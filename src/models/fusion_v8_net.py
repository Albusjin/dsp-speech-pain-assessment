"""Shallow Wav2Vec2-base, matched DSP inputs and controlled fine-tuning."""
import copy

import numpy as np
from scipy.signal import butter, sosfiltfilt
import torch
from torch import nn
from torch.nn import functional as F

from src.models.fusion import require, sha
from src.models.fusion_frames import MODELS

PRIMARY = ("lora", "lora_dsp")
EXTRA = ("mean", "attention", "partial", "nrs", "adversary", "joint")
HP = butter(6, 150, "high", fs=16000, output="sos")
BANDS = 16


def waveform(x):
    return sosfiltfilt(HP, x).astype("f4")


def spectral(x):
    """Match the 400-sample receptive field and stride of the convolutional stack."""
    w = np.lib.stride_tricks.sliding_window_view(x, 400)[::320]
    p = abs(np.fft.rfft(w*np.hamming(400), n=512)[:, :256])**2
    p = p.reshape(len(w), BANDS, -1).mean(2)
    z = np.log((p+1e-12)/(p.mean(1, keepdims=True)+1e-12))
    return ((z-z.mean(0))/(z.std(0)+.1)).astype("f4")


def weights(folder):
    for name, h in MODELS["m5"][2].items():
        require(sha(folder/name) == h, "weight_digest")
    return torch.load(folder/"pytorch_model.bin", map_location="cpu", weights_only=True)


class Front(nn.Module):
    """Exact eval-mode L0 of the pinned checkpoint. No temporal padding across sentences."""
    def __init__(self, state):
        super().__init__()
        prefix = "wav2vec2."
        for name, value in state.items():
            if name.startswith(prefix) and name.startswith(
                    tuple(prefix+p for p in ("feature_extractor.", "feature_projection.",
                                             "encoder.pos_conv_embed.", "encoder.layer_norm."))):
                self.register_buffer(name[len(prefix):].replace(".", "__"), value)
        v = self.get("encoder.pos_conv_embed.conv.weight_v")
        g = self.get("encoder.pos_conv_embed.conv.weight_g")
        self.register_buffer("pos", v*(g/v.norm(dim=(0, 1), keepdim=True)))

    def get(self, name):
        return getattr(self, name.replace(".", "__"))

    def pair(self, name):
        return self.get(name+".weight"), self.get(name+".bias")

    def forward(self, signal):
        x = (signal-signal.mean())/torch.sqrt(signal.var(unbiased=False)+1e-7)
        x = x[None, None, :]
        for j, stride in enumerate((5, 2, 2, 2, 2, 2, 2)):
            k = f"feature_extractor.conv_layers.{j}."
            x = F.conv1d(x, self.get(k+"conv.weight"), stride=stride)
            if j == 0:
                x = F.group_norm(x, 512, *self.pair(k+"layer_norm"))
            x = F.gelu(x)
        h = F.layer_norm(x.transpose(1, 2), (512,), *self.pair("feature_projection.layer_norm"))
        h = F.linear(h, *self.pair("feature_projection.projection"))
        y = F.conv1d(h.transpose(1, 2), self.pos, self.get("encoder.pos_conv_embed.conv.bias"),
                     padding=64, groups=16)[:, :, :-1]
        return F.layer_norm(h+F.gelu(y.transpose(1, 2)), (768,), *self.pair("encoder.layer_norm"))[0]


class Increment(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.down = nn.Linear(d, 8, bias=False)
        self.up = nn.Linear(8, d, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return 2*self.up(self.down(x))


class Block(nn.Module):
    """First post-norm encoder layer with explicit padding mask, dropout off."""
    def __init__(self, d=768, heads=12):
        super().__init__()
        self.heads = heads
        self.attention = nn.ModuleDict({k+"_proj": nn.Linear(d, d) for k in ("q", "k", "v", "out")})
        self.layer_norm = nn.LayerNorm(d)
        self.feed_forward = nn.ModuleDict(dict(intermediate_dense=nn.Linear(d, 4*d),
                                               output_dense=nn.Linear(4*d, d)))
        self.final_layer_norm = nn.LayerNorm(d)
        self.adapt = nn.ModuleDict()

    @classmethod
    def pretrained(cls, state):
        base = cls()
        prefix = "wav2vec2.encoder.layers.0."
        base.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}, strict=True)
        return base.requires_grad_(False)

    def forward(self, h, mask):
        n, t, d = h.shape

        def project(k):
            y = self.attention[k+"_proj"](h)
            if k in self.adapt:
                y = y+self.adapt[k](h)
            return y.reshape(n, t, self.heads, -1).transpose(1, 2)

        x = F.scaled_dot_product_attention(project("q"), project("k"), project("v"),
                                           attn_mask=mask[:, None, None, :])
        x = self.attention["out_proj"](x.transpose(1, 2).reshape(n, t, d))
        y = self.layer_norm(x+h)
        z = self.feed_forward["output_dense"](F.gelu(self.feed_forward["intermediate_dense"](y)))
        return self.final_layer_norm(y+z)


class Classifier(nn.Module):
    def __init__(self, base, name):
        super().__init__()
        require(name in PRIMARY+EXTRA, "model")
        self.name = name
        self.use_dsp = name in ("lora_dsp", "nrs", "adversary", "joint")
        d = base.layer_norm.normalized_shape[0]
        self.encoder = copy.deepcopy(base).requires_grad_(name == "partial")
        size = min(d, 128)
        self.proj = nn.Linear(d, size)
        self.guide = nn.Linear(BANDS, size, bias=False)
        self.attend = nn.Linear(size, 1)
        self.output = nn.Sequential(nn.LayerNorm(2*size), nn.Linear(2*size, 3))
        if name not in ("partial", "mean", "attention"):
            self.encoder.adapt = nn.ModuleDict({k: Increment(d) for k in ("q", "v")})

    def forward(self, x, dsp, mask):
        h = self.proj(self.encoder(x, mask))
        if self.use_dsp:
            h = h+self.guide(dsp)
        h = h.float().tanh()
        logits = self.attend(h).float().squeeze(-1) if self.name != "mean" else torch.zeros_like(mask, dtype=h.dtype)
        a = logits.masked_fill(~mask, -torch.inf).softmax(1).unsqueeze(-1)
        mu = (a*h).sum(1)
        sigma = ((a*(h-mu[:, None]).square()).sum(1)+1e-5).sqrt()
        feat = self.output[0](torch.cat([mu, sigma], dim=1))
        head = self.output[1]
        yz = F.linear(feat, head.weight[:2], head.bias[:2])
        reverse = feat.detach()-.10*(feat-feat.detach())
        c = F.linear(reverse, head.weight[2:], head.bias[2:])
        return torch.cat([yz, c], dim=1).float()


def targets(train, device):
    """No data from the held-out people. Column order y, weight, NRS, cold, condition weight."""
    counts = train.groupby("pid").pid.transform("size")
    w = 1./counts
    w = w/w.mean()
    low = train[train.target.eq(0)]
    both = low.groupby("pid").condition.transform("nunique").eq(2)
    pairs = low.loc[both]
    n = pairs.groupby(["pid", "condition"]).pid.transform("size")
    require(len(n) > 0, "no_condition_pairs")
    cw = (1./n).reindex(train.index, fill_value=0.)
    cw = cw/cw.mean()
    z = np.column_stack([train.target, w, (train.pain_score_revised-3.5)/3,
                         train.condition.eq("cold").astype(float), cw])
    require(np.isfinite(z).all(), "targets")
    return torch.tensor(z, device=device, dtype=torch.float32)


def loss(name, out, target):
    y, w, nrs, cond, cw = target.unbind(1)
    pred, reg, domain = out.unbind(1)
    obj = w*F.binary_cross_entropy_with_logits(pred, y, reduction="none")
    if name in ("nrs", "joint"):
        obj = obj+.25*w*F.smooth_l1_loss(reg, nrs, reduction="none")
    if name in ("adversary", "joint"):
        obj = obj+cw*F.binary_cross_entropy_with_logits(domain, cond, reduction="none")
    return obj.mean()
