"""Round nine: fold-local controls, late fusion and pair-augmented shallow adapters."""
import copy

import numpy as np
from scipy.optimize import minimize
from sklearn.svm import LinearSVC
import torch
from torch import nn
from torch.nn import functional as F

from src.models import fusion_v8_net as net
from src.models.fusion import pid_ridge, require, standardized
from src.models.fusion_spectra import PANELS

SEEDS = (42, 142, 242, 342, 442)
VARIANTS = ("speech", "speech_dsp", "rank", "rank_dsp")
SEVEN = ("ssl", *PANELS)


def weight(rows):
    w = 1./rows.groupby("pid").pid.transform("size").to_numpy()
    return w/w.mean()


def projection(a, b, rows):
    pid = rows.pid.to_numpy()
    low = rows.target.eq(0).to_numpy()
    cold = rows.condition.eq("cold").to_numpy()
    gaps = []
    for p in np.unique(pid):
        g = (pid == p) & low
        if (g & cold).any() and (g & ~cold).any():
            gaps.append(a[g & cold].mean(0)-a[g & ~cold].mean(0))
    require(len(gaps) >= 2, "projection_pairs")
    u = np.mean(gaps, 0)
    u /= max(np.linalg.norm(u), 1e-12)
    return tuple(x-(x@u)[:, None]*u for x in (a, b))


def convex(x, train, inside):
    w = weight(inside)/len(inside)
    y = 2.*inside.target.to_numpy()-1
    init = np.full(x.shape[1], 1/x.shape[1])
    z = x[train]

    def loss(beta):
        err = z@beta-y
        return (w@(err*err)+.005*np.sum((beta-init)**2),
                2*z.T@(w*err)+.01*(beta-init))

    fit = minimize(loss, init, jac=True, method="SLSQP", bounds=[(0., 1.)]*len(init),
                   constraints={"type": "eq", "fun": lambda a: a.sum()-1},
                   options={"ftol": 1e-11, "maxiter": 200})
    require(fit.success and abs(fit.x.sum()-1) < 1e-7, "weights")
    return x@fit.x, fit.x.tolist()


def mlp(a, b, y, w, device, seed):
    torch.manual_seed(seed)
    head = nn.Sequential(nn.Linear(a.shape[1], 96), nn.GELU(), nn.Dropout(.2), nn.Linear(96, 1)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=.001)
    x, z, y, w = [torch.tensor(t, device=device, dtype=torch.float32) for t in (a, b, y, w)]
    for _ in range(12):
        for ix in torch.randperm(len(y), device=device).split(64):
            opt.zero_grad(set_to_none=True)
            obj = F.binary_cross_entropy_with_logits(head(x[ix]).flatten(), y[ix], weight=w[ix])
            obj.backward()
            opt.step()
    with torch.no_grad():
        return head.eval()(z).flatten().cpu().numpy()


def controls(blocks, inside, tr, va, device, seed):
    y, pid = inside.target.to_numpy(int), inside.pid.to_numpy()
    out, dsp = {}, []

    def ridge(k, a, b):
        coef, bias = pid_ridge(a, y, pid, 1.)
        out[k] = b@coef+bias

    for k in SEVEN:
        a, b = standardized(blocks[k], tr, va)
        a, b = a/np.sqrt(a.shape[1]), b/np.sqrt(a.shape[1])
        ridge(k, a, b)
        ridge("orth_"+k, *projection(a, b, inside))
        if k != "ssl":
            dsp.append((a, b))
    a, b = [np.column_stack(v)/np.sqrt(len(dsp)) for v in zip(*dsp)]
    ridge("matched_ridge", a, b)
    w = weight(inside)
    svm = LinearSVC(C=1, dual=True, random_state=seed, max_iter=5000).fit(a, y, sample_weight=w)
    require(svm.n_iter_ < 5000, "svm")
    out["matched_svm"] = svm.decision_function(b)
    out["matched_mlp"] = mlp(a, b, y, w, device, seed)
    return out


def second_layer(state):
    prefix = "wav2vec2.encoder.layers.1."
    return net.Block.pretrained({k.replace(prefix, "wav2vec2.encoder.layers.0."): v
                                 for k, v in state.items() if k.startswith(prefix)})


class Shallow(nn.Module):
    def __init__(self, bases, dim, use_dsp):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(b).requires_grad_(False) for b in bases])
        d = bases[0].layer_norm.normalized_shape[0]
        for layer in self.layers:
            layer.adapt = nn.ModuleDict({k: net.Increment(d) for k in ("q", "v")})
        self.proj = nn.Linear(d, 128)
        self.att = nn.Linear(128, 1)
        self.dsp = nn.Sequential(nn.Linear(dim, 96), nn.GELU(), nn.Dropout(.25))
        self.fc = nn.Sequential(nn.LayerNorm(352), nn.Dropout(.2), nn.Linear(352, 1))
        self.use_dsp = use_dsp

    def forward(self, bank, idx, dsp):
        h, _, mask = bank.get(idx)
        for layer in self.layers:
            h = layer(h, mask)
        h = self.proj(h).float().tanh()
        a = self.att(h).float().squeeze(-1).masked_fill(~mask, -torch.inf).softmax(1).unsqueeze(-1)
        mu = (a*h).sum(1)
        std = ((a*(h-mu[:, None]).square()).sum(1)+1e-5).sqrt()
        spec = self.dsp(dsp[torch.as_tensor(idx, device=bank.device)])
        return self.fc(torch.cat([mu, std, spec if self.use_dsp else torch.zeros_like(spec)], 1)).flatten().float()


def pair_pool(rows):
    cold = rows.condition.eq("cold").to_numpy()
    pid = rows.pid.to_numpy()
    y = rows.target.to_numpy()
    pairs = []
    for p in np.unique(pid):
        ok = cold & (pid == p)
        hi, lo = np.flatnonzero(ok & (y == 1)), np.flatnonzero(ok & (y == 0))
        if len(hi) and len(lo):
            pairs.append((hi, lo))
    require(len(pairs) > 0, "no_pairs")
    return pairs


def train_net(name, seed, bases, bank, dsp, tr, va, rows, smoke):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pair_rng = np.random.default_rng(seed+10000)
    device = bank.device
    model = Shallow(bases, dsp.shape[1], name.endswith("_dsp")).to(device)
    train = rows.iloc[tr]
    pool = pair_pool(train)
    y = torch.as_tensor(train.target.to_numpy(float), device=device, dtype=torch.float32)
    w = torch.as_tensor(weight(train), device=device, dtype=torch.float32)
    opt = torch.optim.AdamW([
        {"params": [p for p in model.layers.parameters() if p.requires_grad], "lr": .0002},
        {"params": [p for k, p in model.named_parameters() if not k.startswith("layers.")], "lr": .0005}])
    mixed = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed, init_scale=64.)
    rank = name.startswith("rank")
    for _ in range(1 if smoke else 8):
        order = rng.permutation(len(tr))
        for start in range(0, len(tr), 32):
            ix = order[start:start+32]
            selected = ix
            if rank:
                pairs = [pool[k] for k in pair_rng.integers(len(pool), size=8)]
                selected = np.r_[ix, [pair_rng.choice(h) for h, _ in pairs],
                                 [pair_rng.choice(l) for _, l in pairs]]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.float16, enabled=mixed):
                logits = model(bank, tr[selected], dsp)
            ids = torch.as_tensor(ix, device=device)
            obj = F.binary_cross_entropy_with_logits(logits[:len(ix)], y[ids], weight=w[ids])
            if rank:
                obj = obj+.5*F.softplus(logits[-8:]-logits[-16:-8]).mean()
            scaler.scale(obj).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            scaler.step(opt)
            scaler.update()
    model.eval()
    with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=mixed):
        return torch.cat([model(bank, va[i:i+32], dsp) for i in range(0, len(va), 32)]).cpu().numpy()
