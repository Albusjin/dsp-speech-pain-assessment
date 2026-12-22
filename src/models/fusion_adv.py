"""Small shared head on frozen features. PID labels are training supervision only."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.models.fusion import standardized, require
from src.models.fusion_opt import weights


def reverse(x, strength):
    # Forward identity, gradient multiplied by -strength; no gradient to the target.
    return x.detach()+strength*(x.detach()-x)


class Head(nn.Module):
    def __init__(self, dimension, people):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(.35), nn.Linear(dimension, 96),
                                 nn.LayerNorm(96), nn.GELU())
        self.pain = nn.Linear(96, 1)
        self.speaker = nn.Linear(96, people)

    def forward(self, x, strength):
        z = self.net(x)
        return self.pain(z).flatten(), self.speaker(reverse(z, strength))


def train_predict(x, z, y, pid, epochs, seed, strength):
    torch.manual_seed(seed)
    speakers, codes = np.unique(pid, return_inverse=True)
    head = Head(x.shape[1], len(speakers))
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.03)
    codes = torch.as_tensor(codes, dtype=torch.long)
    truth = torch.as_tensor(y, dtype=torch.float32)
    w = torch.as_tensor(weights(pid, True), dtype=torch.float32)
    outputs = []
    for epoch in range(epochs):
        head.train()
        scale = strength*min(1., (epoch+1)/(epochs*.5))
        for batch in torch.randperm(len(x)).split(192):
            optimizer.zero_grad(set_to_none=True)
            score, speaker = head(x[batch], scale)
            task = F.binary_cross_entropy_with_logits(score, truth[batch], reduction="none")
            identity = F.cross_entropy(speaker, codes[batch], reduction="none")
            loss = ((task+identity)*w[batch]).mean()
            loss.backward()
            optimizer.step()
        if epoch >= epochs//2:
            head.eval()
            with torch.no_grad():
                logit = head.pain(head.net(z)).flatten()
                outputs.append(2*logit.sigmoid()-1.)
    return torch.stack(outputs).mean(0).numpy()


def neural_scores(blocks, y, pid, tr, va, seeds, epochs, strength):
    pairs = []
    for k, scale in (("full", 1.), ("lp", 1.), ("dsp", .5)):
        a, b = standardized(blocks[k], tr, va)
        pairs.append([p*(scale*np.sqrt(1536/p.shape[1])) for p in (a, b)])
    x, z = [torch.tensor(np.column_stack([p[j] for p in pairs]), dtype=torch.float32)
            for j in range(2)]
    result = {}
    for name, factor in (("control", 0.), ("adv", strength)):
        outputs = [train_predict(x, z, y[tr], pid[tr], epochs, seed, factor) for seed in seeds]
        result[name] = np.mean(outputs, axis=0)
        require(np.isfinite(result[name]).all(), "neural scores")
    return result
