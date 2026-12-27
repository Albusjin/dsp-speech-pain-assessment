"""Exploratory fixed-classifier stress test and separate condition-only probes."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.models.fusion_v7 import (ROOT, VIEWS, PLAN, audit, dsp, inputs, membership, normalized,
                                  pid_ridge, require, sha, split, v6, wav, write_json)

CHECKS = Path("docs/FUSION_V7_CHECKS.md")
STRESS = ROOT/"stress.csv"
PROBE = ROOT/"probe.csv"


def low_pairs(rows):
    low = rows.target.eq(0)
    n = rows[low].groupby("pid").condition.nunique()
    return (low & rows.pid.isin(n[n.eq(2)].index)).to_numpy()


def probe(rows, folds, views):
    parts = []
    keep = low_pairs(rows)
    y = rows.condition.eq("cold").to_numpy(int)
    pid = rows.pid.to_numpy()
    for i in range(5):
        role = rows.pid.map(membership(folds, i)).to_numpy()
        tr, te = (role >= 0) & keep, (role == -1) & keep
        require(set(pid[tr]).isdisjoint(pid[te]), "probe overlap")
        if not te.any():
            continue
        for view, blocks in views.items():
            for panel in ("ssl", "quiet"):
                a, b = normalized(blocks[panel], tr, te)
                coef, bias = pid_ridge(a, y[tr], pid[tr], 1.)
                parts.append(rows.loc[te, ["sample_id", "pid"]].assign(
                    model=view+"_"+panel, outer_fold=i, decision_score=b@coef+bias, y_true=y[te]))
    data = pd.concat(parts, ignore_index=True)
    require(data.pid.nunique() == 20 and not data.duplicated(["sample_id", "model"]).any()
            and data.groupby("model").size().eq(keep.sum()).all()
            and np.isfinite(data.decision_score).all(), "condition coverage")
    return data


def stress(rows, folds, views, base, choices):
    pred = []
    for i in range(5):
        role = rows.pid.map(membership(folds, i)).to_numpy()
        tr, te = role >= 0, role == -1
        inside = rows[tr]
        cut = base[base.outer_fold.eq(i)].threshold.unique()
        require(len(cut) == 1, "single threshold")
        beta = choices[i]["stack"]
        scores = np.zeros((te.sum(), len(views)))
        for k in ("ssl", *dsp.PANELS):
            # Concatenate only held-out views. Training rows appear exactly once.
            data = np.concatenate([views["raw"][k][tr]]+[x[k][te] for x in views.values()])
            train = np.arange(len(data)) < tr.sum()
            a, b = normalized(data, train, ~train)
            w, bias = pid_ridge(a, inside.target.to_numpy(), inside.pid.to_numpy(), 1.)
            scores += beta[k]*(b@w+bias).reshape(len(views), -1).T
        for name, s in zip(views, scores.T):
            pred.append(rows.loc[te, ["sample_id", "pid"]].assign(
                model="fixed_"+name, outer_fold=i, threshold=cut[0], decision_score=s,
                y_true=rows.target[te].to_numpy(), y_pred=(s >= cut[0]).astype(int)))
    data = pd.concat(pred, ignore_index=True)
    audit(data, rows, folds)
    a = data[data.model.eq("fixed_raw")].sort_values("sample_id")
    b = base.sort_values("sample_id")
    require(np.allclose(a.decision_score, b.decision_score, atol=1e-7, rtol=0)
            and np.array_equal(a.y_pred, b.y_pred), "fixed replay")
    return data


def main():
    start = time.monotonic()
    require(not STRESS.exists() and not PROBE.exists(), "preserve checks")
    rows, folds = wav.frames.cohort(wav.ARCHIVE, ROOT/"check")
    info = dict(plan=sha(PLAN), checks=sha(CHECKS), source=sha(Path(__file__)), seed=42)
    raw = dsp.read(Path("outputs/fusion-v5/spectra/features.npz"), rows)
    raw["ssl"], _ = v6.cached(rows, Path("outputs/fusion-v3/chunks"), info)
    record = json.loads((ROOT/"raw.json").read_text())
    require(record["predictions"] == sha(ROOT/"raw.csv") and record["plan"] == sha(PLAN)
            and record["inputs"]["cache_digest"] == info["cache_digest"], "raw reference")
    info["raw"] = sha(ROOT/"raw.json")
    base = pd.read_csv(ROOT/"raw.csv", dtype={"pid": str, "sample_id": str})
    audit(base, rows, folds)
    array, _ = inputs(rows, 4, info)
    views = dict(raw=raw, **{k: split(array[:, i]) for i, k in enumerate(VIEWS)})
    del array
    cond = probe(rows, folds, views)
    fixed = stress(rows, folds, views, base[base.model.eq("raw_stack")], record["steps"])
    fixed.to_csv(STRESS, index=False)
    cond.to_csv(PROBE, index=False)
    info.update(exit_code=0, stress=sha(STRESS), probe=sha(PROBE), seconds=time.monotonic()-start)
    write_json(ROOT/"checks.json", info)


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
