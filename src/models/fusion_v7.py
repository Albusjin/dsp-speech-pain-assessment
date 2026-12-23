"""Matched interventions. Nested evaluation, with a fixed condition penalty control."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from src.models import fusion_v7_audio as wav, fusion_v7_voice as voice, fusion_v6 as v6
from src.models.fusion import binary_threshold, fold_version, membership, pid_ridge, require, sha, write_json
from src.models.fusion_opt import weights
from src.models.fusion_v5 import normalized, blend
from src.models.fusion_v7_audio import ROOT, VIEWS, PLAN, dsp

ALL = ("raw", *VIEWS, "voice")
PRIMARY = "hp150_stack"
REFERENCES = ("v5_spectral_stack", "v5_spectral_stack_avg", "v5_spectral_only", "clean_stack",
              "full_ssl", "only_0", "lp_ssl_0.1")


def inputs(rows, total, info):
    paths = {}
    meta = None
    for i in range(total):
        obj = json.loads((ROOT/f"part_{i}_{total}.json").read_text())
        if i == 0:
            meta = obj["meta"]
        require(obj["exit_code"] == 0 and meta == obj["meta"] and
                all(meta[k] == v for k, v in wav.source().items()), "wave receipt")
        for name, digest in obj["chunks"].items():
            require(name not in paths, "duplicate chunk")
            paths[name] = digest
    sig = json.dumps(meta, sort_keys=True)
    require(len(paths) == (len(rows)+99)//100, "missing chunks")
    tensors, counts = [], []
    for i in range(0, len(rows), 100):
        path = ROOT/"chunks"/f"wav_{i:04}.npz"
        require(sha(path) == paths[path.name], "shard mismatch")
        a, n = wav.read(path, rows.sample_id.iloc[i:i+100].astype(str).tolist(), sig)
        tensors.append(a)
        counts.append(n)
    info.update(meta=meta, chunks=paths)
    return np.concatenate(tensors), np.concatenate(counts)


def voice_data(rows, info):
    obj = json.loads(voice.DEST.with_suffix(".json").read_text())
    require(obj["exit_code"] == 0 and obj["meta"] == wav.source() and obj["voice"] == sha(voice.DEST)
            and obj["source"] == sha(Path(voice.__file__)) and obj["names"] == voice.NAMES, "voice receipt")
    info.update(voice=obj)
    with np.load(voice.DEST, allow_pickle=False) as z:
        require(z["ids"].tolist() == rows.sample_id.astype(str).tolist(), "voice order")
        frames = {k: z["spectra"][:, i] for i, k in enumerate(voice.TYPES)}
        return dict(**frames, phonation=z["params"], stable=z["params"][:, :-2]), z["counts"]


def constrained(x, inner):
    """Penalize same-PID cold vs warm low-class mean score gaps, using only inner OOF."""
    w = weights(inner.pid.to_numpy(), True)/len(inner)
    y = 2.*inner.target.to_numpy()-1
    gap = v6.paired_gap(x, inner)
    start = np.full(x.shape[1], 1/x.shape[1])

    def objective(beta):
        d = beta-start
        e = x@beta-y
        g = gap@beta
        return (w@(e*e)+.005*(d@d)+np.mean(g*g),
                2*x.T@(w*e)+.01*d+2*gap.T@g/len(g))

    fit = minimize(objective, start, jac=True, method="SLSQP", bounds=[(0., 1.)]*len(start),
                   constraints={"type": "eq", "fun": lambda a: a.sum()-1},
                   options={"ftol": 1e-11, "maxiter": 200})
    require(fit.success and abs(fit.x.sum()-1) < 1e-7, "condition constraint")
    return fit.x


def fold(rows, role, i, name, blocks):
    require(set(role) == {-1, 0, 1, 2}, "fold roles")
    raw = {}
    choices = {}
    for j in (0, 1, 2, -1):
        tr, va = (role >= 0) & (role != j), role == j
        inside = rows.loc[tr]
        pid = inside.pid.to_numpy()
        y = inside.target.to_numpy(int)
        require(set(pid).isdisjoint(rows.pid[va]), "pid")
        for k, x in blocks.items():
            a, b = normalized(x, tr, va)
            for lam in ((1., .1) if k == "ssl" else (1.,)):
                key = k if lam == 1. else "weak"
                coef, bias = pid_ridge(a, y, pid, lam)
                raw.setdefault(key, np.full(len(rows), np.nan))[va] = b@coef+bias
    require(all(np.isfinite(s).all() for s in raw.values()), "incomplete prediction")
    outputs = dict(raw)

    def stack(key, names, robust=False):
        x = np.column_stack([raw[k] for k in names])
        if robust:
            beta = constrained(x[tr], inside)
        else:
            _, _, beta = blend(inside, x[tr], x[va])
        outputs[key] = x@beta
        choices[key] = dict(zip(names, map(float, beta)))

    if name != "voice":
        names = ("ssl", *dsp.PANELS)
        stack("stack", names)
        stack("dsp", dsp.PANELS)
        stack("guard", names, True)
        outputs["equal"] = np.mean([raw[k] for k in names], axis=0)
    else:
        stack("joint", ("ssl", "phonation", "periodic"))
    parts = []
    for key, scores in outputs.items():
        cut = binary_threshold(inside[["pid", "target"]], scores[tr], 0.)
        parts.append(rows.loc[va, ["sample_id", "pid"]].assign(
            model=name+"_"+key, outer_fold=i, threshold=cut, decision_score=scores[va],
            y_true=rows.loc[va, "target"].to_numpy(), y_pred=(scores[va] >= cut).astype(int)))
    return pd.concat(parts, ignore_index=True), choices


def audit(data, rows, folds):
    test = folds[folds.inner_fold.eq(-1)].set_index("pid").outer_fold
    require(data.groupby("model").size().eq(len(rows)).all()
            and not data.duplicated(["model", "sample_id"]).any(), "coverage")
    g = data.merge(rows[["sample_id", "pid", "target"]], on=["sample_id", "pid"], validate="m:1")
    require(len(g) == len(data) and g.y_true.eq(g.target).all()
            and g.outer_fold.eq(g.pid.map(test)).all() and np.isfinite(g.decision_score).all()
            and np.isfinite(g.threshold).all() and g.decision_score.ge(g.threshold).eq(g.y_pred).all(),
            "alignment")


def load_refs(rows, folds):
    obj = json.loads((v6.ROOT/"receipt.json").read_text())
    path = v6.ROOT/"predictions.csv"
    require(obj["exit_code"] == 0 and obj["predictions"] == sha(path)
            and obj["fold"] == fold_version(folds) and obj["bundle"] == wav.frames.BUNDLE, "v6 reference")
    data = pd.read_csv(path, dtype={"sample_id": str, "pid": str})
    v6.audit(data, rows, folds)
    return data[data.model.isin(REFERENCES)].copy()


def split(x):
    return dict(zip(("ssl", *dsp.PANELS), np.split(x.astype(float), np.cumsum([1536, *dsp.DIMS[:-1]]), 1)))


def receipt(name):
    return ROOT/("voice_model.json" if name == "voice" else name+".json")


def train(rows, folds, name, blocks, meta):
    path = ROOT/(name+".csv")
    start = time.monotonic()
    require(not path.exists() and not receipt(name).exists(), "preserve "+name)
    info = dict(source=sha(Path(__file__)), view=name, plan=sha(PLAN), seed=42, primary=PRIMARY,
                fold=fold_version(folds), inputs=meta, steps=[])
    preds = []
    for i in range(5):
        role = rows.pid.map(membership(folds, i)).to_numpy()
        part, choices = fold(rows, role, i, name, blocks)
        preds.append(part)
        info["steps"].append(choices)
    data = pd.concat(preds, ignore_index=True)
    audit(data, rows, folds)
    data.to_csv(path, index=False)
    info.update(exit_code=0, predictions=sha(path), seconds=time.monotonic()-start)
    write_json(receipt(name), info)
    print(name, round(info["seconds"], 1), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", nargs="+", choices=ALL, default=ALL)
    parser.add_argument("--total", type=int, default=4)
    args = parser.parse_args()
    rows, folds = wav.frames.cohort(wav.ARCHIVE, ROOT/("train_"+args.views[0]))
    if "raw" in args.views:
        info = {}
        path = Path("outputs/fusion-v5/spectra/features.npz")
        blocks = dsp.read(path, rows)
        blocks["ssl"], _ = v6.cached(rows, Path("outputs/fusion-v3/chunks"), info)
        info.update(spectra=sha(path))
        train(rows, folds, "raw", blocks, info)
    if set(args.views)-{"raw"}:
        info = {}
        values, counts = inputs(rows, args.total, info)
        for name in args.views:
            if name in VIEWS:
                train(rows, folds, name, split(values[:, VIEWS.index(name)]), info)
            elif name == "voice":
                voice_info = info.copy()
                voice_blocks, n = voice_data(rows, voice_info)
                require(np.array_equal(n, counts), "VAD reproduction")
                voice_blocks["ssl"] = values[:, VIEWS.index("hp80"), :1536].astype(float)
                train(rows, folds, name, voice_blocks, voice_info)


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
