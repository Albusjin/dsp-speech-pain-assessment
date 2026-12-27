"""Post-hoc V3 sensitivity analysis. Fit within-speaker differences on training people only."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.models.fusion import (binary_threshold, cache, membership, require, score, standardized,
                               write_json, sha, fold_version)
from src.models.fusion_frames import cohort, extract, BUNDLE
from src.models.fusion_opt import weights
from src.models.fusion_v3 import DSP, summary


def paired_fit(x, y, pid, z):
    # Removing person means is equivalent to fitting all within-person differences.
    # A single global training center is applied to every validation/test row.
    return paired_sb_fit(x, y, pid, z, lam_b=0.0, lam=1.0)


def paired_sb_fit(x, y, pid, z, lam_b=1.0, lam=1.0):
    """Within-speaker covariance fit with explicit between-speaker covariance penalty:
    (S_W + lam_b * S_B + lam * I) beta = r_W.
    When lam_b=0, reduces exactly to the original paired_fit (S_W + lam * I) beta = r_W.
    """
    w = weights(pid, True)
    center = np.average(x, axis=0, weights=w)
    target = 2*y-1.
    intercept = np.average(target, weights=w)
    a, b = x.copy(), target.copy()
    x_between = np.zeros_like(x)
    for p in np.unique(pid):
        take = pid == p
        mu_p = a[take].mean(axis=0)
        a[take] -= mu_p
        b[take] -= b[take].mean()
        x_between[take] = mu_p - center
    s_w = (a.T*w)@a
    if lam_b > 0.0:
        s_b = (x_between.T*w)@x_between
        gram = s_w + float(lam_b) * s_b
    else:
        gram = s_w
    gram.flat[::len(gram)+1] += float(lam)
    beta = solve(gram, a.T@(w*b), assume_a="pos")
    return intercept+(z-center)@beta


def paired_predict(data, x, d, role, fold, name):
    y = data.target.to_numpy(int)
    pid = data.pid.to_numpy()
    scores = np.full(len(y), np.nan)
    for j in (0, 1, 2, -1):
        tr, va = (role >= 0) & (role != j), role == j
        u, v = standardized(x, tr, va)
        a, b = standardized(d, tr, va)
        scale = np.sqrt(a.shape[1])
        train = np.c_[u/np.sqrt(u.shape[1]), .25*a/scale]
        test = np.c_[v/np.sqrt(u.shape[1]), .25*b/scale]
        scores[va] = paired_fit(train, y[tr], pid[tr], test)
    require(np.isfinite(scores).all(), "fold coverage")
    cut = binary_threshold(data.loc[role >= 0, ["pid", "target"]], scores[role >= 0], 0.)
    val = role == -1
    return data.loc[val, ["sample_id", "pid", "variant_id"]].assign(
        task="ge4", outer_fold=fold, model=name, y_true=y[val], threshold=cut,
        decision_score=scores[val], y_pred=(scores[val] >= cut).astype(int))


def diagnostic(pred):
    base = pred[pred.model == "baseline"].set_index("sample_id").sort_index()
    lp = pred[pred.model == "lowpass"].set_index("sample_id").sort_index()
    require(base.index.equals(lp.index) and base.y_true.equals(lp.y_true)
            and base.pid.equals(lp.pid) and base.outer_fold.equals(lp.outer_fold), "unpaired")
    def diff(mask):
        return score(lp.loc[mask], (0, 1))-score(base.loc[mask], (0, 1))
    removed = [diff(base.pid != p) for p in base.pid.unique()]
    changed = (lp.y_pred == lp.y_true).astype(int)-(base.y_pred == base.y_true).astype(int)
    auc = []
    for person, sub in base.groupby("pid"):
        if sub.y_true.nunique() == 2:
            auc.append(roc_auc_score(sub.y_true, lp.loc[sub.index, "decision_score"])
                       -roc_auc_score(sub.y_true, sub.decision_score))
    return dict(pair=["lowpass", "baseline"], deletion_range=[min(removed), max(removed)],
                fold_deltas=[diff(base.outer_fold == i) for i in range(5)
                             if base.loc[base.outer_fold == i, "y_true"].nunique() == 2],
                changed_to_right=int((changed > 0).sum()), changed_to_wrong=int((changed < 0).sum()),
                within_auc_up=sum(int(v > 1e-10) for v in auc),
                within_auc_down=sum(int(v < -1e-10) for v in auc), within_n=len(auc))


def main():
    parser = argparse.ArgumentParser()
    for k in ("bundle", "weights", "chunks", "core", "output"):
        parser.add_argument("--"+k, type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    receipt = dict(package="tame-pair-3.1.0", seed=42, stage="posthoc", bundle=BUNDLE,
                   source=sha(Path(__file__)), step="inputs", exit_code=1)
    try:
        ref = json.loads((args.core/"receipt.json").read_text(encoding="utf8"))
        rows, folds = cohort(args.bundle, out/"private")
        require(ref["exit_code"] == 0 and ref["stage"] == "formal"
                and ref["fold_version"] == fold_version(folds), "wrong source")
        receipt["fold_version"] = fold_version(folds)
        for rel in ("predictions.csv", "cold/predictions.csv"):
            require(sha(args.core/rel) == ref["artifacts"][rel], "source digest")
        pred = pd.read_csv(args.core/"predictions.csv", dtype={"pid": str, "sample_id": str})
        pred = pred[pred.model.isin(["baseline", "lowpass"])].copy()
        require(set(pred.sample_id) == set(rows.sample_id), "missing samples")
        cold = set(pd.read_csv(args.core/"cold/predictions.csv", dtype={"sample_id": str}).sample_id)
        receipt["sensitivity"] = {"full": diagnostic(pred), "cold": diagnostic(pred[pred.sample_id.isin(cold)])}
        print(receipt["sensitivity"], flush=True)
        receipt["step"] = "training"
        blocks = extract("m5", rows, args.bundle, args.weights, args.chunks, args.device)
        if "cache_sha256" in ref:
            pins = json.loads(Path(__file__).with_name("fusion_ref.json").read_text())
            require(args.cache is not None and ref["cache_sha256"] == pins["cache"]["m5"], "cache expected")
            blocks["ssl"] = cache(args.cache, "m5", rows.sample_id.astype(str).tolist(),
                                  ref["cache_sha256"], False)[:, 0].copy()
        predictions = [pred]
        with threadpool_limits(3):
            for i in range(5):
                role = rows.pid.map(membership(folds, i)).to_numpy()
                for k in ("ssl", "lp"):
                    predictions.append(paired_predict(rows, blocks[k].astype(float), rows[DSP].to_numpy(float),
                                                      role, i, "paired_"+k))
        receipt["step"] = "evaluation"
        data = pd.concat(predictions, ignore_index=True)
        for sub, part, dest in (("full", data, out), ("cold", data[data.sample_id.isin(cold)], out/"cold")):
            r = summary(part, dest)
            receipt[sub] = r
            print(sub, r["metrics"])
        receipt.update(exit_code=0, step="complete")
    except Exception as exc:
        receipt["error_type"] = type(exc).__name__
        raise
    finally:
        write_json(out/"receipt.json", receipt)


if __name__ == "__main__":
    main()
