"""Exploratory v4 extension: cumulative binary losses with shared voice coefficients."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from src.models.fusion import (binary_threshold, membership, require, standardized,
                               sha, write_json, fold_version)
from src.models.fusion_frames import cohort
from src.models.fusion_v4 import cached, weights, DSP, summary

CUTS = np.arange(2, 11)
MAIN = (CUTS == 4).astype(float)
LOSSES = dict(binary=MAIN, ordinal=np.ones(9)/9, joint=.5*MAIN+.5/9)
PENALTY = .25
BIAS_PENALTY = .01


def objective(params, x, labels, w, alpha):
    beta, bias = params[:-len(alpha)], params[-len(alpha):]
    logits = (x@beta)[:, None]+bias
    loss = (np.logaddexp(0., logits)-labels*logits)@alpha
    val = w@loss+.5*PENALTY*(beta@beta)+.5*BIAS_PENALTY*(alpha@(bias*bias))
    err = (expit(logits)-labels)*w[:, None]*alpha
    grad = np.r_[x.T@err.sum(1)+PENALTY*beta, err.sum(0)+BIAS_PENALTY*alpha*bias]
    return val, grad


def fit(x, rating, pid, alpha):
    require(np.isfinite(rating).all() and np.all((rating >= 1) & (rating <= 10)), "ratings")
    y = (rating[:, None] >= CUTS).astype(float)
    w = weights(pid, True)
    p = (w@y+.5)/(w.sum()+1.)
    init = np.r_[np.zeros(x.shape[1]), np.log(p/(1-p))*np.sign(alpha)]
    result = minimize(objective, init, args=(x, y, w, alpha), method="L-BFGS-B", jac=True,
                      options=dict(maxiter=600, ftol=1e-10, gtol=1e-6))
    require(result.success and np.isfinite(result.x).all(), "convergence")
    # Re-solve the scalar intercept equations at the fitted slope. Missing NRS
    # levels give identical targets and must produce exactly equal cut offsets.
    proj = x@result.x[:-9]
    bias = result.x[-9:].copy()
    bound = w.sum()/BIAS_PENALTY+1.
    for j in np.flatnonzero(alpha):
        count = w@y[:, j]
        bias[j] = brentq(lambda b: w@expit(proj+b)-count+BIAS_PENALTY*b, -bound, bound)
    require(np.all(np.diff(bias[alpha > 0]) <= 1e-6), "ordered offsets")
    return result.x[:-9], bias


def predict(rows, role, xs, dsp, i):
    n = len(rows)
    preds = {p+k: np.full(n, np.nan) for p in ("", "lp_") for k in LOSSES}
    tr, te = role >= 0, role == -1
    for j in (0, 1, 2, -1):
        va = role == j
        use = tr & ~va
        train = rows.loc[use]
        a, b = standardized(dsp, use, va)
        for prefix, raw in zip(("", "lp_"), xs):
            u, v = standardized(raw, use, va)
            x = np.c_[u/np.sqrt(u.shape[1]), .25*a/np.sqrt(a.shape[1])]
            z = np.c_[v/np.sqrt(u.shape[1]), .25*b/np.sqrt(a.shape[1])]
            for k, alpha in LOSSES.items():
                beta, bias = fit(x, train.score.to_numpy(float), train.pid.to_numpy(), alpha)
                preds[prefix+k][va] = z@beta+bias[2]
    result = []
    for name, s in preds.items():
        require(np.isfinite(s).all(), "scores")
        threshold = binary_threshold(rows.loc[tr, ["pid", "target"]], s[tr], 0.)
        result.append(rows.loc[te, ["sample_id", "pid", "variant_id"]].assign(
            task="ge4", model=name, outer_fold=i, threshold=threshold,
            decision_score=s[te], y_true=rows.target.to_numpy(int)[te],
            y_pred=(s[te] >= threshold).astype(int)))
    return pd.concat(result, ignore_index=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, default=Path("outputs/releases/TAME_private_v1.zip"))
    p.add_argument("--chunks", type=Path, default=Path("outputs/fusion-v3/chunks"))
    p.add_argument("--core", type=Path, default=Path("outputs/fusion-v4/formal"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = dict(stage="posthoc", package="tame-ordinal-4.1.0", seed=42, source=sha(Path(__file__)),
                  losses={k: a.tolist() for k, a in LOSSES.items()}, penalty=PENALTY,
                  bias_penalty=BIAS_PENALTY, step="inputs", exit_code=1)
    try:
        rows, folds = cohort(args.bundle, out/"private")
        xs = cached(rows, args.chunks, report)
        dsp = rows[DSP].to_numpy(float)
        ref = json.loads((args.core/"receipt.json").read_text(encoding="utf8"))
        require(ref["stage"] == "formal" and ref["exit_code"] == 0 and
                ref["cache_digest"] == report["cache_digest"] and
                ref["fold_version"] == fold_version(folds) and
                ref["artifacts"]["predictions.csv"] == sha(args.core/"predictions.csv"), "v4 inputs")
        report.update(fold_version=fold_version(folds), core_receipt=sha(args.core/"receipt.json"))
        require(np.array_equal(rows.score.to_numpy(float) >= 4, rows.target.to_numpy(int)), "target")
        base = pd.read_csv(args.core/"predictions.csv", dtype={"pid": str, "sample_id": str})
        pred = [base[base.model.isin(["baseline", "lp_baseline"])]]
        report["step"] = "training"
        with threadpool_limits(3):
            for i in range(5):
                role = rows.pid.map(membership(folds, i)).to_numpy()
                pred.append(predict(rows, role, xs, dsp, i))
                print("fold", i+1, round(time.monotonic()-start, 2), flush=True)
        data = pd.concat(pred, ignore_index=True)
        require(data.model.nunique() == 8 and data.groupby("model").sample_id.nunique().eq(3542).all(),
                "coverage")
        cold = rows.condition.eq("cold")
        cold &= rows.pid.isin(rows[cold].groupby("pid").target.nunique().loc[lambda t: t == 2].index)
        report["step"] = "summary"
        for key, part, folder in (("full", data, out), ("cold", data[data.sample_id.isin(
                rows.loc[cold, "sample_id"])], out/"cold")):
            report[key] = summary(part, folder)
            print(key, pd.DataFrame(report[key]["metrics"]).to_string(index=False))
        report.update(exit_code=0, step="complete")
    except Exception as exc:
        report["error_type"] = type(exc).__name__
        raise
    finally:
        report["seconds"] = round(time.monotonic()-start, 2)
        report["artifacts"] = {f.relative_to(out).as_posix(): sha(f)
                               for d in (out, out/"cold") for f in d.glob("*.csv")}
        write_json(out/"receipt.json", report)


if __name__ == "__main__":
    main()
