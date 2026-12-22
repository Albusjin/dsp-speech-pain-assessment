"""Frozen nested TAME v6. No inference-time condition or speaker adaptation."""
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.linalg import solve
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from src.models import fusion_spectra as v5
from src.models.fusion import (binary_threshold, membership, pid_ridge, fold_version,
                               require, sha, write_json)
from src.models.fusion_frames import BUNDLE, cohort
from src.models.fusion_opt import weights
from src.models.fusion_v3 import DSP
from src.models.fusion_v4 import cached, predict_kernel
from src.models.fusion_v5 import normalized, blend
from src.models.fusion_v6_dsp import ARCHIVE, CACHE, ROOT, read

PLAN = Path("docs/FUSION_V6_PLAN.md")
V5 = Path("outputs/fusion-v5/run-spectra")
M1 = Path("outputs/b-real-ablations-v1/a1/ge4/predictions.csv")
CLEAN = ("clean40", "shape40", "lp_ssl")
MULTI = ("clean20", "clean40", "clean80", "shape20", "shape40", "shape80")
OLD = ("baseline", "lp_baseline", *v5.PANELS)
BANDS = ((0, 16), (16, 48), (48, 112), (112, 256))
SINGLE = ("silence", "bottom", "low", "voice", "raw_voice", "voice_norm", "floor",
          "sub", "relative", *MULTI, *v5.PANELS, "lp_ssl", "full_ssl")
PENALTIES = (.1, 1., 10.)


def cold_mask(rows):
    cold = rows.condition.eq("cold")
    eligible = rows[cold].groupby("pid").target.nunique()
    return (cold & rows.pid.isin(eligible[eligible == 2].index)).to_numpy()


def paired_gap(x, rows, low_only=True):
    """One within-person cold minus warm contrast per eligible training person."""
    keep = rows.target.eq(0).to_numpy() if low_only else np.ones(len(x), bool)
    cold = rows.condition.eq("cold").to_numpy()
    people = rows.pid.to_numpy()
    pairs = []
    for pid in np.unique(people):
        ok = keep & (people == pid)
        if (ok & cold).any() and (ok & ~cold).any():
            pairs.append(x[ok & cold].mean(0)-x[ok & ~cold].mean(0))
    require(len(pairs) >= 2, "condition pairs")
    return np.array(pairs)


def screen(x, rows):
    diff = paired_gap(x, rows)
    strength = np.abs(diff.mean(0))/(diff.std(0)+1e-6)
    peaks = np.argsort(-strength, kind="stable")[:16]
    return np.abs(np.arange(x.shape[1])[:, None]-peaks).min(1) > 1


def weighted_fit(a, b, y, w, penalty=1.):
    mu = np.average(a, axis=0, weights=w)
    intercept = np.average(y, weights=w)
    x = a-mu
    g = (x.T*w)@x
    g.flat[::len(g)+1] += penalty
    coef = solve(g, x.T@(w*(y-intercept)), assume_a="pos")
    return (b-mu)@coef+intercept


def rank_fit(a, b, rows):
    """Exact all high-minus-low cold pairs. Each eligible person contributes one unit."""
    pid = rows.pid.to_numpy()
    y = rows.target.to_numpy()
    keep = cold_mask(rows)
    g = np.eye(a.shape[1])
    rhs = np.zeros(len(g))
    for person in np.unique(pid[keep]):
        take = (pid == person) & keep
        hi, lo = a[take & (y == 1)], a[take & (y == 0)]
        d = hi.mean(0)-lo.mean(0)
        rhs += d
        g += np.outer(d, d)
        for group in (hi, lo):
            x = group-group.mean(0)
            g += x.T@x/len(x)
    require(keep.any(), "no training pairs")
    return (b-a.mean(0))@solve(g, rhs, assume_a="pos")


def condition_weights(rows):
    # Equal total per PID, then equal occupied condition × class cells within PID.
    n = rows.groupby(["pid", "condition", "target"]).pid.transform("size")
    w = 1./n
    w /= w.groupby(rows.pid).transform("sum")
    return (w/w.mean()).to_numpy()


def train_views(blocks, tr, va, inside):
    pid = inside.pid.to_numpy()
    y = inside.target.to_numpy(int)
    w = weights(pid, True)
    result = {}
    scaled = {}

    def ridge(key, a, b, penalty=1.):
        coef, bias = pid_ridge(a, y, pid, penalty)
        result[key] = b@coef+bias

    for k in (*SINGLE, "dsp"):
        a, b = normalized(blocks[k], tr, va)
        scaled[k] = a, b
        if k != "dsp":
            ridge(k, a, b)
        if k in CLEAN:
            for lam in (.1, 10.):
                ridge(f"{k}_{lam}", a, b, lam)
    for name, k in zip(OLD[:2], ("full_ssl", "lp_ssl")):
        ridge(name, *[np.c_[a, .25*d] for a, d in zip(scaled[k], scaled["dsp"])])
    # Masks operate on v5 quiet, the highest-weight branch. Training-only screening.
    mask = screen(blocks["quiet"][tr], inside)
    for name, keep in [("screened", mask)] + [
            (f"{op}_{i}", ((np.arange(256) >= l) & (np.arange(256) < h)) == (op == "only"))
            for i, (l, h) in enumerate(BANDS) for op in ("only", "drop")]:
        ridge(name, *normalized(blocks["quiet"][:, keep], tr, va))
    # A compact speech-only panel for condition, continuous and pair losses.
    a, b = [np.column_stack(v)/np.sqrt(2) for v in zip(scaled["clean40"], scaled["shape40"])]
    target = 2.*y-1
    result["joint"] = weighted_fit(a, b, target, w)
    result["balanced"] = weighted_fit(a, b, target, condition_weights(inside))
    nrs = inside.pain_score_revised.to_numpy(float)
    result["nrs"] = weighted_fit(a, b, .5*target+.5*(nrs-3.5)/3., w)
    result["rank"] = rank_fit(a, b, inside)
    cold = inside.condition.eq("cold").to_numpy()
    result["cold_train"] = weighted_fit(a[cold], b, target[cold], weights(pid[cold], True))
    # Independent linear and Gaussian kernel contributions, learned at score level.
    z = np.vstack([a, b])
    norm = (z*z).sum(1)
    k = np.exp(np.minimum(z@a.T-.5*(norm[:, None]+norm[None, :len(a)]), 0.))
    result["rbf"] = predict_kernel(k, y, w)
    return result, np.flatnonzero(~mask).tolist()


def constrained(inner, x, limit):
    w = weights(inner.pid.to_numpy(), True)/len(inner)
    y = 2.*inner.target.to_numpy()-1
    start = np.ones(x.shape[1])/x.shape[1]

    def objective(beta):
        e = x@beta-y
        return w@(e*e)+.005*np.sum((beta-start)**2), 2*x.T@(w*e)+.01*(beta-start)

    bounds = [(0., limit if k in ("quiet", "contrast") else 1.) for k in OLD]
    fit = minimize(objective, start, jac=True, method="SLSQP", bounds=bounds,
                   constraints={"type": "eq", "fun": lambda b: b.sum()-1},
                   options={"ftol": 1e-11, "maxiter": 200})
    require(fit.success and np.isclose(fit.x.sum(), 1.), "cap fit")
    return fit.x


def combine(scores, tr, inner):
    decisions = {}
    selected = []
    w = weights(inner.pid.to_numpy(), True)
    for k in CLEAN:
        keys = [k+"_0.1", k, k+"_10.0"]
        loss = [np.average((scores[key][tr]-(2*inner.target.to_numpy()-1))**2, weights=w)
                for key in keys]
        selected.append(keys[np.argmin(loss)])
    choices = {"regularization": selected}

    def stack(name, keys, shrink=.5, cap=None):
        x = np.column_stack([scores[k] for k in keys])
        if cap is None:
            _, _, beta = blend(inner, x[tr], x[~tr])
            beta = np.array(beta)
        else:
            beta = constrained(inner, x[tr], cap)
        beta = (1-shrink)*beta+shrink/len(keys)
        decisions[name] = x@beta
        choices[name] = dict(zip(keys, beta.tolist()))

    stack("clean_stack", CLEAN)
    stack("clean_dsp", CLEAN[:2])
    stack("clean_learn", CLEAN, 0)
    stack("clean_equal", CLEAN, 1)
    stack("multi_dsp", MULTI)
    stack("multi_ssl", (*MULTI, "lp_ssl"))
    stack("independent", selected)
    stack("multi_kernel", ("rbf", "joint", "lp_ssl"), 0)
    stack("robust", ("balanced", "cold_train", "rank", "nrs", "lp_ssl"))
    stack("old_replay", OLD, 0)
    stack("old_shrink", OLD)
    stack("old_cap", OLD, 0, .15)
    stack("old_screen", tuple("screened" if k == "quiet" else k for k in OLD), 0)
    stack("extended_dsp", (*v5.PANELS, *MULTI), 0)
    stack("extended", (*OLD, *MULTI), 0)
    # Fixed pairing of score sources. Train one second-level ridge on inner OOF only.
    keys = (*OLD, *MULTI, "rank", "balanced", "rbf", "nrs")
    x = np.column_stack([scores[k] for k in keys])
    a, b = normalized(x, tr, ~tr)
    coef, intercept = pid_ridge(a, inner.target.to_numpy(), inner.pid.to_numpy(), 10.)
    t = np.empty(len(x))
    t[tr], t[~tr] = a@coef+intercept, b@coef+intercept
    decisions["meta_ridge"] = t
    choices["meta_ridge"] = dict(zip(keys, coef.tolist()))
    return decisions, choices


def fold(rows, blocks, role, i):
    require(set(role) == {-1, 0, 1, 2}, "nested membership")
    raw, masks = {}, []
    for j in (0, 1, 2, -1):
        tr, va = (role >= 0) & (role != j), role == j
        require(set(rows.pid[tr]).isdisjoint(rows.pid[va]), "PID overlap")
        scores, mask = train_views(blocks, tr, va, rows.loc[tr])
        masks.append(mask)
        for k, v in scores.items():
            raw.setdefault(k, np.full(len(rows), np.nan))[va] = v
    require(all(np.isfinite(v).all() for v in raw.values()), "incomplete scores")
    inner = rows.loc[tr, ["pid", "target"]]
    decisions, choices = combine(raw, tr, inner)
    preds = []
    for key, s in {**raw, **decisions}.items():
        cut = binary_threshold(inner, s[tr], 0.)
        preds.append(rows.loc[va, ["sample_id", "pid"]].assign(
            model=key, outer_fold=i, threshold=cut, decision_score=s[va],
            y_true=rows.loc[va, "target"].to_numpy(), y_pred=(s[va] >= cut).astype(int)))
    return pd.concat(preds, ignore_index=True), dict(masks=masks, choices=choices)


def references(rows, folds):
    path = V5/"predictions.csv"
    report = json.loads((V5/"receipt.json").read_text(encoding="utf8"))
    require(report["exit_code"] == 0 and report["artifacts"]["predictions.csv"] == sha(path),
            "v5 predictions")
    require(sha(M1) == "551575082243f6c8aaebb10f43047b2511d7bb7d24e9da7b5633ccd7dbacfd36",
            "M1 archive")
    pred = pd.read_csv(path, dtype={"pid": str, "sample_id": str})
    base = pd.read_csv(M1, dtype={"pid": str, "sample_id": str})
    base = base[base.variant_id.eq("16k_full") & base.model.eq("m1_comb_37")].copy()
    require(base.fold_version.eq(fold_version(folds)).all(), "m1 fold")
    keys = ["baseline", "lp_baseline", "spectral_only", "spectral_stack", "spectral_stack_avg"]
    ref = pred[pred.model.isin(keys)].copy()
    ref["model"] = "v5_"+ref.model
    return pd.concat([ref, base], ignore_index=True)[
        ["sample_id", "pid", "model", "outer_fold", "threshold", "decision_score", "y_true", "y_pred"]]


def audit(data, rows, folds):
    outer = folds[folds.inner_fold.eq(-1)].set_index("pid").outer_fold
    require(data.groupby("model").size().eq(len(rows)).all()
            and not data.duplicated(["model", "sample_id"]).any(), "coverage")
    m = data.merge(rows[["sample_id", "pid", "target"]], on=["sample_id", "pid"], validate="m:1")
    require(len(m) == len(data) and m.y_true.eq(m.target).all()
            and m.outer_fold.eq(m.pid.map(outer)).all() and np.isfinite(m.decision_score).all(),
            "unpaired or mismatched")
    part = m[m.model.ne("m1_comb_37")]
    require(part.threshold.notna().all() and (part.decision_score.ge(part.threshold) == part.y_pred).all(),
            "threshold mismatch")
    for k in ("baseline", "lp_baseline", "old_replay"):
        a = m[m.model.eq(k)].sort_values("sample_id")
        b = m[m.model.eq("v5_"+("spectral_stack" if k == "old_replay" else k))].sort_values("sample_id")
        require(np.allclose(a.decision_score, b.decision_score, atol=1e-7, rtol=0)
                and np.array_equal(a.y_pred, b.y_pred), "replay "+k)


def main():
    start = time.monotonic()
    dest = ROOT/"predictions.csv"
    require(not dest.exists(), "preserve previous run")
    rows, folds = cohort(ARCHIVE, ROOT/"private")
    cold = cold_mask(rows)
    require((cold.sum(), rows.pid[cold].nunique(), rows.target[cold].sum(), rows.target.sum())
            == (772, 20, 510, 1331), "support")
    info = dict(version="tame-v6.0", seed=42, primary="clean_stack", plan=sha(PLAN),
                bundle=BUNDLE, fold=fold_version(folds), source=sha(Path(__file__)),
                feature_digest=sha(CACHE), python=platform.python_version(), numpy=np.__version__,
                sklearn=sklearn.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                n=len(rows), pids=rows.pid.nunique(), steps=[], exit_code=1)
    blocks = read(rows)
    blocks.update(v5.read(Path("outputs/fusion-v5/spectra/features.npz"), rows))
    blocks["full_ssl"], blocks["lp_ssl"] = cached(rows, Path("outputs/fusion-v3/chunks"), info)
    blocks["dsp"] = rows[DSP].to_numpy(float)
    ref = references(rows, folds)
    info.update(m1=sha(M1), v5=sha(V5/"predictions.csv"),
                missing_dsp37=np.isnan(blocks["dsp"]).sum(0).tolist())
    parts = [ref]
    with threadpool_limits(3):
        for i in range(5):
            role = rows.pid.map(membership(folds, i)).to_numpy()
            part, choices = fold(rows, blocks, role, i)
            parts.append(part)
            info["steps"].append(choices)
            write_json(ROOT/"receipt.json", info)
            print(i+1, "/5", round(time.monotonic()-start, 1), flush=True)
    data = pd.concat(parts, ignore_index=True)
    audit(data, rows, folds)
    data.to_csv(dest, index=False)
    info.update(exit_code=0, seconds=time.monotonic()-start, predictions=sha(dest))
    write_json(ROOT/"receipt.json", info)


if __name__ == "__main__":
    main()
