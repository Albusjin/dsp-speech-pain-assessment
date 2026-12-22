"""Fourth round: matched full-band / low-pass nonlinear PID ridge classifiers."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from src.models.fusion import (binary_threshold, fold_version, membership, prepare, require,
                               sha, standardized, write_json)
from src.models.fusion_frames import BUNDLE, MODELS, cohort
from src.models.fusion_opt import weights
from src.models.fusion_v3 import DSP, summary

VERSION = "tame-kernel-4.0.0"
PRIMARY = ("hybrid", "baseline")
# Coefficients multiply kernels (squared feature multipliers).
# Columns: linear SSL, linear DSP, Gaussian SSL, Gaussian DSP, tensor product, PID intercept.
KERNELS = {
    "baseline": (1., .0625, 0., 0., 0., 0.),
    "random_intercept": (1., .0625, 0., 0., 0., .025),
    "cross": (1., .0625, 0., 0., .125, 0.),
    "rbf": (0., 0., 1., .0625, 0., 0.),
    "additive": (1., .0625, .25, .0625, 0., 0.),
    "hybrid": (1., .0625, .25, .0625, .125, 0.),
    "hybrid_no_dsp": (1., 0., .25, 0., 0., 0.),
    "hybrid_intercept": (1., .0625, .25, .0625, .125, .025),
}
LATE = ("baseline", "hybrid")
EXPECTED = {"baseline": (.6834334369629059, .56513699906532),
            "lp_baseline": (.6814133205248641, .618591980775867)}


def cached(rows, folder, report):
    """Never write to the v3 cache or run a neural encoder."""
    arrays = []
    hashes = []
    signature = None
    for i in range(0, len(rows), 100):
        p = folder/f"m5_{i:04}.npz"
        h = sha(p)
        require(h == p.with_suffix(".sha256").read_text().strip(), "chunk digest")
        hashes.append(h)
        ids = rows.sample_id.iloc[i:i+100].astype(str).tolist()
        with np.load(p, allow_pickle=False) as f:
            sig = json.loads(f["signature"].item())
            if signature is None:
                signature = sig
            require(signature == sig and len(sig) == 6 and sig[0] == BUNDLE
                    and sig[1] == list(MODELS["m5"])
                    and sig[2] == sha(Path(__file__).with_name("fusion_frames.py")), "chunk source")
            require(f["ids"].tolist() == ids, "chunk alignment")
            pair = [f[k] for k in ("ssl", "lp")]
            require(all(a.shape == (len(ids), 1536) and a.dtype == np.float32
                        and np.isfinite(a).all() for a in pair), "chunk tensor")
            arrays.append(pair)
    report.update(chunks=len(hashes), cache_digest=hashlib.sha256("".join(hashes).encode()).hexdigest(),
                  encoder=signature)
    return [np.concatenate(parts).astype(float) for parts in zip(*arrays)]


def gram(x, train, test):
    a, b = standardized(x, train, test)
    z = np.vstack((a, b))/np.sqrt(a.shape[1])
    lin = z@z[:len(a)].T
    norms = np.einsum("ij,ij->i", z, z)
    exponent = lin-.5*norms[:, None]-.5*norms[None, :len(a)]
    return lin, np.exp(np.minimum(exponent, 0.))


def predict_kernel(k, y, w):
    """Unpenalized global intercept, penalty 1. Input stacks train then held-out rows."""
    n = len(y)
    mat = k[:n].copy(order="F")
    mat.flat[::n+1] += 1./w
    rhs = np.column_stack((2*y-1., np.ones(n)))
    a, b = cho_solve(cho_factor(mat, overwrite_a=True, check_finite=False),
                     rhs, check_finite=False).T
    bias = a.sum()/b.sum()
    return bias+k[n:]@(a-bias*b)


def scores(xs, dsp, y, pid, train, test):
    participants = pid[train]
    w = weights(participants, True)
    n = len(w)
    person = participants[:, None] == participants[None, :]
    d, rd = gram(dsp, train, test)
    out = {}
    for prefix, x in zip(("", "lp_"), xs):
        s, rs = gram(x, train, test)
        for name, (u, v, a, b, c, r) in KERNELS.items():
            k = u*s
            if v:
                k += v*d
            if a:
                k += a*rs
            if b:
                k += b*rd
            if c:
                k += c*(s*d)
            # Penalized random intercept for training PIDs. No test identity is queried.
            if r:
                k[:n] += r*person
            out[prefix+name] = predict_kernel(k, y[train], w)
    for name in LATE:
        out["late_"+name] = .5*(out[name]+out["lp_"+name])
    return out


def fold(rows, role, xs, dsp, i):
    y = rows.target.to_numpy(int)
    pid = rows.pid.to_numpy()
    require(set(role) == {-1, 0, 1, 2}, "roles")
    tr, te = role >= 0, role == -1
    oof = {}
    for j in range(3):
        val = role == j
        for name, s in scores(xs, dsp, y, pid, tr & ~val, val).items():
            oof.setdefault(name, np.full(len(rows), np.nan))[val] = s
    inside = rows.loc[tr, ["pid", "target"]]
    cuts = {name: binary_threshold(inside, values[tr], 0.) for name, values in oof.items()}
    result = []
    for name, s in scores(xs, dsp, y, pid, tr, te).items():
        cut = cuts[name]
        require(np.isfinite(s).all() and np.isfinite(cut), "scores")
        result.append(rows.loc[te, ["sample_id", "pid", "variant_id"]].assign(
            task="ge4", model=name, outer_fold=i, threshold=cut, decision_score=s,
            y_true=y[te], y_pred=(s >= cut).astype(int)))
    return pd.concat(result, ignore_index=True)


def evaluate(pred, out):
    info = summary(pred, out)
    pairs = pd.read_csv(out/"model_differences.csv")
    indices = {(t.model, t.reference_model): t for t in pairs.itertuples()}
    contrasts = []
    targets = []
    for prefix in ("", "lp_"):
        targets.extend((prefix+name, prefix+"baseline") for name in KERNELS if name != "baseline")
        targets.extend((prefix+"hybrid", prefix+ref) for ref in ("additive", "hybrid_no_dsp", "cross"))
        targets.append((prefix+"hybrid_intercept", prefix+"hybrid"))
        targets.extend(("late_"+name, prefix+name) for name in LATE)
    targets.extend(("lp_"+name, name) for name in KERNELS)
    targets.append(("late_hybrid", "late_baseline"))
    for a, b in targets:
        sign = 1 if (a, b) in indices else -1
        r = indices[a, b] if sign == 1 else indices[b, a]
        lo, hi = sorted((sign*r.ci_low, sign*r.ci_high))
        contrasts.append(dict(model=a, reference=b, delta=sign*r.difference, low=lo, high=hi))
    pd.DataFrame(contrasts).to_csv(out/"matched.csv", index=False)
    info["matched"] = contrasts
    return info

def run(args, report):
    out = args.output
    if args.smoke:
        ref = json.loads(Path(__file__).with_name("fusion_ref.json").read_text())
        rows, folds, features, _ = prepare(args, ref, report)
        xs = [features["m5"][:, j].astype(float) for j in (0, 1)]
    else:
        rows, folds = cohort(args.bundle, out/"private")
        xs = cached(rows, args.chunks, report)
        report.update(bundle=BUNDLE, audit_passed=True)
    cold = rows.condition.eq("cold")
    cold &= rows.pid.isin(rows[cold].groupby("pid").target.nunique().loc[lambda t: t == 2].index)
    if not args.smoke:
        require((rows[cold].pid.nunique(), cold.sum()) == (20, 772), "cold cohort")
    report.update(samples=len(rows), pids=rows.pid.nunique(), fold_version=fold_version(folds))
    dsp = rows[DSP].to_numpy(float)
    report["missing_dsp"] = dict(zip(DSP, np.isnan(dsp).sum(0).tolist()))
    report["step"] = "nested"
    predictions = []
    with threadpool_limits(args.threads):
        for i in range(5):
            start = time.monotonic()
            role = rows.pid.map(membership(folds, i)).to_numpy()
            predictions.append(fold(rows, role, xs, dsp, i))
            print("fold", i+1, "of 5", round(time.monotonic()-start, 2), "s", flush=True)
    pred = pd.concat(predictions, ignore_index=True)
    require(len(pred) == len(rows)*(2*len(KERNELS)+len(LATE))
            and pred.groupby("model").sample_id.nunique().eq(len(rows)).all()
            and not pred.duplicated(["model", "sample_id"]).any(), "coverage")
    report["step"] = "metrics"
    report["full"] = evaluate(pred, out)
    report["cold"] = evaluate(pred[pred.sample_id.isin(rows.loc[cold, "sample_id"])], out/"cold")
    if not args.smoke:
        report["step"] = "anchors"
        for i, key in enumerate(("full", "cold")):
            ba = {r["model"]: r["BA"] for r in report[key]["metrics"]}
            report[key]["anchor_delta"] = {k: ba[k]-v[i] for k, v in EXPECTED.items()}
            require(max(map(abs, report[key]["anchor_delta"].values())) < 1e-7, key+" anchors")
            print(key, pd.DataFrame(report[key]["metrics"]).to_string(index=False))
        report["primary_ba"] = next(m["BA"] for m in report["full"]["metrics"] if m["model"] == PRIMARY[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 17))
    parser.add_argument("--bundle", type=Path, default=Path("outputs/releases/TAME_private_v1.zip"))
    parser.add_argument("--chunks", type=Path, default=Path("outputs/fusion-v3/chunks"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    require(not (out/"receipt.json").exists(), "choose a fresh output directory")
    start = time.monotonic()
    config = dict(package=VERSION, seed=42, primary=PRIMARY, kernels=KERNELS, late=LATE,
                  task="ge4", penalty=1., gamma=.5, boot=2000, threads=args.threads, dsp=DSP,
                  source={p.name: sha(p) for p in Path(__file__).parent.glob("*.py") if p.stem in
                          ("fusion_v4", "fusion_v3", "fusion", "fusion_opt", "fusion_frames",
                           "estimators", "evaluation", "cohort", "folds", "panels")})
    report = dict(config=config, stage="smoke" if args.smoke else "formal", step="inputs",
                  python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                  sklearn=sklearn.__version__, scipy=scipy.__version__, exit_code=1)
    try:
        run(args, report)
        report.update(step="complete", exit_code=0)
    except Exception as exc:
        report["error_type"] = type(exc).__name__
        raise
    finally:
        report["seconds"] = round(time.monotonic()-start, 2)
        report["artifacts"] = {p.relative_to(out).as_posix(): sha(p)
                               for d in (out, out/"cold") for p in d.glob("*.csv")}
        write_json(out/"receipt.json", report)


if __name__ == "__main__":
    main()
