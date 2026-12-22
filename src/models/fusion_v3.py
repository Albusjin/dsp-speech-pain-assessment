"""V3 exploratory comparisons. All block multipliers fixed before scoring."""
import argparse
import json
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from src.dsp_core.preprocessing import frame_signal, apply_window
from src.models.fusion import (PANELS, binary_threshold, cache, fold_version, membership,
                               prepare, recompute, require, sha, standardized, write_json)
from src.models.fusion_frames import BUNDLE, MODELS, audio, cohort, extract
from src.models.fusion_opt import weights

VERSION = "tame-fusion-3.0.0"
BASE = dict(ssl=1., dsp=.25)
DYNAMIC = dict(delta=.25, peak=.25)
EXTRA = dict(relative=.125, contour=.125)
JOINT = BASE | DYNAMIC | EXTRA
PRIMARY = ("joint", "baseline")
SPECS = {
    "ssl": {"ssl": 1.}, "baseline": BASE,
    "replace_formants": {"ssl": 1., "replaced": .25},
    "relative": BASE | {"relative": .125},
    "contour": BASE | {"contour": .125},
    "dsp_plus": BASE | EXTRA,
    "delta": BASE | {"delta": .25},
    "peak": BASE | {"peak": .25},
    "dynamic": BASE | DYNAMIC,
    "joint": JOINT,
    "joint_no_dsp": {"ssl": 1.} | DYNAMIC,
    "lowpass_ssl": {"lp": 1.},
    "lowpass": {"lp": 1., "dsp": .25},
    "dual_band": {"ssl": 2**-.5, "lp": 2**-.5, "dsp": .25},
}
EMOTION = {
    "adv_only": {"adv": 1.},
    "emotion": {"emo": 1.},
    "emotion_dsp": {"emo": 1., "dsp": .25},
    "add_adv": BASE | {"adv": .125},
    "add_emotion": BASE | {"emo": .5},
    "joint_emotion": JOINT | {"emo": .5},
}
REL = ["log2_f2_f1", "log2_f3_f1", "log2_f3_f2"]
CONTOUR = [k+"_"+s for k in ("energy_db", "alpha_db", "entropy")
           for s in ("back_minus_front", "p90_minus_p50", "p90_minus_p10", "p90_abs_diff")]
DSP = list(PANELS["comb_37"])


def formants(rows):
    f = rows[["f1_median", "f2_median", "f3_median"]].to_numpy(float)
    a, b, c = np.log2(np.where((f > 0) & np.isfinite(f), f, np.nan)).T
    return np.column_stack([b-a, c-a, c-b])


def contour(signal):
    # Keep pauses. Use a relative floor and differences for gain invariance.
    x = np.asarray(signal, dtype=float)
    x = x-x.mean()
    require(np.isfinite(x).all() and np.max(np.abs(x)) > 0, "silent or invalid")
    frames = frame_signal(x/np.max(np.abs(x)), 16000)
    require(len(frames) >= 2, "short DSP")
    power = abs(np.fft.rfft(apply_window(frames), n=512))**2
    freq = np.fft.rfftfreq(512, 1/16000)
    def db(a):
        return 10*np.log10(np.maximum(a, 1e-12))
    energy = db(np.mean(frames**2, axis=1))
    low = power[:, (freq >= 50) & (freq < 1000)].sum(1)
    high = power[:, (freq >= 1000) & (freq <= 3500)].sum(1)
    prob = power/np.maximum(power.sum(1, keepdims=True), 1e-12)
    entropy = -(prob*np.log(np.maximum(prob, 1e-12))).sum(1)/np.log(power.shape[1])
    result = []
    for v in (energy, db(low)-db(high), entropy):
        half = len(v)//2
        q10, q50, q90 = np.quantile(v, [.1, .5, .9])
        result.extend([v[-half:].mean()-v[:half].mean(), q90-q50, q90-q10,
                       np.quantile(abs(np.diff(v)), .9)])
    return np.asarray(result)


def decisions(blocks, specs, y, pid, train, test):
    """Block Gram matrices for the same centered PID ridge as V2, penalty 1."""
    w = weights(pid[train], True)
    root = np.sqrt(w)
    t = 2*y[train]-1.
    intercept = np.average(t, weights=w)
    grams = {}
    for key in sorted(set().union(*specs.values())):
        a, b = standardized(blocks[key].astype(float, copy=False), train, test)
        center = np.average(a, axis=0, weights=w)
        z = (a-center) * root[:, None] / np.sqrt(a.shape[1])
        grams[key] = (z@z.T, ((b-center)/np.sqrt(a.shape[1]))@z.T)
    out = {}
    for name, spec in specs.items():
        mat = sum(grams[k][0]*(s*s) for k, s in spec.items())
        mat.flat[::len(mat)+1] += 1.
        coef = cho_solve(cho_factor(mat, overwrite_a=True), (t-intercept)*root)
        out[name] = intercept+sum((s*s)*(grams[k][1]@coef) for k, s in spec.items())
    return out


def fold(rows, role, blocks, specs, i):
    y = rows.target.to_numpy(int)
    pid = rows.pid.to_numpy()
    require(set(role) == {-1, 0, 1, 2}, "fold roles")
    train, test = role >= 0, role == -1
    oof = {k: np.full(len(y), np.nan) for k in specs}
    for j in range(3):
        val = role == j
        for k, s in decisions(blocks, specs, y, pid, train & ~val, val).items():
            oof[k][val] = s
    predictions = []
    for k, s in decisions(blocks, specs, y, pid, train, test).items():
        require(np.isfinite(oof[k][train]).all() and np.isfinite(s).all(), "finite scores")
        cut = binary_threshold(rows.loc[train, ["pid", "target"]], oof[k][train], 0.)
        predictions.append(rows.loc[test, ["sample_id", "pid", "variant_id"]].assign(
            task="ge4", outer_fold=i, model=k, y_true=y[test], threshold=cut,
            decision_score=s, y_pred=(s >= cut).astype(int)))
    return pd.concat(predictions, ignore_index=True)

def within_speaker(pred):
    """Mean of within-speaker AUROCs, using only speakers observed in both classes."""
    from scipy.stats import rankdata
    records = []
    for (model, pid), g in pred.groupby(["model", "pid"]):
        pos = g.y_true.to_numpy() == 1
        n = int(pos.sum())
        if 0 < n < len(g):
            ranks = rankdata(g.decision_score.to_numpy())
            auc = (ranks[pos].sum()-n*(n+1)/2)/(n*(len(g)-n))
            records.append((pid, model, auc))
    wide = pd.DataFrame(records, columns=["pid", "model", "auc"]).pivot(
        index="pid", columns="model", values="auc")
    require(len(wide) and not wide.isna().any().any(), "paired within-speaker scores")
    counts = np.random.default_rng(42).multinomial(len(wide), np.full(len(wide), 1/len(wide)), size=2000)
    output = []
    for name in wide.columns:
        diff = (wide[name]-wide["baseline"]).to_numpy()
        lo, hi = np.quantile(counts@diff/len(wide), [.025, .975])
        output.append(dict(model=name, n_pids=len(wide), mean_within_auc=wide[name].mean(),
                           delta_vs_baseline=diff.mean(), low=lo, high=hi))
    return output


def summary(pred, out):
    out.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out/"predictions.csv", index=False)
    metrics = recompute(out/"predictions.csv", out)
    pairs = pd.read_csv(out/"model_differences.csv")
    n = pred.model.nunique()
    require(len(pairs) == n*(n-1)//2 and pairs.bootstrap_valid.eq(2000).all(), "paired coverage")
    errors = pd.read_csv(out/"errors_by_true_level.csv").pivot(
        index="model", columns="true_level", values="recall")
    ranked = []
    for r in metrics.sort_values("value", ascending=False).itertuples():
        fpr, fnr = 1-errors.loc[r.model, 0], 1-errors.loc[r.model, 1]
        require(abs(1-(fpr+fnr)/2-r.value) < 1e-10, "error rates")
        ranked.append(dict(model=r.model, BA=r.value, FPR=fpr, FNR=fnr))
    pd.DataFrame(ranked).to_csv(out/"summary.csv", index=False)
    lookup = {(r.model, r.reference_model): r for r in pairs.itertuples()}
    contrasts = []
    compare = [(a, "baseline") for a in errors.index if a != "baseline"]
    compare += [("lowpass_ssl", "ssl"), ("lowpass", "lowpass_ssl"), ("joint", "joint_no_dsp"),
                ("joint", "dynamic"), ("dynamic", "joint_no_dsp"), ("joint", "dsp_plus")]
    if "paired_lp" in errors.index:
        compare += [("paired_lp", "lowpass"), ("paired_lp", "paired_ssl")]
    compare = [(a, b) for a, b in compare if a in errors.index and b in errors.index]
    if "emotion" in errors.index:
        compare += [("emotion_dsp", "emotion"), ("joint_emotion", "joint")]
    for a, b in compare:
        sign = 1 if (a, b) in lookup else -1
        r = lookup[a, b] if sign == 1 else lookup[b, a]
        lo, hi = sorted([sign*r.ci_low, sign*r.ci_high])
        contrasts.append(dict(model=a, reference=b, delta=sign*r.difference, low=lo, high=hi))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv", index=False)
    support = pred.drop_duplicates("sample_id")
    within = within_speaker(pred)
    pd.DataFrame(within).to_csv(out/"within_speaker.csv", index=False)
    return dict(within=within, n_pids=support.pid.nunique(), rows=len(support),
                class_rows=support.groupby("y_true").size().to_dict(),
                class_pids=support.groupby("y_true").pid.nunique().to_dict(),
                metrics=ranked, contrasts=contrasts, pairs=len(pairs))


def group_audit(pred, rows):
    from src.models.evaluation import score
    # Descriptive only. No group field enters a fit, a cutoff or a model choice.
    group = rows.set_index("sample_id").gender_reported.replace({"Male": "Man"})
    audit = {}
    for name, g in pred.groupby(pred.sample_id.map(group)):
        if g.pid.nunique() >= 10 and g.y_true.nunique() == 2:
            audit[name] = dict(n_pids=g.pid.nunique(), rows=g.sample_id.nunique(),
                               BA={k: score(v, (0, 1)) for k, v in g.groupby("model")})
    return audit


def run(args, report):
    out = args.output
    specs = SPECS if args.no_emotion else SPECS | EMOTION
    ref = json.loads(Path(__file__).with_name("fusion_ref.json").read_text())
    if args.smoke:
        rows, folds, _, _ = prepare(args, ref, report)
        rng = np.random.default_rng(42)
        blocks = {k: rng.normal(size=(len(rows), d)) for k, d in
                  dict(ssl=12, lp=12, peak=6, delta=6, emo=8, adv=3).items()}
        blocks["contour"] = np.stack([contour(rng.normal(size=4000)) for _ in range(len(rows))])
    else:
        import torch
        import transformers
        torch.set_num_threads(args.threads)
        report.update(torch=str(torch.__version__), transformers=transformers.__version__,
                      device=args.device, bundle=BUNDLE)
        rows, folds = cohort(args.bundle, args.work/"tables")
        report.update(fold_version=fold_version(folds), samples=len(rows), pids=rows.pid.nunique(),
                      overlap_check="passed")
        report["step"] = "frames"
        chunks = args.chunks or out/"chunks"
        blocks = extract("m5", rows, args.bundle, args.weights, chunks, args.device)
        if args.cache:
            old = cache(args.cache, "m5", rows.sample_id.astype(str).tolist(), ref["cache"]["m5"], False)
            error = float(np.max(abs(old[:, 0]-blocks["ssl"])))
            report.update(cache_sha256=ref["cache"]["m5"], max_pool_error=error)
            require(error < .001, "inconsistent L0")
            blocks["ssl"] = old[:, 0].copy()
            del old
        if not args.no_emotion:
            report["step"] = "emotion"
            blocks.update(extract("emotion", rows, args.bundle, args.weights, chunks, args.device))
        report["step"] = "DSP"
        with zipfile.ZipFile(args.bundle) as z:
            blocks["contour"] = np.stack([contour(audio(z, r)) for r in rows.itertuples()])
        print("PCM and feature blocks checked", flush=True)
    blocks["dsp"] = rows[DSP].to_numpy(float)
    blocks["relative"] = formants(rows)
    retained = [k for k in DSP if k not in ("f1_median", "f2_median", "f3_median")]
    blocks["replaced"] = np.column_stack([rows[retained].to_numpy(float), blocks["relative"]])
    report["missing"] = {k: np.isnan(a).sum(0).tolist() for k, a in blocks.items()
                         if np.isnan(a).any()}
    report["step"] = "ridge"
    predictions = []
    with threadpool_limits(limits=args.threads):
        for i in range(5):
            role = rows.pid.map(membership(folds, i)).to_numpy()
            predictions.append(fold(rows, role, blocks, specs, i))
            print("fold", i+1, "/ 5", flush=True)
    pred = pd.concat(predictions, ignore_index=True)
    require(pred.groupby("model").sample_id.nunique().eq(len(rows)).all()
            and pred.model.nunique() == len(specs), "coverage")
    report["step"] = "evaluation"
    cold = rows.condition.eq("cold")
    cold &= rows.pid.isin(rows[cold].groupby("pid").target.nunique().loc[lambda x: x == 2].index)
    report["full"] = summary(pred, out)
    report["cold"] = summary(pred[pred.sample_id.isin(rows.loc[cold, "sample_id"])], out/"cold")
    if not args.smoke:
        require((report["cold"]["n_pids"], report["cold"]["rows"]) == (20, 772), "cold subset")
        report["reported_groups"] = group_audit(pred, rows)
        ba = {r["model"]: r["BA"] for r in report["full"]["metrics"]}
        report["anchor_delta"] = {k: ba[k]-v for k, v in dict(ssl=.6689186, baseline=.6834334).items()}
        require(max(map(abs, report["anchor_delta"].values())) <= .005, "v2 anchor drift")
        report["primary_above_70"] = ba["joint"] > .7
        print(pd.DataFrame(report["full"]["metrics"]).to_string(index=False))


def main():
    p = argparse.ArgumentParser()
    for name in ("output", "work", "bundle", "weights", "chunks", "cache"):
        p.add_argument("--"+name, type=Path, required=name == "output")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=2, choices=range(1, 17))
    p.add_argument("--no-emotion", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    args.work = args.work or out/"private"
    start = time.monotonic()
    config = dict(package=VERSION, seed=42, task="ge4", primary=PRIMARY, penalty=1., boot=2000,
                  blocks=SPECS if args.no_emotion else SPECS | EMOTION,
                  dsp=DSP, relative=REL, contour=CONTOUR, models=MODELS,
                  sources={f.name: sha(f) for f in [Path(__file__), Path(__file__).with_name("fusion_frames.py"),
                           Path(__file__).parents[1]/"dsp_core/preprocessing.py"]})
    report = dict(config=config, stage="smoke" if args.smoke else "formal", step="inputs",
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  pandas=pd.__version__, sklearn=sklearn.__version__, exit_code=1)
    try:
        run(args, report)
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
