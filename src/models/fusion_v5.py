"""TAME fifth round. Independent blocks, training-only stacking and PID adversaries."""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from src.models import fusion_bands as bands, fusion_spectra as spectra
from src.models.fusion import (binary_threshold, fold_version, membership, pid_ridge,
                               prepare, require, sha, standardized, write_json)
from src.models.fusion_frames import BUNDLE, cohort
from src.models.fusion_opt import weights
from src.models.fusion_v3 import DSP, summary
from src.models.fusion_v4 import cached, EXPECTED

VERSION = "tame-views-5.0.0"
PRIMARY = "band_stack"
VIEWS = ("baseline", "lp_baseline", *bands.NAMES)
SEEDS = (42, 142, 242)
EPOCHS = 18
STRENGTH = .15
# Coefficients on standardized blocks divided by sqrt(actual dimension).
SPECS = {"baseline": {"full": 1., "dsp": .25}, "lp_baseline": {"lp": 1., "dsp": .25}}
SPECTRAL = {**SPECS, "ssl_mean": {"mean": 1., "dsp": .25},
            "ssl_std": {"std": 1., "dsp": .25},
            **{k: {k: 1.} for k in spectra.PANELS},
            **{"plus_"+k: SPECS["baseline"] | {k: .5} for k in spectra.PANELS},
            "dsp_spectral": {**{k: 6**-.5 for k in spectra.PANELS}, "dsp": .25},
            "early_spectral": {**SPECS["baseline"], **{k: .25 for k in spectra.PANELS}}}
BAND_SPECS = {**SPECS, **{k: {k: 1., "dsp": .25} for k in bands.NAMES},
              **{"only_"+k: {k: 1.} for k in ("full", "lp", *bands.NAMES)}}


def normalized(x, tr, va):
    a, b = standardized(x, tr, va)
    return a/np.sqrt(a.shape[1]), b/np.sqrt(a.shape[1])


def ridge_scores(blocks, specs, y, pid, tr, va):
    scaled = {k: normalized(blocks[k], tr, va) for k in sorted(set().union(*specs.values()))}
    out = {}
    for name, spec in specs.items():
        a, b = [np.column_stack([s*scaled[k][j] for k, s in spec.items()]) for j in range(2)]
        coef, bias = pid_ridge(a, y[tr], pid[tr], 1.)
        out[name] = b@coef+bias
    return out


def blend(inside, x, z):
    """Learn convex score weights on inner OOF rows only, shrink toward uniform."""
    y = inside.target.to_numpy(float)
    w = weights(inside.pid.to_numpy(), True)
    w /= w.sum()
    uniform = np.full(x.shape[1], 1/x.shape[1])
    def loss(beta):
        residual = x@beta-(2*y-1)
        return (np.dot(w, residual**2)+.005*np.sum((beta-uniform)**2),
                2*x.T@(w*residual)+.01*(beta-uniform))
    fit = minimize(loss, uniform, method="SLSQP", jac=True, bounds=[(0., 1.)]*len(uniform),
                   constraints={"type": "eq", "fun": lambda b: b.sum()-1},
                   options={"ftol": 1e-11, "maxiter": 200})
    require(fit.success and abs(fit.x.sum()-1.) < 1e-7, "stack optimizer")
    return x@fit.x, z@fit.x, fit.x.tolist()


def assemble(rows, role, i, oof, external, ensembles):
    tr, te = role >= 0, role == -1
    inner = rows.loc[tr, ["pid", "target"]]
    raw = {k: (a[tr], external[k]) for k, a in oof.items()}
    choices = {}
    for name, keys in ensembles.items():
        x, z = [np.column_stack([raw[k][j] for k in keys]) for j in range(2)]
        s, t, beta = blend(inner, x, z)
        raw[name] = s, t
        raw[name+"_avg"] = x.mean(1), z.mean(1)
        choices[name] = dict(zip(keys, beta))
    preds = []
    for k, (s, t) in raw.items():
        require(np.isfinite(s).all() and np.isfinite(t).all(), "missing score")
        cut = binary_threshold(inner, s, 0.)
        preds.append(rows.loc[te, ["sample_id", "pid", "variant_id"]].assign(
            task="ge4", model=k, outer_fold=i, threshold=cut, decision_score=t,
            y_true=rows.loc[te, "target"].to_numpy(int), y_pred=(t >= cut).astype(int)))
    return pd.concat(preds, ignore_index=True), choices


def fold(rows, role, blocks, stage, i, smoke=False):
    pid, y = rows.pid.to_numpy(), rows.target.to_numpy(int)
    require(set(role) == {-1, 0, 1, 2}, "roles")
    if stage == "spectra":
        specs = SPECTRAL
        ensembles = dict(spectral_stack=("baseline", "lp_baseline", *spectra.PANELS),
                         spectral_only=spectra.PANELS, stats_stack=("baseline", "ssl_mean", "ssl_std"))
    elif stage == "bands":
        specs = BAND_SPECS
        ensembles = dict(band_stack=VIEWS, no_dsp_stack=tuple("only_"+k for k in ("full", "lp", *bands.NAMES)),
                         low_stack=VIEWS[:-1])
    else:
        from src.models.fusion_adv import neural_scores
        specs = SPECS
        ensembles = dict(control_stack=("baseline", "lp_baseline", "control"),
                         adv_stack=("baseline", "lp_baseline", "adv"))
    oof = {}
    for j in (0, 1, 2, -1):
        va = role == j
        tr = (role >= 0) & ~va
        scores = ridge_scores(blocks, specs, y, pid, tr, va)
        if stage == "adv":
            scores.update(neural_scores(blocks, y, pid, tr, va, SEEDS if not smoke else (42,),
                                        EPOCHS if not smoke else 2, STRENGTH))
        if j == -1:
            return assemble(rows, role, i, oof, scores, ensembles)
        for k, s in scores.items():
            oof.setdefault(k, np.full(len(rows), np.nan))[va] = s


def inputs(args, report):
    if args.smoke:
        ref = json.loads(Path(__file__).with_name("fusion_ref.json").read_text())
        rows, folds, features, _ = prepare(args, ref, report)
        rng = np.random.default_rng(42)
        blocks = {k: rng.normal(size=(len(rows), 12)) for k in (*bands.NAMES, *spectra.PANELS)}
        x, lp = [features["m5"][:, i].astype(float) for i in (0, 1)]
    else:
        rows, folds = cohort(args.bundle, args.output/"private")
        x, lp = cached(rows, args.root/"fusion-v3/chunks", report)
        blocks = {}
        if args.stage == "spectra":
            p = args.root/"fusion-v5/spectra/features.npz"
            blocks = spectra.read(p, rows)
            report["spectra_digest"] = sha(p)
        if args.stage == "bands":
            folder = args.root/"fusion-v5/bands"
            metadata = json.loads((folder/"receipt.json").read_text())
            require(metadata["exit_code"] == 0 and metadata["step"] == "complete", "incomplete extraction")
            arrays = []
            for _, path, ids in bands.parts(rows, folder):
                require(metadata["artifacts"][path.name] == sha(path), "band fingerprint")
                arrays.append(bands.read_part(path, ids))
            a = np.concatenate(arrays)
            blocks.update({k: a[:, j].astype(float) for j, k in enumerate(bands.NAMES)})
            report["band_receipt"] = sha(folder/"receipt.json")
    blocks.update(full=x, lp=lp, dsp=rows[DSP].to_numpy(float))
    blocks["mean"], blocks["std"] = np.split(x, 2, axis=1)
    return rows, folds, blocks


def run(args, report):
    if args.stage == "adv":
        import torch
        torch.set_num_threads(args.threads)
        report["torch"] = str(torch.__version__)
    rows, folds, blocks = inputs(args, report)
    report.update(samples=len(rows), pids=rows.pid.nunique(), fold_version=fold_version(folds),
                  missing_dsp=np.isnan(blocks["dsp"]).sum(0).tolist(), step="nested", choices=[])
    cold = rows.condition.eq("cold")
    cold &= rows.pid.isin(rows[cold].groupby("pid").target.nunique().loc[lambda v: v == 2].index)
    if not args.smoke:
        require((rows[cold].pid.nunique(), int(cold.sum())) == (20, 772), "cold cohort")
        report.update(bundle=BUNDLE, audit_passed=True)
    predictions = []
    with threadpool_limits(args.threads):
        for i in range(5):
            start = time.monotonic()
            role = rows.pid.map(membership(folds, i)).to_numpy()
            pred, choice = fold(rows, role, blocks, args.stage, i, args.smoke)
            predictions.append(pred)
            report["choices"].append(choice)
            print(i+1, "/5", round(time.monotonic()-start, 2), "s", flush=True)
    data = pd.concat(predictions, ignore_index=True)
    require(data.groupby("model").sample_id.nunique().eq(len(rows)).all()
            and not data.duplicated(["model", "sample_id"]).any(), "OOF coverage")
    report["step"] = "metrics"
    for j, (key, part, dest) in enumerate([("full", data, args.output),
             ("cold", data[data.sample_id.isin(rows.loc[cold, "sample_id"])], args.output/"cold")]):
        r = summary(part, dest)
        report[key] = r
        if not args.smoke:
            ba = {v["model"]: v["BA"] for v in r["metrics"]}
            require(all(abs(ba[k]-ref[j]) < 1e-7 for k, ref in EXPECTED.items()), "v3 anchors")
            print(key, pd.DataFrame(r["metrics"]).to_string(index=False))
            if args.stage == "bands" and key == "full":
                report.update(primary_ba=ba[PRIMARY], primary_above_70=ba[PRIMARY] > .70)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["spectra", "bands", "adv"])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--bundle", type=Path, default=Path("outputs/releases/TAME_private_v1.zip"))
    p.add_argument("--root", type=Path, default=Path("outputs"))
    p.add_argument("--threads", type=int, default=3, choices=range(1, 9))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    start = time.monotonic()
    report = dict(version=VERSION, experiment=args.stage, stage="smoke" if args.smoke else "formal",
                  seed=42, task="ge4", boot=2000, threads=args.threads, primary=PRIMARY,
                  neural_seeds=SEEDS, epochs=EPOCHS, reversal=STRENGTH,
                  python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                  scipy=scipy.__version__, sklearn=sklearn.__version__, step="inputs", exit_code=1,
                  source={f.name: sha(f) for f in Path(__file__).parent.glob("*.py") if f.stem in
                          ("fusion_v5", "fusion_adv", "fusion_spectra", "fusion_bands", "fusion_v4",
                           "fusion_v3", "fusion", "fusion_frames", "folds", "estimators", "evaluation")})
    try:
        run(args, report)
        report.update(exit_code=0, step="complete")
    except Exception as exc:
        report["error_type"] = type(exc).__name__
        raise
    finally:
        report["seconds"] = round(time.monotonic()-start, 2)
        report["artifacts"] = {f.relative_to(args.output).as_posix(): sha(f)
                               for d in (args.output, args.output/"cold") for f in d.glob("*.csv")}
        write_json(args.output/"receipt.json", report)


if __name__ == "__main__":
    main()
