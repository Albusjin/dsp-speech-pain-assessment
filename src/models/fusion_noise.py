"""Sensitivity of the pure DSP system to controlled additive noise, without retraining."""
import argparse
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.models import fusion_spectra as sp
from src.models.fusion import binary_threshold, membership, require, sha, write_json
from src.models.fusion_frames import cohort, audio
from src.models.fusion_v5 import ridge_scores, blend, summary

SEED = 42
SNRS = (40, 30)
SPECS = {k: {k: 1.} for k in sp.PANELS}


def noisy(x, rng):
    noise = rng.standard_normal(len(x))
    noise -= noise.mean()
    scale = np.std(x.astype(float))/noise.std()
    return [x+scale*10**(-db/20)*noise for db in SNRS]


def perturbations(rows, bundle):
    rng = np.random.default_rng(SEED)
    output = {db: [] for db in SNRS}
    with zipfile.ZipFile(bundle) as z:
        for i, row in enumerate(rows.itertuples()):
            for db, wave in zip(SNRS, noisy(audio(z, row), rng)):
                output[db].append(sp.features(wave))
            if (i+1)%500 == 0:
                print(i+1, flush=True)
    return {db: {k: np.stack(v).astype("f4").astype(float) for k, v in zip(sp.PANELS, zip(*vectors))}
            for db, vectors in output.items()}


def predict(rows, folds, pure, disturbed):
    pid = rows.pid.to_numpy()
    y = rows.target.to_numpy(int)
    predictions = []
    for i in range(5):
        role = rows.pid.map(membership(folds, i)).to_numpy()
        tr, te = role >= 0, role == -1
        val = np.full((len(pid), len(SPECS)), np.nan)
        for j in range(3):
            mask = role == j
            scores = ridge_scores(pure, SPECS, y, pid, tr & ~mask, mask)
            val[mask] = np.column_stack(list(scores.values()))
        held = {"baseline": pure}
        for db, features in disturbed.items():
            held[f"snr_{db}"] = {k: np.where(te[:, None], features[k], pure[k]) for k in SPECS}
        inside = rows.loc[tr, ["pid", "target"]]
        scores = [np.column_stack(list(ridge_scores(blocks, SPECS, y, pid, tr, te).values()))
                  for blocks in held.values()]
        s, t, _ = blend(inside, val[tr], np.vstack(scores))
        cut = binary_threshold(inside, s, 0.)
        for key, pred in zip(held, np.split(t, len(held))):
            predictions.append(rows.loc[te, ["sample_id", "pid", "variant_id"]].assign(
                task="ge4", model=key, outer_fold=i, threshold=cut, decision_score=pred,
                y_true=y[te], y_pred=(pred >= cut).astype(int)))
    return pd.concat(predictions, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=Path("outputs/releases/TAME_private_v1.zip"))
    parser.add_argument("--root", type=Path, default=Path("outputs/fusion-v5"))
    args = parser.parse_args()
    out = args.root/"noise-verified"
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = dict(package="tame-noise-5.1.0", stage="posthoc", source=sha(Path(__file__)),
                  reference="spectral_only", snr_db=SNRS, seed=SEED, step="inputs", exit_code=1)
    try:
        rows, folds = cohort(args.bundle, out/"private")
        pure = sp.read(args.root/"spectra/features.npz", rows)
        report["step"] = "perturb"
        disturbed = perturbations(rows, args.bundle)
        report["step"] = "predict"
        with threadpool_limits(2):
            data = predict(rows, folds, pure, disturbed)
        orig = pd.read_csv(args.root/"run-spectra/predictions.csv", dtype={"sample_id": str})
        def align(d):
            return d.assign(sample_id=d.sample_id.astype("string")).set_index("sample_id").sort_index()[["decision_score", "threshold", "y_pred"]].astype(float)
        pd.testing.assert_frame_equal(align(orig[orig.model == "spectral_only"]),
                                      align(data[data.model == "baseline"]), atol=1e-9, rtol=1e-9)
        cold = rows.condition.eq("cold")
        cold &= rows.pid.isin(rows[cold].groupby("pid").target.nunique().loc[lambda v: v == 2].index)
        report["full"] = summary(data, out)
        report["cold"] = summary(data[data.sample_id.isin(rows.loc[cold, "sample_id"])], out/"cold")
        report.update(exit_code=0, step="complete")
        print(report["full"]["metrics"])
    except Exception as exc:
        report["error_type"] = type(exc).__name__
        raise
    finally:
        report["seconds"] = time.monotonic()-start
        report["artifacts"] = {p.relative_to(out).as_posix(): sha(p)
                               for d in (out, out/"cold") for p in d.glob("*.csv")}
        write_json(out/"receipt.json", report)


if __name__ == "__main__":
    main()
