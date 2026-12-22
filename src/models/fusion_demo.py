"""Local research demonstration of v5 spectral_only. Weights stay in private outputs."""
import argparse
import wave
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.models import fusion_spectra as sp
from src.models.fusion import binary_threshold, membership, pid_ridge, require, sha, write_json
from src.models.fusion_frames import cohort
from src.models.fusion_v5 import ridge_scores, blend


def train(rows, folds, blocks):
    pid, y = rows.pid.to_numpy(), rows.target.to_numpy(int)
    specs = {k: {k: 1.} for k in sp.PANELS}
    oof = np.full((len(rows), len(specs)), np.nan)
    for i in range(5):
        te = rows.pid.map(membership(folds, i)).to_numpy() == -1
        scores = ridge_scores(blocks, specs, y, pid, ~te, te)
        oof[te] = np.column_stack(list(scores.values()))
    require(np.isfinite(oof).all(), "training coverage")
    s, _, alpha = blend(rows, oof, oof[:1])
    threshold = binary_threshold(rows, s, 0.)
    params = dict(threshold=threshold, branches=sp.PANELS, alpha=alpha)
    for k in specs:
        x = blocks[k]
        scaler = StandardScaler().fit(x)
        a = scaler.transform(x)/np.sqrt(x.shape[1])
        beta, bias = pid_ridge(a, y, pid, 1.)
        coef = beta/scaler.scale_/np.sqrt(x.shape[1])
        params[k] = np.r_[coef, bias-scaler.mean_@coef]
        np.testing.assert_allclose(x@coef+params[k][-1], a@beta+bias, atol=1e-9)
    return params


def decision(params, signal):
    require(tuple(params["branches"]) == sp.PANELS, "panels")
    features = sp.features(signal)
    scores = [np.r_[v.astype("f4").astype(float), 1.]@params[k] for v, k in zip(features, sp.PANELS)]
    return float(np.dot(scores, params["alpha"])-params["threshold"])


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--wav", type=Path)
    p.add_argument("--bundle", type=Path, default=Path("outputs/releases/TAME_private_v1.zip"))
    p.add_argument("--features", type=Path, default=Path("outputs/fusion-v5/spectra/features.npz"))
    p.add_argument("--model", type=Path, default=Path("outputs/fusion-v5/demo/spectral_only.npz"))
    args = p.parse_args()
    if args.train:
        require(not args.model.exists(), "use a new model filename")
        rows, folds = cohort(args.bundle, args.model.parent/"private")
        with threadpool_limits(2):
            params = train(rows, folds, sp.read(args.features, rows))
        with args.model.open("xb") as f:
            np.savez(f, **params)
        write_json(args.model.with_suffix(".json"), dict(
            package="tame-demo-5.0.0", stage="refit", seed=42, model=sha(args.model),
            code=sha(Path(__file__)), features=sha(args.features), n_pids=rows.pid.nunique(),
            n_rows=len(rows), alpha=params["alpha"], branches=sp.PANELS, exit_code=0))
        print("Fitted research demo. No held-out score is assigned to this refit.")
    else:
        with wave.open(str(args.wav), "rb") as w:
            require(w.getparams()[:3] == (1, 2, 16000), "expected mono 16 kHz PCM16 WAV")
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype("f4")/32768
        with np.load(args.model, allow_pickle=False) as params:
            margin = decision(params, x)
        print("实验分类", "NRS ≥ 4" if margin >= 0 else "NRS 1–3", "决策值", round(margin, 4))
        print("受控英文朗读实验，仅供课程演示。决策值不是概率，不能用于诊断。")


if __name__ == "__main__":
    main()
