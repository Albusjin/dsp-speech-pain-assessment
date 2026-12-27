"""CPU-only controls from the read-only round-seven cache. No Colab scores."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from src.models import fusion_v7 as v7
from src.models.fusion_v9 import frames, m, splits, store, decision, prev, membership, require, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("outputs/fusion-v9/local"))
    dest = p.parse_args().output
    dest.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    rows, folds = frames.cohort(v7.wav.ARCHIVE, dest/"private")
    x, _ = v7.inputs(rows, 4, {})
    blocks = v7.split(x[:, 0])
    del x
    raw = {}
    for i, j, tr, va in splits(rows, folds):
        out = m.controls(blocks, rows.iloc[tr], tr, va, "cpu", 42+100*i+j+1)
        store(raw, out, i, va, len(rows))
    parts = []
    for i in range(5):
        tr = rows.pid.map(membership(folds, i)).ge(0).to_numpy()
        for k, prefix in [("seven", ""), ("orthogonal", "orth_")]:
            scores, _ = m.convex(np.column_stack([raw[prefix+n][i] for n in m.SEVEN]), tr, rows.loc[tr])
            parts.append(decision(rows, i, k, tr, scores))
        for k in ("matched_ridge", "matched_svm", "matched_mlp"):
            parts.append(decision(rows, i, k, tr, raw[k][i]))
    data = pd.concat(parts, ignore_index=True)
    orig = pd.read_csv(v7.ROOT/"hp150.csv", dtype={"sample_id": str, "pid": str})
    orig = orig[orig.model.eq("hp150_stack")].sort_values("sample_id")
    z = data[data.model.eq("seven")].sort_values("sample_id")
    require(np.array_equal(orig.sample_id, z.sample_id) and np.array_equal(orig.y_pred, z.prediction)
            and np.allclose(orig.decision_score, z.score, atol=1e-7, rtol=0), "v7 replay")
    data.to_csv(dest/"predictions.csv", index=False)
    stats = prev.summarize(data.assign(model=data.model.replace({"seven": "lora"})), False)
    stats["metrics"]["seven"] = stats["metrics"].pop("lora")
    stats.update(reference="seven", primary="none_local_controls")
    write_json(dest/"local.json", stats)


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
