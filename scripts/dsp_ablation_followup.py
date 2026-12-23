"""Exploratory, post hoc feature prototypes evaluated directly in A's M1."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.dsp_ablation import (A37, GROUPS, frames, fold_version, predict, replay, require,
                                  sha, summarize, v7, write_json)


def prototypes(blocks):
    q = blocks["quiet"]
    return {"quiet_all": q, "quiet_low": q[:, :16], "quiet_mid": q[:, 48:112],
            "quiet_pool": q[:, :16].reshape(len(q), 4, 4).mean(axis=2),
            "active_low": blocks["active"][:, :16], "contrast_low": blocks["contrast"][:, :16]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("outputs/dsp-ablation-followup"))
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    rows, folds = frames.cohort(v7.wav.ARCHIVE, out/"private")
    info = dict(seed=42, bootstrap=2000, fold=fold_version(folds), source=sha(Path(__file__)),
                runner=sha(Path("scripts/dsp_ablation.py")), plan=sha(Path("docs/DSP_ABLATION_FOLLOWUP.md")))
    x, _ = v7.inputs(rows, 4, info)
    blocks = v7.split(x[:, v7.VIEWS.index("hp150")])
    del x
    svm, pairs = {"m1": A37}, []
    for name, a in prototypes(blocks).items():
        cols = [f"{name}_{i}" for i in range(a.shape[1])]
        rows = pd.concat([rows, pd.DataFrame(a, columns=cols, index=rows.index)], axis=1)
        svm[name] = A37+cols
        pairs.append(("prototype", name, name, "m1"))
    small = {k: [k] for k in GROUPS["f0"]}
    for a, b in [(1, 4), (5, 8), (9, 13)]:
        small[f"mfcc_mean_{a}_{b}"] = [f"mfcc_{i}_mean" for i in range(a, b+1)]
    for k, names in small.items():
        svm["drop_"+k] = [x for x in A37 if x not in names]
        pairs.append(("detail", k, "m1", "drop_"+k))
    data = predict(rows, folds, blocks, {"seven": tuple(blocks)}, svm)
    replay(data, folds)
    data.to_csv(out/"private_predictions.csv", index=False)
    metrics, contrasts = summarize(data, pairs)
    metrics.to_csv(out/"dsp_followup_metrics.csv", index=False, float_format="%.9f")
    contrasts.to_csv(out/"dsp_followup_contrasts.csv", index=False, float_format="%.9f")
    info.update(exit_code=0, seconds=time.monotonic()-start, predictions=sha(out/"private_predictions.csv"),
                gap_present=int(rows.breath_to_voiced_gap_ms.notna().sum()),
                positive_entropy=int(rows.aperiodic_high_entropy_ratio.gt(0).sum()))
    write_json(out/"receipt.json", info)
    print("Verified both references and", len(pairs), "additional comparisons")


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
