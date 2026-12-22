"""Post-hoc controls. Separate from the frozen primary experiment."""
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.models import fusion_v6_lines as lines
from src.models.fusion_v6 import (ROOT, ARCHIVE, cohort, membership, require, sha, write_json,
                                  v5, normalized, pid_ridge, read, cached, cold_mask, blend,
                                  binary_threshold, rank_fit)
from src.models.fusion_v6_lines import LINES, HZ, placebo

POOL = ("lp_ssl", "lp_ssl_0.1", "lp_ssl_10.0", "screened", "voice_norm", "clean40",
        "shape40", "clean20", "clean80", "raw_voice")
DEST = ROOT/"follow"


def load_cache(key, info, rows):
    path = LINES/f"{key}.npz"
    require(sha(path) == info["artifacts"][path.name], "line digest")
    with np.load(path, allow_pickle=False) as z:
        require(z["ids"].tolist() == rows.sample_id.astype(str).tolist(), "scan alignment")
        return {k: z[k] for k in z.files if k != "ids"}


def predict(x, tr, va, rows, lam=1.):
    a, b = normalized(x, tr, va)
    beta, bias = pid_ridge(a, rows.target.to_numpy(), rows.pid.to_numpy(), lam)
    return b@beta+bias


def process(blocks, load, band, tr, va, inner):
    result = {}
    for k in POOL:
        if k.startswith("lp_ssl"):
            result[k] = predict(blocks["lp_ssl"], tr, va, inner,
                                {"lp_ssl": 1., "lp_ssl_0.1": .1, "lp_ssl_10.0": 10.}[k])
        elif k == "screened":
            from src.models.fusion_v6 import screen
            mask = screen(blocks["quiet"][tr], inner)
            result[k] = predict(blocks["quiet"][:, mask], tr, va, inner)
        else:
            result[k] = predict(blocks[k], tr, va, inner)
    for name, edge in (("sham", "sham"), ("clip", "clip"), ("notch", band), ("offset", placebo(band))):
        for k, x in load(edge).items():
            result[name+"_"+k] = predict(x.astype(float), tr, va, inner)
    for key in ("power", "level"):
        x = blocks[key]
        use = (HZ >= band) & (HZ < band+10)
        result["line_"+key] = predict(x[:, use].astype(float), tr, va, inner)
    return result


def fold(rows, blocks, role, i, load, info):
    raw = {}
    for l, j in enumerate((0, 1, 2, -1)):
        tr, va = (role >= 0) & (role != j), role == j
        inner = rows.loc[tr]
        edge = lines.select_band(blocks["level"][tr], inner)
        require(edge == info["bands"][i][l], "mask reproducibility")
        scores = process(blocks, load, edge, tr, va, inner)
        for k, v in scores.items():
            raw.setdefault(k, np.full(len(rows), np.nan))[va] = v
    require(all(np.isfinite(x).all() for x in raw.values()), "follow coverage")
    final = {k: raw[k] for k in ("line_level", "line_power")}
    choices = {}
    for name in ("sham", "clip", "notch", "offset"):
        x = np.column_stack([raw[name+"_"+k] for k in v5.PANELS])
        a, b, beta = blend(inner, x[tr], x[va])
        score = np.empty(len(rows))
        score[tr], score[va] = a, b
        final[name] = score
        final[name+"_quiet"] = raw[name+"_quiet"]
        choices[name] = beta
    z = np.column_stack([raw[k] for k in POOL])
    a, b = normalized(z, tr, va)
    pred = np.empty(len(rows))
    # A single trained linear map for training-OOF threshold calibration and inference.
    pred[tr], pred[va] = np.split(rank_fit(a, np.vstack((a, b)), inner), [len(a)])
    final.update(rank_oof=pred, rank_oof_coldcut=pred)
    output = []
    for name, s in final.items():
        choose = cold_mask(inner) if name.endswith("coldcut") else np.ones(len(inner), bool)
        cut = binary_threshold(inner.loc[choose], s[tr][choose], 0.)
        output.append(rows.loc[va, ["sample_id", "pid"]].assign(
            model=name, outer_fold=i, threshold=cut, decision_score=s[va],
            y_true=rows.target[va].to_numpy(), y_pred=(s[va] >= cut).astype(int)))
    return pd.concat(output, ignore_index=True), choices


def main():
    start = time.monotonic()
    info = json.loads((LINES/"receipt.json").read_text(encoding="utf8"))
    require(info["exit_code"] == 0 and info["source"] == sha(Path(lines.__file__))
            and info["plan"] == sha(lines.PLAN), "line provenance")
    rows, folds = cohort(ARCHIVE, ROOT/"private")
    DEST.mkdir(exist_ok=False)
    report = dict(source=sha(Path(__file__)), scan=sha(LINES/"receipt.json"), choices=[], exit_code=1)
    blocks = read(rows)
    blocks["quiet"] = v5.read(Path("outputs/fusion-v5/spectra/features.npz"), rows)["quiet"]
    blocks["lp_ssl"] = cached(rows, Path("outputs/fusion-v3/chunks"), report)[1]
    blocks.update(load_cache("scan", info, rows))

    @lru_cache(maxsize=7)
    def load(k):
        return load_cache(k, info, rows)

    result = []
    with threadpool_limits(3):
        for i in range(5):
            role = rows.pid.map(membership(folds, i)).to_numpy()
            pred, params = fold(rows, blocks, role, i, load, info)
            result.append(pred)
            report["choices"].append(params)
            print(i+1, round(time.monotonic()-start, 1), flush=True)
    data = pd.concat(result, ignore_index=True)
    path = DEST/"predictions.csv"
    data.to_csv(path, index=False)
    report.update(exit_code=0, seconds=time.monotonic()-start, predictions=sha(path))
    write_json(DEST/"receipt.json", report)


if __name__ == "__main__":
    main()
