"""Independent, post hoc check of condition transfer, cold-only learning and RMS."""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from scipy import signal
from scipy.fft import rfft
from threadpoolctl import threadpool_limits

from src.models import fusion_frames as frames, fusion_v7 as v7, fusion_v8_stats as stat
from src.models.fusion import fold_version, membership, require, sha, write_json
from src.models.estimators import fit_nested
from src.models.panels import PANELS


def reextract(x):
    y = signal.sosfiltfilt(v7.wav.FILTERS["hp150"], x).astype("f4").astype(float)
    y -= y.mean()
    rms = np.sqrt(np.mean(y*y))
    y = np.pad(y, (0, -len(y) % 160))
    w = np.lib.stride_tricks.sliding_window_view(y, 640)[::160]
    order = np.argsort(np.mean(w*w, axis=1), kind="stable")
    n = len(w)//4
    p = abs(rfft(w*np.hamming(640), 1024, axis=1)[:, :224])**2
    p = p.reshape(len(w), 112, 2).mean(2)
    db = 10*np.log10(np.maximum(p/rms**2, 1e-9))
    q = db[order[:n]].mean(0)
    a = db[order[-n:]].mean(0)
    raw = 10*np.log10(np.maximum(p[order[:n], :16], 1e-9)).mean(0)
    return np.r_[q[:16], (a-q)[:16], q[48:112], raw, 20*np.log10(rms)]


def crossfit(rows, folds, columns, mode):
    parts = []
    for i in range(5):
        role = rows.pid.map(membership(folds, i)).to_numpy()
        tr, te = role >= 0, role == -1
        if mode == "low_water":
            tr &= rows.target.eq(0).to_numpy()
        known, test = rows.loc[tr], rows.loc[te]
        require(set(known.pid).isdisjoint(test.pid) and len(test) > 0, "pid")
        if mode in ("water", "low_water"):
            known = known.assign(target=known.condition.eq("cold").astype(int))
        model = fit_nested(known, role[tr], "m1_comb_37", columns, (0, 1), 42)
        pred, s = model.predict(test)
        parts.append(test[["sample_id", "pid", "target", "condition"]].assign(
            fold=i, prediction=pred, score=s, threshold=model.threshold))
    data = pd.concat(parts).sort_values("sample_id")
    require(len(data) == len(rows) and data.sample_id.is_unique, "coverage")
    return data


def metrics(data):
    cold = data[data.condition.eq("cold")]
    cold = cold[cold.groupby("pid").target.transform("nunique").eq(2)]
    require((cold.pid.nunique(), len(cold), cold.target.sum()) == (20, 772, 510), "cold")
    out = dict(cold_BA=stat.balanced(cold),
               cold_auc=stat.average([stat.auc(g, g.target) for _, g in cold.groupby("pid")]))
    if len(data) == 3542:
        low = data[data.target.eq(0)]
        low = low[low.groupby("pid").condition.transform("nunique").eq(2)]
        require(len(low) == 1133, "low")
        out.update(full_BA=stat.balanced(data), condition_auc=stat.average(
            [stat.auc(g, g.condition.eq("cold")) for _, g in low.groupby("pid")]))
    return out


def main(dest):
    dest.mkdir(exist_ok=False, parents=True)
    rows, folds = frames.cohort(v7.wav.ARCHIVE, dest/"private")
    info = dict(archive=frames.BUNDLE, fold=fold_version(folds), seed=42, source=sha(Path(__file__)))
    with zipfile.ZipFile(v7.wav.ARCHIVE) as z:
        a = np.stack([reextract(frames.audio(z, r)) for r in rows.itertuples()])
    cache, _ = v7.inputs(rows, 4, {})
    b = v7.split(cache[:, v7.VIEWS.index("hp150")])
    expected = np.column_stack([b["quiet"][:, :16], b["contrast"][:, :16], b["quiet"][:, 48:112]])
    require(np.allclose(a[:, :96], expected, rtol=0, atol=2e-5), "reference")
    info["max_abs_error_db"] = float(abs(a[:, :96]-expected).max())
    info["rms_offset_median_abs_error_db"] = float(np.median(abs(a[:, :16]-a[:, 96:112]+a[:, -1:])))
    del cache
    groups = {}
    for key, v in zip(("quiet", "contrast", "mid", "raw"), np.split(
            np.column_stack([expected, a[:, 96:112].astype("f4").astype(float)]), [16, 32, 96], axis=1)):
        names = [key+str(j) for j in range(v.shape[1])]
        groups[key] = names
        rows = pd.concat([rows, pd.DataFrame(v, columns=names, index=rows.index)], axis=1)
    cold = rows[rows.condition.eq("cold")]
    cold = cold[cold.groupby("pid").target.transform("nunique").eq(2)]
    models = {}
    for key in ("quiet", "contrast", "mid"):
        for mode in ("water", "low_water", "cold_only"):
            models[key+"_"+mode] = crossfit(cold if mode == "cold_only" else rows, folds, groups[key], mode)
    for key in ("quiet", "raw"):
        models[key+"_m1"] = crossfit(rows, folds, list(PANELS["comb_37"])+groups[key], "pain")
    old = Path("outputs/dsp-ablation-followup")
    path = old/"private_predictions.csv"
    require(sha(path) == json.loads((old/"receipt.json").read_bytes())["predictions"], "archive")
    ref = pd.read_csv(path, dtype={"sample_id": str, "pid": str})
    for key in ("quiet_low", "seven"):
        g = ref[ref.model.eq(key)].sort_values("sample_id")
        for field in ("sample_id", "pid", "target", "condition", "fold"):
            require(np.array_equal(g[field], models["quiet_m1"][field]), "order "+field)
        if key == "seven":
            models[key] = g.drop(columns="model")
        else:
            require(np.array_equal(g.prediction, models["quiet_m1"].prediction), "replay")
    draws = {k: metrics(g) for k, g in models.items()}
    for k in ("quiet_water", "raw_m1"):
        for base in (("quiet_m1", "seven") if k == "quiet_water" else ("quiet_m1",)):
            draws[k+"_minus_"+base] = {name: a-draws[base][name] for name, a in draws[k].items()}
    lines = []
    for key, d in draws.items():
        row = dict(model=key)
        for name, values in d.items():
            row[name], row[name+"_lo"], row[name+"_hi"] = stat.estimate(values)
        lines.append(row)
    table = pd.DataFrame(lines)
    table.to_csv(dest/"dsp_condition_check.csv", index=False, float_format="%.9f")
    pd.concat([g.assign(model=k) for k, g in models.items()]).to_csv(dest/"private_predictions.csv", index=False)
    info.update(exit_code=0, models=len(models), predictions=sha(dest/"private_predictions.csv"))
    write_json(dest/"receipt.json", info)
    print(info)
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/dsp-condition-check-v1"))
    with threadpool_limits(2):
        main(parser.parse_args().out)
