"""Post-V9 exploratory paired ablations, using only local frozen features."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.models import fusion_v7 as v7, fusion_v8_stats as stats
from src.models.estimators import fit_nested
from src.models.fusion import binary_threshold, fold_version, membership, pid_ridge, require, sha, write_json
from src.models import fusion_frames as frames
from src.models.panels import PANELS

PLAN = Path("docs/DSP_ABLATION_PLAN.md")
SEVEN = ("ssl", *v7.dsp.PANELS)
A37 = list(PANELS["comb_37"])
GROUPS = dict(f0=["f0_st_median", "f0_st_iqr", "f0_st_slope"], hnr=["hnr_db"],
              formants=["f1_median", "f2_median", "f3_median"], alpha=["alpha_ratio_db"],
              rhythm=["speech_ratio", "pause_rate_hz", "speaking_rate_proxy"],
              mfcc_mean=[k for k in A37 if k.startswith("mfcc") and k.endswith("_mean")],
              mfcc_std=[k for k in A37 if k.startswith("mfcc") and k.endswith("_std")])
EXTRAS = dict(perturb=["jitter_local", "shimmer_local"], entropy=["aperiodic_high_entropy_ratio"])
AGROUPS = {**GROUPS, "mfcc": list(PANELS["mfcc_26"]), **EXTRAS}
MASKS = {f"quiet_{a}_{b}": ("quiet", a*4//125, b*4//125)
         for a, b in [(0, 250), (250, 500), (500, 1500), (1500, 3500), (3500, 8000), (0, 500)]}
MASKS.update({f"cep_{k}": ("cepstral", i*128, (i+1)*128) for i, k in enumerate(("mean", "std", "diff"))})
MASKS.update(mod10=("modulation", 0, 256), mod80=("modulation", 256, 512))


def design():
    models = {"seven": SEVEN, "ssl": ("ssl",)}
    pairs = []
    for k in SEVEN:
        models["drop_"+k] = tuple(v for v in SEVEN if v != k)
        pairs.append(("seven", k, "seven", "drop_"+k))
        if k != "ssl":
            models["pair_"+k] = ("ssl", k)
            pairs.append(("l0_add", k, "pair_"+k, "ssl"))
    models["drop_both"] = tuple(k for k in SEVEN if k not in ("quiet", "contrast"))
    pairs.append(("joint", "quiet_contrast", "seven", "drop_both"))
    for name, (base, _, _) in MASKS.items():
        key = "mask_"+name
        models[key] = tuple(key if k == base else k for k in SEVEN)
        pairs.append(("subset", name, "seven", key))
    svm = {"m1": A37}
    for k, cols in AGROUPS.items():
        key = "a_"+k
        models[key] = (*SEVEN, key)
        pairs.append(("seven_add", k, key, "seven"))
        if k in EXTRAS:
            svm["m1_add_"+k] = A37+cols
            pairs.append(("m1_add", k, "m1_add_"+k, "m1"))
        else:
            svm["m1_drop_"+k] = [v for v in A37 if v not in cols]
            pairs.append(("m1", k, "m1", "m1_drop_"+k))
    return models, svm, pairs


def decision(rows, i, key, tr, scores):
    cut = binary_threshold(rows.loc[tr, ["pid", "target"]], scores[tr], 0.)
    return rows.loc[~tr, ["sample_id", "pid", "condition", "target"]].assign(
        model=key, fold=i, score=scores[~tr], threshold=cut, prediction=(scores[~tr] >= cut).astype(int))


def predict(rows, folds, blocks, models, svm, diagnostics=None):
    parts = []
    for i in range(5):
        role = rows.pid.map(membership(folds, i)).to_numpy()
        require(set(role) == {-1, 0, 1, 2}, "fold")
        raw = {}
        for j in (0, 1, 2, -1):
            tr, va = (role >= 0) & (role != j), role == j
            train = rows.loc[tr]
            require(set(train.pid).isdisjoint(rows.pid[va]), "pid")
            y, pid = train.target.to_numpy(int), train.pid.to_numpy()

            def fit(key, a, b):
                coef, bias = pid_ridge(a, y, pid, 1.)
                raw.setdefault(key, np.full(len(rows), np.nan))[va] = b@coef+bias

            for k, x in blocks.items():
                a, b = v7.normalized(x, tr, va)
                fit(k, a, b)
                for name, (base, lo, hi) in MASKS.items():
                    if base == k:
                        require(a.shape[1] == x.shape[1], "no indicators for masked blocks")
                        keep = np.r_[0:lo, hi:a.shape[1]]
                        fit("mask_"+name, a[:, keep], b[:, keep])
        require(all(np.isfinite(x).all() for x in raw.values()), "coverage")
        predictions = {}
        for name, keys in models.items():
            x = np.column_stack([raw[k] for k in keys])
            if len(keys) == 1:
                s = x[:, 0]
            else:
                _, _, w = v7.blend(train, x[tr], x[va])
                s = x@w
            pred = decision(rows, i, name, tr, s)
            predictions[name] = pred
            if diagnostics is not None and name.startswith("a_"):
                require(keys == (*SEVEN, name) and x.shape[1] == 8, "added branch")
                require(abs(sum(w)-1) < 1e-7 and min(w) >= -1e-10, "convex weights")
                base = predictions["seven"]
                diagnostics.append(dict(model=name, fold=i, n_columns=len(keys), n_test=len(pred),
                                        added_weight=w[-1], oof_std=x[tr, -1].std(),
                                        max_score_delta=abs(pred.score-base.score).max(),
                                        threshold_delta=pred.threshold.iloc[0]-base.threshold.iloc[0],
                                        changed=int(pred.prediction.ne(base.prediction).sum())))
            parts.append(pred)
        for name, cols in svm.items():
            model = fit_nested(train, role[tr], "m1_comb_37", cols, (0, 1), 42)
            pred, scores = model.predict(rows.loc[va])
            parts.append(rows.loc[va, ["sample_id", "pid", "condition", "target"]].assign(
                model=name, fold=i, score=scores, threshold=model.threshold, prediction=pred))
        print("Finished outer fold", i+1, flush=True)
    return pd.concat(parts, ignore_index=True)


def replay(data, folds):
    for key, path, original in [("seven", v7.ROOT/"hp150.csv", "hp150_stack"),
                                ("m1", v7.v6.M1, "m1_comb_37")]:
        if key == "seven":
            receipt = json.loads(v7.receipt("hp150").read_bytes())
            require(receipt["predictions"] == sha(path) and receipt["fold"] == fold_version(folds), "v7")
        else:
            require(sha(path) == "551575082243f6c8aaebb10f43047b2511d7bb7d24e9da7b5633ccd7dbacfd36", "M1")
        old = pd.read_csv(path, dtype={"sample_id": str, "pid": str})
        if key == "m1":
            old = old[old.variant_id.eq("16k_full")]
        old = old[old.model.eq(original)].sort_values("sample_id")
        new = data[data.model.eq(key)].sort_values("sample_id")
        require(np.array_equal(old.sample_id, new.sample_id) and np.array_equal(old.pid, new.pid)
                and np.array_equal(old.outer_fold, new.fold) and np.array_equal(old.y_pred, new.prediction)
                and np.allclose(old.decision_score, new.score, atol=1e-7, rtol=0), "replay "+key)


def accuracy(g):
    tab = g.prediction.eq(g.target).groupby(g.pid, sort=True).agg(["sum", "size"]).to_numpy()
    t = np.vstack([tab.sum(0), stats.draws(len(tab))@tab])
    return 100*t[:, 0]/t[:, 1]


def summarize(data, pairs):
    draws, metrics, changes = {}, [], []
    order = None
    for name, g in data.groupby("model"):
        g = g.sort_values("sample_id")
        index = g[["sample_id", "pid", "target", "condition", "fold"]].reset_index(drop=True)
        if order is None:
            order = index
        require(index.equals(order) and g.sample_id.is_unique and g.groupby("pid").fold.nunique().eq(1).all()
                and g.score.ge(g.threshold).eq(g.prediction).all(), "alignment")
        cold = g[g.condition.eq("cold")]
        cold = cold[cold.groupby("pid").target.transform("nunique").eq(2)]
        low = g[g.target.eq(0)]
        low = low[low.groupby("pid").condition.transform("nunique").eq(2)]
        require([g.pid.nunique(), len(g), g.target.sum(), cold.pid.nunique(), len(cold),
                 cold.target.sum(), low.pid.nunique(), len(low)] == [46, 3542, 1331, 20, 772, 510, 20, 1133], "support")
        draws[name] = dict(full_BA=stats.balanced(g), accuracy=accuracy(g), cold_BA=stats.balanced(cold),
                           cold_auc=stats.average([stats.auc(t, t.target) for _, t in cold.groupby("pid")]),
                           condition_auc=stats.average([stats.auc(t, t.condition.eq("cold"))
                                                        for _, t in low.groupby("pid")]))
        metrics.append(dict(model=name, **{k: v[0] for k, v in draws[name].items()}))
    for family, feature, yes, no in pairs:
        row = dict(family=family, feature=feature, included=yes, excluded=no)
        for k, x in draws[yes].items():
            row[k], row[k+"_lo"], row[k+"_hi"] = stats.estimate(x-draws[no][k])
        changes.append(row)
    return pd.DataFrame(metrics), pd.DataFrame(changes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/dsp-ablation-v1"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    rows, folds = frames.cohort(v7.wav.ARCHIVE, out/"private")
    info = dict(seed=42, fold=fold_version(folds), bundle=frames.BUNDLE, source=sha(Path(__file__)),
                plan=sha(PLAN), bootstrap=2000, pids=rows.pid.nunique(), samples=len(rows))
    x, _ = v7.inputs(rows, 4, info)
    blocks = v7.split(x[:, v7.VIEWS.index("hp150")])
    del x
    blocks.update({"a_"+k: rows[cols].to_numpy(float) for k, cols in AGROUPS.items()})
    info["missing"] = rows[list(PANELS["comb_39"])+["aperiodic_high_entropy_ratio",
                                                       "breath_to_voiced_gap_ms"]].isna().sum().to_dict()
    models, svm, pairs = design()
    print("Verified 46 speakers,", len(models)+len(svm), "models,", len(pairs), "pairs", flush=True)
    diagnostics = []
    data = predict(rows, folds, blocks, models, svm, diagnostics)
    data.to_csv(out/"private_predictions.csv", index=False)
    replay(data, folds)
    scores, changes = summarize(data, pairs)
    weights = pd.DataFrame(diagnostics)
    require(len(weights) == 5*len(AGROUPS) and not weights.duplicated(["model", "fold"]).any(),
            "weight coverage")
    weights.to_csv(out/"dsp_ablation_weights.csv", index=False, float_format="%.12g")
    info["weights"] = sha(out/"dsp_ablation_weights.csv")
    for name, table in [("metrics", scores), ("contrasts", changes)]:
        table.to_csv(out/f"dsp_ablation_{name}.csv", index=False, float_format="%.9f")
    info.update(exit_code=0, models=len(scores), pairs=len(changes), seconds=time.monotonic()-start,
                predictions=sha(out/"private_predictions.csv"))
    write_json(out/"receipt.json", info)
    print("Both references reproduced", round(info["seconds"], 1), "s")


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
