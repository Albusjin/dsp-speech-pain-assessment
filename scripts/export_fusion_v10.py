"""Audit the private V10 run and emit aggregate tables only."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.models import fusion_v10 as v, fusion_v8_stats as st
from src.models.cohort import BATCH
from src.models.evaluation import subject_components
from src.models.fusion import require, sha, write_json, fold_version
from scripts.dsp_ablation import accuracy


def rates(g):
    mat = subject_components(g.rename(columns={"prediction": "y_pred", "target": "y_true"}), (0, 1))
    a = np.vstack([mat.mean(0), st.draws(len(mat))@mat])
    return 100*a[:, 1]/a[:, :2].sum(1), 100*a[:, 2]/a[:, 2:].sum(1)


def auc_draws(g, condition=False):
    return st.average([st.auc(t, t.condition.eq("cold") if condition else t.target)
                       for _, t in g.groupby("pid", sort=True)])


def describe(g):
    c = g[v.cold_mask(g)]
    low = g[g.target.eq(0)]
    low = low[low.groupby("pid").condition.transform("nunique").eq(2)]
    require([len(g), g.pid.nunique(), g.target.sum(), len(c), c.pid.nunique(), c.target.sum(),
             len(low), low.pid.nunique()] == [3542, 46, 1331, 772, 20, 510, 1133, 20], "support")
    batch = c.groupby(BATCH, as_index=False).agg(score=("score", "mean"), target=("target", "mean"))
    require(len(batch) == 255 and batch.target.isin([0, 1]).all(), "rating batches")
    pair = low.groupby(["pid", "condition"]).prediction.mean().unstack()
    fpr, fnr = rates(g)
    cfpr, cfnr = rates(c)
    return dict(cold_auc=auc_draws(c), batch_auc=auc_draws(batch), cold_BA=st.balanced(c),
                cold_accuracy=accuracy(c), cold_fpr=cfpr, cold_fnr=cfnr, full_BA=st.balanced(g),
                accuracy=accuracy(g), fpr=fpr, fnr=fnr, condition_auc=auc_draws(low, True),
                gap_pp=st.average(100*(pair.cold-pair.warm)))


def record(draws, **kwargs):
    for name, x in draws.items():
        kwargs[name], kwargs[name+"_lo"], kwargs[name+"_hi"] = st.estimate(x)
    return kwargs


def compare(draws):
    pairs = [(k+"_seven", k+"_"+other) for k in ("cold", "paired", "all")
             for other in ("ssl", "dsp", "noquiet")]
    pairs += [("center_seven", "center_ssl"), ("center_seven", "cold_seven"), ("center_ssl", "cold_ssl"),
              ("cold_seven", "paired_seven"), ("paired_seven", "all_seven"), ("cold_seven", "all_seven"),
              ("m1_raw", "m1_quiet"), ("water_quiet", "all_seven")]
    pairs += [(k, "water_quiet") for k in sorted(draws) if k.startswith("water_") and k != "water_quiet"]
    return pd.DataFrame([record({n: x-draws[b][n] for n, x in draws[a].items()}, model=a, reference=b)
                         for a, b in pairs])


def spectra(rows, panels):
    cold = v.cold_mask(rows)
    settings = {"low_cold_warm": (rows.target.eq(0), rows.condition.eq("cold")),
                "cold_high_low": (cold, rows.target.eq(1))}
    table, corr = [], []
    for mode, (subset, positive) in settings.items():
        estimates = {}
        for key in ("quiet", "edge", "local", "middle", "raw"):
            x = pd.DataFrame(panels[key]).assign(pid=rows.pid, pos=positive)[subset]
            mean = x.groupby(["pid", "pos"]).mean()
            diff = (mean.xs(True, level=1)-mean.xs(False, level=1)).dropna().to_numpy()
            require(diff.shape == (20, 16), "spectral pairs")
            sims = st.draws(len(diff))@diff
            point = diff.mean(0)
            estimates[key] = point, sims
            radius = np.quantile(abs(sims-point).max(1), .95)
            for i, center in enumerate(point):
                table.append(dict(comparison=mode, panel=key, band=i, hz_start=i*31.25,
                                  db=center, simultaneous_lo=center-radius, simultaneous_hi=center+radius))
        q, samples = estimates["quiet"]
        for k in ("edge", "local", "middle", "raw"):
            x, draws = estimates[k]
            a = samples-samples.mean(1, keepdims=True)
            b = draws-draws.mean(1, keepdims=True)
            r = (a*b).sum(1)/(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1))
            corr.append(record({"r": np.r_[np.corrcoef(q, x)[0, 1], r]}, comparison=mode, panel=k))
    return pd.DataFrame(table), pd.DataFrame(corr)


def gaps(rows, level, data):
    cols = ["m1_quiet", "m1_raw"]
    pred = data[data.model.isin(cols)].pivot(index="sample_id", columns="model", values="prediction")
    low = rows.assign(level=level).join(pred, on="sample_id", validate="1:1").query("target == 0").copy()
    low["soft"] = low["level"].le(low.groupby("pid")["level"].transform("median"))
    require(low.groupby("pid").soft.nunique().eq(2).all(), "volume halves")
    diff = (low[low.soft].groupby("pid")[cols].mean()-low[~low.soft].groupby("pid")[cols].mean())
    d = {k: st.average(100*diff[k]) for k in cols}
    out = [record(dict(**d, raw_minus_quiet=d[cols[1]]-d[cols[0]]), grouping="soft_minus_loud",
                  n_a=len(diff), n_b=len(diff), rows_a=low.soft.sum(), rows_b=(~low.soft).sum())]
    require(low.groupby("pid").gender_reported.nunique().eq(1).all(), "gender consistency")
    # Binary comparison only. Other categories stay in every model and primary analysis.
    a, b = low[low.gender_reported.eq("Woman")], low[low.gender_reported.isin(["Man", "Male"])]
    groups = [g.groupby("pid")[cols].mean() for g in (a, b)]
    rng = np.random.default_rng(42)
    def means(m):
        require(len(m) >= 5, "small group")
        weights = rng.multinomial(len(m), np.full(len(m), 1/len(m)), size=2000)/len(m)
        return np.vstack([m.mean(0), weights@m.to_numpy()])
    draws = 100*(means(groups[0])-means(groups[1]))
    out.append(record(dict(m1_quiet=draws[:, 0], m1_raw=draws[:, 1], raw_minus_quiet=draws[:, 1]-draws[:, 0]),
                      grouping="woman_minus_man", n_a=len(groups[0]), n_b=len(groups[1]), rows_a=len(a), rows_b=len(b)))
    return pd.DataFrame(out)


def main(root):
    obj = json.loads((root/"receipt.json").read_bytes())
    path = root/"private_predictions.csv"
    features = root/"private_features.npz"
    require(obj["plan"] == sha(v.PLAN) and obj["source"] == sha(Path(v.__file__))
            and obj["bundle"] == v.frames.BUNDLE and obj["predictions"] == sha(path)
            and obj["features"] == sha(features) and obj["exit_code"] == 0
            and all(sha(Path(k)) == h for k, h in obj["dependencies"].items()), "receipt")
    rows, folds = v.frames.cohort(v.v7.wav.ARCHIVE, root/"private_verify")
    require(obj["fold"] == fold_version(folds), "fold")
    data = pd.read_csv(path, dtype={"pid": str, "sample_id": str}, float_precision="round_trip")
    v.audit(data, rows, folds)
    require(data.model.nunique() == obj["models"] == 25, "coverage")
    extra = rows[["sample_id", "hand", "rating_block_id"]]
    data = data.merge(extra, on="sample_id", validate="m:1")
    draws = {k: describe(g) for k, g in data.groupby("model")}
    scores = pd.DataFrame([record(x, model=k) for k, x in draws.items()])
    contrasts = compare(draws)
    with np.load(features, allow_pickle=False) as arr:
        require(arr["ids"].tolist() == rows.sample_id.tolist(), "features order")
        bands, corr = spectra(rows, arr)
        groups = gaps(rows, arr["rms"].ravel(), data)
    weights = []
    for regime, fits in obj["steps"].items():
        for fit in fits:
            for panel, w in fit["weights"].items():
                require(abs(sum(w.values())-1.) < 1e-7 and min(w.values()) >= -1e-10, "weights")
                weights.append(dict(regime=regime, model=panel, **{k: val for k, val in fit.items()
                                                                 if k != "weights"}, **w))
    summary = dict(receipt=sha(root/"receipt.json"), exporter=sha(Path(__file__)), bootstrap=2000, seed=42,
                   primary="cold_seven minus cold_ssl, cold_auc", tables={})
    for name, table in dict(metrics=scores, contrasts=contrasts, bands=bands, correlations=corr,
                            groups=groups, weights=pd.DataFrame(weights)).items():
        f = root/("fusion_v10_"+name+".csv")
        table.to_csv(f, index=False, float_format="%.9f")
        summary["tables"][f.name] = sha(f)
    write_json(root/"summary.json", summary)
    print(scores[["model", "full_BA", "accuracy", "cold_BA", "cold_accuracy", "cold_auc", "cold_auc_lo",
                  "cold_auc_hi", "batch_auc", "condition_auc", "gap_pp"]].round(4).to_string(index=False))
    print(contrasts[["model", "reference", "cold_auc", "cold_auc_lo", "cold_auc_hi", "cold_BA",
                     "cold_BA_lo", "cold_BA_hi", "full_BA", "full_BA_lo", "full_BA_hi"]].round(5).to_string(index=False))
    print(groups.round(3).to_string(index=False))
    print(corr.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=v.ROOT)
    with threadpool_limits(2):
        main(parser.parse_args().root)
