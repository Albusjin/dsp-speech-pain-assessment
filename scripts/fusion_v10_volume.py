"""Post hoc volume strata on fixed, paired M1 predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from scripts.export_fusion_v10 import record, st, v
from src.models.fusion import require, sha, write_json

PLAN = Path("docs/FUSION_V10_FOLLOWUP.md")
NAMES = ["m1_quiet", "m1_raw"]


def tails(low):
    masks = np.zeros((len(low), 2), bool)
    for fold in sorted(low.fold.unique()):
        test = low.fold.eq(fold)
        a, b = low.loc[~test, "level"].quantile([.25, .75])
        require(a < b, "quartiles")
        masks[test, 0] = low.loc[test, "level"].le(a)
        masks[test, 1] = low.loc[test, "level"].ge(b)
    return masks


def difference(x, a, b, name, pooled):
    require(not (a & b).any(), "overlap")
    ids = sorted(x.pid.unique()) if pooled else sorted(set(x.pid[a]) & set(x.pid[b]))
    w = np.vstack([np.full(len(ids), 1/len(ids)), st.draws(len(ids))])
    report = dict(grouping=name, people=len(ids))
    rates = []
    for group, mask in (("soft", a), ("loud", b)):
        g = x.loc[mask & x.pid.isin(ids)]
        report[group+"_people"] = g.pid.nunique()
        report[group+"_rows"] = len(g)
        report[group+"_cold_pct"] = 100*g.condition.eq("cold").mean()
        by = g.groupby("pid")[NAMES]
        if pooled:
            sums = by.sum().reindex(ids, fill_value=0)
            count = by.size().reindex(ids, fill_value=0).to_numpy()
            rates.append((w@sums.to_numpy())/(w@count)[:, None])
        else:
            rates.append(w@by.mean().loc[ids].to_numpy())
    d = 100*(rates[0]-rates[1])
    return record(dict(m1_quiet=d[:, 0], m1_raw=d[:, 1], raw_minus_quiet=d[:, 1]-d[:, 0]), **report)


def main(root):
    obj = json.loads((root/"receipt.json").read_bytes())
    pred, features = root/"private_predictions.csv", root/"private_features.npz"
    require(obj["predictions"] == sha(pred) and obj["features"] == sha(features), "source")
    data = pd.read_csv(pred, dtype={"pid": str, "sample_id": str})
    base = data[data.model.eq(NAMES[0]) & data.target.eq(0)].set_index("sample_id")
    low = base[["pid", "condition", "fold"]].join(data[data.model.isin(NAMES)].pivot(
        index="sample_id", columns="model", values="prediction"), validate="1:1")
    with np.load(features, allow_pickle=False) as z:
        low["level"] = pd.Series(z["rms"].ravel(), index=z["ids"])
    require(len(low) == 2211 and not low.isna().any().any() and low.groupby("pid").fold.nunique().eq(1).all(),
            "volume panel")
    out = [difference(low, *tails(low).T, "pooled_tails", True)]
    paired = low[low.groupby("pid").condition.transform("nunique").eq(2)]
    require(len(paired) == 1133 and paired.pid.nunique() == 20, "matched support")
    for condition, g in paired.groupby("condition"):
        a = g["level"].le(g.groupby("pid")["level"].transform("median"))
        out.append(difference(g, a, ~a, "within_"+condition, False))
    result = pd.DataFrame(out)
    path = root/"fusion_v10_volume.csv"
    result.to_csv(path, index=False, float_format="%.9f")
    write_json(root/"volume.json", dict(plan=sha(PLAN), source=sha(Path(__file__)), table=sha(path),
                                       receipt=sha(root/"receipt.json"), seed=42, bootstrap=2000))
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=v.ROOT)
    main(parser.parse_args().root)
