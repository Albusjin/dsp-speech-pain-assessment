"""Recheck v4 receipts and export aggregate tables only. Run at the repository root."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path("outputs/fusion-v4")
BASES = ["baseline", "lp_baseline"]


def condition_audit(pred, inputs):
    # Count exact NRS matches. Report the broader low-score group separately.
    meta = pd.read_csv(inputs, usecols=["sample_id", "condition", "pain_score"])
    low = pred[pred.y_true == 0].merge(meta, on="sample_id", validate="many_to_one")
    assert len(low) == (pred.y_true == 0).sum() and low.pain_score.between(1, 3).all()
    out = []
    for model, g in low.groupby("model"):
        table = g.groupby(["pid", "pain_score", "condition"]).y_pred.mean().unstack()
        matched = table[["warm", "cold"]].dropna()
        means = g.groupby(["pid", "condition"]).y_pred.mean().unstack()[["warm", "cold"]].dropna()
        n = len(means)
        diff = (means.cold-means.warm).to_numpy()
        counts = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=2000)
        lo, hi = np.quantile(counts@diff/n, [.025, .975])
        out.append(dict(model=model, n_people=n, exact_nrs_people=matched.index.get_level_values('pid').nunique(),
                        warm_fpr_pct=100*means.warm.mean(), cold_fpr_pct=100*means.cold.mean(),
                        diff_pp=100*diff.mean(), low_pp=lo*100, high_pp=hi*100))
    return out


def main():
    records, pairs, audit = [], [], []
    for stage, folder, n in [("kernel", ROOT/"formal", 18), ("ordinal", ROOT/"ordinal-final", 8)]:
        receipt = json.loads((folder/"receipt.json").read_text())
        assert receipt["exit_code"] == 0 and receipt["step"] == "complete"
        for path, h in receipt["artifacts"].items():
            assert hashlib.sha256((folder/path).read_bytes()).hexdigest() == h
        for cohort, path, rows, people in [("full", folder, 3542, 46), ("cold", folder/"cold", 772, 20)]:
            pred = pd.read_csv(path/"predictions.csv")
            assert pred.pid.nunique() == people and pred.sample_id.nunique() == rows
            assert len(pred) == n*rows and pred.model.nunique() == n
            assert not pred.duplicated(["sample_id", "model"]).any()
            assert pred.groupby("pid").outer_fold.nunique().eq(1).all()
            assert ((pred.decision_score >= pred.threshold) == pred.y_pred).all()
            if cohort == "full":
                full = pred
                a = condition_audit(pred, ROOT/"formal/private/manifest_tame.csv")
                audit.extend(t for t in a if stage == "kernel" or t["model"] not in BASES)
            else:
                check = full[full.sample_id.isin(pred.sample_id)]
                pd.testing.assert_frame_equal(check.reset_index(drop=True), pred)
            ba = {}
            for row in receipt[cohort]["metrics"]:
                k = row["model"]
                group = pred[pred.model == k]
                ba[k] = balanced_accuracy_score(group.y_true, group.y_pred,
                    sample_weight=1/group.groupby("pid").pid.transform("size"))
                assert abs(ba[k]-row["BA"]) < 1e-10
                if stage == "kernel" or k not in BASES:
                    records.append(dict(stage=stage, cohort=cohort, model=k,
                                        **{key+"_pct": 100*row[key] for key in ("BA", "FPR", "FNR")}))
            contrasts = pd.read_csv(path/"model_differences.csv")
            assert len(contrasts) == n*(n-1)//2 and contrasts.bootstrap_valid.eq(2000).all()
            for r in contrasts.itertuples():
                assert abs(ba[r.model]-ba[r.reference_model]-r.difference) < 1e-10
                if stage == "ordinal" and {r.model, r.reference_model} == set(BASES):
                    continue
                flip = r.model in BASES and r.reference_model not in BASES
                pairs.append(dict(stage=stage, cohort=cohort,
                                  model=r.reference_model if flip else r.model,
                                  reference=r.model if flip else r.reference_model,
                                  delta_pp=100*(-r.difference if flip else r.difference),
                                  low_pp=100*(-r.ci_high if flip else r.ci_low),
                                  high_pp=100*(-r.ci_low if flip else r.ci_high)))
            print(stage, cohort, len(pred), "rows verified")
    ranked = pd.DataFrame(records).sort_values(["cohort", "BA_pct"], ascending=False)
    ranked.to_csv("docs/fusion_v4_metrics.csv", index=False, float_format="%.5f")
    pd.DataFrame(pairs).to_csv("docs/fusion_v4_contrasts.csv", index=False, float_format="%.5f")
    pd.DataFrame(audit).to_csv("docs/fusion_v4_conditions.csv", index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
