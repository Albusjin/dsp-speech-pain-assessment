"""Audit OOF data at PID level. No model or threshold is fitted in this script."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from src.models.fusion import require, sha
from src.models.evaluation import subject_components, score_components

ROOT = Path("outputs/fusion-v5")
FULL = ("baseline", "lp_baseline", "spectral_stack", "spectral_only", "spectral_stack_avg",
        "quiet", "active", "drop_quiet", "drop_both", "minimal_dsp", "band_stack", "adv", "control")


def audit(group, meta, check_prompt):
    rows = group.merge(meta, validate="one_to_one", on=["sample_id", "pid"])
    require(len(group) == len(rows) and rows.pid.nunique() == 46, "alignment")
    require((rows.pain_score.ge(4) == rows.y_true).all(), "truth")
    require(rows.groupby("pid").outer_fold.nunique().eq(1).all(), "person roles")
    require((rows.decision_score.ge(rows.threshold) == rows.y_pred).all(), "thresholds")
    if check_prompt:
        require(rows.groupby("prompt_id").prompt_fold.nunique().eq(1).all(), "test prompt roles")
    def ba(g):
        return balanced_accuracy_score(g.y_true, g.y_pred, sample_weight=1/g.groupby("pid").pid.transform("size"))
    scores = [ba(g) for _, g in rows.groupby("outer_fold")]
    weights = 1/rows.groupby("pid").pid.transform("size")
    auc = roc_auc_score(rows.condition.eq("cold"), rows.decision_score, sample_weight=weights)
    low = rows[rows.y_true.eq(0)]
    paired = low.groupby(["pid", "condition"]).y_pred.mean().unstack().dropna()
    high = rows[rows.y_true.eq(1)]
    return dict(BA=ba(rows), above_70_folds=sum(v > .70 for v in scores), min_fold=min(scores),
                max_fold=max(scores), condition_auc=auc, low_paired_n=len(paired),
                low_warm_fpr=paired.warm.mean(), low_cold_fpr=paired.cold.mean(),
                high_cold_n=int(high.condition.eq("cold").sum()))


def main():
    ref = ROOT/"run-spectra"
    meta = pd.read_csv(ref/"private/manifest_tame.csv",
                       usecols=["sample_id", "pid", "condition", "prompt_id", "pain_score"],
                       dtype={"pid": str, "sample_id": str, "prompt_id": str})
    checks, table, differences = [], [], []
    stages = {"spectra": ref, "adv": ROOT/"run-adv", "bands": ROOT/"run-bands",
              "repeat": ROOT/"stress/speaker", "crossed": ROOT/"stress/crossed"}
    seen = {}
    stages["noise"] = ROOT/"noise-verified"
    for stage, root in stages.items():
        stress = stage in ("repeat", "crossed")
        folder = root.parent if stress else root
        receipt = json.loads((folder/"receipt.json").read_text(encoding="utf8"))
        require(receipt["exit_code"] == 0 and receipt["step"] == "complete", "receipt")
        for name, h in receipt["artifacts"].items():
            require(sha(folder/name) == h, "artifact digest")
        result = receipt[root.name] if stress else receipt
        for cohort, path, n, p in [("full", root, 3542, 46), ("cold", root/"cold", 772, 20)]:
            pred = pd.read_csv(path/"predictions.csv", dtype={"sample_id": str, "pid": str})
            scores = {r["model"]: r for r in result[cohort]["metrics"]}
            within = {r["model"]: r["mean_within_auc"] for r in result[cohort]["within"]}
            require(len(pred) == n*len(scores) and pred.pid.nunique() == p
                    and pred.sample_id.nunique() == n and not pred.duplicated(["model", "sample_id"]).any(),
                    "sample support")
            if cohort == "full":
                full = pred
            else:
                filtered = full[full.sample_id.isin(pred.sample_id)].reset_index(drop=True)
                pd.testing.assert_frame_equal(filtered, pred)
            for k, g in pred.groupby("model"):
                score = scores[k]
                ba = balanced_accuracy_score(g.y_true, g.y_pred,
                                             sample_weight=1/g.groupby("pid").pid.transform("size"))
                require(abs(score["BA"]-ba) < 1e-10, "independent score")
                if cohort == "full":
                    cur = g.set_index("sample_id").sort_index()[["decision_score", "threshold", "y_pred"]]
                    if stage not in ("crossed", "noise"):
                        if k in seen:
                            pd.testing.assert_frame_equal(cur, seen[k], atol=1e-9, rtol=1e-9)
                        else:
                            seen[k] = cur
                    if k in FULL and stage != "noise":
                        checks.append(dict(stage=stage, model=k, **audit(g, meta, stage == "crossed")))
                comp = subject_components(g, (0, 1))
                counts = np.random.default_rng(42).multinomial(p, np.full(p, 1/p), size=2000)
                lo, hi = np.quantile(score_components(counts@comp/p, (0, 1)), [.025, .975])
                table.append(dict(stage=stage, cohort=cohort, model=k, BA_pct=100*ba,
                                  lower_pct=100*lo, upper_pct=100*hi,
                                  FPR_pct=100*score["FPR"], FNR_pct=100*score["FNR"], within_auc=within[k]))
            pairs = pd.read_csv(path/"model_differences.csv")
            require(len(pairs) == len(scores)*(len(scores)-1)//2 and pairs.bootstrap_valid.eq(2000).all(), "pairs")
            for r in pairs.itertuples():
                a, b = r.model, r.reference_model
                require(abs(scores[a]["BA"]-scores[b]["BA"]-r.difference) < 1e-10, "paired difference")
                differences.append(dict(stage=stage, cohort=cohort, model=a, reference=b,
                                        delta_pp=r.difference*100, low_pp=r.ci_low*100, high_pp=r.ci_high*100))
            print(stage, cohort, len(scores), "verified")
    for name, records in [("metrics", table), ("contrasts", differences), ("diagnostics", checks)]:
        out = pd.DataFrame(records)
        if name == "metrics":
            out = out.sort_values(["stage", "cohort", "BA_pct"], ascending=[True, False, False])
        out.to_csv(Path("docs")/f"fusion_v5_{name}.csv", float_format="%.6f", index=False)


if __name__ == "__main__":
    main()
