"""Fold-specific TreeSHAP with training-subject backgrounds and PID summaries."""

import numpy as np
import pandas as pd

from src.models.estimators import matrix
from src.models.panels import MFCC


def physical_family(column):
    base = column.removeprefix("missingindicator_")
    if base in MFCC:
        return "MFCC"
    if base.startswith(("f0_", "jitter_", "shimmer_", "hnr_")):
        return "Source and pitch"
    if base.startswith(("f1_", "f2_", "f3_", "alpha_")):
        return "Formants and spectral tilt"
    return "Timing and voicing"


class TreeAttribution:
    def __init__(self, seed):
        self.seed = seed
        self.values = []
        self.audit = []

    def __call__(self, fitted, train, test, fold, task, model):
        import shap

        background = train.sample(frac=1, random_state=self.seed).groupby("pid", sort=True).head(2)
        if set(background.pid) & set(test.pid):
            raise ValueError("TreeSHAP background overlaps held-out PIDs")
        x_bg = matrix(background, fitted.columns)
        x_eval = matrix(test, fitted.columns)
        estimator = fitted.estimator
        names = list(fitted.columns)
        if model == "m2_rf":
            preprocess = estimator[:-1]
            names = list(preprocess.get_feature_names_out())
            x_bg, x_eval = preprocess.transform(x_bg), preprocess.transform(x_eval)
            estimator = estimator[-1]
        explainer = shap.TreeExplainer(estimator, data=x_bg, feature_perturbation="interventional")
        values = np.asarray(explainer(x_eval, check_additivity=True).values)
        if values.ndim == 3:
            values = np.mean(np.abs(values), axis=2)
        if values.shape != (len(test), len(names)) or not np.isfinite(values).all():
            raise ValueError("invalid or nonfinite TreeSHAP values")
        summary = pd.DataFrame(np.abs(values), columns=names)
        summary["pid"] = test.pid.to_numpy()
        per_pid = summary.groupby("pid", as_index=False).mean().melt(
            id_vars="pid", var_name="feature", value_name="mean_abs_shap")
        self.values.append(per_pid.assign(outer_fold=fold, task=task, model=model))
        self.audit.append({"task": task, "model": model, "outer_fold": fold,
                           "background_pids": background.pid.nunique(), "background_rows": len(background),
                           "test_pids": test.pid.nunique(), "pid_overlap": 0})

    def write(self, output):
        values = pd.concat(self.values, ignore_index=True)
        keys = ["task", "model"]
        feature = values.groupby([*keys, "feature"], as_index=False).agg(
            mean_abs_shap=("mean_abs_shap", "mean"), pids=("pid", "nunique"))
        values["feature_family"] = values.feature.map(physical_family)
        family = values.groupby([*keys, "feature_family", "pid"], as_index=False).mean_abs_shap.sum()
        family = family.groupby([*keys, "feature_family"], as_index=False).agg(
            mean_abs_shap=("mean_abs_shap", "mean"), pids=("pid", "nunique"))
        values.to_csv(output / "tree_shap_by_pid.csv", index=False)
        feature.to_csv(output / "tree_shap_features.csv", index=False)
        family.to_csv(output / "tree_shap_families.csv", index=False)
        pd.DataFrame(self.audit).to_csv(output / "tree_shap_audit.csv", index=False)
