"""Independent metrics and paired subject bootstrap from persisted predictions."""

import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import auc, cohen_kappa_score, precision_recall_curve, roc_auc_score

from src.models.cohort import TASKS, nonempty, require, unique

PREDICTION_KEY = ["sample_id", "pid", "outer_fold"]
SERIES = ["model", "variant_id"]
REQUIRED = [*PREDICTION_KEY, *SERIES, "task", "y_true", "y_pred", "decision_score"]
READ_IDS = dict.fromkeys(["sample_id", "pid", "task", *SERIES], "string")


def subject_components(rows, labels):
    if not labels:
        data = rows.assign(error=(rows.y_true - rows.y_pred).abs())
        return data.groupby("pid", sort=True).error.mean().to_numpy()[:, None]
    confusion = pd.crosstab(index=rows.pid, columns=[rows.y_true, rows.y_pred])
    grid = pd.MultiIndex.from_product([labels, labels])
    counts = confusion.reindex(columns=grid, fill_value=0).to_numpy(dtype=float)
    return counts / counts.sum(axis=1, keepdims=True)


def score_components(components, labels):
    if not labels:
        return components[..., 0]
    matrix = components.reshape(*components.shape[:-1], len(labels), len(labels))
    hits = np.diagonal(matrix, axis1=-2, axis2=-1)
    true = matrix.sum(axis=-1)
    denom = true if len(labels) == 2 else (true + matrix.sum(axis=-2)) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        score = (hits / denom).mean(axis=-1)
    return np.where((true > 0).all(axis=-1), score, np.nan)


def metric_name(labels):
    return {0: "mae", 2: "balanced_accuracy", 3: "macro_f1", 4: "macro_f1"}[len(labels)]


def score(rows, labels):
    return float(score_components(subject_components(rows, labels).mean(axis=0), labels))


def check_predictions(predictions):
    require(predictions, REQUIRED, "predictions")
    nonempty(predictions, REQUIRED, "predictions")
    unique(predictions, ["sample_id", "task", *SERIES], "predictions")
    if not set(predictions.task) <= set(TASKS):
        raise ValueError("predictions: unknown task")
    binary = predictions.task.isin([task for task, labels in TASKS.items() if len(labels) == 2])
    for column in ("y_true", "y_pred"):
        values = predictions[column].astype("string")
        legacy = values.str.lower().map({"true": "1", "false": "0"})
        predictions[column] = pd.to_numeric(
            values.mask(binary & legacy.notna(), legacy), errors="raise").astype(float)
    predictions["decision_score"] = pd.to_numeric(predictions.decision_score, errors="raise")
    if not np.isfinite(predictions[["y_true", "y_pred", "decision_score"]]).all().all():
        raise ValueError("predictions: nonfinite truth, prediction or score")
    for (task, _, _), rows in predictions.groupby(["task", *SERIES]):
        if rows.groupby("pid").outer_fold.nunique().gt(1).any():
            raise ValueError("predictions: PID assigned to multiple test folds")
        labels = TASKS[task]
        if labels and not rows[["y_true", "y_pred"]].isin(labels).all().all():
            raise ValueError(f"predictions: invalid label for {task}")


def evaluate(predictions, seed=42, replicates=2000):
    predictions = predictions.copy()
    check_predictions(predictions)
    if predictions.empty or replicates < 1:
        raise ValueError("evaluation requires predictions and positive bootstrap replicates")
    metrics, differences = [], []
    for task, task_rows in predictions.groupby("task"):
        labels = TASKS[task]
        metric = metric_name(labels)
        groups = {}
        for (model, variant), rows in task_rows.groupby(SERIES):
            groups[(model, variant)] = rows.set_index(PREDICTION_KEY).sort_index()
            metrics.append({"task": task, "model": model, "variant_id": variant, "metric": metric,
                            "n_pids": rows.pid.nunique(), "n_rows": len(rows),
                            "value": score(rows, labels),
                            **{f"class_{label}_pids": rows.loc[rows.y_true.eq(label), "pid"].nunique()
                               for label in labels}})
        for left, right in itertools.combinations(groups, 2):
            a, b = groups[left], groups[right]
            if not a.index.equals(b.index) or not np.array_equal(a.y_true, b.y_true):
                raise ValueError(f"predictions: unpaired sample/fold or truth for {left} and {right}")
            a_parts = subject_components(a.reset_index(), labels)
            b_parts = subject_components(b.reset_index(), labels)
            n = len(a_parts)
            counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=replicates)
            boot = score_components(counts @ b_parts / n, labels) - score_components(
                counts @ a_parts / n, labels)
            valid = boot[np.isfinite(boot)]
            low, high = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
            difference = score_components(b_parts.mean(axis=0), labels) - score_components(
                a_parts.mean(axis=0), labels)
            differences.append({"task": task, "metric": metric,
                                "reference_model": left[0], "reference_variant": left[1],
                                "model": right[0], "variant_id": right[1], "n_pids": n,
                                "difference": difference, "ci_low": low, "ci_high": high,
                                "bootstrap_valid": len(valid), "bootstrap_requested": replicates})
    columns = ["task", "metric", "reference_model", "reference_variant", "model", "variant_id",
               "n_pids", "difference", "ci_low", "ci_high", "bootstrap_valid", "bootstrap_requested"]
    return pd.DataFrame(metrics), pd.DataFrame(differences, columns=columns)


def diagnostics(predictions, output):
    summary, errors = [], []
    for (task, model, variant), rows in predictions.groupby(["task", *SERIES]):
        ids = {"task": task, "model": model, "variant_id": variant}
        labels = TASKS[task]
        weights = 1 / rows.groupby("pid").pid.transform("size")
        # Give each participant equal total test weight, also for auxiliary metrics.
        record = {**ids, "unweighted_primary": score(
            rows.assign(pid=np.arange(len(rows))), labels)}
        if not labels:
            error = rows.y_pred - rows.y_true
            record["rmse"] = np.sqrt(np.average(error**2, weights=weights))
            correlations = [group.y_pred.corr(group.y_true, method="spearman")
                            for _, group in rows.groupby("pid")
                            if group.y_true.nunique() > 1 and group.y_pred.nunique() > 1]
            record["within_pid_spearman_median"] = np.median(correlations) if correlations else np.nan
            record["within_pid_spearman_pids"] = len(correlations)
            for truth, subset in rows.assign(error=error).groupby("y_true"):
                band = subset.groupby("pid").error
                errors.append({**ids, "true_level": truth, "pids": subset.pid.nunique(),
                               "rows": len(subset), "mean_error": band.mean().mean(),
                               "mean_absolute_error": subset.assign(abs_error=subset.error.abs())
                               .groupby("pid").abs_error.mean().mean()})
        else:
            confusion = subject_components(rows, labels).mean(axis=0).reshape(len(labels), len(labels))
            for label in labels:
                total = confusion[label].sum()
                subset = rows.loc[rows.y_true.eq(label)]
                errors.append({**ids, "true_level": label, "pids": subset.pid.nunique(),
                               "rows": len(subset),
                               "recall": confusion[label, label] / total if total else np.nan})
            class_support = rows.y_true.nunique() == len(labels)
            if len(labels) == 2:
                record["positive_fraction"] = np.average(rows.y_true, weights=weights)
                record["auroc"] = np.nan
                record["pr_auc"] = np.nan
                if class_support:
                    record["auroc"] = roc_auc_score(rows.y_true, rows.decision_score, sample_weight=weights)
                    precision, recall, _ = precision_recall_curve(rows.y_true, rows.decision_score,
                                                                  sample_weight=weights)
                    record["pr_auc"] = auc(recall, precision)
            else:
                record["quadratic_weighted_kappa"] = cohen_kappa_score(
                    rows.y_true, rows.y_pred, labels=labels, weights="quadratic",
                    sample_weight=weights) if class_support else np.nan
        summary.append(record)
    pd.DataFrame(summary).to_csv(output / "secondary_metrics.csv", index=False, na_rep="NA")
    pd.DataFrame(errors).to_csv(output / "errors_by_true_level.csv", index=False, na_rep="NA")


def recompute(path, output, seed=42):
    predictions = pd.read_csv(path, dtype=READ_IDS)
    metrics, comparisons = evaluate(predictions, seed=seed)
    metrics.to_csv(output / "metrics.csv", index=False, na_rep="NA")
    comparisons.to_csv(output / "model_differences.csv", index=False, na_rep="NA")
    diagnostics(predictions, output)
    return metrics
