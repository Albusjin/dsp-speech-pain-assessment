"""Fit the CPU models and select parameters on inner held-out participants."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, LinearSVR

from src.models.cohort import require
from src.models.evaluation import score
from src.models.folds import membership
from src.models.panels import PANELS

M0 = {"m0_constant": None, "m0_duration": "duration"}


@dataclass
class Fitted:
    estimator: object
    columns: tuple[str, ...]
    labels: tuple[int, ...]
    threshold: float | None
    parameters: dict

    def predict(self, rows):
        x = matrix(rows, self.columns)
        decision = decision_scores(self.estimator, x, self.labels)
        predicted = (decision >= self.threshold).astype(int) if self.threshold is not None else self.estimator.predict(x)
        return predicted, decision


def model_panels(core, combination):
    return M0 | {f"m1_{panel}": panel for panel in (core, "mfcc_26", combination)} | {
        "m2_rf": combination, "m2_xgb": combination,
    }


def matrix(rows, columns):
    require(rows, columns, "acoustic feature panel")
    if not columns:
        return np.zeros((len(rows), 1))
    x = rows.loc[:, list(columns)].apply(pd.to_numeric, errors="raise").astype(float)
    if np.isinf(x.to_numpy()).any():
        raise ValueError("model features contain infinities; encode unavailable measurements as NaN")
    return x


def imputer():
    return SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)


def candidates(model):
    if model.startswith("m1_"):
        return [{"C": c} for c in (0.1, 1.0, 10.0)]
    if model == "m2_rf":
        return [{"max_depth": d} for d in (3, 6)]
    if model == "m2_xgb":
        return [{"max_depth": d} for d in (2, 3)]
    return [{}]


def build(model, labels, seed, parameters, early_stopping=False):
    if model == "m0_constant":
        return DummyClassifier(strategy="most_frequent") if labels else DummyRegressor(strategy="median")
    if model == "m0_duration":
        estimator = LogisticRegression(random_state=seed) if labels else Ridge()
        return make_pipeline(StandardScaler(), estimator)
    if model.startswith("m1_"):
        estimator = (LinearSVC(random_state=seed, max_iter=10000, dual=False, **parameters)
                     if labels else LinearSVR(random_state=seed, epsilon=0.5, max_iter=10000,
                                              loss="squared_epsilon_insensitive", dual=False, **parameters))
        return make_pipeline(imputer(), StandardScaler(), estimator)
    if model == "m2_rf":
        estimator = RandomForestClassifier if labels else RandomForestRegressor
        return make_pipeline(imputer(), estimator(n_estimators=300, min_samples_leaf=10,
                                                  random_state=seed, n_jobs=1, **parameters))
    if model == "m2_xgb":
        from xgboost import XGBClassifier, XGBRegressor
        estimator = XGBClassifier if labels else XGBRegressor
        return estimator(learning_rate=0.05, n_jobs=1, random_state=seed, tree_method="hist",
                         early_stopping_rounds=15 if early_stopping else None,
                         **({"n_estimators": 200} | parameters))
    raise ValueError(f"unknown model {model}")


def decision_scores(estimator, x, labels):
    if not labels:
        return estimator.predict(x)
    if hasattr(estimator, "decision_function"):
        decisions = estimator.decision_function(x)
        return decisions if len(labels) == 2 else decisions.max(axis=1)
    probabilities = estimator.predict_proba(x)
    return probabilities[:, 1] if len(labels) == 2 else probabilities.max(axis=1)


def binary_threshold(rows, decision, default):
    weights = 1 / rows.groupby("pid").pid.transform("size")
    fpr, tpr, thresholds = roc_curve(rows.target, decision, sample_weight=weights,
                                     drop_intermediate=False)
    thresholds = np.where(np.isfinite(thresholds), thresholds, np.nextafter(decision.max(), np.inf))
    objective = tpr - fpr
    best = np.flatnonzero(np.isclose(objective, objective.max(), rtol=0, atol=1e-12))
    return float(thresholds[best[np.argmin(abs(thresholds[best] - default))]])


def fit_nested(train_rows, inner_roles, model, columns, labels, seed, train_filter=None):
    """Tune and refit inside an outer training set. Filter affects fitting rows only."""
    columns = tuple(columns)
    x = matrix(train_rows, columns)
    y = train_rows.target.astype(int if labels else float).to_numpy()
    inner_roles = np.asarray(inner_roles)
    eligible = (np.ones(len(y), dtype=bool) if train_filter is None
                else np.asarray(train_filter, dtype=bool))
    if labels and set(y[eligible]) != set(labels):
        raise ValueError(f"{model}: outer training filter removed an entire class")
    binary = len(labels) == 2 and model != "m0_constant"
    tune = binary or model.startswith(("m1_", "m2_"))
    threshold = None
    parameters = {}
    inner_metric = None
    if tune:
        if set(inner_roles) != {0, 1, 2}:
            raise ValueError("expected three inner validation folds")
        best = -np.inf
        for candidate in candidates(model):
            decisions, predictions = np.empty(len(y)), np.empty(len(y))
            rounds = []
            for inner in (0, 1, 2):
                valida = inner_roles == inner
                fit = ~valida & eligible
                if not fit.any() or (labels and set(y[fit]) != set(labels)):
                    raise ValueError(f"{model}: insufficient training support in inner fold {inner}")
                early_stop = model == "m2_xgb"
                estimator = build(model, labels, seed, candidate, early_stop)
                if early_stop:
                    estimator.fit(x[fit], y[fit], eval_set=[(x[valida], y[valida])], verbose=False)
                    rounds.append(estimator.best_iteration + 1)
                else:
                    estimator.fit(x[fit], y[fit])
                predictions[valida] = estimator.predict(x[valida])
                decisions[valida] = decision_scores(estimator, x[valida], labels)
            default = 0.0 if model.startswith("m1_") else 0.5
            cut = binary_threshold(train_rows, decisions, default) if binary else None
            if cut is not None:
                predictions = (decisions >= cut).astype(int)
            value = score(train_rows[["pid"]].assign(y_true=y, y_pred=predictions), labels)
            objective = value if labels else -value
            if objective > best + 1e-12:
                best, threshold, inner_metric = objective, cut, value
                parameters = dict(candidate)
                if rounds:
                    parameters["n_estimators"] = int(np.median(rounds))
    estimator = build(model, labels, seed, parameters)
    estimator.fit(x[eligible], y[eligible])
    return Fitted(estimator, columns, labels, threshold,
                  parameters | {"inner_metric": inner_metric, "threshold": threshold,
                                "n_train_pids": int(train_rows.loc[eligible, "pid"].nunique()),
                                "n_train_rows": int(eligible.sum())})


def fit_oof(rows, fold_table, labels, task, seed, models=M0, *,
            output=None, train_filters=None, feature_panels=PANELS, explain=None):
    predictions = []
    for name, panel in models.items():
        columns = list(feature_panels[panel]) if panel else []
        for fold in sorted(fold_table.outer_fold.unique()):
            role = rows.pid.map(membership(fold_table, fold)).to_numpy()
            train, test = role >= 0, role == -1
            filter_fn = (train_filters or {}).get(name)
            train_rows, test_rows = rows.loc[train], rows.loc[test]
            fitted = fit_nested(train_rows, role[train], name, columns, labels, seed,
                                filter_fn(train_rows) if filter_fn else None)
            if output is not None:
                output.append({"task": task, "model": name, "outer_fold": int(fold),
                               "variant_id": str(test_rows.variant_id.iloc[0]), **fitted.parameters})
            result = test_rows[["sample_id", "pid", "variant_id"]].copy()
            result["outer_fold"] = fold
            result["task"] = task
            result["model"] = name
            result["y_true"] = test_rows.target
            result["y_pred"], result["decision_score"] = fitted.predict(test_rows)
            result["model_version"] = "cpu-v2"
            predictions.append(result)
            if explain and name.startswith("m2_"):
                explain(fitted, train_rows, test_rows, fold, task, name)
    return pd.concat(predictions, ignore_index=True)
