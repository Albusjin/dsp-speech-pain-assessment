"""Pair cold/warm within hand, then estimate condition and rating effects."""

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.stats import binomtest, t
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.stats.multitest import multipletests

from src.models.cohort import BATCH, build_cohort, read_inputs, require, resolve_input
from src.models.panels import CORE

PRIMARY = ("f0_st_median", "hnr_db", "speech_ratio")


def aggregate(rows, features):
    require(rows, [*BATCH, "score", *features], "short-sentence cohort")
    rows = rows.loc[rows.condition.isin(["cold", "warm"])].copy()
    rows[list(features)] = rows[list(features)].apply(pd.to_numeric, errors="raise")
    if np.isinf(rows[list(features)]).any().any():
        raise ValueError("statistics: infinite acoustic values")
    if rows.groupby(BATCH).score.nunique().gt(1).any():
        raise ValueError("statistics: multiple scores in one rating batch")
    return rows.groupby(BATCH, as_index=False).agg(
        {"score": "first", **dict.fromkeys(features, "median")})


def interval(values):
    valid = np.asarray(values)[np.isfinite(values)]
    return np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)


def paired_condition(batches, feature, seed, replicates):
    levels = batches.groupby(["pid", "hand", "condition"])[feature].median().unstack("condition")
    pairs = levels.reindex(columns=["warm", "cold"]).dropna()
    persons = pairs.groupby("pid").agg(warm=("warm", "mean"), cold=("cold", "mean"),
                                      hands=("cold", "size")).reset_index()
    persons["difference"] = persons.cold - persons.warm
    persons["feature"] = feature
    diffs = persons.difference.to_numpy()
    nonzero = diffs[diffs != 0]
    p = binomtest(int((nonzero > 0).sum()), len(nonzero)).pvalue if len(nonzero) else 1.0
    if len(diffs):
        boot = np.random.default_rng(seed).choice(diffs, (replicates, len(diffs)), replace=True)
        low, high = interval(np.median(boot, axis=1))
    else:
        low, high = np.nan, np.nan
    deviation = np.std(diffs, ddof=1) if len(diffs) > 1 else np.nan
    result = {"feature": feature, "n_pids": len(diffs), "n_zero": len(diffs) - len(nonzero),
              "n_nonzero": len(nonzero), "n_single_hand": int(persons.hands.eq(1).sum()),
              "n_rating_batches": int(batches[feature].notna().sum()),
              "median": np.median(diffs) if len(diffs) else np.nan,
              "mean": np.mean(diffs) if len(diffs) else np.nan,
              "dz": np.mean(diffs) / deviation if deviation > 0 else np.nan,
              "ci_low": low, "ci_high": high, "p": p if len(diffs) else np.nan}
    return result, persons


def add_adjustment(table, primary):
    table["p_adjusted"] = np.nan
    table["family"] = np.where(primary, "Holm", "BH-FDR")
    for mask, method in ((primary, "holm"), (~primary, "fdr_bh")):
        data = table.loc[mask, "p"]
        if len(data):
            adjusted = multipletests(data.fillna(1), method=method)[1]
            table.loc[mask, "p_adjusted"] = np.where(data.notna(), adjusted, np.nan)


def mixed_fit(y, x, groups):
    if np.linalg.matrix_rank(x) < x.shape[1]:
        return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            result = MixedLM(y, x, groups).fit(method="lbfgs", reml=True, disp=False)
        except (ValueError, np.linalg.LinAlgError):
            return np.nan
    variance = result.cov_re[0, 0]
    if not result.converged or not np.isfinite(variance) or variance <= result.scale * 1e-8:
        return np.nan
    return float(result.fe_params[-1])


def full_rank_columns(design):
    columns = []
    for column in range(design.shape[1]):
        subset = columns + [column]
        if np.linalg.matrix_rank(design[:, subset]) == len(subset):
            columns.append(column)
    return columns


def fixed_effects(data, y, within, nuisance, group_codes, counts):
    model = pd.DataFrame(np.column_stack([nuisance, within, y]), index=data.index)
    demeaned = (model - model.groupby(data.pid).transform("mean")).to_numpy()
    x, y = demeaned[:, :-1], demeaned[:, -1]
    columns = full_rank_columns(x)
    if not columns or columns[-1] != x.shape[1] - 1:
        return np.nan, np.nan, np.array([])
    x = x[:, columns]
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ (x.T @ y)
    error = y - x @ beta
    n_groups = counts.shape[1]
    xx = np.zeros((n_groups, len(beta), len(beta)))
    xy = np.zeros((n_groups, len(beta)))
    cluster_score = np.zeros_like(xy)
    np.add.at(xx, group_codes, x[:, :, None] * x[:, None, :])
    np.add.at(xy, group_codes, x * y[:, None])
    np.add.at(cluster_score, group_codes, x * error[:, None])
    clustered_cov = (n_groups / (n_groups - 1)) * bread @ (cluster_score.T @ cluster_score) @ bread
    total_xx = np.einsum("bi,ijk->bjk", counts, xx)
    total_xy = counts @ xy
    valid = np.linalg.matrix_rank(total_xx) == len(beta)
    sampler = np.linalg.solve(total_xx[valid], total_xy[valid, :, None])[:, -1, 0]
    return float(beta[-1]), np.sqrt(max(0, clustered_cov[-1, -1])), sampler


def rating_slope(batches, feature, seed, replicates):
    data = batches.dropna(subset=[feature, "score"]).copy()
    within_cond = data.groupby(["pid", "condition"]).score.transform("nunique").gt(1)
    supported = data.loc[within_cond]
    spans = supported.groupby(["pid", "condition"]).score.agg(lambda x: x.max() - x.min())
    n_supported = supported.pid.nunique()
    record = {"feature": feature, "n_pids": data.pid.nunique(), "n_rating_batches": len(data),
              "same_condition_pids": n_supported, "same_condition_batches": len(supported),
              "same_condition_span_median": spans.median() if len(spans) else np.nan,
              "same_condition_span_max": spans.max() if len(spans) else np.nan,
              "method": "insufficient_support", "slope": np.nan, "se": np.nan,
              "cluster_se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan,
              "bootstrap_valid": 0, "bootstrap_requested": replicates}
    if n_supported < 2:
        return record
    means = data.groupby("pid").score.transform("mean").to_numpy()
    within = data.score.to_numpy() - means
    cold = data.condition.eq("cold").astype(float)
    hands = pd.get_dummies(data.hand, drop_first=True, dtype=float).to_numpy()
    nuisance = np.column_stack([cold, hands])
    design = np.column_stack([np.ones(len(data)), means, nuisance, within])
    columns = full_rank_columns(design)
    if not columns or columns[-1] != design.shape[1] - 1:
        return record
    x, y = design[:, columns], data[feature].to_numpy()
    group_codes, group_ids = pd.factorize(data.pid, sort=True)
    blocks = [np.flatnonzero(group_codes == code) for code in range(len(group_ids))]
    size = len(blocks)
    draws = np.random.default_rng(seed).integers(size, size=(replicates, size))
    estimate = mixed_fit(y, x, group_codes)
    if np.isfinite(estimate):
        method = "random_intercept_REML"
        cluster_se = np.nan
        samples = []
        for draw in draws:
            subset = [blocks[i] for i in draw]
            indexes = np.concatenate(subset)
            groups = np.repeat(np.arange(size), [len(indices) for indices in subset])
            samples.append(mixed_fit(y[indexes], x[indexes], groups))
    else:
        method = "subject_fixed_effects_clustered"
        counts = np.stack([(draws == i).sum(axis=1) for i in range(size)], axis=1)
        estimate, cluster_se, samples = fixed_effects(data, y, within, nuisance, group_codes, counts)
    if not np.isfinite(estimate):
        return record
    low, high = interval(samples)
    valid = np.asarray(samples)[np.isfinite(samples)]
    se = np.std(valid, ddof=1) if len(valid) > 1 else np.nan
    p = 2 * t.sf(abs(estimate / se), n_supported - 1) if se > 0 else np.nan
    record.update(method=method, slope=estimate, se=se, cluster_se=cluster_se,
                  ci_low=low, ci_high=high, p=p, bootstrap_valid=len(valid))
    return record


def analyze(rows, features, seed, replicates):
    if replicates < 2 or not set(PRIMARY).issubset(features):
        raise ValueError("statistics requires the three primary features and at least two resamples")
    batches = aggregate(rows, features)
    paired, persons, slopes = [], [], []
    for feature in features:
        record, differences = paired_condition(batches, feature, seed, replicates)
        paired.append(record)
        persons.append(differences)
        if feature in PRIMARY:
            slopes.append(rating_slope(batches, feature, seed, replicates))
    condition = pd.DataFrame(paired)
    slope = pd.DataFrame(slopes)
    add_adjustment(condition, condition.feature.isin(PRIMARY))
    add_adjustment(slope, slope.feature.isin(PRIMARY))
    return batches, pd.concat(persons, ignore_index=True), condition, slope


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "features"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset", default="tame_pain")
    parser.add_argument("--variant", default="16k_full")
    parser.add_argument("--dev-pids")
    parser.add_argument("--exploratory", nargs="*", choices=sorted(set(CORE) - set(PRIMARY)))
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--replicates", default=2000, type=int)
    args = parser.parse_args()
    rows, funnel = build_cohort(*read_inputs(resolve_input(args.manifest), resolve_input(args.features)),
                                args.variant, "nrs", args.dataset)
    features = tuple(dict.fromkeys([*PRIMARY, *(args.exploratory or [])]))
    args.output.mkdir(parents=True, exist_ok=False)
    funnel.to_csv(args.output / "cohort_funnel.csv", index=False)
    for name, table in zip(["rating_batches", "person_differences", "condition_effects", "rating_slopes"],
                           analyze(rows, features, args.seed, args.replicates), strict=True):
        table.to_csv(args.output / f"{name}.csv", index=False, na_rep="NA")
    if args.dev_pids:
        dev = resolve_input(args.dev_pids).read_text(encoding="utf-8-sig").split()
        if len(dev) != 5 or len(set(dev)) != 5:
            raise ValueError("statistics: expected exactly five distinct development PIDs")
        _, _, effects, slopes = analyze(rows.loc[~rows.pid.isin(dev)].copy(),
                                        features, args.seed, args.replicates)
        effects.to_csv(args.output / "condition_effects_without_dev.csv", index=False, na_rep="NA")
        slopes.to_csv(args.output / "rating_slopes_without_dev.csv", index=False, na_rep="NA")
    missing = rows.groupby("target")[list(features)].agg(lambda x: x.isna().mean())
    missing.to_csv(args.output / "missing_by_score.csv", na_rep="NA")


if __name__ == "__main__":
    cli()
