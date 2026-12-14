"""Freeze the English linear model, then evaluate a specified Chinese prompt."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.analysis.within_subject import aggregate, interval, paired_condition
from src.models.cohort import TASKS, build_cohort, calibration_anchors, read_inputs, require, resolve_input
from src.models.estimators import fit_nested
from src.models.evaluation import recompute
from src.models.folds import choose
from src.models.panels import PANELS
from src.models.run import RUN_VERSION, file_digest, write_json

VOWEL = ("f0_st_median", "hnr_db", "jitter_local", "shimmer_local", "f1_median", "f2_median", "f3_median")
COMMON = ("f0_st_median", "hnr_db", "speech_ratio", "alpha_ratio_db")


def provenance(rows):
    return (str(rows.extractor_version.iloc[0]), str(rows.config_hash.iloc[0]))


def freeze(args, manifest, features):
    rows, _ = build_cohort(manifest, features, args.variant, args.task, "tame_pain")
    dev = resolve_input(args.dev_pids).read_text(encoding="utf-8-sig").split()
    english_pids = set(manifest.loc[manifest.dataset.eq("tame_pain"), "pid"])
    if len(dev) != 5 or len(set(dev)) != 5 or not set(dev) <= english_pids:
        raise ValueError("freeze: expected exactly five TAME development PIDs")
    train = rows.loc[~rows.pid.isin(dev)].copy()
    labels = TASKS[args.task]
    inner = choose(train, labels, 3, args.seed, strict=True)
    if inner is None:
        inner = choose(train, labels, 3, args.seed, strict=False)
    if inner is None:
        raise ValueError("freeze: insufficient English training class support")
    roles = train.pid.map({pid: i for i, pids in enumerate(inner) for pid in pids})
    model = f"m1_{args.panel}"
    fitted = fit_nested(train, roles, model, PANELS[args.panel], labels, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    joblib.dump(fitted, args.output / "model.joblib")
    train[["pid"]].assign(inner_fold=roles).drop_duplicates().sort_values("pid").to_csv(
        args.output / "training_folds.csv", index=False)
    write_json(args.output / "run.json", {"task": args.task, "variant": args.variant, "panel": args.panel,
               "model": model, "run_version": RUN_VERSION, "seed": args.seed,
               "input_version": args.input_version, "feature_provenance": list(provenance(train)),
               "feature_units": PANELS[args.panel], "parameters": fitted.parameters,
               "model_sha256": file_digest(args.output / "model.joblib")})


def low_alarm(predictions, seed):
    low = predictions.loc[predictions.y_true.eq(0)].copy()
    high = predictions.loc[predictions.y_true.eq(1)]
    rates = low.groupby("pid").y_pred.mean().to_numpy()
    positive = high.groupby("pid").y_pred.mean()
    if len(rates):
        samples = np.random.default_rng(seed).choice(rates, (2000, len(rates)), replace=True)
        lower, upper = interval(samples.mean(axis=1))
        fpr = float(rates.mean())
    else:
        fpr = lower = upper = np.nan
    return {"low_pids": len(rates), "low_sentences": len(low), "high_pids": len(positive),
            "high_sentences": len(high), "fpr": fpr, "fpr_ci_low": lower, "fpr_ci_high": upper,
            "specificity": 1 - fpr, "specificity_ci_low": 1 - upper, "specificity_ci_high": 1 - lower,
            "sensitivity": positive.mean(), "bootstrap_requested": 2000}


def vowel_repeat(rows, seed):
    require(rows, ["calibration_role", "trial_order", *VOWEL], "Chinese vowels")
    baseline = rows.loc[rows.condition.isin(["baseline", "calibration"]) & calibration_anchors(rows) &
                        rows.pain_score_raw.eq(0)].copy()
    baseline["trial_order"] = pd.to_numeric(baseline.trial_order, errors="raise")
    if not np.isfinite(baseline.trial_order).all():
        raise ValueError("Chinese vowel baseline requires finite trial_order")
    batches = baseline.groupby(["pid", "rating_source_id", "trial_order"], as_index=False)[list(VOWEL)].median()
    batches = batches.sort_values(["trial_order", "rating_source_id"]).drop_duplicates(["pid", "trial_order"])
    two = batches.groupby("pid").head(2).copy()
    two["repetition"] = two.groupby("pid").cumcount()
    records = []
    for feature in VOWEL:
        values = two.pivot(index="pid", columns="repetition", values=feature).reindex(columns=[0, 1])
        diffs = (values[1] - values[0]).dropna().to_numpy()
        if len(diffs):
            draws = np.random.default_rng(seed).choice(abs(diffs), (2000, len(diffs)), replace=True)
            low, high = interval(np.median(draws, axis=1))
        else:
            low, high = np.nan, np.nan
        records.append({"feature": feature, "n_pids": len(diffs),
                        "median_absolute_difference": np.median(abs(diffs)) if len(diffs) else np.nan,
                        "median_signed_difference": np.median(diffs) if len(diffs) else np.nan,
                        "ci_low": low, "ci_high": high})
    return pd.DataFrame(records)


def external(args, manifest, features):
    import json

    meta = json.loads((args.frozen / "run.json").read_text(encoding="utf-8"))
    if meta["run_version"] != RUN_VERSION or file_digest(args.frozen / "model.joblib") != meta["model_sha256"]:
        raise ValueError("frozen model/version digest mismatch")
    rows, _ = build_cohort(manifest, features, meta["variant"], meta["task"], "self_collected")
    require(rows, ["prompt_id", "calibration_role"], "Chinese fixed sentences")
    rows = rows.loc[rows.prompt_id.eq(args.prompt) & rows.condition.isin(["cold", "warm"]) &
                    ~calibration_anchors(rows)].copy()
    if rows.empty:
        raise ValueError("no eligible fixed Chinese test sentences for the selected prompt")
    if provenance(rows) != tuple(meta["feature_provenance"]):
        raise ValueError("external: acoustic extractor version/config mismatch")
    train = pd.read_csv(args.frozen / "training_folds.csv", dtype={"pid": "string"})
    if set(train.pid) & set(rows.pid):
        raise ValueError("external: participant overlaps frozen English training")
    # This artifact must come from the local freeze step in a trusted working directory.
    model = joblib.load(args.frozen / "model.joblib")
    y_pred, decision = model.predict(rows)
    predictions = rows[["sample_id", "pid", "variant_id"]].assign(
        outer_fold=-1, task=meta["task"], model=meta["model"], y_true=rows.target, y_pred=y_pred,
        decision_score=decision, dataset="self_collected", input_version=args.input_version,
        frozen_model_sha256=meta["model_sha256"], run_version=RUN_VERSION)
    if meta["task"] == "ge4":
        coverage = low_alarm(predictions, args.seed)
    else:
        coverage = {"n_pids": rows.pid.nunique(), "n_sentences": len(rows)}
        if meta["task"] == "nrs":
            common = predictions.copy()
            common["y_true"] = common.y_true.clip(lower=1)
            common["y_pred"] = common.y_pred.clip(lower=1)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "predictions.csv"
    predictions.to_csv(path, index=False)
    recompute(path, args.output, args.seed)
    pd.DataFrame([coverage]).to_csv(args.output / "coverage.csv", index=False, na_rep="NA")
    if meta["task"] == "nrs":
        directory = args.output / "common_1_to_10"
        directory.mkdir()
        path = directory / "predictions.csv"
        common.to_csv(path, index=False)
        recompute(path, directory, args.seed)
    vowel, _ = build_cohort(manifest, features, meta["variant"], "nrs", "self_collected", "vowel_a")
    vowel_repeat(vowel, args.seed).to_csv(args.output / "vowel_retest.csv", index=False, na_rep="NA")
    english, _ = build_cohort(manifest, features, meta["variant"], "nrs", "tame_pain")
    english = english.loc[english.pid.isin(train.pid)]
    if set(COMMON) <= set(rows) and set(COMMON) <= set(english):
        effects = []
        for dataset, table in (("tame_pain", english), ("self_collected", rows)):
            batches = aggregate(table, COMMON)
            for feature in COMMON:
                effect, _ = paired_condition(batches, feature, args.seed, 2000)
                effects.append({"dataset": dataset, **effect})
        pd.DataFrame(effects).to_csv(args.output / "cross_dataset_effects.csv", index=False, na_rep="NA")
    write_json(args.output / "run.json", {"task": meta["task"], "prompt": args.prompt, "seed": args.seed,
               "input_version": args.input_version, "frozen_run": meta,
               "n_pids": rows.pid.nunique(), "n_sentences": len(rows)})


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("freeze", "score"):
        sub = commands.add_parser(command)
        for name in ("manifest", "features", "input-version"):
            sub.add_argument(f"--{name}", required=True)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--seed", type=int, default=42)
        if command == "freeze":
            sub.add_argument("--dev-pids", required=True)
            sub.add_argument("--variant", default="16k_full")
            sub.add_argument("--panel", choices=["core_12", "core_13", "comb_38", "comb_39"], default="comb_39")
            sub.add_argument("--task", choices=["nrs", "ge4", "three"], default="ge4")
        else:
            sub.add_argument("--frozen", type=Path, required=True)
            sub.add_argument("--prompt", required=True)
    args = parser.parse_args()
    data = read_inputs(resolve_input(args.manifest), resolve_input(args.features))
    (freeze if args.command == "freeze" else external)(args, *data)


if __name__ == "__main__":
    cli()
