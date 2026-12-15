"""Paired sampling-rate, individual calibration and breathing comparisons."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.cohort import TASKS, VARIANTS, build_cohort, calibration_anchors, read_inputs, require, resolve_input
from src.models.estimators import fit_oof
from src.models.evaluation import recompute
from src.models.folds import audit_folds, fold_version
from src.models.panels import BREATH, MODEL_PANELS, PANELS
from src.models.run import RUN_VERSION, write_json


def restrict_fold_table(rows, table, labels):
    if not set(rows.pid) <= set(table.pid):
        raise ValueError("comparison contains eligible PIDs outside the frozen fold table")
    kept = table.loc[table.pid.isin(rows.pid)].copy()
    if set(kept.outer_fold) != set(table.outer_fold):
        raise ValueError("comparison drops an entire frozen outer fold")
    return kept, audit_folds(rows, kept, labels)


def align(variants):
    common = set.intersection(*(set(rows.sample_id) for rows in variants.values()))
    if not common:
        raise ValueError("sampling-rate variants have no common eligible samples")
    aligned = {name: rows.loc[rows.sample_id.isin(common)].sort_values("sample_id")
               for name, rows in variants.items()}
    columns = ["sample_id", "pid", "pcm_hash", "recording_id", "target"]
    reference = next(iter(aligned.values()))[columns].reset_index(drop=True)
    for name, rows in aligned.items():
        if not reference.equals(rows[columns].reset_index(drop=True)):
            raise ValueError(f"inconsistent sample, PID, waveform or label in {name}")
    return aligned


def calibrate(rows, columns, reference="zero"):
    require(rows, ["calibration_role", "trial_order", *columns], "A2")
    if reference == "low" and not rows.dataset.eq("tame_pain").all():
        raise ValueError("A2: Chinese calibration requires independent zero-score baseline samples")
    score_ok = rows.pain_score_raw.eq(0) if reference == "zero" else rows.score.between(1, 3)
    eligible_conditions = ["warm"] if rows.dataset.eq("tame_pain").all() else ["baseline", "calibration"]
    condition_ok = rows.condition.isin(eligible_conditions)
    flagged = calibration_anchors(rows)
    # The relaxed warm-reference protocol chooses its own low-score batches.
    eligible = flagged if reference == "zero" else rows.rating_source.isin(["direct_block", "synthetic_direct"])
    anchors = rows.loc[score_ok & condition_ok & eligible & ~rows.rating_copied].copy()
    anchors["trial_order"] = pd.to_numeric(anchors.trial_order, errors="raise")
    if (~np.isfinite(anchors.trial_order)).any():
        raise ValueError("A2: anchor trial_order must be finite")
    anchors = anchors.sort_values(["trial_order", "sample_id"])
    for key in ("rating_source_id", "rating_block_id", "recording_id", "pcm_hash"):
        anchors = anchors.drop_duplicates(["pid", key])
    anchors = anchors.groupby("pid").head(2)
    qualifying = anchors.groupby("pid").size()
    pids = qualifying.index[qualifying.eq(2)]
    anchors = anchors.loc[anchors.pid.isin(pids)]
    sources = pd.MultiIndex.from_frame(rows[["pid", "rating_source_id"]])
    blocks = pd.MultiIndex.from_frame(rows[["pid", "rating_block_id"]])
    reserved = flagged if reference == "zero" else rows.sample_id.isin(anchors.sample_id)
    target = rows.loc[
        rows.pid.isin(pids) & ~reserved &
        ~sources.isin(pd.MultiIndex.from_frame(anchors[["pid", "rating_source_id"]])) &
        ~blocks.isin(pd.MultiIndex.from_frame(anchors[["pid", "rating_block_id"]])) &
        ~rows.recording_id.isin(anchors.recording_id) & ~rows.pcm_hash.isin(anchors.pcm_hash)
    ].copy()
    if target.empty:
        raise ValueError("A2: no target samples with two eligible independent anchor batches")
    baseline = anchors.groupby("pid")[list(columns)].median()
    relative = target.copy()
    for col in columns:
        delta = pd.to_numeric(target[col], errors="raise") - target.pid.map(baseline[col])
        relative[col] = 100 * delta if col in ("jitter_local", "shimmer_local") else delta
    return target, relative, anchors[["sample_id", "pid", "rating_block_id", "rating_source_id"]]


def fit_comparison(rows, folds, task, panel, seed, choices, label, strategy=None):
    model = f"m1_{label}"
    panels = PANELS | {"breath": PANELS[panel] | BREATH}
    return fit_oof(
        rows, folds, TASKS[task], task, seed, {model: "breath" if strategy == "R2" else panel},
        output=choices, feature_panels=panels,
        train_filters={model: lambda train: ~train.audible_breath} if strategy == "R1" else None,
    )


def experiment(args):
    labels = TASKS[args.task]
    manifest, features = read_inputs(resolve_input(args.manifest), resolve_input(args.features))
    frozen = pd.read_csv(args.folds_root / args.task / "folds.csv", dtype={"pid": "string"})
    dev = resolve_input(args.dev_pids).read_text(encoding="utf-8-sig").split()
    if len(dev) != 5 or len(set(dev)) != 5 or set(dev) & set(frozen.pid):
        raise ValueError("invalid development PIDs or overlap with frozen evaluation folds")
    def cohort(variant):
        rows, _ = build_cohort(manifest, features, variant, args.task, args.dataset)
        return rows.loc[~rows.pid.isin(dev)].copy()

    choices = []
    if args.kind == "a1":
        variants = align({key: cohort(key) for key in VARIANTS})
        reference = variants["16k_full"]
        folds, audit = restrict_fold_table(reference, frozen, labels)
        predictions = []
        for key, rows in variants.items():
            audit_folds(rows, folds, labels)
            predictions.append(fit_comparison(rows, folds, args.task, args.panel, args.seed,
                                              choices, args.panel))
        prediction = pd.concat(predictions, ignore_index=True)
    else:
        reference = cohort(args.variant)
        if args.kind == "a2":
            reference, delta, anchors = calibrate(reference, PANELS[args.panel], args.calibration)
            folds, audit = restrict_fold_table(reference, frozen, labels)
            prediction = pd.concat([
                fit_comparison(rows, folds, args.task, args.panel, args.seed, choices, label)
                for label, rows in (("absolute", reference), ("calibrated", delta))], ignore_index=True)
        else:
            folds, audit = restrict_fold_table(reference, frozen, labels)
            prediction = pd.concat([
                fit_comparison(reference, folds, args.task, args.panel, args.seed, choices, strategy, strategy)
                for strategy in ("R0", "R1", "R2")], ignore_index=True)

    args.output.mkdir(parents=True, exist_ok=False)
    folds.to_csv(args.output / "folds.csv", index=False)
    audit.to_csv(args.output / "fold_audit.csv", index=False)
    write_json(args.output / "selected_parameters.json", choices)
    write_json(args.output / "run.json", {"experiment": args.kind, "panel": args.panel,
               "n_samples": len(reference), "n_pids": reference.pid.nunique(),
               "input_version": args.input_version, "seed": args.seed, "task": args.task,
               "parent_fold_version": fold_version(frozen), "fold_version": fold_version(folds),
               "calibration": args.calibration if args.kind == "a2" else None})
    prediction = prediction.assign(fold_version=fold_version(folds), run_version=RUN_VERSION,
                                   input_version=args.input_version)
    path = args.output / "predictions.csv"
    prediction.to_csv(path, index=False)
    recompute(path, args.output, args.seed)
    if args.kind == "a2":
        anchors.to_csv(args.output / "calibration_anchors.csv", index=False)
    if args.kind == "a3":
        for label, flag in (("with_breath", True), ("without_breath", False)):
            ids = reference.loc[reference.audible_breath.eq(flag), "sample_id"]
            if len(ids):
                directory = args.output / label
                directory.mkdir()
                path = directory / "predictions.csv"
                prediction.loc[prediction.sample_id.isin(ids)].to_csv(path, index=False)
                recompute(path, directory, args.seed)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["a1", "a2", "a3"])
    for field in ("manifest", "features", "dev-pids", "input-version"):
        parser.add_argument(f"--{field}", required=True)
    for field in ("folds-root", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--dataset", default="tame_pain")
    parser.add_argument("--task", default="ge4", choices=TASKS)
    parser.add_argument("--variant", default="16k_full")
    parser.add_argument("--panel", default="comb_39", choices=MODEL_PANELS)
    parser.add_argument("--calibration", default="zero", choices=["zero", "low"])
    parser.add_argument("--seed", type=int, default=42)
    experiment(parser.parse_args())


if __name__ == "__main__":
    cli()
