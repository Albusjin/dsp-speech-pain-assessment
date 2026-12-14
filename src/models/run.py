"""Command-line entry point for the member B CPU workflow."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.models.cohort import TASKS, build_cohort, canonical_dataset, read_inputs, resolve_input
from src.models.estimators import M0, fit_oof, model_panels
from src.models.evaluation import recompute
from src.models.folds import audit_folds, fold_version, make_folds
from src.models.panels import CORE_COMBINATIONS, PANELS, PERTURBATION_SENSITIVITY
from src.models.synthetic import VERSION, generate

RUN_VERSION = "analysis-b-v2"


def file_digest(path):
    if path.is_dir():
        digest = hashlib.sha256()
        for child in sorted(path.rglob("*.parquet")):
            digest.update(child.relative_to(path).as_posix().encode("utf-8") + b"\0")
            digest.update(bytes.fromhex(file_digest(child)))
        return digest.hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def selected_models(model_set, core, perturbation_sensitivity=False):
    if perturbation_sensitivity and (core != "core_11" or model_set == "m0"):
        raise ValueError("the perturbation sensitivity requires core_11 and an acoustic model set")
    combination = CORE_COMBINATIONS[core]
    if model_set == "m0":
        return M0
    models = model_panels(core, combination)
    if model_set == "cpu":
        models.pop("m2_xgb")
    if perturbation_sensitivity:
        models[f"m1_{PERTURBATION_SENSITIVITY}"] = PERTURBATION_SENSITIVITY
    return models


def run(args):
    manifest_path = resolve_input(args.manifest)
    features_path = resolve_input(args.features)
    dev_path = resolve_input(args.dev_pids)
    manifest, features = read_inputs(manifest_path, features_path)
    dev = dev_path.read_text(encoding="utf-8-sig").split()
    if len(dev) != 5 or len(set(dev)) != 5:
        raise ValueError("exactly five distinct DSP-development PIDs are required")
    if not set(dev) <= set(manifest.loc[manifest.dataset.map(canonical_dataset).eq(canonical_dataset(args.dataset)), "pid"]):
        raise ValueError("development PIDs must exist in the selected manifest dataset")
    models = selected_models(args.model_set, args.core, args.perturbation_sensitivity)
    explanation = None
    if args.tree_shap:
        from src.models.attribution import TreeAttribution
        explanation = TreeAttribution(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {"run_version": RUN_VERSION, "input_version": args.input_version,
                "seed": args.seed, "variant_id": args.variant, "dataset": args.dataset,
                "input_sha256": {p: file_digest(q)
                                 for p, q in (("manifest", manifest_path), ("features", features_path),
                                              ("dev_pids", dev_path))},
                "panels": {panel: PANELS[panel] for panel in sorted(set(filter(None, models.values())))},
                "models": models, "primary_core": args.core, "tasks": {}}
    predictions, choices, loso_predictions, loso_choices = [], [], [], []
    for task in args.tasks:
        labels = TASKS[task]
        rows, funnel = build_cohort(manifest, features, args.variant, task, args.dataset)
        output = args.output / task
        output.mkdir()
        funnel.to_csv(output / "cohort_funnel.csv", index=False)
        rows[["sample_id", "pid", "rating_block_id", "variant_id"]].assign(
            development=rows.pid.isin(dev)
        ).to_csv(output / "cohort.csv", index=False)
        if args.folds_root:
            evaluation = rows.loc[~rows.pid.isin(dev)].reset_index(drop=True)
            folds = pd.read_csv(args.folds_root / task / "folds.csv", dtype={"pid": "string"})
        else:
            evaluation, folds = make_folds(rows, dev, labels, args.seed)
        version = write_folds(output, evaluation, folds, labels)
        metadata["tasks"][task] = {
            "fold_version": version, "n_outer_folds": int(folds.outer_fold.nunique()),
            "eligible_dev_pids": int(rows.loc[rows.pid.isin(dev), "pid"].nunique()),
            "evaluation_pids": int(evaluation.pid.nunique()),
            "extractor_version": str(rows.extractor_version.iloc[0]),
            "feature_config_hash": str(rows.config_hash.iloc[0]),
        }
        predictions.append(fit_oof(evaluation, folds, labels, task, args.seed, models,
                                   output=choices, explain=explanation).assign(fold_version=version))
        if args.loso:
            evaluation, table = make_folds(rows, dev, labels, args.seed, loso=True)
            loso_dir = output / "loso"
            loso_dir.mkdir()
            version = write_folds(loso_dir, evaluation, table, labels, loso=True)
            metadata["tasks"][task]["loso_fold_version"] = version
            panel = CORE_COMBINATIONS[args.core]
            loso_predictions.append(fit_oof(
                evaluation, table, labels, task, args.seed,
                {f"m1_{panel}": panel}, output=loso_choices).assign(fold_version=version))
    write_run(args.output, predictions, choices, args)
    write_json(args.output / "run.json", metadata)
    if explanation:
        explanation.write(args.output)
    if args.loso:
        destination = args.output / "loso"
        destination.mkdir()
        write_run(destination, loso_predictions, loso_choices, args)
    return metadata


def write_folds(output, evaluation, folds, labels, loso=False):
    path = output / "folds.csv"
    folds.to_csv(path, index=False)
    persisted = pd.read_csv(path, dtype={"pid": "string"})
    audit_folds(evaluation, persisted, labels, loso).to_csv(output / "fold_audit.csv", index=False)
    return fold_version(persisted)


def write_run(destination, predictions, choices, args):
    path = destination / "predictions.csv"
    pd.concat(predictions, ignore_index=True).assign(
        run_version=RUN_VERSION, input_version=args.input_version).to_csv(path, index=False)
    write_json(destination / "selected_parameters.json", choices)
    print(recompute(path, destination, args.seed).to_string(index=False))


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("demo", "run", "recompute"):
        sub = commands.add_parser(command)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--seed", type=int, default=42)
        if command != "recompute":
            sub.add_argument("--tasks", nargs="+", choices=TASKS, default=["nrs", "ge4", "three"])
            sub.add_argument("--variant", default="16k_full")
            sub.add_argument("--dataset", default="tame_pain")
            sub.add_argument("--model-set", choices=["m0", "cpu", "cpu-xgb"], default="m0")
            sub.add_argument("--core", choices=CORE_COMBINATIONS, default="core_13")
            sub.add_argument("--folds-root", type=Path)
            sub.add_argument("--loso", action="store_true")
            sub.add_argument("--perturbation-sensitivity", action="store_true")
            sub.add_argument("--tree-shap", action="store_true")
        if command == "run":
            for option in ("manifest", "features", "dev-pids", "input-version"):
                sub.add_argument(f"--{option}", required=True)
        if command == "recompute":
            sub.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "recompute":
        args.output.mkdir(parents=True, exist_ok=False)
        print(recompute(args.predictions, args.output, args.seed).to_string(index=False))
        return
    if args.tree_shap and args.model_set == "m0":
        parser.error("--tree-shap requires --model-set cpu or cpu-xgb")
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("--tasks must be distinct")
    if args.command == "demo":
        parent = args.output
        generate(parent / "inputs", args.seed)
        args.manifest = (parent / "inputs/manifest.csv").resolve()
        args.features = (parent / "inputs/features.parquet").resolve()
        args.dev_pids = (parent / "inputs/dev_pids.txt").resolve()
        args.input_version = VERSION
        args.output = parent / "run"
    run(args)


if __name__ == "__main__":
    cli()
