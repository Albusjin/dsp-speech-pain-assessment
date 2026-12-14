"""Run a bundled analysis stage and emit an aggregate-only receipt."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "analysis-b-receipt-v1"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def release():
    manifest = read_json(ROOT / "release.json")
    if canonical(manifest["files"]) != manifest["content_sha256"]:
        raise ValueError("inconsistent release manifest")
    for name, expected in manifest["files"].items():
        if digest(ROOT / name) != expected:
            raise ValueError("bundle member digest mismatch")
    return manifest


def write_receipt(path, receipt):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def invoke(log, module, *args):
    subprocess.run([sys.executable, "-B", "-m", module, *map(str, args)], cwd=ROOT,
                   stdout=log, stderr=subprocess.STDOUT, check=True)


def forward_backward(device):
    import torch
    from src.models.logmel import MaskedCNN, verify_padding

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    selected = torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for this PyTorch build")
    verify_padding(selected)
    model = MaskedCNN(2).to(selected)
    inputs = torch.ones((2, 64, 28), device=selected)
    mask = torch.ones((2, 28), device=selected, dtype=torch.bool)
    mask[0, 20:] = False
    output = model(inputs, mask, torch.empty((2, 0), device=selected))
    output.square().mean().backward()
    gradients = [param.grad for param in model.parameters()]
    if not torch.isfinite(output).all() or not all(g is not None and torch.isfinite(g).all() for g in gradients):
        raise ValueError("nonfinite forward or backward result")
    if selected.type == "cuda":
        torch.cuda.synchronize()
    return {"forward_pass": True, "backward_pass": True, "padding_invariance": True,
            "device": str(selected), "cuda_build": torch.version.cuda,
            "compute_capability": list(torch.cuda.get_device_capability(selected)) if selected.type == "cuda" else None}


def environment():
    packages = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "statsmodels", "xgboost", "torch"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "platform": platform.system(), "packages": packages}


def paths(args):
    return ("--manifest", args.manifest.resolve(), "--features", args.features.resolve(),
            "--dev-pids", args.dev_pids.resolve(), "--input-version", args.input_version,
            "--seed", args.seed)


def audit_table(path, stage):
    with path.open(encoding="utf-8", newline="") as stream:
        audit = list(csv.DictReader(stream))
    if not audit:
        raise ValueError(f"{stage}: fold audit is empty")
    counts = {key: sum(int(row[key]) for row in audit)
              for key in ("pid_overlap", "pcm_hash_overlap", "recording_id_overlap")}
    if any(counts.values()):
        raise ValueError(f"{stage}: participant or waveform leakage in fold audit")
    return counts


def aggregate(path):
    """The caller provides only a fixed aggregate export, never row-level files."""
    def parse(value):
        if value in ("", "NA"):
            return None
        try:
            return int(value)
        except ValueError:
            try:
                result = float(value)
                return result if abs(result) < float("inf") else None
            except ValueError:
                return value

    with path.open(encoding="utf-8", newline="") as stream:
        return [{key: parse(value) for key, value in row.items()} for row in csv.DictReader(stream)]


def check_cpu(target, allow_loso):
    import pandas as pd

    run = read_json(target / "run.json")
    trials = {}
    prediction = pd.read_csv(target / "predictions.csv", dtype={"sample_id": "string", "pid": "string"})
    for task, spec in run["tasks"].items():
        directory = target / task
        counts = audit_table(directory / "fold_audit.csv", task)
        cohort = pd.read_csv(directory / "cohort.csv", dtype={"sample_id": "string", "pid": "string"})
        eligible = cohort.loc[~cohort.development, ["pid", "sample_id"]]
        keys = set(eligible.itertuples(index=False, name=None))
        part = prediction.loc[prediction.task.eq(task)]
        expected = spec["n_outer_folds"]
        if set(part.model) != set(run["models"]) or not part.fold_version.eq(spec["fold_version"]).all():
            raise ValueError("OOF model or fold version mismatch")
        for _, rows in part.groupby("model"):
            observed = set(zip(rows.pid, rows.sample_id, strict=True))
            if observed != keys or len(rows) != len(keys) or rows.outer_fold.nunique() != expected:
                raise ValueError("incomplete outer-fold predictions")
        entry = {"expected_folds": expected, "completed_folds": part.outer_fold.nunique(),
                 "fold_version": spec["fold_version"], "pids": eligible.pid.nunique(), **counts}
        if allow_loso:
            audit_table(directory / "loso/fold_audit.csv", f"{task}/loso")
            loso = pd.read_csv(target / "loso/predictions.csv")
            subset = loso.loc[loso.task.eq(task)]
            if subset.outer_fold.nunique() != eligible.pid.nunique() or len(subset) != len(keys):
                raise ValueError("incomplete LOSO predictions")
            entry["loso_completed_folds"] = subset.outer_fold.nunique()
        trials[task] = entry
    return trials


def check_cnn(target, require_all):
    import pandas as pd

    run = read_json(target / "run.json")
    part = pd.read_csv(target / "predictions.csv")
    expected, completed = run["expected_outer_folds"], run["completed_outer_folds"]
    counts = audit_table(target / "fold_audit.csv", run["task"])
    intended = set(range(expected)) if require_all else {0}
    if set(completed) != intended or set(part.model) != {"m3", "m4"}:
        raise ValueError("incorrect completed outer folds")
    if not part.fold_version.eq(run["fold_version"]).all():
        raise ValueError("CNN fold version mismatch")
    checks = run["checkpoint_checks"]
    if len(checks) != 2 * len(completed) or not all(check["checkpoint_reload"] for check in checks):
        raise ValueError("incomplete checkpoint reload checks")
    audit = pd.read_csv(target / "fold_audit.csv").set_index(["outer_fold", "inner_fold"])
    for check in checks:
        fold = check["outer_fold"]
        rows = part.loc[part.outer_fold.eq(fold) & part.model.eq(check["model"])]
        if (len(rows) != check["test_rows"] or check["parameters"] >= 150_000 or
                rows.pid.nunique() != audit.loc[(fold, -1), "test_pids"]):
            raise ValueError("CNN prediction coverage or parameter budget mismatch")
    logmel = run["logmel"]
    return {run["task"]: {"expected_folds": expected, "completed_folds": len(completed),
                          "fold_version": run["fold_version"], **counts,
                          "pids": part.pid.nunique(), "checkpoint_reloads": len(checks),
                          "logmel": logmel, "core_panel": run["core_panel"]}}


def recompute(log, target, output, seed):
    invoke(log, "src.models.run", "recompute", "--predictions", target / "predictions.csv",
           "--output", output, "--seed", seed)
    results = {}
    for artifact in ("metrics.csv", "model_differences.csv", "secondary_metrics.csv",
                     "errors_by_true_level.csv"):
        if digest(target / artifact) != digest(output / artifact):
            raise ValueError("independent aggregate recomputation differs")
        results[artifact] = aggregate(output / artifact)
    return results


def run(args):
    from src.models.panels import CORE_COMBINATIONS

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    safe_config = {"stage": args.stage, "seed": args.seed, "tasks": args.tasks, "device": args.device,
                   "core": args.core, "has_reference": bool(args.reference)}
    if args.stage == "smoke":
        safe_config.update(tasks=["ge4"], core="core_13", model_set="m0+m3+m4", max_epochs=1)
    elif args.stage == "cpu":
        safe_config.update(model_set=args.model_set,
                           perturbation_sensitivity=args.perturbation_sensitivity)
    else:
        safe_config["max_epochs"] = 30
        safe_config["logmel_format"] = "npz_by_pid" if args.logmel_by_pid else "indexed_npz"
    task_input = "synthetic-b-v1" if args.stage == "smoke" else args.input_version
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    receipt = {"schema": SCHEMA, "package_version": None, "package_content_sha256": None,
               "configuration": safe_config, "configuration_sha256": canonical(safe_config),
               "input_version": task_input, "environment": environment(),
               "exit_code": 1, "checks": {}, "artifacts": {}, "aggregates": {}}
    failed_step = "bundle_integrity"
    try:
        manifest = release()
        receipt.update(package_version=manifest["package_version"],
                       package_content_sha256=manifest["content_sha256"])
        cpu = args.output / "cpu"
        cnn = args.output / "cnn"
        with (args.output / "server-local.log").open("wb") as log:
            if args.stage == "smoke":
                failed_step = "synthetic_cpu"
                invoke(log, "src.models.run", "demo", "--output", cpu, "--seed", args.seed,
                       "--tasks", "ge4")
                target = cpu / "run"
                receipt["checks"]["cpu"] = check_cpu(target, False)
                receipt["aggregates"]["cpu"] = recompute(log, target, args.output / "cpu-recompute", args.seed)
                failed_step = "forward_backward"
                receipt["checks"]["device"] = forward_backward(args.device)
                failed_step = "synthetic_cnn"
                fixture = cpu / "inputs"
                invoke(log, "src.models.logmel", "--manifest", fixture / "manifest.csv", "--features",
                       fixture / "features.parquet", "--dev-pids", fixture / "dev_pids.txt",
                       "--input-version", task_input, "--folds-root", target, "--output", cnn,
                       "--only-fold", 0, "--max-epochs", 1, "--device", args.device, "--seed", args.seed,
                       "--task", "ge4", "--demo")
            elif args.stage == "cpu":
                failed_step = "formal_cpu"
                sensitivity = ["--perturbation-sensitivity"] if args.perturbation_sensitivity else []
                invoke(log, "src.models.run", "run", *paths(args), "--output", cpu, "--tasks", *args.tasks,
                       "--core", args.core, "--model-set", args.model_set, "--loso", *sensitivity)
                receipt["checks"]["cpu"] = check_cpu(cpu, True)
                failed_step = "cpu_recompute"
                receipt["aggregates"]["cpu"] = recompute(log, cpu, args.output / "cpu-recompute", args.seed)
                receipt["aggregates"]["loso"] = recompute(log, cpu / "loso", args.output / "loso-recompute", args.seed)
            else:
                failed_step = "forward_backward"
                receipt["checks"]["device"] = forward_backward(args.device)
                failed_step = "formal_cnn"
                reference = (["--reference", args.reference.resolve(),
                              "--reference-model", f"m1_{CORE_COMBINATIONS[args.core]}"]
                             if args.reference else [])
                source_args = (["--logmel-by-pid", args.logmel_by_pid.resolve()] if args.logmel_by_pid else
                               ["--logmel", args.logmel.resolve(), "--logmel-index", args.logmel_index.resolve()])
                for task in args.tasks:
                    target = cnn / task
                    invoke(log, "src.models.logmel", *paths(args), *source_args,
                           "--folds-root", args.folds_root.resolve(),
                           "--output", target, "--device", args.device, "--task", task, "--core", args.core,
                           *reference)
                    receipt["checks"].setdefault("cnn", {}).update(check_cnn(target, True))
                    receipt["aggregates"][f"cnn_{task}"] = recompute(
                        log, target, args.output / f"cnn-{task}-recompute", args.seed)
                    if args.reference:
                        receipt["aggregates"][f"m1_comparison_{task}"] = recompute(
                            log, target / "comparison", args.output / f"m1-{task}-recompute", args.seed)
            if args.stage == "smoke":
                failed_step = "synthetic_cnn_recompute"
                receipt["checks"]["cnn"] = check_cnn(cnn, False)
                receipt["aggregates"]["cnn"] = recompute(log, cnn, args.output / "cnn-recompute", args.seed)
        failed_step = "aggregate_inventory"
        for path in sorted(args.output.rglob("*.csv")):
            if path.name in {"metrics.csv", "model_differences.csv", "secondary_metrics.csv",
                             "errors_by_true_level.csv", "fold_audit.csv"}:
                receipt["artifacts"][path.relative_to(args.output).as_posix()] = {
                    "sha256": digest(path), "bytes": path.stat().st_size}
        receipt["exit_code"] = 0
    except Exception as error:
        exit_code = error.returncode if isinstance(error, subprocess.CalledProcessError) else 1
        receipt.update(exit_code=exit_code, failure={"step": failed_step, "error_type": type(error).__name__,
                                                   "local_diagnostic": "server-local.log"})
    write_receipt(args.output / "receipt.json", receipt)
    print(f"Receipt written: {args.output / 'receipt.json'}")
    return receipt["exit_code"]


def verify(path):
    data = read_json(path)
    manifest = release()
    if (data["schema"] != SCHEMA or data["package_version"] != manifest["package_version"] or
            data["package_content_sha256"] != manifest["content_sha256"] or
            data["configuration_sha256"] != canonical(data["configuration"])):
        raise ValueError("receipt does not match bundle or configuration digest")
    if data["exit_code"] != 0:
        raise ValueError(f"server stage failed: {data['failure']['step']}")
    stage = data["configuration"]["stage"]
    if stage not in ("smoke", "cpu", "cnn"):
        raise ValueError("unknown stage")
    if stage != "cpu":
        device = data["checks"]["device"]
        if not all(device[key] is True for key in ("forward_pass", "backward_pass", "padding_invariance")):
            raise ValueError("missing device proof")
        if data["configuration"]["device"].startswith("cuda") and device["compute_capability"] is None:
            raise ValueError("missing CUDA compute capability")
    types = ("cpu", "cnn") if stage == "smoke" else (stage,)
    for typ in types:
        entries = data["checks"][typ]
        tasks = {"ge4"} if stage == "smoke" else set(data["configuration"]["tasks"])
        if set(entries) != tasks:
            raise ValueError("receipt tasks differ from configured tasks")
        for entry in entries.values():
            overlaps = [entry[f"{key}_overlap"] for key in ("pid", "pcm_hash", "recording_id")]
            expected = 1 if stage == "smoke" and typ == "cnn" else entry["expected_folds"]
            if any(overlaps) or entry["completed_folds"] != expected or len(entry["fold_version"]) != 64:
                raise ValueError("fold acceptance check failed")
            if typ == "cnn" and (entry["checkpoint_reloads"] != expected * 2 or
                                 entry["core_panel"] != data["configuration"]["core"]):
                raise ValueError("incomplete checkpoint reload evidence or mismatched core panel")
            if stage == "cnn" and data["configuration"]["logmel_format"] == "npz_by_pid":
                logmel = entry["logmel"]
                checksums = [logmel.get(name, "") for name in (
                    "cache_sha256", "index_sha256", "features_parquet_sha256")]
                if (logmel["format"] != "npz_by_pid" or logmel["archives"] != entry["pids"] or
                        not all(len(value) == 64 and set(value) <= set("0123456789abcdef") for value in checksums) or
                        logmel.get("indexed_archives", 0) < entry["pids"] or
                        logmel.get("indexed_samples", 0) < logmel["indexed_archives"] or
                        not logmel["config_hash"] or not logmel["extractor_version"]):
                    raise ValueError("missing native Log-Mel cache evidence")
            if stage == "cpu" and entry["loso_completed_folds"] != entry["pids"]:
                raise ValueError("incomplete LOSO evidence")
    aggregates = data["aggregates"]
    expected_aggregates = set(types)
    if stage == "cpu":
        expected_aggregates.add("loso")
    if stage == "cnn":
        expected_aggregates = {f"cnn_{task}" for task in tasks}
        if data["configuration"]["has_reference"]:
            expected_aggregates |= {f"m1_comparison_{task}" for task in tasks}
    if (expected_aggregates != set(aggregates) or not data["artifacts"] or
            any(not report["metrics.csv"] or not report["secondary_metrics.csv"] or
                not report["errors_by_true_level.csv"] or "model_differences.csv" not in report
                for report in aggregates.values())):
        raise ValueError("missing independent aggregate recomputation evidence")
    print(f"Accepted {stage} receipt for {data['package_version']}: {data['input_version']}")
    return 0


def cli():
    # Bundled entry point may be invoked outside the extracted bundle directory.
    sys.path.insert(0, os.fspath(ROOT))
    from src.models.panels import CORE_COMBINATIONS

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for stage in ("smoke", "cpu", "cnn"):
        sub = commands.add_parser(stage)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--seed", type=int, default=42)
        sub.add_argument("--device", default="cpu" if stage == "cpu" else "cuda")
        sub.add_argument("--core", choices=CORE_COMBINATIONS, default="core_13")
        sub.add_argument("--tasks", nargs="+", choices=["ge4", "nrs", "three"],
                         default=["ge4", "nrs", "three"] if stage == "cpu" else ["ge4", "nrs"])
        sub.add_argument("--model-set", choices=["cpu", "cpu-xgb"], default="cpu-xgb")
        sub.set_defaults(reference=None)
        if stage == "cpu":
            sub.add_argument("--perturbation-sensitivity", action="store_true")
        if stage != "smoke":
            for name in ("manifest", "features", "dev-pids"):
                sub.add_argument(f"--{name}", type=Path, required=True)
            sub.add_argument("--input-version", required=True)
        if stage == "cnn":
            sub.add_argument("--folds-root", type=Path, required=True)
            source = sub.add_mutually_exclusive_group(required=True)
            source.add_argument("--logmel", type=Path)
            source.add_argument("--logmel-by-pid", type=Path)
            sub.add_argument("--logmel-index", type=Path)
            sub.add_argument("--reference", type=Path)
    sub = commands.add_parser("verify")
    sub.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "verify":
        return verify(args.receipt)
    if args.stage == "cnn" and bool(args.logmel) != bool(args.logmel_index):
        parser.error("--logmel and --logmel-index must be supplied together")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(cli())
