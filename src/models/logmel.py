"""Masked Log-Mel CNN and acoustic fusion under nested participant splits."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.models.cohort import TASKS, build_cohort, read_inputs, require, resolve_input, unique
from src.models.estimators import binary_threshold, matrix
from src.models.evaluation import recompute
from src.models.folds import audit_folds, fold_version, membership
from src.models.panels import CORE_COMBINATIONS, PANELS
from src.models.run import RUN_VERSION, write_json

MODEL_VERSION = "logmel-cnn-v1"


class MaskedCNN(nn.Module):
    def __init__(self, classes, acoustic_dim=0):
        super().__init__()
        channels = (1, 16, 32, 64)
        self.convs = nn.ModuleList(nn.Conv2d(a, b, 3, padding=1) for a, b in zip(channels[:-1], channels[1:]))
        self.pool = nn.MaxPool2d((2, 1))
        self.dropout = nn.Dropout(0.3)
        self.projection = nn.Linear(128, 64) if acoustic_dim else None
        self.head = (nn.Sequential(nn.Linear(64 + acoustic_dim, 32), nn.ReLU(), nn.Dropout(0.3),
                                   nn.Linear(32, max(1, classes)))
                     if acoustic_dim else nn.Linear(128, max(1, classes)))

    def forward(self, logmel, mask, acoustic):
        valid = mask[:, None, None, :]
        x = torch.where(valid, logmel[:, None], 0)
        for conv in self.convs:
            x = self.pool(conv(x).relu())
            x = torch.where(valid, x, 0)
        x = x.mean(dim=2)
        valid = mask[:, None, :]
        n = valid.sum(dim=2).clamp_min(1)
        mean = x.sum(dim=2) / n
        centered = torch.where(valid, x - mean[:, :, None], 0)
        std = (centered.square().sum(dim=2) / n + 1e-8).sqrt()
        pooled = torch.cat([mean, std], dim=1)
        if self.projection is not None:
            pooled = torch.cat([self.projection(pooled).relu(), acoustic], dim=1)
        return self.head(self.dropout(pooled))


def read_logmel(rows, index_path, bundle_path):
    index = pd.read_csv(index_path, dtype={"sample_id": "string", "pid": "string"})
    require(index, ["sample_id", "pid", "variant_id", "frames", "extractor_version", "config_hash"], "Log-Mel index")
    unique(index, ["sample_id", "variant_id"], "Log-Mel index")
    matched = rows[["sample_id", "pid", "variant_id"]].merge(index, how="left", validate="one_to_one",
                                                             on=["sample_id", "pid", "variant_id"])
    if matched.frames.isna().any():
        raise ValueError("Log-Mel index: missing sample or mismatched PID/variant")
    for col in ("extractor_version", "config_hash"):
        if matched[col].isna().any() or matched[col].nunique() != 1:
            raise ValueError(f"Log-Mel index: mixed or unavailable {col}")
    samples = []
    with np.load(bundle_path, allow_pickle=False) as loaded:
        for sample, frames in zip(matched.sample_id, matched.frames, strict=True):
            if sample not in loaded:
                raise ValueError("Log-Mel archive lacks an indexed sample_id")
            array = np.asarray(loaded[sample], dtype=np.float32)
            if frames <= 0 or array.shape != (64, frames) or not np.isfinite(array).all():
                raise ValueError("Log-Mel array must be finite with exact [64, indexed frames] shape")
            samples.append(array)
    return samples, {col: str(matched[col].iloc[0]) for col in ("extractor_version", "config_hash")}


def load_native_index(directory, feature_input, provenance):
    """Tie the native cache to the exact feature partition used by the run."""
    variant = directory.parent.name
    index_path = directory.parent / "log_mel_index.json"
    if not index_path.is_file():
        raise ValueError("missing producer log_mel_index.json beside the selected variant")
    raw = index_path.read_bytes()
    index = json.loads(raw)
    if index.get("variant_id") != variant or any(
        index.get(column) != provenance[column] for column in ("extractor_version", "config_hash")
    ):
        raise ValueError("Log-Mel index variant, extractor version or config hash mismatch")

    feature_path = Path(feature_input)
    if feature_path.is_dir():
        partition = feature_path / variant / "features.parquet"
        feature_path = partition if partition.is_file() else feature_path / "features.parquet"
    if not feature_path.is_file():
        raise ValueError("native Log-Mel requires the matching producer Parquet file or variant root")
    columns = ["sample_id", "pid", "variant_id", "valid_frames", "extractor_version", "config_hash"]
    with feature_path.open("rb") as stream:
        features_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if index.get("features_parquet_sha256") != features_sha:
            raise ValueError("Log-Mel index features_parquet_sha256 mismatch")
        stream.seek(0)
        features = pd.read_parquet(stream, columns=columns)
    if any(not features[column].eq(expected).fillna(False).all() for column, expected in (
            ("variant_id", variant), ("extractor_version", provenance["extractor_version"]),
            ("config_hash", provenance["config_hash"]))):
        raise ValueError("Log-Mel index feature partition has mixed provenance")
    unique(features, ["sample_id"], "Log-Mel feature partition")

    entries = index.get("samples")
    archives = index.get("npz_files")
    if (not isinstance(entries, dict) or not isinstance(archives, dict)
            or index.get("total_samples") != len(entries)
            or index.get("total_npz_files") != len(archives)
            or set(entries) != set(features.sample_id)
            or set(archives) != set(features.pid)):
        raise ValueError("Log-Mel index does not cover the producer feature partition")
    for pid, group in features.groupby("pid", sort=False):
        expected_file = f"{directory.name}/{pid}.npz"
        archive = archives[pid]
        if archive.get("rel_path") != expected_file or archive.get("num_samples") != len(group):
            raise ValueError("Log-Mel index archive path or sample count mismatch")
        for sample, frames in group[["sample_id", "valid_frames"]].itertuples(index=False):
            entry = entries[sample]
            if (entry.get("pid") != pid or entry.get("npz_file") != expected_file
                    or entry.get("dtype") != "float32" or entry.get("n_mels") != 64
                    or entry.get("n_frames") != frames):
                raise ValueError("Log-Mel index sample PID, path, dtype or frame count mismatch")
    provenance.update(index_sha256=hashlib.sha256(raw).hexdigest(),
                      features_parquet_sha256=features_sha,
                      indexed_samples=len(entries), indexed_archives=len(archives))
    return archives


def read_logmel_by_pid(rows, directory, feature_input=None):
    """Load A's native cache and verify the frame count against the joined feature rows."""
    keys = ["pid", "sample_id", "variant_id", "valid_frames", "extractor_version", "config_hash"]
    require(rows, keys, "Log-Mel feature join")
    unique(rows, ["sample_id", "variant_id"], "Log-Mel feature join")
    if not directory.is_dir() or set(rows.variant_id) != {directory.parent.name}:
        raise ValueError("Log-Mel PID cache must be inside the selected variant directory")
    provenance = {"format": "npz_by_pid"}
    for col in ("extractor_version", "config_hash"):
        if rows[col].isna().any() or rows[col].nunique() != 1:
            raise ValueError(f"Log-Mel feature join: mixed or unavailable {col}")
        provenance[col] = str(rows[col].iloc[0])

    archives = load_native_index(directory, feature_input, provenance) if feature_input is not None else None
    samples = [None] * len(rows)
    cache_digest = hashlib.sha256()
    grouped = rows[keys].reset_index(drop=True).groupby("pid", sort=True)
    for pid, group in grouped:
        if "/" in pid or chr(92) in pid:
            raise ValueError("Log-Mel PID cannot contain a path separator")
        path = directory / f"{pid}.npz"
        if not path.is_file():
            raise ValueError("Log-Mel cache lacks an archive for an evaluation PID")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256")
            if archives is not None and (digest.hexdigest() != archives[pid].get("sha256")
                                         or os.fstat(stream.fileno()).st_size != archives[pid].get("size_bytes")):
                raise ValueError("Log-Mel PID archive checksum or size mismatch")
            cache_digest.update(digest.digest())
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                if len(archive.files) != len(set(archive.files)):
                    raise ValueError("duplicate sample keys in Log-Mel PID archive")
                if archives is not None and len(archive.files) != archives[pid]["num_samples"]:
                    raise ValueError("Log-Mel PID archive entry count mismatch")
                for index, sample, frames in group[["sample_id", "valid_frames"]].itertuples():
                    if sample not in archive:
                        raise ValueError("Log-Mel PID archive lacks a joined sample_id")
                    raw = archive[sample]
                    if archives is not None and raw.dtype != np.float32:
                        raise ValueError("Log-Mel PID archive array dtype differs from the index")
                    array = np.asarray(raw, dtype=np.float32)
                    if (pd.isna(frames) or frames <= 0 or array.shape != (64, frames)
                            or not np.isfinite(array).all()):
                        raise ValueError("Log-Mel PID array must be finite [64, valid_frames] from the feature table")
                    samples[index] = array
    provenance["archives"] = len(grouped)
    provenance["cache_sha256"] = cache_digest.hexdigest()
    return samples, provenance


def synthetic_mels(rows, seed):
    result = []
    for sample, target in zip(rows.sample_id, rows.score, strict=True):
        key = int.from_bytes(hashlib.sha256(str(sample).encode()).digest()[:4], "little")
        rng = np.random.default_rng(seed + key)
        value = rng.normal(size=(64, int(rng.integers(29, 76)))).astype(np.float32)
        value[:12] += target * 0.18
        result.append(value)
    return result


def preprocess(samples, acoustic, train):
    frames = sum(samples[i].shape[1] for i in train)
    total = sum(samples[i].sum(axis=1, dtype=np.float64) for i in train)
    squares = sum(np.square(samples[i], dtype=np.float64).sum(axis=1) for i in train)
    mean = total / frames
    std = np.sqrt(np.maximum(squares / frames - mean**2, 1e-8))
    fit = pd.DataFrame(acoustic[train])
    median = fit.median().fillna(0).to_numpy()
    imputed = np.where(np.isnan(acoustic[train]), median, acoustic[train])
    scale = imputed.std(axis=0)
    return {"mean": mean.tolist(), "std": std.tolist(), "median": median.tolist(),
            "acoustic_mean": imputed.mean(axis=0).tolist(), "acoustic_std": np.where(scale > 0, scale, 1).tolist()}


class AudioRows(Dataset):
    def __init__(self, samples, acoustic, y, indices, state):
        self.samples = samples
        self.indices = np.asarray(indices)
        self.y = y
        self.mean = np.asarray(state["mean"], dtype=np.float32)[:, None]
        self.std = np.asarray(state["std"], dtype=np.float32)[:, None]
        missing = np.isnan(acoustic)
        filled = np.where(missing, state["median"], acoustic)
        standardized = (filled - state["acoustic_mean"]) / state["acoustic_std"]
        self.acoustic = np.concatenate([standardized, missing], axis=1).astype(np.float32)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        index = self.indices[i]
        return (self.samples[index] - self.mean) / self.std, self.acoustic[index], self.y[index]


def pad(batch):
    spectra, acoustic, target = zip(*batch, strict=True)
    lengths = torch.tensor([x.shape[1] for x in spectra])
    values = torch.zeros(len(batch), 64, int(lengths.max()))
    for i, array in enumerate(spectra):
        values[i, :, :array.shape[1]] = torch.from_numpy(array)
    return values, torch.arange(values.shape[-1])[None, :] < lengths[:, None], torch.from_numpy(
        np.stack(acoustic)), torch.from_numpy(np.asarray(target))


def augment(values, mask, generator):
    values = values.clone()
    lengths = mask.sum(dim=1).tolist()
    for i, length in enumerate(lengths):
        columns = max(1, min(8, length // 10))
        start = int(torch.randint(max(1, length - columns + 1), (), generator=generator))
        low = int(torch.randint(61, (), generator=generator))
        values[i, :, start:start + columns] = 0
        values[i, low:low + 4, :] = 0
    return values


def loader(samples, acoustic, y, rows, indices, state, seed, training):
    dataset = AudioRows(samples, acoustic, y, indices, state)
    sampler = None
    if training:
        selected = rows.iloc[indices]
        weights = (1 / selected.groupby("pid").pid.transform("size")).to_numpy(copy=True)
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True,
                                        generator=torch.Generator().manual_seed(seed))
    return DataLoader(dataset, batch_size=32, sampler=sampler, collate_fn=pad)


def prediction(model, dataloader, device, labels, threshold=None):
    model.eval()
    predicted, decision, loss = [], [], []
    criterion = nn.CrossEntropyLoss(reduction="none") if labels else nn.L1Loss(reduction="none")
    with torch.no_grad():
        for x, mask, acoustic, y in dataloader:
            out = model(x.to(device), mask.to(device), acoustic.to(device))
            value = out if labels else out[:, 0]
            loss.extend(criterion(value, y.to(device)).cpu().tolist())
            if labels:
                prob = out.softmax(dim=1)
                decisions = prob[:, 1] if len(labels) == 2 else prob.max(dim=1).values
                cut = 0.5 if threshold is None else threshold
                result = (decisions >= cut).long() if len(labels) == 2 else out.argmax(dim=1)
            else:
                result = decisions = value
            predicted.extend(result.cpu().tolist())
            decision.extend(decisions.cpu().tolist())
    return np.asarray(predicted), np.asarray(decision), np.asarray(loss)


def train_model(samples, acoustic, y, rows, train, validation, state, labels, device,
                seed, epochs, stage, encoder=None):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 1)
    dimension = 2 * acoustic.shape[1] if stage == "m4" else 0
    model = MaskedCNN(len(labels), dimension).to(device)
    if encoder is not None:
        model.convs.load_state_dict(encoder.convs.state_dict())
    if sum(p.numel() for p in model.parameters()) >= 150_000:
        raise ValueError("CNN exceeds the parameter budget")
    criterion = nn.CrossEntropyLoss() if labels else nn.L1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    train_loader = loader(samples, acoustic, y, rows, train, state, seed, True)
    val_loader = (loader(samples, acoustic, y, rows, validation, state, seed, False)
                  if validation is not None else None)
    if val_loader is not None:
        val_rows = rows.iloc[validation]
        val_weights = (1 / val_rows.groupby("pid").pid.transform("size")).to_numpy(copy=True)
    history, best = [], np.inf
    best_epoch, best_state = None, None
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for x, mask, ab, target in train_loader:
            x = augment(x, mask, generator)
            optimizer.zero_grad()
            out = model(x.to(device), mask.to(device), ab.to(device))
            error = criterion(out if labels else out[:, 0], target.to(device))
            if not bool(torch.isfinite(error)):
                raise ValueError("nonfinite CNN training loss")
            error.backward()
            optimizer.step()
            losses.append(error.detach().item())
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": None}
        if val_loader is not None:
            _, _, losses = prediction(model, val_loader, device, labels)
            val_loss = float(np.average(losses, weights=val_weights))
            record["val_loss"] = val_loss
            if val_loss < best - 1e-8:
                best, best_epoch = val_loss, epoch
                best_state = copy.deepcopy(model.state_dict())
        history.append(record)
        if best_epoch is not None and epoch - best_epoch >= 5:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch or epochs, history


def fit_outer(rows, samples, acoustic, labels, role, device, seed, epochs):
    y = rows.target.to_numpy(dtype=np.int64 if labels else np.float32)
    outer_train, outer_test = np.flatnonzero(role >= 0), np.flatnonzero(role == -1)
    decisions = {stage: np.empty(len(rows)) for stage in ("m3", "m4")}
    counts = {stage: [] for stage in decisions}
    history = []
    for inner in range(3):
        train = np.flatnonzero((role >= 0) & (role != inner))
        validation = np.flatnonzero(role == inner)
        state = preprocess(samples, acoustic, train)
        encoder = None
        for stage in decisions:
            encoder, count, trace = train_model(samples, acoustic, y, rows, train, validation,
                                                state, labels, device, seed + inner, epochs, stage, encoder)
            counts[stage].append(count)
            history.extend({"stage": stage, "inner_fold": inner, **point} for point in trace)
            val_loader = loader(samples, acoustic, y, rows, validation, state, seed, False)
            _, decisions[stage][validation], _ = prediction(encoder, val_loader, device, labels)
    state = preprocess(samples, acoustic, outer_train)
    test_loader = loader(samples, acoustic, y, rows, outer_test, state, seed, False)
    encoder = None
    results = {}
    for stage in decisions:
        count = int(np.median(counts[stage]))
        threshold = (binary_threshold(rows.iloc[outer_train], decisions[stage][outer_train], 0.5)
                     if len(labels) == 2 else None)
        encoder, _, trace = train_model(samples, acoustic, y, rows, outer_train, None,
                                        state, labels, device, seed, count, stage, encoder)
        history.extend({"stage": stage, "inner_fold": -1, **point} for point in trace)
        results[stage] = (encoder, threshold, count, prediction(encoder, test_loader, device, labels, threshold))
    return results, state, history


def verify_padding(device):
    model = MaskedCNN(2).to(device).eval()
    with torch.no_grad():
        actual = torch.rand(1, 64, 37, device=device)
        tail = torch.full((1, 64, 21), float("nan"), device=device)
        short = torch.ones((1, 37), dtype=torch.bool, device=device)
        long = torch.nn.functional.pad(short, (0, 21), value=False)
        acoustic = torch.empty((1, 0), device=device)
        torch.testing.assert_close(model(actual, short, acoustic),
                                   model(torch.cat([actual, tail], dim=2), long, acoustic))


def experiment(args):
    torch.set_num_threads(args.threads)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    verify_padding(device)
    labels = TASKS[args.task]
    feature_input = resolve_input(args.features)
    rows, _ = build_cohort(*read_inputs(resolve_input(args.manifest), feature_input),
                           args.variant, args.task)
    dev = resolve_input(args.dev_pids).read_text(encoding="utf-8-sig").split()
    if len(dev) != 5 or len(set(dev)) != 5:
        raise ValueError("Log-Mel: exactly five explicit development PIDs are required")
    rows = rows.loc[~rows.pid.isin(dev)].reset_index(drop=True)
    folds = pd.read_csv(args.folds_root / args.task / "folds.csv", dtype={"pid": "string"})
    audit = audit_folds(rows, folds, labels)
    version = fold_version(folds)
    if args.demo:
        if not rows.extractor_version.str.startswith("synthetic-b-").all():
            raise ValueError("--demo requires the synthetic feature producer")
        samples, provenance = synthetic_mels(rows, args.seed), {"extractor_version": "synthetic-logmel-v1"}
    elif args.logmel_by_pid:
        samples, provenance = read_logmel_by_pid(
            rows, resolve_input(args.logmel_by_pid), None if args.allow_unindexed_logmel else feature_input)
    else:
        samples, provenance = read_logmel(rows, resolve_input(args.logmel_index), resolve_input(args.logmel))
    available = sorted(folds.outer_fold.unique())
    if args.only_fold is not None and args.only_fold not in available:
        raise ValueError("--only-fold must select an existing outer fold")
    selected = available if args.only_fold is None else [args.only_fold]
    acoustic = matrix(rows, tuple(PANELS[args.core])).to_numpy(dtype=np.float32)
    args.output.mkdir(parents=True, exist_ok=False)
    audit.to_csv(args.output / "fold_audit.csv", index=False)
    predictions, traces, checks = [], [], []
    for fold in selected:
        role = rows.pid.map(membership(folds, fold)).to_numpy()
        results, state, history = fit_outer(
            rows, samples, acoustic, labels, role, device, args.seed, args.max_epochs)
        traces.extend({"outer_fold": int(fold), **point} for point in history)
        for stage, (model, threshold, epochs, (y_pred, decisions, _)) in results.items():
            checkpoint = args.output / f"{stage}-fold-{fold}.pt"
            count = sum(p.numel() for p in model.parameters())
            dimension = 2 * acoustic.shape[1] if stage == "m4" else 0
            torch.save({"weights": model.state_dict(), "labels": list(labels), "acoustic_dim": dimension,
                        "core": args.core, "preprocess": state, "threshold": threshold,
                        "epochs": epochs, "fold_version": version, "model_version": MODEL_VERSION}, checkpoint)
            saved = torch.load(checkpoint, map_location=device, weights_only=True)
            restored = MaskedCNN(len(saved["labels"]), saved["acoustic_dim"]).to(device)
            restored.load_state_dict(saved["weights"])
            reloaded = loader(samples, acoustic, rows.target.to_numpy(
                dtype=np.int64 if labels else np.float32), rows, np.flatnonzero(role == -1),
                saved["preprocess"], args.seed, False)
            new_pred, new_scores, _ = prediction(restored, reloaded, device, labels, saved["threshold"])
            np.testing.assert_array_equal(y_pred, new_pred)
            np.testing.assert_allclose(decisions, new_scores, rtol=1e-6, atol=1e-7)
            result = rows.loc[role == -1, ["sample_id", "pid", "variant_id"]].copy()
            predictions.append(result.assign(outer_fold=fold, task=args.task, model=stage,
                                             y_true=rows.loc[role == -1, "target"], y_pred=y_pred,
                                             decision_score=decisions, model_version=MODEL_VERSION,
                                             fold_version=version, run_version=RUN_VERSION,
                                             input_version=args.input_version))
            checks.append({"outer_fold": int(fold), "model": stage, "parameters": count,
                           "checkpoint_reload": True, "epochs": epochs, "test_rows": len(result)})
    path = args.output / "predictions.csv"
    pd.concat(predictions, ignore_index=True).to_csv(path, index=False)
    pd.DataFrame(traces).to_csv(args.output / "learning_curves.csv", index=False, na_rep="NA")
    recompute(path, args.output, args.seed)
    if args.reference:
        from src.models.evaluation import READ_IDS
        reference = pd.read_csv(args.reference, dtype=READ_IDS)
        reference = reference.loc[
            reference.task.eq(args.task) & reference.variant_id.eq(args.variant) &
            reference.model.eq(args.reference_model) & reference.outer_fold.isin(selected)]
        if reference.empty or not reference.fold_version.eq(version).all():
            raise ValueError("reference predictions must use the same task, variant and fold version")
        if not reference.input_version.eq(args.input_version).all():
            raise ValueError("reference predictions must use the same input version")
        comparison = args.output / "comparison"
        comparison.mkdir()
        matched = comparison / "predictions.csv"
        pd.concat([pd.read_csv(path, dtype=READ_IDS), reference], ignore_index=True).to_csv(matched, index=False)
        recompute(matched, comparison, args.seed)
    write_json(args.output / "run.json", {"input_version": args.input_version, "variant": args.variant,
               "seed": args.seed, "device": str(device), "fold_version": version, "task": args.task,
               "core_panel": args.core,
               "expected_outer_folds": len(available), "completed_outer_folds": [int(f) for f in selected],
               "torch_version": torch.__version__, "padding_invariance": True, "checkpoint_checks": checks,
               "logmel": provenance})


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "features", "dev-pids", "input-version"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("folds-root", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--logmel")
    source.add_argument("--logmel-by-pid")
    source.add_argument("--demo", action="store_true")
    parser.add_argument("--logmel-index")
    parser.add_argument("--allow-unindexed-logmel", action="store_true",
                        help="Use only for replaying historical native caches without an A index")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", default=1, type=int)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--reference-model", help="Defaults to M1 with the matching combination panel")
    parser.add_argument("--task", choices=["nrs", "ge4", "three"], default="ge4")
    parser.add_argument("--core", choices=CORE_COMBINATIONS, default="core_13")
    parser.add_argument("--variant", default="16k_full")
    parser.add_argument("--only-fold", type=int)
    parser.add_argument("--max-epochs", type=int, choices=range(1, 31), default=30, metavar="1–30")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if bool(args.logmel) != bool(args.logmel_index):
        parser.error("--logmel and --logmel-index must be supplied together")
    if args.allow_unindexed_logmel and not args.logmel_by_pid:
        parser.error("--allow-unindexed-logmel requires --logmel-by-pid")
    if args.reference_model is None:
        args.reference_model = f"m1_{CORE_COMBINATIONS[args.core]}"
    experiment(args)


if __name__ == "__main__":
    cli()
