"""Layer-wise linear probes (L0-L12) for frozen Wav2Vec2 and WavLM encoders."""
import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import subprocess
import time
import wave
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import transformers

from src.models.cohort import build_cohort, read_inputs
from src.models.estimators import fit_oof
from src.models.evaluation import evaluate, recompute
from src.models.folds import audit_folds, fold_version, make_folds
from src.models.panels import PANELS
from src.models.synthetic import generate

VERSION = "analysis-b-ssl-layers-1.0.0"
MODELS = {
    "m5": (
        "facebook/wav2vec2-base",
        "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8",
        "3249fe98bfc62fcbc26067f724716a6ec49d12c4728a2af1df659013905dff21",
        "4937977e24d12d1bba70cdce8709c3c04807a8e4ae8ddac4229c48c436ae99ae",
    ),
    "m7": (
        "microsoft/wavlm-base-plus",
        "4c66d4806a428f2e922ccfa1a962776e232d487b",
        "3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51",
        "fea6df1c2700a3954fc07e70588aecc9055eeb28db2ff57151a2db0d19180ed4",
    ),
}
MODEL_SEEDS = {"m5": 47, "m7": 49}
LAYERS = tuple(f"L{i}" for i in range(13))
FOLD = "86c68347ddd6793c4d029cd343c267c52505d59bb401657f9ffda54f66959ca6"
INPUT_DIGESTS = [
    "8627e8522d42b27b85a17112f66c1c779269ac270a8818798ce65797b5186495",
    "4498f8dc379091a8476dc7da561e1a6c0c067612d93e9aa5551fa2322730bd68",
    "3d7df9dd6d65717336cffefda462ed38b3385a3cad8a6582037c20ab9418c65b",
]
M1_REF_BA = 0.5933532670921633
L12_REF_BA = {"m5": 0.5777267710519665, "m7": 0.5349161555084956}
EXPECTED_COLD_PIDS = 20
EXPECTED_COLD_ROWS = 772
META_COLUMNS = ["sample_id", "pid", "variant_id", "target", "condition"]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def write_npz_atomic(dest, **arrays):
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(dest.name + ".partial")
    with temp.open("wb") as stream:
        np.savez(stream, **arrays)
    temp.replace(dest)
    marker = dest.with_suffix(".sha256")
    marker.write_text(digest(dest), encoding="utf-8")


def verify_sha256_file(dest):
    marker = dest.with_suffix(".sha256")
    return dest.is_file() and marker.is_file() and digest(dest) == marker.read_text(encoding="utf-8").strip()


def prepare(args):
    if args.smoke:
        directory = args.output / "fixture"
        generate(directory)
        manifest, features = read_inputs(directory / "manifest.csv", directory / "features.parquet")
        dev = (directory / "dev_pids.txt").read_text(encoding="utf-8").split()
    else:
        paths = [
            args.data / "manifest_tame.csv",
            args.data / "derived/tame_v1/16k_full/features.parquet",
            args.data / "dev_pids.txt",
        ]
        check([digest(p) for p in paths] == INPUT_DIGESTS, "input digest")
        manifest, features = read_inputs(*paths[:2])
        dev = paths[2].read_text(encoding="utf-8-sig").split()
    rows, _ = build_cohort(manifest, features, "16k_full", "ge4")
    if args.smoke:
        rows = rows.groupby(["pid", "target"]).head(1).copy().reset_index(drop=True)
        # Ensure synthetic evaluation includes both classes under condition == "cold".
        even_pid = rows["pid"].str.split("p").str[1].astype(int).mod(2).eq(0)
        rows.loc[even_pid & rows["target"].eq(0), "condition"] = "cold"
        rows["wav_path"] = rows.sample_id + ".wav"
        for index, row in rows.iterrows():
            time = np.arange(6400 + index) / 16000
            pcm = (10000 * np.sin(2 * np.pi * (150 + index) * time)).astype("<i2").tobytes()
            with wave.open(str(directory / row.wav_path), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(pcm)
            rows.loc[index, "pcm_hash"] = hashlib.sha1(pcm).hexdigest()
    rows, folds = make_folds(rows, dev, (0, 1), 42)
    if not args.smoke:
        check(fold_version(folds) == FOLD and len(rows) == 3542 and rows.pid.nunique() == 46, "frozen cohort")
    return rows, folds


def waveform(path, expected):
    with wave.open(str(path), "rb") as wav:
        check(wav.getparams()[:3] == (1, 2, 16000), "audio format")
        pcm = wav.readframes(wav.getnframes())
    check(hashlib.sha1(pcm).hexdigest() == expected, "PCM mismatch")
    signal = torch.tensor(np.frombuffer(pcm, dtype="<i2"), dtype=torch.float32) / 32768
    return (signal - signal.mean()) / torch.sqrt(signal.var(unbiased=False) + 1e-7)


def ensure_weights(args):
    for key, (repo, revision, weights_sha, config_sha) in MODELS.items():
        folder = args.weights / key
        folder.mkdir(parents=True, exist_ok=True)
        for filename, expected in [("config.json", config_sha), ("pytorch_model.bin", weights_sha)]:
            path = folder / filename
            if path.exists() and digest(path) == expected:
                print("Reuse weights", key, filename, flush=True)
                continue
            temp = path.with_suffix(".partial")
            print("Download", key, filename, flush=True)
            subprocess.run(
                [
                    "curl", "-q", "-fL", "--retry", "3", "--connect-timeout", "30",
                    "-o", str(temp), f"https://huggingface.co/{repo}/resolve/{revision}/{filename}",
                ],
                check=True,
            )
            check(digest(temp) == expected, f"checkpoint digest {key} {filename}")
            temp.replace(path)


def load_encoder(folder, name):
    _, _, weights_sha, config_sha = MODELS[name]
    check(
        digest(folder / "config.json") == config_sha
        and digest(folder / "pytorch_model.bin") == weights_sha,
        f"checkpoint fingerprint {name}",
    )
    encoder, info = transformers.AutoModel.from_pretrained(
        folder, local_files_only=True, output_loading_info=True, weights_only=True
    )
    check(not info["missing_keys"] and not info["mismatched_keys"], f"incomplete encoder {name}")
    return encoder


def build_encoder(name, args):
    if args.tiny:
        torch.manual_seed(MODEL_SEEDS[name])
        classes = {"m5": transformers.Wav2Vec2Config, "m7": transformers.WavLMConfig}
        tiny = classes[name](
            hidden_size=32,
            num_attention_heads=2,
            num_hidden_layers=12,
            intermediate_size=64,
            conv_dim=(16,) * 7,
            num_conv_pos_embedding_groups=2,
        )
        return transformers.AutoModel.from_config(tiny)
    return load_encoder(args.weights / name, name)


def model_cache_meta(name, args):
    repo, revision, weights_sha, config_sha = MODELS[name]
    return {
        "package": VERSION,
        "model": name,
        "repo": repo,
        "revision": revision,
        "weights_sha256": weights_sha,
        "config_sha256": config_sha,
        "tiny": bool(args.tiny),
        "pooling": "hidden_states_L0_L12_mean_std",
        "layers": list(LAYERS),
        "dim": 64 if args.tiny else 1536,
    }


def load_cached_npz(path, expected_sample_ids, expected_meta):
    if not verify_sha256_file(path):
        return None
    with np.load(path, allow_pickle=False) as data:
        stored_ids = data["sample_ids"].astype(str).tolist()
        stored_layers = data["layers"].astype(str).tolist()
        stored_meta = json.loads(str(data["model_meta_json"].item()))
        if stored_ids != expected_sample_ids or stored_layers != list(LAYERS) or stored_meta != expected_meta:
            return None
        features = np.asarray(data["features"], dtype=np.float32)
        max_diff = float(np.asarray(data["max_l12_last_diff"]).item())
    check(features.shape == (len(expected_sample_ids), len(LAYERS), expected_meta["dim"]), "cached feature shape")
    check(np.isfinite(features).all(), "cached features non-finite")
    return features, max_diff


@torch.inference_mode()
def extract_batch(encoder, batch_rows, name, root, device, expected_dim):
    vectors = np.empty((len(batch_rows), len(LAYERS), expected_dim), dtype=np.float32)
    max_diff = 0.0
    for i, row in enumerate(batch_rows.itertuples()):
        signal = waveform(root / row.wav_path, row.pcm_hash)
        out = encoder(signal[None].to(device), output_hidden_states=True)
        hidden_states = out.hidden_states
        check(hidden_states is not None and len(hidden_states) == len(LAYERS), f"{name}: expected 13 hidden states")
        diff = float((hidden_states[12] - out.last_hidden_state).abs().max().item())
        check(diff <= 1e-6, f"{name}: L12 != last_hidden_state ({diff})")
        if diff > max_diff:
            max_diff = diff
        for layer_idx, state in enumerate(hidden_states):
            hidden = state[0]
            pooled = torch.cat([hidden.mean(0), hidden.std(0, unbiased=False)])
            vectors[i, layer_idx] = pooled.cpu().numpy().astype(np.float32, copy=False)
        if i % 200 == 0:
            print(f"{name} batch row {i + 1}/{len(batch_rows)}", flush=True)
    check(np.isfinite(vectors).all(), f"{name}: non-finite extracted features")
    return vectors, max_diff


def extract_all_layers(rows, name, args, stage, cache_root):
    sample_ids = rows["sample_id"].astype(str).tolist()
    meta = model_cache_meta(name, args)
    meta_json = json.dumps(meta, sort_keys=True)
    expected_dim = meta["dim"]
    root = args.output / "fixture" if args.smoke else args.data

    summary_path = None
    batch_dir = None
    batch_key = sha256_text(json.dumps([meta, sample_ids], sort_keys=True))[:16]
    if cache_root is not None:
        summary_path = cache_root / "features" / stage / f"{name}_layers_L0_L12.npz"
        batch_dir = cache_root / "batches" / stage
        cached = load_cached_npz(summary_path, sample_ids, meta)
        if cached is not None:
            features, max_diff = cached
            print(f"Resume summary cache {name} ({summary_path.name})", flush=True)
            cache_info = {
                "file": f"features/{stage}/{summary_path.name}",
                "shape": list(features.shape),
                "dtype": str(features.dtype),
                "sha256": digest(summary_path),
                "max_l12_last_diff": max_diff,
                "resumed_summary": True,
            }
            return features, max_diff, cache_info

    encoder = None
    chunks = []
    max_diff = 0.0
    batch_paths = []
    resumed_batches = 0
    computed_batches = 0
    try:
        for start in range(0, len(rows), args.batch_size):
            end = min(start + args.batch_size, len(rows))
            batch_rows = rows.iloc[start:end]
            batch_ids = batch_rows["sample_id"].astype(str).tolist()
            bpath = None
            if batch_dir is not None:
                bpath = batch_dir / f"{name}_{batch_key}_b{start:04d}_{end:04d}.npz"
                batch_paths.append(bpath)
                loaded = load_cached_npz(bpath, batch_ids, meta)
                if loaded is not None:
                    chunk, chunk_diff = loaded
                    resumed_batches += 1
                    print(f"Resume batch {name} [{start}:{end}]", flush=True)
                    chunks.append(chunk)
                    max_diff = max(max_diff, chunk_diff)
                    continue
            if encoder is None:
                encoder = build_encoder(name, args).eval().requires_grad_(False).to(args.device)
            print(f"Extract batch {name} [{start}:{end}] / {len(rows)}", flush=True)
            chunk, chunk_diff = extract_batch(encoder, batch_rows, name, root, args.device, expected_dim)
            computed_batches += 1
            if bpath is not None:
                write_npz_atomic(
                    bpath,
                    features=chunk,
                    sample_ids=np.asarray(batch_ids),
                    layers=np.asarray(LAYERS),
                    max_l12_last_diff=np.asarray(chunk_diff, dtype=np.float64),
                    model_meta_json=np.asarray(meta_json),
                )
            chunks.append(chunk)
            max_diff = max(max_diff, chunk_diff)
    finally:
        if encoder is not None:
            del encoder
            if args.device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    features = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
    check(features.shape == (len(rows), len(LAYERS), expected_dim) and np.isfinite(features).all(), f"{name}: invalid full matrix")
    cache_info = {
        "file": None,
        "shape": list(features.shape),
        "dtype": str(features.dtype),
        "sha256": None,
        "max_l12_last_diff": max_diff,
        "resumed_summary": False,
        "resumed_batches": resumed_batches,
        "computed_batches": computed_batches,
    }
    if summary_path is not None:
        write_npz_atomic(
            summary_path,
            features=features,
            sample_ids=np.asarray(sample_ids),
            layers=np.asarray(LAYERS),
            max_l12_last_diff=np.asarray(max_diff, dtype=np.float64),
            model_meta_json=np.asarray(meta_json),
        )
        check(verify_sha256_file(summary_path), f"{name}: summary cache verification failed")
        cache_info["file"] = f"features/{stage}/{summary_path.name}"
        cache_info["sha256"] = digest(summary_path)
        for bpath in batch_paths:
            for p in (bpath, bpath.with_suffix(".sha256")):
                if p.exists():
                    p.unlink()
    return features, max_diff, cache_info


def cached_fold(probe_dir, key, compute):
    if probe_dir is None:
        return compute()
    probe_dir.mkdir(parents=True, exist_ok=True)
    dest = probe_dir / f"{key}.parquet"
    marker = dest.with_suffix(".sha256")
    if dest.exists() and marker.exists() and digest(dest) == marker.read_text(encoding="utf-8").strip():
        return pd.read_parquet(dest)
    frame = compute()
    temp = dest.with_name(dest.name + ".partial")
    frame.to_parquet(temp, index=False)
    temp.replace(dest)
    marker.write_text(digest(dest), encoding="utf-8")
    return frame


_WORKER_STATE = {}


def _init_probe_worker(meta_rows, folds, features_or_path, name, probe_dir):
    torch.set_num_threads(1)
    if isinstance(features_or_path, (str, Path)):
        with np.load(features_or_path, allow_pickle=False) as data:
            features = np.asarray(data["features"], dtype=np.float32)
    else:
        features = features_or_path
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        meta_rows=meta_rows,
        folds=folds,
        features=features,
        name=name,
        probe_dir=Path(probe_dir) if probe_dir is not None else None,
    )


def _run_probe_task(layer_idx, fold):
    t0 = time.perf_counter()
    state = _WORKER_STATE
    name = state["name"]
    layer_name = LAYERS[layer_idx]
    features = state["features"]
    dim = features.shape[2]
    cols = [f"{name}_{layer_name}_{j}" for j in range(dim)]
    layer_df = pd.DataFrame(features[:, layer_idx, :], columns=cols)
    table = pd.concat([state["meta_rows"], layer_df], axis=1)
    model_key = f"m1_{name}_{layer_name}"
    folds = state["folds"]
    probe_dir = state["probe_dir"]

    def fit():
        params = []
        part = fit_oof(
            table,
            folds[folds.outer_fold.eq(fold)],
            (0, 1),
            "ge4",
            42,
            {model_key: model_key},
            output=params,
            feature_panels={model_key: cols},
        )
        part["params"] = json.dumps(params[0], sort_keys=True)
        return part

    part = cached_fold(probe_dir, f"{model_key}_fold{fold}", fit)
    info = json.loads(part["params"].iloc[0])
    elapsed = time.perf_counter() - t0
    if probe_dir is not None:
        return layer_idx, fold, elapsed, float(info["inner_metric"]), float(info["C"]), None
    return layer_idx, fold, elapsed, float(info["inner_metric"]), float(info["C"]), part


def resolve_workers(requested, smoke):
    if requested < 0:
        raise ValueError("--workers must be >= 0")
    if requested > 0:
        return requested
    if smoke:
        return 1
    return max(1, min(os.cpu_count() or 1, 10))


def probe_model_layers(name, meta_rows, folds, features, summary_path, probe_dir, workers):
    fold_ids = [int(f) for f in sorted(folds.outer_fold.unique())]
    total = len(LAYERS) * len(fold_ids)
    loaded = {}
    pending = []

    for layer_idx, layer_name in enumerate(LAYERS):
        model_key = f"m1_{name}_{layer_name}"
        for fold in fold_ids:
            if probe_dir is not None:
                dest = probe_dir / f"{model_key}_fold{fold}.parquet"
                if verify_sha256_file(dest):
                    loaded[(layer_idx, fold)] = pd.read_parquet(dest)
                    continue
            pending.append((layer_idx, fold))

    resumed_count = len(loaded)
    pending_count = len(pending)
    print(
        f"[{name} probe] total={total} folds | resumed={resumed_count} | pending={pending_count} | workers={workers}",
        flush=True,
    )

    if pending_count > 0:
        t_start = time.perf_counter()
        done_now = 0
        if workers == 1 or pending_count == 1:
            features_source = features
            _init_probe_worker(meta_rows, folds, features_source, name, probe_dir)
            try:
                for layer_idx, fold in pending:
                    li, f, elapsed, inner_ba, c_val, part = _run_probe_task(layer_idx, fold)
                    if probe_dir is not None:
                        model_key = f"m1_{name}_{LAYERS[li]}"
                        loaded[(li, f)] = pd.read_parquet(probe_dir / f"{model_key}_fold{f}.parquet")
                    else:
                        loaded[(li, f)] = part
                    done_now += 1
                    wall = time.perf_counter() - t_start
                    eta = (wall / done_now) * (pending_count - done_now)
                    pct = 100.0 * (resumed_count + done_now) / total
                    print(
                        f"[{name} probe {resumed_count + done_now}/{total} | {pct:5.1f}%] "
                        f"{LAYERS[li]}_fold{f} done (inner_ba={inner_ba:.4f}, C={c_val:g}, {elapsed:.1f}s) | "
                        f"wall {wall / 60:.1f}m, ETA ~{eta / 60:.1f}m",
                        flush=True,
                    )
            finally:
                _WORKER_STATE.clear()
        else:
            features_source = str(summary_path) if summary_path is not None and summary_path.is_file() else features
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=ctx,
                initializer=_init_probe_worker,
                initargs=(meta_rows, folds, features_source, name, str(probe_dir) if probe_dir is not None else None),
            ) as executor:
                futures = [executor.submit(_run_probe_task, li, f) for li, f in pending]
                for future in as_completed(futures):
                    li, f, elapsed, inner_ba, c_val, part = future.result()
                    if probe_dir is not None:
                        model_key = f"m1_{name}_{LAYERS[li]}"
                        loaded[(li, f)] = pd.read_parquet(probe_dir / f"{model_key}_fold{f}.parquet")
                    else:
                        loaded[(li, f)] = part
                    done_now += 1
                    wall = time.perf_counter() - t_start
                    eta = (wall / done_now) * (pending_count - done_now)
                    pct = 100.0 * (resumed_count + done_now) / total
                    print(
                        f"[{name} probe {resumed_count + done_now}/{total} | {pct:5.1f}%] "
                        f"{LAYERS[li]}_fold{f} done (inner_ba={inner_ba:.4f}, C={c_val:g}, {elapsed:.1f}s) | "
                        f"wall {wall / 60:.1f}m, ETA ~{eta / 60:.1f}m",
                        flush=True,
                    )

    layer_preds = {}
    layer_params = {}
    all_parts = []
    all_choices = []
    for layer_idx, layer_name in enumerate(LAYERS):
        parts = []
        fold_choices = []
        for fold in fold_ids:
            part = loaded[(layer_idx, fold)].copy()
            fold_choices.append(json.loads(part.pop("params").iloc[0]))
            parts.append(part)
        combined_layer = pd.concat(parts, ignore_index=True)
        combined_layer["model"] = f"{name}_{layer_name}"
        layer_preds[layer_name] = combined_layer
        layer_params[layer_name] = {int(c["outer_fold"]): c for c in fold_choices}
        all_parts.append(combined_layer)
        all_choices.extend(fold_choices)
    return all_parts, all_choices, layer_preds, layer_params


def fit_model_by_fold(table, folds, model_key, panel_cols, probe_dir, choices):
    parts = []
    panels = {model_key: panel_cols}
    resumed = 0
    for fold in sorted(folds.outer_fold.unique()):
        dest = probe_dir / f"{model_key}_fold{fold}.parquet" if probe_dir is not None else None
        hit = dest is not None and verify_sha256_file(dest)
        if hit:
            resumed += 1

        def fit():
            params = []
            part = fit_oof(
                table,
                folds[folds.outer_fold.eq(fold)],
                (0, 1),
                "ge4",
                42,
                {model_key: model_key},
                output=params,
                feature_panels=panels,
            )
            part["params"] = json.dumps(params[0], sort_keys=True)
            return part

        part = cached_fold(probe_dir, f"{model_key}_fold{fold}", fit).copy()
        choices.append(json.loads(part.pop("params").iloc[0]))
        parts.append(part)
    print(f"[{model_key}] done (5 folds, resumed={resumed})", flush=True)
    return pd.concat(parts, ignore_index=True)


def select_comparisons(paired, reference_model, target_models):
    """Extract BA(model) - BA(reference_model) with sign/CI flipped when lexicographically reversed."""
    selected = []
    for target in target_models:
        fwd = paired.loc[paired["reference_model"].eq(reference_model) & paired["model"].eq(target)]
        rev = paired.loc[paired["reference_model"].eq(target) & paired["model"].eq(reference_model)]
        if len(fwd) == 1:
            row = fwd.iloc[0]
            selected.append(
                {
                    "task": str(row["task"]),
                    "metric": str(row["metric"]),
                    "reference_model": reference_model,
                    "model": target,
                    "n_pids": int(row["n_pids"]),
                    "difference": float(row["difference"]),
                    "ci_low": float(row["ci_low"]),
                    "ci_high": float(row["ci_high"]),
                    "bootstrap_valid": int(row["bootstrap_valid"]),
                    "bootstrap_requested": int(row["bootstrap_requested"]),
                }
            )
        elif len(rev) == 1:
            row = rev.iloc[0]
            selected.append(
                {
                    "task": str(row["task"]),
                    "metric": str(row["metric"]),
                    "reference_model": reference_model,
                    "model": target,
                    "n_pids": int(row["n_pids"]),
                    "difference": float(-row["difference"]),
                    "ci_low": float(-row["ci_high"]),
                    "ci_high": float(-row["ci_low"]),
                    "bootstrap_valid": int(row["bootstrap_valid"]),
                    "bootstrap_requested": int(row["bootstrap_requested"]),
                }
            )
        else:
            raise ValueError(f"missing unique paired comparison: {target} vs {reference_model}")
    return selected


def cold_both_classes_ids(rows):
    cold = rows.loc[rows["condition"].astype(str).eq("cold")]
    support = cold.groupby("pid")["target"].nunique()
    pids = support.index[support.eq(2)]
    subset = cold.loc[cold["pid"].isin(pids)]
    return subset["sample_id"].astype(str).tolist(), int(len(pids)), int(len(subset))


def evaluate_and_verify(combined, out_dir, expected_models, expected_rows):
    out_dir.mkdir(parents=True, exist_ok=True)
    first, differences = evaluate(combined, seed=42, replicates=2000)
    pred_path = out_dir / "predictions.csv"
    combined.to_csv(pred_path, index=False)
    second = recompute(pred_path, out_dir, seed=42)
    pd.testing.assert_frame_equal(first, second, check_dtype=False, atol=1e-12, rtol=0)
    paired = pd.read_csv(out_dir / "model_differences.csv")
    pd.testing.assert_frame_equal(differences, paired, check_dtype=False, atol=1e-12, rtol=0)
    n_models = len(expected_models)
    check(len(second) == n_models, f"expected {n_models} model metrics, got {len(second)}")
    check(len(combined) == n_models * expected_rows, "prediction row count mismatch")
    check(len(paired) == n_models * (n_models - 1) // 2, "paired comparison count mismatch")
    check(paired["bootstrap_valid"].eq(2000).all(), "invalid bootstrap replicates")
    return second, paired


def run(args, receipt):
    torch.set_num_threads(1)
    receipt.update(
        numpy=np.__version__,
        pandas=pd.__version__,
        sklearn=sklearn.__version__,
        scipy=scipy.__version__,
        cuda=torch.version.cuda,
    )
    if args.device == "cuda":
        receipt["gpu"] = torch.cuda.get_device_name()
        probe = torch.ones((8, 8), device="cuda")
        check((probe @ probe).sum().item() == 512, "GPU test")
    torch.manual_seed(42)

    rows, folds = prepare(args)
    audit = audit_folds(rows, folds, (0, 1))
    audit.to_csv(args.output / "audit.csv", index=False)
    folds.to_csv(args.output / "folds.csv", index=False)
    receipt.update(
        fold_version=fold_version(folds),
        pids=int(rows.pid.nunique()),
        samples=int(len(rows)),
        folds=int(folds.outer_fold.nunique()),
        overlaps={k: int(v) for k, v in audit.filter(like="overlap").sum().to_dict().items()},
    )
    check(receipt["folds"] == 5 and not any(receipt["overlaps"].values()), "fold audit")

    if args.preflight:
        receipt["step"] = "PCM"
        for row in rows.itertuples():
            waveform(args.data / row.wav_path, row.pcm_hash)
        receipt["pcm_verified"] = len(rows)
        return

    if not args.smoke:
        receipt["step"] = "PCM"
        for row in rows.itertuples():
            waveform(args.data / row.wav_path, row.pcm_hash)
        receipt["pcm_verified"] = len(rows)

    if not args.tiny:
        receipt["step"] = "weights"
        ensure_weights(args)

    stage = receipt["stage"]
    cache_root = args.cache
    probe_dir = None
    if cache_root is not None:
        sample_ids_sha = sha256_text("\n".join(rows["sample_id"].astype(str).tolist()))
        probe_key = sha256_text(
            json.dumps([VERSION, receipt["fold_version"], sample_ids_sha, receipt["config_sha256"], args.tiny])
        )[:16]
        probe_dir = cache_root / "probes" / stage / probe_key
        probe_dir.mkdir(parents=True, exist_ok=True)

    choices = []
    predictions = []
    workers = resolve_workers(args.workers, args.smoke)
    receipt["workers"] = int(workers)

    # Phase 1: Extract all models' 13-layer features on GPU first and release VRAM.
    extracted_features = {}
    feature_cache = {}
    max_diffs = {}
    for name in MODELS:
        receipt["step"] = f"extract_{name}"
        features, max_diff, cache_info = extract_all_layers(rows, name, args, stage, cache_root)
        extracted_features[name] = features
        feature_cache[name] = cache_info
        max_diffs[name] = max_diff
        print(f"[{name} extract] ready shape={list(features.shape)} resumed_summary={cache_info['resumed_summary']}", flush=True)

    # Phase 2: Baseline M1 + concurrent CPU layer probes (strictly reusing existing cache keys).
    receipt["step"] = "M1"
    m1_pred = fit_model_by_fold(rows, folds, "m1_comb_37", list(PANELS["comb_37"]), probe_dir, choices)
    predictions.append(m1_pred)

    nested_selection = {}
    meta_rows = rows[META_COLUMNS].reset_index(drop=True)

    for name in MODELS:
        receipt["step"] = f"probe_{name}"
        summary_path = (cache_root / "features" / stage / f"{name}_layers_L0_L12.npz") if cache_root is not None else None
        model_parts, model_choices, layer_preds, layer_params = probe_model_layers(
            name, meta_rows, folds, extracted_features[name], summary_path, probe_dir, workers
        )
        predictions.extend(model_parts)
        choices.extend(model_choices)
        # Drop in-memory tensor reference once all 65 folds for this model are done.
        extracted_features[name] = None

        # Nested-CV automatic layer selection using outer-train inner-CV BA only.
        nested_parts = []
        fold_records = []
        for fold in sorted(folds.outer_fold.unique()):
            fold = int(fold)
            best_layer = None
            best_inner = -np.inf
            best_info = None
            for layer_idx, layer_name in enumerate(LAYERS):
                info = layer_params[layer_name][fold]
                inner_ba = float(info["inner_metric"])
                if inner_ba > best_inner + 1e-12:
                    best_inner = inner_ba
                    best_layer = layer_name
                    best_info = (layer_idx, info)
            chosen_idx, chosen_info = best_info
            chosen_df = layer_preds[best_layer]
            fold_pred = chosen_df.loc[chosen_df["outer_fold"].eq(fold)].copy()
            fold_pred["model"] = f"{name}_nested_layer"
            nested_parts.append(fold_pred)
            fold_records.append(
                {
                    "outer_fold": fold,
                    "selected_layer": best_layer,
                    "layer_index": int(chosen_idx),
                    "inner_ba": float(chosen_info["inner_metric"]),
                    "C": float(chosen_info["C"]),
                    "threshold": float(chosen_info["threshold"]),
                }
            )
        predictions.append(pd.concat(nested_parts, ignore_index=True))
        nested_selection[name] = fold_records

    receipt["feature_cache"] = feature_cache
    receipt["nested_layer_selection"] = nested_selection

    expected_models = (
        ["m1_comb_37"]
        + [f"{name}_{layer}" for name in MODELS for layer in LAYERS]
        + [f"{name}_nested_layer" for name in MODELS]
    )
    receipt["step"] = "recompute"
    combined = pd.concat(predictions, ignore_index=True)
    completed = combined.groupby("model").outer_fold.nunique().to_dict()
    receipt["completed_folds"] = {k: int(v) for k, v in completed.items()}
    check(
        set(completed) == set(expected_models) and all(v == 5 for v in completed.values()),
        "OOF coverage mismatch",
    )

    metrics, paired = evaluate_and_verify(combined, args.output, expected_models, len(rows))
    pd.DataFrame(choices).to_csv(args.output / "parameters.csv", index=False)

    # Cold subset (both classes present within each PID), no re-tuning.
    receipt["step"] = "cold_subset"
    cold_ids, cold_pids, cold_rows = cold_both_classes_ids(rows)
    if not args.smoke:
        check(cold_pids == EXPECTED_COLD_PIDS and cold_rows == EXPECTED_COLD_ROWS, "cold subset cohort mismatch")
    cold_combined = combined.loc[combined["sample_id"].astype(str).isin(cold_ids)].copy()
    cold_metrics, cold_paired = evaluate_and_verify(
        cold_combined, args.output / "cold_subset", expected_models, cold_rows
    )
    receipt["cold_subset"] = {"n_pids": cold_pids, "n_rows": cold_rows}

    non_m1 = [m for m in expected_models if m != "m1_comb_37"]
    receipt["metrics"] = metrics.to_dict("records")
    receipt["differences_vs_m1"] = select_comparisons(paired, "m1_comb_37", non_m1)
    receipt["differences_vs_l12"] = {
        name: select_comparisons(paired, f"{name}_L12", [f"{name}_{layer}" for layer in LAYERS[:-1]] + [f"{name}_nested_layer"])
        for name in MODELS
    }
    receipt["cold_metrics"] = cold_metrics.to_dict("records")
    receipt["cold_differences_vs_m1"] = select_comparisons(cold_paired, "m1_comb_37", non_m1)
    receipt["cold_differences_vs_l12"] = {
        name: select_comparisons(cold_paired, f"{name}_L12", [f"{name}_{layer}" for layer in LAYERS[:-1]] + [f"{name}_nested_layer"])
        for name in MODELS
    }

    # Anchor checks
    score_map = metrics.set_index("model")["value"].to_dict()
    m1_ba = float(score_map["m1_comb_37"])
    m1_diff = abs(m1_ba - M1_REF_BA)
    if not args.smoke:
        check(m1_diff < 1e-12, f"M1 anchor mismatch: {m1_ba} vs {M1_REF_BA}")
    l12_checks = {}
    for name, ref_ba in L12_REF_BA.items():
        obs = float(score_map[f"{name}_L12"])
        abs_diff = abs(obs - ref_ba)
        l12_checks[name] = {
            "observed": obs,
            "reference": ref_ba,
            "abs_diff": abs_diff,
            "within_0.005": bool(abs_diff <= 0.005),
        }
        print(f"Anchor {name}_L12: observed={obs:.6f} ref={ref_ba:.6f} diff={abs_diff:.6f}", flush=True)
    receipt["anchor_checks"] = {
        "m1_comb_37": {
            "observed": m1_ba,
            "reference": M1_REF_BA,
            "abs_diff": m1_diff,
            "passed": bool(True if args.smoke else m1_diff < 1e-12),
            "enforced": bool(not args.smoke),
        },
        "l12_equals_last_hidden_state": {
            "max_diff": max_diffs,
            "tolerance": 1e-6,
            "passed": bool(all(v <= 1e-6 for v in max_diffs.values())),
        },
        "l12_vs_v101": l12_checks,
    }


def collect_artifacts(output_dir):
    artifacts = {}
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.suffix in {".csv", ".png"}:
            rel = path.relative_to(output_dir).as_posix()
            artifacts[rel] = digest(path)
    return artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--cache", type=Path, default=Path(os.environ["SSL_CACHE"]) if os.environ.get("SSL_CACHE") else None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=600)
    parser.add_argument("--workers", type=int, default=0, help="parallel CPU probe workers (0=auto, max 10)")
    stage_group = parser.add_mutually_exclusive_group()
    stage_group.add_argument("--smoke", action="store_true")
    stage_group.add_argument("--preflight", action="store_true")
    parser.add_argument("--tiny", action="store_true", help="random reduced encoders for smoke only")
    args = parser.parse_args()
    if args.tiny and not args.smoke:
        parser.error("--tiny requires --smoke")
    if not args.smoke and not args.data:
        parser.error("--data is required")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.workers < 0:
        parser.error("--workers must be >= 0")
    args.output.mkdir(parents=True, exist_ok=False)

    config = {
        "tiny": args.tiny,
        "models": {k: list(v) for k, v in MODELS.items()},
        "layers": list(LAYERS),
        "seed": 42,
        "model_seeds": MODEL_SEEDS,
        "pooling": "hidden_states_L0_L12_mean_std",
        "task": "ge4",
        "batch_size": args.batch_size,
    }
    receipt = {
        "package": VERSION,
        "config": config,
        "device": args.device,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "transformers": transformers.__version__,
        "stage": "smoke" if args.smoke else "preflight" if args.preflight else "formal",
        "input_version": "synthetic-b-v1" if args.smoke else "tame-frozen-v1",
        "config_sha256": sha256_text(json.dumps(config, sort_keys=True)),
        "step": "inputs",
        "exit_code": 1,
    }
    try:
        run(args, receipt)
        receipt.update(exit_code=0, step="complete")
    except Exception as error:
        receipt["error_type"] = type(error).__name__
        raise
    finally:
        receipt["artifacts"] = collect_artifacts(args.output)
        (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
