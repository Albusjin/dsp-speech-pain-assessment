"""Versioned analysis inputs and strict one-to-one feature joins."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.panels import BREATH, CORE, MFCC

KEY = "sample_id"
PCM_KEYS = ["pcm_hash", "recording_id"]
FLAGS = ("audio_cutout", "no_assigned_sentence", "rating_copied",
         "no_pain_rating", "audible_breath", "speech_error", "external_disturbance")
BATCH = ["pid", "hand", "condition", "rating_block_id"]
MANIFEST = (KEY, "pid", "dataset", "task_type", "sr", "duration_sec",
            "quality_ok", "action_label", "pain_score_raw", "rating_source", "rating_source_id",
            *BATCH[1:], *PCM_KEYS, *FLAGS)
FEATURES = (KEY, "pid", "dataset", "variant_id", "analysis_sr",
            "extractor_version", "config_hash", "feature_status", "speech_frames")
TASKS = {
    "nrs": (),
    "ge4": (0, 1),
    "three": (0, 1, 2),
    "legacy_ge1": (0, 1),
    "legacy_four": (0, 1, 2, 3),
}
VARIANTS = {"16k_full": 16000, "16k_lp35": 16000, "8k_lp35": 8000}
SILENT_FEATURES = {"silence", "no_speech", "all_zero_or_constant"}
PARTIAL_FEATURES = {"no_voiced_frames", "insufficient_cycles_lt10", "clipped_gt_0.1pct"}


def require(frame, columns, name):
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name}: missing columns {', '.join(missing)}")


def nonempty(frame, columns, name):
    for col in columns:
        values = frame[col].astype("string")
        if (values.isna() | values.str.strip().eq("")).any():
            raise ValueError(f"{name}: empty {col}")


def unique(frame, columns, name):
    if frame.duplicated(columns).any():
        raise ValueError(f"{name}: duplicate key {columns}")


def bool_column(frame, col):
    parsed = frame[col].astype("string").str.lower().map({"true": True, "false": False})
    if parsed.isna().any():
        raise ValueError(f"manifest: {col} must be True or False")
    return parsed.astype(bool)


def check_sources(frame):
    for col in PCM_KEYS:
        if frame.groupby(col)["pid"].nunique().gt(1).any():
            raise ValueError(f"cross-PID source leakage: {col}")


def read_inputs(manifest_path, features_path):
    # Read IDs as strings even when a producer uses numeric-looking tokens.
    source = {col: "string" for col in (KEY, "pid", "uttid", "rating_block_id",
                                      "rating_source_id", *PCM_KEYS)}
    source.update(prompt_id="string", hand="string")
    manifest = pd.read_csv(manifest_path, dtype=source, keep_default_na=False, na_values={
        col: ["", "NA", "None"] for col in ("pain_score_raw", "pain_score_revised", "pain_score", "action_label", "pain_binary_ge4", "pain_class_3")
    })
    return manifest, read_features(features_path)


def read_features(path):
    """A writes one Parquet table per variant, alongside non-Parquet artifacts."""
    path = Path(path)
    partitions = [path / variant / "features.parquet" for variant in VARIANTS]
    partitions = [part for part in partitions if part.is_file()]
    if not partitions:
        single = path / "features.parquet"
        return pd.read_parquet(single if single.is_file() else path)
    tables = []
    for part in partitions:
        table = pd.read_parquet(part)
        require(table, ("variant_id",), "feature partition")
        if not table.variant_id.eq(part.parent.name).fillna(False).all():
            raise ValueError(f"features: variant_id differs from partition {part.parent.name}")
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def usable_feature_status(status):
    return status == "ok" or set(status.split(";")) <= PARTIAL_FEATURES


def canonical_dataset(dataset):
    return "self_collected" if dataset == "self_zh" else dataset


def calibration_anchors(rows):
    return rows.calibration_role.isin(["anchor", "warm_zero_candidate", "zh_calibration"])


def adapt_manifest(manifest):
    require(manifest, MANIFEST, "manifest")
    manifest = manifest.drop(columns=list(set(manifest) & set(CORE | MFCC | BREATH))).copy()
    if "uttid" not in manifest:
        if "prompt_id" not in manifest:
            raise ValueError("manifest: missing columns uttid or prompt_id (UTTID)")
        manifest["uttid"] = manifest["prompt_id"]
    if "pain_score_revised" not in manifest:
        if "pain_score" not in manifest:
            raise ValueError("manifest: missing columns pain_score_revised or pain_score (TAME revised NRS)")
        manifest["pain_score_revised"] = manifest["pain_score"]
    if "foreground_disturbance" not in manifest:
        if "noise_relation" not in manifest and "exclusion_reason" not in manifest:
            raise ValueError("manifest: missing foreground_disturbance or A noise_relation/exclusion_reason")
        foreground = pd.Series(False, index=manifest.index)
        if "noise_relation" in manifest:
            foreground = bool_column(manifest, "external_disturbance") & manifest.noise_relation.astype(
                "string").str.contains("foreground|overlap", case=False, na=False)
        if "exclusion_reason" in manifest:
            foreground |= manifest.exclusion_reason.astype("string").str.contains(
                r"(?:^|;)foreground_external_disturbance(?:;|$)", na=False)
        manifest["foreground_disturbance"] = foreground
    manifest["dataset"] = manifest.dataset.map(canonical_dataset)
    return manifest


def check_rating_links(manifest):
    direct = manifest.loc[manifest.dataset.eq("tame_pain") & manifest.rating_source.eq("direct_block")]
    columns = ["pid", "condition", "hand", "rating_block_id", "pain_score_revised"]
    source = manifest.set_index(KEY)
    # A can send a bounded handoff sample without every referenced provenance row.
    linked = direct.loc[direct.rating_source_id.isin(source.index)]
    found = source.loc[linked.rating_source_id].reset_index(drop=True)
    expected = linked[columns].reset_index(drop=True)
    checks = found[columns].eq(expected).fillna(False)
    if not checks.all().all() or not found.uttid.astype(str).isin(["99999", "99999.0"]).all():
        raise ValueError("manifest: direct TAME rating_source_id disagrees with its 99999 scoring batch")


def check_supplied_labels(manifest, score):
    expected = {
        "pain_binary_ge4": score.ge(4).astype(float).where(score.notna()),
        "pain_class_3": pd.Series(np.searchsorted([4, 7], score, side="right"),
                                 index=score.index, dtype=float).where(score.notna()),
    }
    for col, target in expected.items():
        if col in manifest:
            supplied = pd.to_numeric(manifest[col], errors="raise")
            match = supplied.eq(target) | (supplied.isna() & target.isna())
            if not match.all():
                raise ValueError(f"manifest: {col} disagrees with the 4/7 score boundaries")


def build_cohort(manifest, features, variant="16k_full", task="nrs",
                 dataset="tame_pain", recording="sentence"):
    require(features, FEATURES, "features")
    if task not in TASKS:
        raise ValueError(f"unknown task: {task}")
    manifest = adapt_manifest(manifest)
    features = features.copy()
    features["dataset"] = features.dataset.map(canonical_dataset)
    dataset = canonical_dataset(dataset)
    nonempty(manifest, [KEY, "pid", "dataset", "task_type", "uttid", "recording_id"], "manifest")
    nonempty(features, [KEY, "pid", "dataset", "variant_id", "extractor_version",
                        "config_hash", "feature_status"], "features")
    unique(manifest, [KEY], "manifest")
    unique(features, [KEY, "variant_id"], "features")
    readable = manifest.loc[bool_column(manifest, "quality_ok")]
    nonempty(readable, ["pcm_hash"], "physically readable manifest")
    if readable.pcm_hash.isin(["missing_wav", "unreadable"]).any():
        raise ValueError("manifest: readable WAV has an unavailable PCM hash")
    check_sources(readable)
    source_sr = pd.to_numeric(readable.sr, errors="raise")
    if (~np.isfinite(source_sr) | source_sr.le(0) | source_sr.mod(1).ne(0)).any():
        raise ValueError("manifest: sr of a readable WAV must be a positive integer")
    if not manifest[["pid", "dataset"]].groupby("pid")["dataset"].nunique().eq(1).all():
        raise ValueError("manifest: pid must identify a single dataset")
    prefixes = {"tame_pain": ("tame_",), "self_collected": ("self_", "zh_")}
    for name, allowed in prefixes.items():
        ids = manifest.loc[manifest.dataset.eq(name), "pid"].astype(str)
        if not ids.str.startswith(allowed).all():
            raise ValueError(f"manifest: pid lacks dataset prefix for {name}")

    for col in ["quality_ok", "foreground_disturbance", *FLAGS]:
        manifest[col] = bool_column(manifest, col)
    for col in ["pain_score_raw", "pain_score_revised"]:
        manifest[col] = pd.to_numeric(manifest[col], errors="raise")
        if (~manifest[col].dropna().between(0, 10)).any():
            raise ValueError(f"manifest: {col} outside [0, 10]")
    raw, revised = manifest.pain_score_raw, manifest.pain_score_revised
    tame = manifest.dataset.eq("tame_pain")
    if (tame & revised.notna() & (revised.lt(1) | (raw.notna() &
            revised.ne(raw.replace(0, 1))))).any():
        raise ValueError("manifest: TAME revised score must equal raw score with 0 mapped to 1")
    main_score = revised.where(tame, raw)
    check_supplied_labels(manifest, main_score)
    check_rating_links(manifest)
    score = raw if task.startswith("legacy_") else main_score
    manifest["score"] = score
    if task == "nrs":
        manifest["target"] = score
    elif task in ("ge4", "legacy_ge1"):
        manifest["target"] = score.ge(4 if task == "ge4" else 1).where(score.notna())
    else:
        boundaries = [4, 7] if task == "three" else [1, 4, 7]
        manifest["target"] = np.searchsorted(boundaries, score, side="right")
        manifest["target"] = manifest.target.where(score.notna())
    manifest["target"] = pd.to_numeric(manifest.target)

    keys = [KEY, "pid", "dataset"]
    matches = features[keys].merge(manifest[keys], on=keys, how="left", indicator=True)
    if matches["_merge"].ne("both").any():
        raise ValueError("features: unknown sample_id or mismatched pid/dataset")
    keys_in_both = set(features).intersection(manifest).difference(keys)
    ambiguous = keys_in_both.intersection(FEATURES)
    if ambiguous:
        raise ValueError(f"manifest: feature-only columns {sorted(ambiguous)}")
    part = features.loc[features.variant_id.eq(variant)].drop(columns=sorted(keys_in_both))
    if part.empty:
        raise ValueError(f"features: no rows for variant_id={variant}")
    usable = part.feature_status.map(usable_feature_status)
    if variant in VARIANTS and not pd.to_numeric(part.loc[usable, "analysis_sr"]).eq(VARIANTS[variant]).all():
        raise ValueError(f"features: wrong analysis_sr for {variant}")
    rows = manifest.loc[manifest.dataset.eq(dataset)].merge(
        part, on=keys, how="left", validate="one_to_one", suffixes=("", "_feature"),
        indicator="feature_join",
    )
    if rows.empty:
        raise ValueError(f"manifest: no rows for dataset={dataset}")

    counts = []
    def keep(stage, mask):
        nonlocal rows
        before = len(rows)
        rows = rows.loc[mask].copy()
        counts.append({"stage": stage, "rows": len(rows), "removed": before - len(rows),
                       "pids": rows.pid.nunique(),
                       "rating_batches": len(rows.dropna(subset=BATCH).drop_duplicates(BATCH))})

    keep("manifest", rows.index == rows.index)
    keep("recording", rows.task_type.eq(recording) & ~rows.uttid.astype(str).isin(["99999", "99999.0"]))
    keep("known_score", rows.score.notna() & ~rows.no_pain_rating)
    missing_tokens = ["", "unknown", "missing", "na", "none"]
    source = rows.rating_source.astype("string").str.strip().str.lower()
    block = rows.rating_block_id.astype("string").str.strip().str.lower()
    source_id = rows.rating_source_id.astype("string").str.strip().str.lower()
    keep("known_rating_source", source.notna() & ~source.isin([*missing_tokens, "copied", "self_rating_utterance"]) &
         block.notna() & ~block.isin(missing_tokens) & source_id.notna() & ~source_id.isin(missing_tokens))
    action = pd.to_numeric(rows.action_label, errors="raise")
    observed = action.dropna()
    if (~observed.between(0, 4) | observed.mod(1).ne(0)).any():
        raise ValueError("manifest: action_label must be an integer in [0, 4] or missing")
    action_ok = action.le(2) | (rows.dataset.ne("tame_pain") & action.isna())
    keep("quality", rows.quality_ok & action_ok & ~rows.audio_cutout &
         ~rows.no_assigned_sentence & ~rows.foreground_disturbance & ~rows.rating_copied)
    keep("feature_match", rows.feature_join.eq("both"))
    frames = pd.to_numeric(rows.speech_frames, errors="raise")
    usable = rows.feature_status.map(usable_feature_status)
    if (usable & (~np.isfinite(frames) | frames.lt(0) | frames.mod(1).ne(0))).any():
        raise ValueError("features: usable rows require nonnegative integer speech_frames")
    keep("not_silent", ~rows.feature_status.isin(SILENT_FEATURES) & ~frames.eq(0))
    keep("feature_ok", usable.loc[rows.index])
    nonempty(rows, [*BATCH, "rating_source_id"], "eligible cohort")
    if rows.groupby(BATCH)[["score", "rating_source_id"]].nunique().gt(1).any().any():
        raise ValueError("manifest: inconsistent score/source within rating batch")
    duration = pd.to_numeric(rows.duration_sec, errors="raise")
    if (~np.isfinite(duration) | duration.le(0)).any():
        raise ValueError("manifest: duration_sec must be finite and positive")
    rows["duration_sec"] = duration
    if TASKS[task]:
        rows["target"] = rows.target.astype(int)
    for col in ("extractor_version", "config_hash"):
        if rows[col].nunique() > 1:
            raise ValueError(f"features: mixed {col} within selected variant and cohort")
    if rows.empty:
        raise ValueError("no eligible rows after cohort filtering")
    return rows.sort_values(KEY).reset_index(drop=True), pd.DataFrame(counts)


def resolve_input(path):
    """Explicit data paths resolve under DATA_ROOT when they are relative."""
    import os
    path = Path(path)
    root = os.environ.get("DATA_ROOT")
    return Path(root) / path if root and not path.is_absolute() else path
