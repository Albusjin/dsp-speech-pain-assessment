"""Deterministic synthetic handoff tables. No real speech or scores are used."""

import hashlib

import numpy as np
import pandas as pd

from src.models.cohort import FLAGS, VARIANTS
from src.models.panels import CORE, MFCC, BREATH

VERSION = "synthetic-b-v1"
EXTENDED = "synthetic-b-extensions-v1"


def generate(directory, seed=42, extended=False):
    rng = np.random.default_rng(seed)
    manifest, features = [], []
    for participant in range(30):
        pid = f"tame_p{participant:02d}"
        person = rng.normal()
        for index, (hand, condition, raw) in enumerate([
            ("L", "warm", 0), ("L", "warm", 2), ("L", "cold", 4),
            ("L", "cold", 7), ("R", "warm", 3), ("R", "cold", 8),
        ]):
            for rep in range(2):
                add(manifest, features, rng, pid, person, hand, condition, raw, index, rep)
    for extra, updates in enumerate([
        {"uttid": "99999"}, {"pain_score_raw": np.nan, "pain_score_revised": np.nan,
                             "no_pain_rating": True},
        {"silent": True}, {"failed": True}, {"quality_ok": False}, {"missing": True},
    ], start=10):
        add(manifest, features, rng, "tame_p00", 0, "L", "warm", 0, extra, 0, **updates)
    # Duplicate PCM remains with the original PID across both samples and all variants.
    manifest[1]["pcm_hash"] = manifest[0]["pcm_hash"]
    manifest[1]["recording_id"] = manifest[0]["recording_id"]
    features[0]["hnr_db"] = np.nan
    if extended:
        add_extensions(manifest, features, rng)
    directory.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(manifest).to_csv(directory / "manifest.csv", index=False)
    pd.DataFrame(features).to_parquet(directory / "features.parquet", index=False)
    (directory / "dev_pids.txt").write_text(
        "".join(f"tame_p{i:02d}\n" for i in range(25, 30)), encoding="utf-8"
    )


def add(manifest, features, rng, pid, person, hand, condition, raw, batch, rep, **updates):
    dataset = "self_collected" if pid.startswith("zh_") else "tame_pain"
    sample = f"{pid}_{batch:02d}_{rep}"
    block = f"{pid}_b{batch}"
    duration = max(0.5, 2 + raw * 0.07 + rng.normal(0, 0.35))
    row = dict(sample_id=sample, pid=pid, dataset=dataset, sr=16000, uttid="123",
               duration_sec=duration, quality_ok=True, pain_score_raw=raw,
               pain_score_revised=max(raw, 1) if dataset == "tame_pain" else np.nan,
               rating_source_id=block, rating_block_id=block, rating_source="synthetic_direct",
               hand=hand, condition=condition, task_type="sentence", action_label=0,
               foreground_disturbance=False, recording_id=sample,
               pcm_hash=hashlib.sha1(sample.encode()).hexdigest(), **dict.fromkeys(FLAGS, False))
    row.update(audible_breath=bool((batch + rep) % 3 == 0))
    silent = updates.pop("silent", False)
    failed = updates.pop("failed", False)
    missing = updates.pop("missing", False)
    row.update(updates)
    manifest.append(row)
    if missing:
        return
    for variant, sr in VARIANTS.items():
        noise = 0.2 if sr == 16000 else 0.45
        values = {col: 0.4 * raw + person + rng.normal(0, noise)
                  for col in [*CORE, *MFCC, *BREATH]}
        values.update(f0_st_median=88 + raw * 0.35 + person + rng.normal(0, noise),
                      hnr_db=18 - raw * 0.6 + person + rng.normal(0, noise),
                      speech_ratio=np.clip(0.84 - raw * 0.024 + rng.normal(0, 0.025), 0, 1))
        features.append(dict(sample_id=sample, pid=pid, dataset=dataset, variant_id=variant,
                             analysis_sr=sr, extractor_version=VERSION, config_hash="demo-v1",
                             speech_frames=0 if silent else 92,
                             feature_status="silence" if silent else "failed" if failed else "ok",
                             **values))


def add_extensions(manifest, features, rng):
    for index in range(30):
        pid = f"tame_p{index:02d}"
        person = rng.normal()
        for batch in (20, 21):
            for rep in (0, 1):
                add(manifest, features, rng, pid, person, "L", "warm", 0, batch, rep,
                    calibration_role="anchor" if rep == 0 else "shared_batch", trial_order=batch)
    for index in range(8):
        pid = f"zh_s{index:02d}"
        person = rng.normal()
        for batch, (condition, raw) in enumerate([
            ("baseline", 0), ("baseline", 0), ("warm", 0), ("warm", 1), ("cold", 2), ("cold", 3),
        ]):
            for rep in (0, 1):
                role = "anchor" if condition == "baseline" else "target"
                add(manifest, features, rng, pid, person, "L", condition, raw, batch, rep,
                    calibration_role=role, trial_order=batch, prompt_id="zh_fixed")
                add(manifest, features, rng, pid, person, "L", condition, raw, batch + 40, rep,
                    calibration_role=role, trial_order=batch, prompt_id="vowel_a", task_type="vowel_a")


def cli():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    generate(args.output, args.seed, args.extended)
    print(EXTENDED if args.extended else VERSION)


if __name__ == "__main__":
    cli()
