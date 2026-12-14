"""TAME Pain v1.0.0 全量对账入库与 manifest_tame.csv 生成器（成员 A 核心底座）。

核心保证：
1. 七份 Annotations/*.csv 先按 (PID, COND, UTTNUM, UTTID) 预聚合去重再左联，杜绝行膨胀；
2. 100% 识别 UTTID=99999 口述报分句，严禁进入主监督队列；
3. 同 pid × condition_raw 内按 UTTNUM 顺序追溯评分批次（rating_block_id / rating_source_id），绝不跨条件或跨手插补；
4. quality_ok 严格解耦为“WAV 物理可读且非全零/常数波形”，队列过滤原因透明写入 exclusion_reason；
5. 自动计算每条音频的原始 PCM SHA-1 哈希（pcm_hash）用于跨折防重复审计。
"""

from __future__ import annotations

import argparse
import array
import csv
import hashlib
import json
import math
import os
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.dataset.schema import (
    MANIFEST_COLUMNS,
    map_pain_score_to_3class,
    map_pain_score_to_binary,
    parse_nullable_float,
    parse_nullable_int,
    validate_manifest_records,
)

COND_MAP: dict[str, tuple[str, str]] = {
    "LC": ("L", "cold"),
    "LW": ("L", "warm"),
    "RC": ("R", "cold"),
    "RW": ("R", "warm"),
}

ANNOTATION_FILE_TO_FLAG: dict[str, str] = {
    "External_Disturbances.csv": "external_disturbance",
    "Speech_Errors_and_Disturbances.csv": "speech_error",
    "Audio_Cut_Out.csv": "audio_cutout",
    "Audible_Breath.csv": "audible_breath",
    "No_Pain_Rating_Given_So_Copied.csv": "rating_copied",
    "No_Assigned_Sentence.csv": "no_assigned_sentence",
    "No_Pain_Rating.csv": "no_pain_rating",
}


def _make_key(pid: str, cond: str, uttnum: str | int, uttid: str | int) -> tuple[str, str, str, str]:
    return (pid.strip(), cond.strip(), str(uttnum).strip(), str(uttid).strip())


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _index_wav_files(raw_dir: Path) -> dict[tuple[str, str, str, str], Path]:
    """兼容 mic1_trim_v1 / mic1_trim_v2 嵌套目录，按四元组键索引全部 WAV。"""
    wav_map: dict[tuple[str, str, str, str], Path] = {}
    for p in sorted(raw_dir.rglob("*.wav")):
        parts = p.stem.split(".")
        if len(parts) != 4:
            continue
        k = _make_key(parts[0], parts[1], parts[2], parts[3])
        if k in wav_map:
            raise ValueError(f"检测到重复 WAV 键值 {k}：{wav_map[k]} vs {p}")
        wav_map[k] = p
    return wav_map


def _inspect_wav(path: Path) -> tuple[int, float, str, bool]:
    """读取 WAV 头文件、真实时长、原始 PCM SHA-1 与物理可读标志 quality_ok。"""
    try:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            sw = wf.getsampwidth()
            nframes = wf.getnframes()
            pcm_bytes = wf.readframes(nframes)
    except Exception:
        return 0, 0.0, "unreadable", False

    dur_sec = (nframes / sr) if sr > 0 else 0.0
    pcm_hash = hashlib.sha1(pcm_bytes).hexdigest()

    is_const = False
    if nframes == 0:
        is_const = True
    elif sw == 2:
        samples = array.array("h")
        samples.frombytes(pcm_bytes)
        if min(samples) == max(samples):
            is_const = True

    quality_ok = sr > 0 and nframes > 0 and math.isfinite(dur_sec) and not is_const
    return sr, dur_sec, pcm_hash, quality_ok


def _load_preaggregated_annotations(
    ann_dir: Path,
) -> tuple[dict[str, set[tuple[str, str, str, str]]], dict[tuple[str, str, str, str], str]]:
    """先按 (PID, COND, UTTNUM, UTTID) 预聚合去重，避免左联行膨胀。"""
    flag_sets: dict[str, set[tuple[str, str, str, str]]] = {
        flag: set() for flag in ANNOTATION_FILE_TO_FLAG.values()
    }
    noise_relations: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)

    for fname, flag in ANNOTATION_FILE_TO_FLAG.items():
        fpath = ann_dir / fname
        if not fpath.exists():
            continue
        for r in _read_csv(fpath):
            k = _make_key(r["PID"], r["COND"], r["UTTNUM"], r["UTTID"])
            flag_sets[flag].add(k)
            if fname == "External_Disturbances.csv":
                nr = r.get("NOISE RELATION", "").strip()
                if nr:
                    noise_relations[k].add(nr)

    merged_noise_rel = {
        k: "|".join(sorted(vals)) for k, vals in noise_relations.items()
    }
    return flag_sets, merged_noise_rel


def _is_foreground_disturbance(noise_relation: str) -> bool:
    nr = noise_relation.lower()
    return "foreground" in nr or "overlap" in nr


def build_tame_pain_manifest(
    raw_dir: str | Path,
    data_root: str | Path | None = None,
    binary_threshold: float = 4.0,
    rating_utterance_id: str = "99999",
) -> list[dict[str, Any]]:
    """构建 TAME Pain v1.0.0 全量留痕 manifest 记录列表，并执行严格契约校验。"""
    raw_path = Path(raw_dir).resolve()
    root_path = Path(data_root).resolve() if data_root is not None else raw_path.parent.parent

    meta_part_rows = _read_csv(raw_path / "meta_participant.csv")
    meta_part = {r["PID"].strip(): r for r in meta_part_rows}

    meta_audio_rows = _read_csv(raw_path / "meta_audio.csv")
    wav_map = _index_wav_files(raw_path)
    ann_flags, noise_rel_map = _load_preaggregated_annotations(raw_path / "Annotations")

    # 按 (PID, COND) 分组并按 UTTNUM 数值排序以追溯评分批次
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in meta_audio_rows:
        grouped[(row["PID"].strip(), row["COND"].strip())].append(row)

    records: list[dict[str, Any]] = []

    for (raw_pid, cond_raw), group_rows in sorted(grouped.items()):
        group_rows.sort(key=lambda r: (int(r["UTTNUM"]), str(r["UTTID"])))
        hand, condition = COND_MAP[cond_raw]
        pid_prefixed = f"tame_{raw_pid}"
        session_id = f"{pid_prefixed}_{cond_raw}"
        part_info = meta_part.get(raw_pid, {})
        gender = part_info.get("GENDER", "").strip()
        age_years = parse_nullable_float(part_info.get("AGE", ""), field_name="age_years")
        cond_completed = part_info.get(cond_raw, "").strip()

        # 先构建每行基础信息，再在同一 (pid, cond_raw) 内追踪评分批次
        session_records: list[dict[str, Any]] = []
        for trial_order, row in enumerate(group_rows, start=1):
            utt_num = int(row["UTTNUM"])
            prompt_id = str(row["UTTID"]).strip()
            k = _make_key(raw_pid, cond_raw, utt_num, prompt_id)
            recording_id = ".".join(k)
            sample_id = f"tame_{recording_id}"

            wav_file = wav_map.get(k)
            if wav_file is None:
                sr, dur_sec, pcm_hash, quality_ok = 0, 0.0, "missing_wav", False
                rel_wav = f"missing/{recording_id}.wav"
            else:
                sr, dur_sec, pcm_hash, quality_ok = _inspect_wav(wav_file)
                try:
                    rel_wav = str(wav_file.relative_to(root_path)).replace("\\", "/")
                except ValueError:
                    rel_wav = str(wav_file).replace("\\", "/")

            task_type = "rating_utterance" if prompt_id == rating_utterance_id else "sentence"
            pain_raw = parse_nullable_float(row.get("PAIN LEVEL", ""), field_name="pain_score_raw")
            pain_rev = parse_nullable_float(row.get("REVISED PAIN", ""), field_name="pain_score")
            action_label = parse_nullable_int(row.get("ACTION LABEL", ""), field_name="action_label")

            flags = {flag: (k in keys) for flag, keys in ann_flags.items()}
            noise_rel = noise_rel_map.get(k, "")

            # 透明构建队列过滤原因（主监督队列 Primary Cohort）
            reasons: list[str] = []
            if task_type == "rating_utterance":
                reasons.append("rating_utterance_99999")
            if pain_rev is None:
                reasons.append("missing_pain_score")
            if wav_file is None:
                reasons.append("missing_wav")
            elif not quality_ok:
                reasons.append("audio_quality_fail")
            if action_label is None or action_label > 2:
                reasons.append(f"action_label_gt2({action_label})")
            if flags["audio_cutout"]:
                reasons.append("audio_cutout")
            if flags["no_assigned_sentence"]:
                reasons.append("no_assigned_sentence")
            if flags["external_disturbance"] and _is_foreground_disturbance(noise_rel):
                reasons.append("foreground_external_disturbance")
            if flags["rating_copied"]:
                reasons.append("rating_copied")

            rec: dict[str, Any] = {
                "sample_id": sample_id,
                "dataset": "tame_pain",
                "pid": pid_prefixed,
                "wav_path": rel_wav,
                "sr": sr,
                "duration_sec": round(dur_sec, 6),
                "language": "en",
                "condition_raw": cond_raw,
                "condition": condition,
                "hand": hand,
                "session_id": session_id,
                "trial_order": trial_order,
                "utt_num": utt_num,
                "prompt_id": prompt_id,
                "task_type": task_type,
                "rep": 1,
                "recording_id": recording_id,
                "pcm_hash": pcm_hash,
                "pain_score_raw": pain_raw,
                "pain_score": pain_rev,
                "pain_binary_ge4": map_pain_score_to_binary(pain_rev, threshold=binary_threshold),
                "pain_class_3": map_pain_score_to_3class(pain_rev),
                "pain_binary_any": None,
                "pain_class_4": None,
                "rating_block_id": "pending",
                "rating_source_id": "unknown",
                "rating_source": "unknown",
                "action_label": action_label,
                "quality_ok": quality_ok,
                "exclusion_reason": ";".join(reasons),
                "calibration_role": "none",
                **flags,
                "gender_reported": gender,
                "age_years": age_years,
                "condition_completed": cond_completed,
                "noise_relation": noise_rel,
                "device_id": "tame_mic1",
            }
            session_records.append(rec)

        # 在当前 pid × condition_raw 内按 UTTNUM 顺序追溯 99999 评分批次
        block_idx = 0
        pending_indices: list[int] = []
        for idx, rec in enumerate(session_records):
            if rec["task_type"] == "rating_utterance":
                block_idx += 1
                block_id = f"{session_id}_b{block_idx:02d}"
                source_id = rec["sample_id"]
                rec["rating_block_id"] = block_id
                rec["rating_source_id"] = source_id
                rec["rating_source"] = "self_rating_utterance"
                block_score = rec["pain_score"]

                for p_idx in pending_indices:
                    p_rec = session_records[p_idx]
                    p_rec["rating_block_id"] = block_id
                    if p_rec["pain_score"] is None or p_rec["no_pain_rating"]:
                        p_rec["rating_source_id"] = "unknown"
                        p_rec["rating_source"] = "missing"
                    elif p_rec["rating_copied"]:
                        p_rec["rating_source_id"] = source_id
                        p_rec["rating_source"] = "copied"
                    elif block_score is not None and p_rec["pain_score"] == block_score:
                        p_rec["rating_source_id"] = source_id
                        p_rec["rating_source"] = "direct_block"
                    else:
                        p_rec["rating_source_id"] = "unknown"
                        p_rec["rating_source"] = "unknown"
                pending_indices.clear()
            else:
                pending_indices.append(idx)

        # 处理该条件下末尾无闭合 99999 的残留句（严禁跨条件插补）
        for p_idx in pending_indices:
            p_rec = session_records[p_idx]
            if p_rec["pain_score"] is None or p_rec["no_pain_rating"]:
                p_rec["rating_block_id"] = f"{session_id}_unclosed"
                p_rec["rating_source_id"] = "unknown"
                p_rec["rating_source"] = "missing"
            elif p_rec["rating_copied"]:
                p_rec["rating_block_id"] = f"{session_id}_copied"
                p_rec["rating_source_id"] = "unknown"
                p_rec["rating_source"] = "copied"
            else:
                p_rec["rating_block_id"] = f"{session_id}_unclosed"
                p_rec["rating_source_id"] = "unknown"
                p_rec["rating_source"] = "unknown"

        # 批次溯源完成后，将所有未知评分来源（rating_source=unknown）的普通句明确剔除出主队列
        for rec in session_records:
            if rec["task_type"] != "rating_utterance" and rec["rating_source"] == "unknown":
                existing = [r for r in rec["exclusion_reason"].split(";") if r]
                if "unknown_rating_source" not in existing:
                    existing.append("unknown_rating_source")
                    rec["exclusion_reason"] = ";".join(existing)

        # 标记严格温水零分校准候选（仅限 warm + pain_score_raw == 0 + direct_block + 进入主队列）
        if condition == "warm":
            seen_blocks: list[str] = []
            for rec in session_records:
                if (
                    rec["exclusion_reason"] == ""
                    and rec["pain_score_raw"] == 0.0
                    and rec["rating_source"] == "direct_block"
                ):
                    if rec["rating_block_id"] not in seen_blocks:
                        if len(seen_blocks) < 2:
                            seen_blocks.append(rec["rating_block_id"])
                    if rec["rating_block_id"] in seen_blocks:
                        rec["calibration_role"] = "warm_zero_candidate"

        records.extend(session_records)

    validate_manifest_records(records, binary_threshold=binary_threshold, allow_legacy=False)
    return records


def write_manifest_csv(records: list[dict[str, Any]], output_path: str | Path) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        for rec in records:
            row = {col: ("" if rec[col] is None else rec[col]) for col in MANIFEST_COLUMNS}
            writer.writerow(row)
    tmp.replace(out)


def summarize_manifest(records: list[dict[str, Any]]) -> dict[str, Any]:
    primary = [r for r in records if r["exclusion_reason"] == ""]
    reason_counter: Counter[str] = Counter()
    for r in records:
        if r["exclusion_reason"]:
            for part in r["exclusion_reason"].split(";"):
                if part:
                    reason_counter[part] += 1
    return {
        "total_rows": len(records),
        "unique_pids": len({r["pid"] for r in records}),
        "rated_rows": sum(1 for r in records if r["pain_score"] is not None),
        "rating_utterance_99999_rows": sum(1 for r in records if r["task_type"] == "rating_utterance"),
        "missing_wav_rows": sum(1 for r in records if r["pcm_hash"] == "missing_wav"),
        "quality_fail_rows": sum(1 for r in records if not r["quality_ok"]),
        "primary_cohort_rows": len(primary),
        "primary_cohort_99999_rows": sum(1 for r in primary if r["task_type"] == "rating_utterance"),
        "primary_cohort_unknown_rating_rows": sum(1 for r in primary if r["rating_source"] == "unknown"),
        "primary_cohort_pids": len({r["pid"] for r in primary}),
        "primary_binary_ge4_dist": dict(Counter(r["pain_binary_ge4"] for r in primary)),
        "primary_class_3_dist": dict(Counter(r["pain_class_3"] for r in primary)),
        "rating_source_dist": dict(Counter(r["rating_source"] for r in records)),
        "exclusion_reason_counts": dict(reason_counter.most_common()),
        "calibration_role_dist": dict(Counter(r["calibration_role"] for r in records)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 TAME Pain 全量留痕 manifest_tame.csv")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(os.environ.get("DATA_ROOT", ".")) / "raw" / "tame_pain",
        help="TAME Pain 解压目录（包含 meta_audio.csv 与 Annotations/）",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("DATA_ROOT", ".")),
        help="DATA_ROOT 根目录，用于生成规范相对 wav_path",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="输出 manifest_tame.csv 路径",
    )
    parser.add_argument(
        "--sample-output",
        type=Path,
        default=None,
        help="可选：输出 20 行脱敏联调样例 CSV 给成员 B",
    )
    args = parser.parse_args()

    records = build_tame_pain_manifest(raw_dir=args.raw_dir, data_root=args.data_root)
    write_manifest_csv(records, args.output)

    if args.sample_output is not None:
        # 精选 20 行覆盖正常主队列、报分句 99999、缺评分与外部干扰样例
        sample_rows: list[dict[str, Any]] = []
        sample_rows.extend([r for r in records if r["exclusion_reason"] == ""][:12])
        sample_rows.extend([r for r in records if r["task_type"] == "rating_utterance"][:3])
        sample_rows.extend([r for r in records if r["pain_score"] is None][:2])
        sample_rows.extend([r for r in records if r["external_disturbance"]][:3])
        # 去重保持 20 行
        seen: set[str] = set()
        dedup_sample: list[dict[str, Any]] = []
        for r in sample_rows:
            if r["sample_id"] not in seen:
                seen.add(r["sample_id"])
                dedup_sample.append(r)
        write_manifest_csv(dedup_sample[:20], args.sample_output)

    print(json.dumps(summarize_manifest(records), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
