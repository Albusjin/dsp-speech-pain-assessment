"""数据清单（manifest.csv）契约定义与严格校验工具（Day 1–3 冻结版）。"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

LEGACY_MANIFEST_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "dataset",
    "pid",
    "wav_path",
    "sr",
    "duration_sec",
    "condition",
    "pain_score",
    "pain_class_4",
    "pain_binary",
    "quality_ok",
)

TAME_ANNOTATION_BOOL_COLUMNS: tuple[str, ...] = (
    "external_disturbance",
    "speech_error",
    "audio_cutout",
    "audible_breath",
    "rating_copied",
    "no_assigned_sentence",
    "no_pain_rating",
)

MANIFEST_COLUMNS: tuple[str, ...] = (
    # 基础与实验结构列
    "sample_id",
    "dataset",
    "pid",
    "wav_path",
    "sr",
    "duration_sec",
    "language",
    "condition_raw",
    "condition",
    "hand",
    "session_id",
    "trial_order",
    "utt_num",
    "prompt_id",
    "task_type",
    "rep",
    "recording_id",
    "pcm_hash",
    # 评分追溯与质控标记列
    "pain_score_raw",
    "pain_score",
    "pain_binary_ge4",
    "pain_class_3",
    "pain_binary_any",
    "pain_class_4",
    "rating_block_id",
    "rating_source_id",
    "rating_source",
    "action_label",
    "quality_ok",
    "exclusion_reason",
    "calibration_role",
    # TAME 七项独立布尔标记
    *TAME_ANNOTATION_BOOL_COLUMNS,
    # 人口学与设备协变量
    "gender_reported",
    "age_years",
    "condition_completed",
    "noise_relation",
    "device_id",
)

NON_EMPTY_REQUIRED_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "dataset",
    "pid",
    "wav_path",
    "sr",
    "duration_sec",
    "language",
    "condition_raw",
    "condition",
    "hand",
    "session_id",
    "prompt_id",
    "task_type",
    "recording_id",
    "pcm_hash",
    "rating_block_id",
    "rating_source_id",
    "rating_source",
    "quality_ok",
    "calibration_role",
)

VALID_TASK_TYPES: frozenset[str] = frozenset(
    {"sentence", "vowel_a", "rating_utterance", "room_noise"}
)


def is_missing_value(val: Any) -> bool:
    """判断值是否为合法缺失（None / 空字符串 / NA / NaN）。"""
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    if isinstance(val, str):
        s = val.strip().lower()
        if s in {"", "na", "nan", "none", "null"}:
            return True
    return False


def parse_nullable_float(val: Any, field_name: str = "value") -> float | None:
    """解析可空有限浮点数；拒绝 +/-Inf 与非法字符串。"""
    if is_missing_value(val):
        return None
    if isinstance(val, bool):
        raise ValueError(f"字段 {field_name} 不能为布尔值：{val!r}")
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"字段 {field_name} 无法解析为浮点数：{val!r}") from exc
    if not math.isfinite(num):
        if math.isnan(num):
            return None
        raise ValueError(f"字段 {field_name} 必须为有限数值：{val!r}")
    return num


def parse_nullable_int(val: Any, field_name: str = "value") -> int | None:
    """解析可空整数。"""
    num = parse_nullable_float(val, field_name=field_name)
    if num is None:
        return None
    if not num.is_integer():
        raise ValueError(f"字段 {field_name} 期望整数，收到：{val!r}")
    return int(num)


def parse_strict_bool(val: Any, field_name: str = "flag") -> bool:
    """严格解析布尔值，防止 CSV 字符串 'False' 被 Python bool() 误判为 True。"""
    if isinstance(val, bool):
        return val
    if isinstance(val, int) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in {"true", "1", "yes"}:
            return True
        if s in {"false", "0", "no"}:
            return False
    raise ValueError(f"字段 {field_name} 必须为严格布尔枚举，收到：{val!r}")


def _validate_finite_score(score: Any) -> float | None:
    """首行强制 math.isfinite 检查：缺失/NaN 返回 None，越界或 Inf 抛 ValueError。"""
    if score is None:
        return None
    if isinstance(score, bool):
        raise ValueError(f"pain_score 不能为布尔值：{score!r}")
    if isinstance(score, str) and is_missing_value(score):
        return None
    val = float(score)
    if math.isnan(val):
        return None
    if not math.isfinite(val):
        raise ValueError(f"pain_score 必须为有限数值：{score}")
    if val < 0.0 or val > 10.0:
        raise ValueError(f"pain_score 超出合法范围 [0, 10]：{val}")
    return val


def map_pain_score_to_binary(score: float | None, threshold: float = 4.0) -> int | None:
    """将 0–10 疼痛分值映射为二分类标签；默认主切点 >= 4.0，缺失/NaN 返回 None。"""
    val = _validate_finite_score(score)
    if val is None:
        return None
    return 1 if val >= threshold else 0


def map_pain_score_to_3class(score: float | None) -> int | None:
    """将 0–10 疼痛分值映射为主三分类：0=低(0–3/1–3), 1=中(4–6), 2=高(7–10)；缺失返回 None。"""
    val = _validate_finite_score(score)
    if val is None:
        return None
    if val <= 3.0:
        return 0
    if val <= 6.0:
        return 1
    return 2


def map_pain_score_to_4class(score: float | None) -> int | None:
    """将 0–10 疼痛分值映射为四分类（0=无痛0, 1=轻度1–3, 2=中度4–6, 3=重度7–10）；缺失返回 None。"""
    val = _validate_finite_score(score)
    if val is None:
        return None
    if val == 0.0:
        return 0
    if val <= 3.0:
        return 1
    if val <= 6.0:
        return 2
    return 3


def is_primary_cohort_row(row: Mapping[str, Any]) -> bool:
    """判断一条 manifest 记录是否满足主监督队列（Primary Cohort）准入条件。"""
    return str(row.get("exclusion_reason", "")).strip() == ""


def validate_manifest_records(
    records: Iterable[Mapping[str, Any]],
    binary_threshold: float = 4.0,
    allow_legacy: bool = False,
) -> None:
    """校验 manifest 记录列表是否满足字段完整性、类型、范围、外键与唯一性约束。"""
    seen_ids: set[str] = set()

    for idx, row in enumerate(records):
        is_legacy = allow_legacy and "pain_binary" in row and "pain_binary_ge4" not in row
        required_cols = LEGACY_MANIFEST_COLUMNS if is_legacy else MANIFEST_COLUMNS
        missing = [col for col in required_cols if col not in row]
        if missing:
            raise ValueError(f"第 {idx} 条记录缺少必填字段：{missing}")

        sample_id = str(row["sample_id"]).strip()
        if not sample_id:
            raise ValueError(f"第 {idx} 条记录 sample_id 为空。")
        if sample_id in seen_ids:
            raise ValueError(f"检测到重复的 sample_id：{sample_id}")
        seen_ids.add(sample_id)

        quality_ok = parse_strict_bool(row["quality_ok"], field_name="quality_ok")

        sr = parse_nullable_int(row["sr"], field_name="sr")
        duration = parse_nullable_float(row["duration_sec"], field_name="duration_sec")

        if is_legacy:
            if sr is None or sr <= 0:
                raise ValueError(f"sample_id={sample_id} 的采样率 sr 必须为正整数：{row['sr']!r}")
            if duration is None or duration <= 0.0:
                raise ValueError(
                    f"sample_id={sample_id} 的时长 duration_sec 必须为有限正数：{row['duration_sec']!r}"
                )
            score = parse_nullable_float(row["pain_score"], field_name="pain_score")
            if score is None:
                raise ValueError(f"sample_id={sample_id} 在旧版契约中 pain_score 不能为空。")
            expected_4 = map_pain_score_to_4class(score)
            expected_b = map_pain_score_to_binary(score, threshold=1.0)
            if parse_nullable_int(row["pain_class_4"], "pain_class_4") != expected_4:
                raise ValueError(f"sample_id={sample_id} 的 pain_class_4 与 pain_score 不一致。")
            if parse_nullable_int(row["pain_binary"], "pain_binary") != expected_b:
                raise ValueError(f"sample_id={sample_id} 的 pain_binary 与 pain_score 不一致。")
            continue

        # 物理可读行强制 sr > 0 且 duration > 0；缺文件/坏文件（quality_ok=False）允许留痕但禁止入主队列
        if quality_ok:
            if sr is None or sr <= 0:
                raise ValueError(f"sample_id={sample_id} 物理可读时采样率 sr 必须为正整数：{row['sr']!r}")
            if duration is None or duration <= 0.0:
                raise ValueError(
                    f"sample_id={sample_id} 物理可读时时长 duration_sec 必须为有限正数：{row['duration_sec']!r}"
                )
        else:
            if sr is not None and sr < 0:
                raise ValueError(f"sample_id={sample_id} 的采样率 sr 不能为负：{row['sr']!r}")
            if duration is not None and duration < 0.0:
                raise ValueError(f"sample_id={sample_id} 的时长 duration_sec 不能为负：{row['duration_sec']!r}")
            if is_primary_cohort_row(row):
                raise ValueError(f"sample_id={sample_id} 的 quality_ok=False，严禁进入主监督队列。")

        # 新版全量留痕契约校验
        for col in NON_EMPTY_REQUIRED_COLUMNS:
            if col in {"quality_ok", "sr", "duration_sec"}:
                continue
            val = row[col]
            if val is None or (isinstance(val, float) and math.isnan(val)) or (
                isinstance(val, str) and not val.strip()
            ):
                raise ValueError(f"sample_id={sample_id} 必填字段 {col} 不能为空。")

        task_type = str(row["task_type"]).strip()
        if task_type not in VALID_TASK_TYPES:
            raise ValueError(f"sample_id={sample_id} 的 task_type 非法：{task_type!r}")

        for bcol in TAME_ANNOTATION_BOOL_COLUMNS:
            parse_strict_bool(row[bcol], field_name=bcol)

        score = parse_nullable_float(row["pain_score"], field_name="pain_score")
        bin_ge4 = parse_nullable_int(row["pain_binary_ge4"], field_name="pain_binary_ge4")
        cls_3 = parse_nullable_int(row["pain_class_3"], field_name="pain_class_3")

        expected_bin = map_pain_score_to_binary(score, threshold=binary_threshold)
        expected_cls3 = map_pain_score_to_3class(score)
        if bin_ge4 != expected_bin:
            raise ValueError(
                f"sample_id={sample_id} 的 pain_binary_ge4={bin_ge4} 与 pain_score={score} 不一致（期望 {expected_bin}）。"
            )
        if cls_3 != expected_cls3:
            raise ValueError(
                f"sample_id={sample_id} 的 pain_class_3={cls_3} 与 pain_score={score} 不一致（期望 {expected_cls3}）。"
            )

        # 红线守卫：口述报分句与未知评分来源句绝不能进入主监督队列
        if task_type == "rating_utterance" and is_primary_cohort_row(row):
            raise ValueError(f"sample_id={sample_id} 为口述报分句，严禁进入主监督队列。")
        if (
            task_type != "rating_utterance"
            and str(row["rating_source"]).strip() == "unknown"
            and is_primary_cohort_row(row)
        ):
            raise ValueError(f"sample_id={sample_id} 的 rating_source=unknown，严禁进入主监督队列。")
