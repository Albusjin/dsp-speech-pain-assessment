"""数据清单（manifest.csv）契约定义与校验工具。"""

from typing import Any, Iterable, Mapping

MANIFEST_COLUMNS: tuple[str, ...] = (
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


def map_pain_score_to_4class(score: float) -> int:
    """将 0–10 主观疼痛分值映射为四分类等级（0=无痛, 1=轻度, 2=中度, 3=重度）。"""
    if score < 0.0 or score > 10.0:
        raise ValueError(f"pain_score 超出合法范围 [0, 10]：{score}")
    if score == 0.0:
        return 0
    if score <= 3.0:
        return 1
    if score <= 6.0:
        return 2
    return 3


def map_pain_score_to_binary(score: float, threshold: float = 1.0) -> int:
    """将 0–10 主观疼痛分值映射为二分类标签（0=无痛, 1=有痛）。"""
    if score < 0.0 or score > 10.0:
        raise ValueError(f"pain_score 超出合法范围 [0, 10]：{score}")
    return 1 if score >= threshold else 0


def validate_manifest_records(records: Iterable[Mapping[str, Any]]) -> None:
    """校验 manifest 记录列表是否满足字段完整性、范围及唯一性约束。"""
    seen_ids: set[str] = set()

    for idx, row in enumerate(records):
        missing = [col for col in MANIFEST_COLUMNS if col not in row]
        if missing:
            raise ValueError(f"第 {idx} 条记录缺少必填字段：{missing}")

        for col in MANIFEST_COLUMNS:
            val = row[col]
            if val is None or (isinstance(val, str) and not val.strip()):
                raise ValueError(f"第 {idx} 条记录字段 {col} 为空。")

        sample_id = str(row["sample_id"])
        if sample_id in seen_ids:
            raise ValueError(f"检测到重复的 sample_id：{sample_id}")
        seen_ids.add(sample_id)

        sr = int(row["sr"])
        if sr <= 0:
            raise ValueError(f"sample_id={sample_id} 的采样率 sr 必须大于 0：{sr}")

        duration = float(row["duration_sec"])
        if duration <= 0.0:
            raise ValueError(f"sample_id={sample_id} 的时长 duration_sec 必须大于 0：{duration}")

        score = float(row["pain_score"])
        expected_4class = map_pain_score_to_4class(score)
        expected_binary = map_pain_score_to_binary(score)

        if int(row["pain_class_4"]) != expected_4class:
            raise ValueError(
                f"sample_id={sample_id} 的 pain_class_4={row['pain_class_4']} 与 pain_score={score} 不一致。"
            )
        if int(row["pain_binary"]) != expected_binary:
            raise ValueError(
                f"sample_id={sample_id} 的 pain_binary={row['pain_binary']} 与 pain_score={score} 不一致。"
            )
        if not isinstance(row["quality_ok"], bool):
            raise ValueError(f"sample_id={sample_id} 的 quality_ok 必须为布尔类型。")
