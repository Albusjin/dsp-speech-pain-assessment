"""多进程批量抽取 TAME Pain / 自采语音三路采样率特征表（features.parquet）与 Log-Mel 谱图缓存。

严格遵循 INTERFACE_CONTRACT.md 与 EXECUTION_PLAN 规范：
1. 默认提取全部非口述报分句（task_type != 'rating_utterance'）且物理可读（quality_ok == True）的样本；
2. 按 variant_id 分区落盘至 derived/{release}/{variant_id}/features.parquet（单文件内 sample_id 唯一）；
3. 所有大文件先写 .tmp 临时文件再原子重命名；
4. 16k_full 变体同步按 PID 分组保存 float32 压缩 Log-Mel 谱图（log_mel_by_pid/{pid}.npz）供轻量 2D-CNN 读取。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.dataset.schema import parse_strict_bool
from src.dsp_core.features import CORE_13_FEATURES, extract_utterance_features
from src.dsp_core.preprocessing import load_wav_pcm16_fullscale
from src.utils.config import compute_config_hash, load_config


def _process_pid_batch(
    task: tuple[str, list[dict[str, str]], str, dict[str, Any], str, str, bool, str | None],
) -> tuple[str, list[dict[str, Any]]]:
    """按受试者 PID 批量抽取特征，减少多进程 IPC 开销并便于按 PID 落盘 Log-Mel。"""
    pid, pid_rows, data_root_str, cfg, variant_id, config_hash, save_spec, spec_dir_str = task
    data_root = Path(data_root_str)
    out_rows: list[dict[str, Any]] = []
    spec_dict: dict[str, np.ndarray] = {}

    for row in pid_rows:
        wav_path = data_root / row["wav_path"]
        sig, sr = load_wav_pcm16_fullscale(wav_path)
        feats = extract_utterance_features(
            sig,
            sr=sr,
            config=cfg,
            variant_id=variant_id,
            return_spectrogram=save_spec,
        )
        if save_spec:
            log_mel = feats.pop("log_mel_matrix")
            spec_dict[row["sample_id"]] = np.asarray(log_mel, dtype=np.float32)

        record: dict[str, Any] = {
            "sample_id": row["sample_id"],
            "pid": row["pid"],
            "dataset": row["dataset"],
            "config_hash": config_hash,
        }
        record.update(feats)
        out_rows.append(record)

    if save_spec and spec_dir_str is not None and spec_dict:
        spec_dir = Path(spec_dir_str)
        spec_dir.mkdir(parents=True, exist_ok=True)
        out_npz = spec_dir / f"{pid}.npz"
        tmp_npz = spec_dir / f"{pid}.tmp.npz"
        np.savez_compressed(tmp_npz, **spec_dict)
        tmp_npz.replace(out_npz)

    return pid, out_rows


def run_batch_extraction(
    manifest_path: Path,
    data_root: Path,
    config_path: Path,
    output_root: Path,
    variants: list[str],
    workers: int,
    save_spectrogram_variant: str = "16k_full",
) -> dict[str, Any]:
    cfg = load_config(config_path)
    config_hash = compute_config_hash(cfg)

    with manifest_path.open("r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    # 严格剔除口述报分句 99999，保留全部物理可读语音（涵盖主队列、纯净队列及敏感性队列）
    target_rows = [
        r for r in all_rows
        if r.get("task_type", "").strip() != "rating_utterance"
        and parse_strict_bool(r.get("quality_ok", "False"), field_name="quality_ok")
    ]

    by_pid: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in target_rows:
        by_pid[r["pid"]].append(r)

    audit_summary: dict[str, Any] = {
        "manifest_path": str(manifest_path),
        "config_hash": config_hash,
        "target_utterances": len(target_rows),
        "unique_pids": len(by_pid),
        "workers": workers,
        "variants": {},
    }

    for variant_id in variants:
        t0 = time.time()
        var_dir = output_root / variant_id
        var_dir.mkdir(parents=True, exist_ok=True)
        save_spec = variant_id == save_spectrogram_variant
        spec_dir = str(var_dir / "log_mel_by_pid") if save_spec else None

        tasks = [
            (pid, rows, str(data_root), cfg, variant_id, config_hash, save_spec, spec_dir)
            for pid, rows in sorted(by_pid.items())
        ]

        collected: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_process_pid_batch, t) for t in tasks]
            for fut in as_completed(futures):
                _, pid_out = fut.result()
                collected.extend(pid_out)

        # 按 sample_id 确定性排序，校验主键唯一
        collected.sort(key=lambda d: d["sample_id"])
        df = pd.DataFrame(collected)
        if df["sample_id"].nunique() != len(df):
            raise RuntimeError(f"变体 {variant_id} 检测到重复 sample_id！")

        out_parquet = var_dir / "features.parquet"
        tmp_parquet = var_dir / "features.parquet.tmp"
        df.to_parquet(tmp_parquet, index=False, engine="pyarrow")
        tmp_parquet.replace(out_parquet)

        elapsed = time.time() - t0
        cov_stats: dict[str, dict[str, float]] = {}
        for col in (*CORE_13_FEATURES, "f3_detect_rate", "aperiodic_high_entropy_ratio"):
            if col in df.columns:
                valid = df[col].dropna()
                cov_stats[col] = {
                    "coverage_pct": round(float(len(valid) / len(df) * 100.0), 2),
                    "median": round(float(valid.median()), 4) if len(valid) > 0 else float("nan"),
                }

        audit_summary["variants"][variant_id] = {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "elapsed_sec": round(elapsed, 2),
            "parquet_path": str(out_parquet),
            "parquet_size_mb": round(out_parquet.stat().st_size / (1024 * 1024), 2),
            "status_counts": {str(k): int(v) for k, v in df["feature_status"].value_counts().items()},
            "core_coverage_and_median": cov_stats,
        }
        print(
            f"[{variant_id}] done: {len(df)} rows x {len(df.columns)} cols in {elapsed:.1f}s -> {out_parquet}"
        )

    summary_path = output_root / "extraction_audit_summary.json"
    tmp_summary = output_root / "extraction_audit_summary.json.tmp"
    tmp_summary.write_text(json.dumps(audit_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_summary.replace(summary_path)
    return audit_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="多进程批量抽取三路采样率 DSP 特征与 Log-Mel 谱图")
    parser.add_argument("--manifest", type=Path, required=True, help="输入 manifest_tame.csv 路径")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("DATA_ROOT", ".")),
        help="DATA_ROOT 根目录",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"), help="配置文件路径")
    parser.add_argument("--output-root", type=Path, required=True, help="输出分区根目录（如 derived/tame_v1）")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["16k_full", "16k_lp35", "8k_lp35"],
        help="要抽取的采样率变体列表",
    )
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1), help="并发进程数")
    args = parser.parse_args()

    summary = run_batch_extraction(
        manifest_path=args.manifest,
        data_root=args.data_root,
        config_path=args.config,
        output_root=args.output_root,
        variants=args.variants,
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
