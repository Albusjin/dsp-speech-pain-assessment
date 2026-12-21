"""在冻结的 dev_5 受试者名单上执行正式 DSP 算子误差核验（对照 Praat & librosa）与三路采样率对照审计。

补测升级：
1. 拆分相对 Praat 的浊音漏检（FN）归因：VAD 剔除 vs 底噪地板 vs YIN 门限 (0.15) vs 边界/频段越界，并附 YIN 门限敏感性诊断；
2. 独立计算 Shimmer 有效覆盖率（不再复用 Jitter 百分比）；
3. 抽取每句最长连续稳态元音核片段（>= 100 ms），在完全相同的波形片段与周期门槛（1/500–1/60 s, 1.3, 1.6）上苹果对苹果复测 Jitter / Shimmer vs Praat PointProcess。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call

from src.dsp_core.features import (
    _align_mask_by_center,
    extract_lpc_formants,
    extract_perturbation_and_hnr,
    extract_spectral_mfcc,
    extract_utterance_features,
    extract_yin_f0,
    vad_segment,
)
from src.dsp_core.preprocessing import (
    apply_window,
    frame_signal_with_meta,
    load_wav_pcm16_fullscale,
    prepare_dual_branches,
)
from src.utils.config import compute_config_hash, load_config


def _longest_voiced_segment(
    voiced_mask: np.ndarray,
    centers_sec: np.ndarray,
    hop_ms: float = 10.0,
    min_ms: float = 100.0,
) -> tuple[float, float] | None:
    """找出单句中最长的连续高置信浊音段 [t_start, t_end]（秒）。"""
    min_frames = max(1, int(round(min_ms / hop_ms)))
    best_len = 0
    best_span: tuple[int, int] | None = None
    n = voiced_mask.size
    i = 0
    while i < n:
        if voiced_mask[i]:
            j = i
            while j < n and voiced_mask[j]:
                j += 1
            if (j - i) >= min_frames and (j - i) > best_len:
                best_len = j - i
                best_span = (i, j - 1)
            i = j
        else:
            i += 1
    if best_span is None:
        return None
    half_hop = 0.5 * hop_ms / 1000.0
    t0 = max(0.0, float(centers_sec[best_span[0]] - half_hop))
    t1 = float(centers_sec[best_span[1]] + half_hop)
    return t0, t1


def run_dev5_verification(
    manifest_path: Path,
    data_root: Path,
    config_path: Path,
    output_dir: Path,
    dev5_pids: list[str],
) -> dict[str, Any]:
    cfg = load_config(config_path)
    config_hash = compute_config_hash(cfg)
    dev5_set = set(dev5_pids)

    with manifest_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    dev_rows = [
        r for r in rows
        if r["pid"] in dev5_set and r.get("exclusion_reason", "").strip() == ""
    ]

    # 1. F0 vs Praat AC + 清浊混淆 + FN 归因拆分
    f0_rel_errs: list[float] = []
    f0_gross_count = 0
    vu_tp = vu_fp = vu_fn = vu_tn = 0
    fn_by_vad = 0
    fn_by_energy_floor = 0
    fn_by_yin_thresh = 0
    fn_by_edge_or_range = 0

    # YIN 门限敏感性诊断（在 dev_5 内部、固定 VAD 下观察 0.15/0.20/0.25/0.30）
    yin_thresh_diag: dict[str, dict[str, Any]] = {
        f"{th:.2f}": {"tp": 0, "fp": 0, "fn": 0, "rel_errs": [], "gross": 0}
        for th in (0.15, 0.20, 0.25, 0.30)
    }

    # 2. Formants F1/F2/F3 vs Praat Burg + 检出率
    f1_abs_errs: list[float] = []
    f2_abs_errs: list[float] = []
    f3_abs_errs: list[float] = []
    f1_det_rates: list[float] = []
    f2_det_rates: list[float] = []
    f3_det_rates: list[float] = []

    # 3a. 句级 Jitter / Shimmer / HNR vs Praat
    jitter_abs_pp: list[float] = []
    shimmer_abs_pp: list[float] = []
    hnr_abs_db: list[float] = []
    ours_jitter_valid_utts = 0
    ours_shimmer_valid_utts = 0

    # 3b. 同一稳态元音核片段（>=100ms）苹果对苹果 Jitter / Shimmer 复测
    seg_eligible_utts = 0
    seg_jitter_ours_valid = 0
    seg_shimmer_ours_valid = 0
    seg_jitter_abs_pp: list[float] = []
    seg_shimmer_abs_pp: list[float] = []
    seg_jitter_signed_pp: list[float] = []
    seg_shimmer_signed_pp: list[float] = []

    # 4. HTK MFCC vs librosa
    mfcc_rel_frob: list[float] = []

    # 5. 三路采样率对比
    sr_f3_det: dict[str, list[float]] = {"16k_full": [], "16k_lp35": [], "8k_lp35": []}
    sr_jitter_valid: dict[str, int] = {"16k_full": 0, "16k_lp35": 0, "8k_lp35": 0}
    sr_shimmer_valid: dict[str, int] = {"16k_full": 0, "16k_lp35": 0, "8k_lp35": 0}
    f3_diff_16lp_vs_full: list[float] = []
    f3_diff_8lp_vs_16lp: list[float] = []

    e_floor = 10.0 ** (-55.0 / 10.0)

    for r in dev_rows:
        wav_path = data_root / r["wav_path"]
        sig, sr = load_wav_pcm16_fullscale(wav_path)
        src, vt, qc = prepare_dual_branches(sig, pre_emphasis_coeff=0.97)

        m25_src = frame_signal_with_meta(src, sr=sr, frame_ms=25.0, hop_ms=10.0)
        m25_vt = frame_signal_with_meta(vt, sr=sr, frame_ms=25.0, hop_ms=10.0)
        m60_src = frame_signal_with_meta(src, sr=sr, frame_ms=60.0, hop_ms=10.0)
        vad = vad_segment(
            m25_src["frames"],
            sr=sr,
            valid_frame_mask=m25_src["valid_frame_mask"],
            frame_centers_sec=m25_src["frame_centers_sec"],
        )
        yin = extract_yin_f0(
            src,
            sr=sr,
            speech_mask_25ms=vad["speech_mask"],
            speech_centers_sec=vad["frame_centers_sec"],
        )
        # 对照无 VAD 门控的纯 YIN，用于精确拆分漏检归因
        yin_no_vad = extract_yin_f0(src, sr=sr, speech_mask_25ms=None, speech_centers_sec=None, yin_threshold=0.15)
        aligned_vad_60 = _align_mask_by_center(vad["speech_mask"], vad["frame_centers_sec"], yin["frame_centers_sec"])
        frame_energy_60 = np.mean(m60_src["frames"] ** 2, axis=1)

        pert = extract_perturbation_and_hnr(
            src,
            sr=sr,
            yin_result=yin,
            clip_ratio=float(qc["clip_ratio"]),
        )
        if np.isfinite(pert["jitter_local"]):
            ours_jitter_valid_utts += 1
        if np.isfinite(pert["shimmer_local"]):
            ours_shimmer_valid_utts += 1

        v25 = (
            _align_mask_by_center(yin["voiced_mask"], yin["frame_centers_sec"], m25_vt["frame_centers_sec"])
            & vad["speech_mask"]
        )
        win_vt = apply_window(m25_vt["frames"], "hamming")
        lpc = extract_lpc_formants(
            win_vt,
            sr=sr,
            speech_mask=vad["speech_mask"],
            voiced_mask=v25,
            lpc_order=18,
            already_windowed=True,
        )
        f1_det_rates.append(lpc["f1_detect_rate"])
        f2_det_rates.append(lpc["f2_detect_rate"])
        f3_det_rates.append(lpc["f3_detect_rate"])

        # MFCC vs librosa
        ours_mfcc = extract_spectral_mfcc(
            win_vt,
            sr=sr,
            already_windowed=True,
            n_fft=512,
            fmin=50.0,
            fmax=7600.0,
            speech_mask=vad["speech_mask"],
        )["mfcc_frames"]
        spec_p = np.abs(np.fft.rfft(win_vt, n=512, axis=1)) ** 2
        fb_ref = librosa.filters.mel(sr=sr, n_fft=512, n_mels=64, fmin=50.0, fmax=7600.0, htk=True, norm=None)
        lm_ref = 10.0 * np.log10(np.maximum(spec_p @ fb_ref.T, 1e-10))
        ref_mfcc = librosa.feature.mfcc(S=lm_ref.T, n_mfcc=14, dct_type=2, norm="ortho")[1:].T
        mfcc_rel_frob.append(float(np.linalg.norm(ours_mfcc - ref_mfcc) / (np.linalg.norm(ref_mfcc) + 1e-12)))

        # Praat reference
        snd = parselmouth.Sound(str(wav_path))
        pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=60.0, pitch_ceiling=500.0)
        praat_f0_at_60 = []
        for idx_f, (tc, f_est, v_ours) in enumerate(zip(yin["frame_centers_sec"], yin["f0_hz_track"], yin["voiced_mask"])):
            f_ref = pitch.get_value_at_time(float(tc))
            v_ref = bool(f_ref is not None and not np.isnan(f_ref) and f_ref > 0)
            praat_f0_at_60.append(float(f_ref) if v_ref else float("nan"))
            if v_ours and v_ref:
                vu_tp += 1
                re = abs(float(f_est) - float(f_ref)) / float(f_ref)
                f0_rel_errs.append(re)
                if re > 0.20:
                    f0_gross_count += 1
            elif v_ours and not v_ref:
                vu_fp += 1
            elif (not v_ours) and v_ref:
                vu_fn += 1
                # 精确互斥归因拆分：先看是否被 VAD 拒掉 -> 再看是否低于底噪门 -> 再看是否因 YIN 门限 >= 0.15
                if not aligned_vad_60[idx_f]:
                    fn_by_vad += 1
                elif frame_energy_60[idx_f] <= e_floor:
                    fn_by_energy_floor += 1
                elif yin["yin_min_cmndf"][idx_f] >= 0.15:
                    fn_by_yin_thresh += 1
                else:
                    fn_by_edge_or_range += 1
            else:
                vu_tn += 1

        # YIN 门限敏感性诊断（不改变当前冻结配置，仅在 dev_5 上统计）
        for th in (0.15, 0.20, 0.25, 0.30):
            key = f"{th:.2f}"
            y_th = yin if abs(th - 0.15) < 1e-9 else extract_yin_f0(
                src, sr=sr, speech_mask_25ms=vad["speech_mask"], speech_centers_sec=vad["frame_centers_sec"], yin_threshold=th
            )
            bucket = yin_thresh_diag[key]
            for f_ref, f_est, v_o in zip(praat_f0_at_60, y_th["f0_hz_track"], y_th["voiced_mask"]):
                v_r = np.isfinite(f_ref)
                if v_o and v_r:
                    bucket["tp"] += 1
                    re = abs(float(f_est) - f_ref) / f_ref
                    bucket["rel_errs"].append(re)
                    if re > 0.20:
                        bucket["gross"] += 1
                elif v_o and not v_r:
                    bucket["fp"] += 1
                elif (not v_o) and v_r:
                    bucket["fn"] += 1

        # Formants vs Praat Burg
        formant = snd.to_formant_burg(
            time_step=0.01,
            max_number_of_formants=5,
            maximum_formant=5500.0,
            window_length=0.025,
            pre_emphasis_from=50.0,
        )
        for tc, v, e1, e2, e3 in zip(m25_vt["frame_centers_sec"], v25, lpc["f1_track"], lpc["f2_track"], lpc["f3_track"]):
            if not v:
                continue
            p1 = formant.get_value_at_time(1, float(tc))
            p2 = formant.get_value_at_time(2, float(tc))
            p3 = formant.get_value_at_time(3, float(tc))
            if np.isfinite(e1) and p1 and not np.isnan(p1):
                f1_abs_errs.append(abs(float(e1) - float(p1)))
            if np.isfinite(e2) and p2 and not np.isnan(p2):
                f2_abs_errs.append(abs(float(e2) - float(p2)))
            if np.isfinite(e3) and p3 and not np.isnan(p3):
                f3_abs_errs.append(abs(float(e3) - float(p3)))

        # Praat Harmonicity HNR & 全句 PointProcess
        try:
            harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=60.0)
            h_vals = harm.values[harm.values > -100.0]
            if h_vals.size > 0 and np.isfinite(pert["hnr_db"]):
                hnr_abs_db.append(abs(float(pert["hnr_db"]) - float(np.median(h_vals))))
        except Exception:
            pass

        if np.isfinite(pert["jitter_local"]) or np.isfinite(pert["shimmer_local"]):
            try:
                pp = call(snd, "To PointProcess (periodic, cc)", 60.0, 500.0)
                if np.isfinite(pert["jitter_local"]):
                    j_ref = call(pp, "Get jitter (local)", 0.0, 0.0, 1.0 / 500.0, 1.0 / 60.0, 1.3)
                    if j_ref is not None and np.isfinite(j_ref):
                        jitter_abs_pp.append(abs(float(pert["jitter_local"]) - float(j_ref)) * 100.0)
                if np.isfinite(pert["shimmer_local"]):
                    s_ref = call([snd, pp], "Get shimmer (local)", 0.0, 0.0, 1.0 / 500.0, 1.0 / 60.0, 1.3, 1.6)
                    if s_ref is not None and np.isfinite(s_ref):
                        shimmer_abs_pp.append(abs(float(pert["shimmer_local"]) - float(s_ref)) * 100.0)
            except Exception:
                pass

        # 同一稳态元音核片段（>=100ms）苹果对苹果复测 Jitter / Shimmer
        seg_span = _longest_voiced_segment(yin["voiced_mask"], yin["frame_centers_sec"], hop_ms=10.0, min_ms=100.0)
        if seg_span is not None:
            t0_s, t1_s = seg_span
            s0_i = max(0, int(round(t0_s * sr)))
            s1_i = min(src.size, int(round(t1_s * sr)))
            if s1_i - s0_i >= int(round(0.10 * sr)):
                seg_eligible_utts += 1
                seg_wav = src[s0_i:s1_i]
                seg_yin = extract_yin_f0(seg_wav, sr=sr, speech_mask_25ms=None, speech_centers_sec=None)
                seg_pert = extract_perturbation_and_hnr(
                    seg_wav, sr=sr, yin_result=seg_yin, clip_ratio=float(qc["clip_ratio"]), min_segment_ms=80.0, min_cycle_pairs=10
                )
                if np.isfinite(seg_pert["jitter_local"]):
                    seg_jitter_ours_valid += 1
                if np.isfinite(seg_pert["shimmer_local"]):
                    seg_shimmer_ours_valid += 1
                try:
                    seg_snd = parselmouth.Sound(seg_wav, sampling_frequency=float(sr))
                    seg_pp = call(seg_snd, "To PointProcess (periodic, cc)", 60.0, 500.0)
                    if np.isfinite(seg_pert["jitter_local"]):
                        jr = call(seg_pp, "Get jitter (local)", 0.0, 0.0, 1.0 / 500.0, 1.0 / 60.0, 1.3)
                        if jr is not None and np.isfinite(jr):
                            diff_pp = (float(seg_pert["jitter_local"]) - float(jr)) * 100.0
                            seg_jitter_signed_pp.append(diff_pp)
                            seg_jitter_abs_pp.append(abs(diff_pp))
                    if np.isfinite(seg_pert["shimmer_local"]):
                        sr_val = call([seg_snd, seg_pp], "Get shimmer (local)", 0.0, 0.0, 1.0 / 500.0, 1.0 / 60.0, 1.3, 1.6)
                        if sr_val is not None and np.isfinite(sr_val):
                            diff_pp = (float(seg_pert["shimmer_local"]) - float(sr_val)) * 100.0
                            seg_shimmer_signed_pp.append(diff_pp)
                            seg_shimmer_abs_pp.append(abs(diff_pp))
                except Exception:
                    pass

        # 三路采样率对比
        f_var: dict[str, dict[str, Any]] = {}
        for vid in ("16k_full", "16k_lp35", "8k_lp35"):
            fv = extract_utterance_features(sig, sr=sr, config=cfg, variant_id=vid)
            f_var[vid] = fv
            sr_f3_det[vid].append(float(fv["f3_detect_rate"]))
            if np.isfinite(fv["jitter_local"]):
                sr_jitter_valid[vid] += 1
            if np.isfinite(fv["shimmer_local"]):
                sr_shimmer_valid[vid] += 1

        if np.isfinite(f_var["16k_full"]["f3_median"]) and np.isfinite(f_var["16k_lp35"]["f3_median"]):
            f3_diff_16lp_vs_full.append(abs(float(f_var["16k_lp35"]["f3_median"]) - float(f_var["16k_full"]["f3_median"])))
        if np.isfinite(f_var["16k_lp35"]["f3_median"]) and np.isfinite(f_var["8k_lp35"]["f3_median"]):
            f3_diff_8lp_vs_16lp.append(abs(float(f_var["8k_lp35"]["f3_median"]) - float(f_var["16k_lp35"]["f3_median"])))

    n_utts = len(dev_rows)
    f0_arr = np.array(f0_rel_errs, dtype=np.float64)
    total_praat_voiced = vu_tp + vu_fn
    voiced_recall = round(vu_tp / max(total_praat_voiced, 1) * 100.0, 2)

    yin_thresh_summary: dict[str, dict[str, float]] = {}
    for k, b in yin_thresh_diag.items():
        re_arr = np.array(b["rel_errs"], dtype=np.float64)
        tp, fp, fn = b["tp"], b["fp"], b["fn"]
        yin_thresh_summary[k] = {
            "recall_vs_praat_pct": round(tp / max(tp + fn, 1) * 100.0, 2),
            "precision_vs_praat_pct": round(tp / max(tp + fp, 1) * 100.0, 2),
            "median_rel_err_pct": round(float(np.median(re_arr) * 100.0), 3) if re_arr.size else float("nan"),
            "gross_err_pct": round(b["gross"] / max(re_arr.size, 1) * 100.0, 3),
        }

    summary: dict[str, Any] = {
        "dev5_pids": dev5_pids,
        "config_hash": config_hash,
        "utterances_evaluated": n_utts,
        "f0_vs_praat": {
            "common_voiced_frames": int(f0_arr.size),
            "voiced_recall_vs_praat_pct": voiced_recall,
            "median_rel_err_pct": round(float(np.median(f0_arr) * 100.0), 3),
            "p90_rel_err_pct": round(float(np.percentile(f0_arr, 90) * 100.0), 3),
            "gross_err_gt20pct_rate_pct": round(float(f0_gross_count / max(f0_arr.size, 1) * 100.0), 3),
            "voiced_unvoiced_confusion": {
                "TP_both_voiced": vu_tp,
                "FP_ours_only": vu_fp,
                "FN_praat_only": vu_fn,
                "TN_both_unvoiced": vu_tn,
            },
            "fn_breakdown": {
                "total_fn": vu_fn,
                "dropped_by_vad": fn_by_vad,
                "dropped_by_vad_pct_of_fn": round(fn_by_vad / max(vu_fn, 1) * 100.0, 2),
                "dropped_by_energy_floor_55dbfs": fn_by_energy_floor,
                "dropped_by_energy_floor_pct_of_fn": round(fn_by_energy_floor / max(vu_fn, 1) * 100.0, 2),
                "dropped_by_yin_threshold_015": fn_by_yin_thresh,
                "dropped_by_yin_threshold_pct_of_fn": round(fn_by_yin_thresh / max(vu_fn, 1) * 100.0, 2),
                "dropped_by_edge_or_f0_range": fn_by_edge_or_range,
                "dropped_by_edge_or_range_pct_of_fn": round(fn_by_edge_or_range / max(vu_fn, 1) * 100.0, 2),
            },
            "yin_threshold_sensitivity_dev5": yin_thresh_summary,
        },
        "perturbation_hnr_vs_praat_whole_utterance": {
            "ours_jitter_valid_utts": ours_jitter_valid_utts,
            "ours_jitter_coverage_pct": round(ours_jitter_valid_utts / max(n_utts, 1) * 100.0, 2),
            "jitter_paired_utts": len(jitter_abs_pp),
            "jitter_median_abs_diff_pp": round(float(np.median(jitter_abs_pp)), 3) if jitter_abs_pp else None,
            "jitter_p90_abs_diff_pp": round(float(np.percentile(jitter_abs_pp, 90)), 3) if jitter_abs_pp else None,
            "ours_shimmer_valid_utts": ours_shimmer_valid_utts,
            "ours_shimmer_coverage_pct": round(ours_shimmer_valid_utts / max(n_utts, 1) * 100.0, 2),
            "shimmer_paired_utts": len(shimmer_abs_pp),
            "shimmer_median_abs_diff_pp": round(float(np.median(shimmer_abs_pp)), 3) if shimmer_abs_pp else None,
            "shimmer_p90_abs_diff_pp": round(float(np.percentile(shimmer_abs_pp, 90)), 3) if shimmer_abs_pp else None,
            "hnr_paired_utts": len(hnr_abs_db),
            "hnr_coverage_pct": round(len(hnr_abs_db) / max(n_utts, 1) * 100.0, 2),
            "hnr_median_abs_diff_db": round(float(np.median(hnr_abs_db)), 3) if hnr_abs_db else None,
            "hnr_p90_abs_diff_db": round(float(np.percentile(hnr_abs_db, 90)), 3) if hnr_abs_db else None,
        },
        "perturbation_same_steady_vowel_segment": {
            "eligible_segments_ge100ms": seg_eligible_utts,
            "ours_jitter_valid": seg_jitter_ours_valid,
            "ours_jitter_coverage_pct": round(seg_jitter_ours_valid / max(seg_eligible_utts, 1) * 100.0, 2),
            "jitter_paired": len(seg_jitter_abs_pp),
            "jitter_median_abs_diff_pp": round(float(np.median(seg_jitter_abs_pp)), 3) if seg_jitter_abs_pp else None,
            "jitter_median_signed_diff_pp": round(float(np.median(seg_jitter_signed_pp)), 3) if seg_jitter_signed_pp else None,
            "jitter_p90_abs_diff_pp": round(float(np.percentile(seg_jitter_abs_pp, 90)), 3) if seg_jitter_abs_pp else None,
            "ours_shimmer_valid": seg_shimmer_ours_valid,
            "ours_shimmer_coverage_pct": round(seg_shimmer_ours_valid / max(seg_eligible_utts, 1) * 100.0, 2),
            "shimmer_paired": len(seg_shimmer_abs_pp),
            "shimmer_median_abs_diff_pp": round(float(np.median(seg_shimmer_abs_pp)), 3) if seg_shimmer_abs_pp else None,
            "shimmer_median_signed_diff_pp": round(float(np.median(seg_shimmer_signed_pp)), 3) if seg_shimmer_signed_pp else None,
            "shimmer_p90_abs_diff_pp": round(float(np.percentile(seg_shimmer_abs_pp, 90)), 3) if seg_shimmer_abs_pp else None,
        },
        "lpc_formants_vs_praat_burg": {
            "f1_median_abs_err_hz": round(float(np.median(f1_abs_errs)), 2),
            "f1_p90_abs_err_hz": round(float(np.percentile(f1_abs_errs, 90)), 2),
            "f1_mean_detect_rate_pct": round(float(np.mean(f1_det_rates) * 100.0), 2),
            "f2_median_abs_err_hz": round(float(np.median(f2_abs_errs)), 2),
            "f2_p90_abs_err_hz": round(float(np.percentile(f2_abs_errs, 90)), 2),
            "f2_mean_detect_rate_pct": round(float(np.mean(f2_det_rates) * 100.0), 2),
            "f3_median_abs_err_hz": round(float(np.median(f3_abs_errs)), 2),
            "f3_p90_abs_err_hz": round(float(np.percentile(f3_abs_errs, 90)), 2),
            "f3_mean_detect_rate_pct": round(float(np.mean(f3_det_rates) * 100.0), 2),
        },
        "mfcc_vs_librosa": {
            "median_rel_frobenius_err": float(f"{np.median(mfcc_rel_frob):.3e}"),
            "max_rel_frobenius_err": float(f"{np.max(mfcc_rel_frob):.3e}"),
        },
        "three_way_sr_dev5_comparison": {
            vid: {
                "f3_mean_detect_rate_pct": round(float(np.mean(sr_f3_det[vid]) * 100.0), 2),
                "jitter_coverage_pct": round(float(sr_jitter_valid[vid] / max(n_utts, 1) * 100.0), 2),
                "shimmer_coverage_pct": round(float(sr_shimmer_valid[vid] / max(n_utts, 1) * 100.0), 2),
            }
            for vid in ("16k_full", "16k_lp35", "8k_lp35")
        },
        "f3_shift_16k_lp35_vs_16k_full_median_hz": round(float(np.median(f3_diff_16lp_vs_full)), 2) if f3_diff_16lp_vs_full else None,
        "f3_shift_8k_lp35_vs_16k_lp35_median_hz": round(float(np.median(f3_diff_8lp_vs_16lp)), 2) if f3_diff_8lp_vs_16lp else None,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "dev5_verification_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 生成详细 Markdown 报告
    f0s = summary["f0_vs_praat"]
    fnb = f0s["fn_breakdown"]
    ps = summary["perturbation_hnr_vs_praat_whole_utterance"]
    ss = summary["perturbation_same_steady_vowel_segment"]
    ls = summary["lpc_formants_vs_praat_burg"]
    ms = summary["mfcc_vs_librosa"]
    sr3 = summary["three_way_sr_dev5_comparison"]

    md = [
        "# 冻结 `dev_5` 正式 DSP 算子误差核验与补测诊断报告",
        "",
        f"- **冻结受试者名单**：`{', '.join(dev5_pids)}`",
        f"- **评估样本**：`dev_5` 主监督队列全量 **{n_utts}** 条自然朗读句（零挑片）",
        f"- **配置摘要 `config_hash`**：`{config_hash}`",
        "",
        "## 1. 核心算子精度核验总表（独立统计各自有效覆盖率）",
        "| 算子 | 对比标准 | 中位误差 | P90 误差 | 各自有效覆盖率 / 检出率 | 工程目标线 |",
        "| :--- | :--- | ---: | ---: | ---: | :--- |",
        f"| **60 ms YIN $F_0$** | Praat AC ({f0s['common_voiced_frames']} 共同浊音帧) | **{f0s['median_rel_err_pct']}%** | {f0s['p90_rel_err_pct']}% | 召回 {f0s['voiced_recall_vs_praat_pct']}% / 毛误差 **{f0s['gross_err_gt20pct_rate_pct']}%** | $\\le 3\\%$, 毛误差 $\\le 5\\%$ |",
        f"| **Jitter (同稳态元音核)** | 同段 Praat PointProcess (`>=100ms`) | **{ss['jitter_median_abs_diff_pp']} pp** | {ss['jitter_p90_abs_diff_pp']} pp | {ss['ours_jitter_coverage_pct']}% ({ss['ours_jitter_valid']}/{ss['eligible_segments_ge100ms']}) | $\\le 0.3$ pp |",
        f"| **Shimmer (同稳态元音核)** | 同段 Praat PointProcess (`>=100ms`) | **{ss['shimmer_median_abs_diff_pp']} pp** | {ss['shimmer_p90_abs_diff_pp']} pp | {ss['ours_shimmer_coverage_pct']}% ({ss['ours_shimmer_valid']}/{ss['eligible_segments_ge100ms']}) | $\\le 1.0$ pp |",
        f"| **Jitter (全句口径)** | 全句 Praat PointProcess | {ps['jitter_median_abs_diff_pp']} pp | {ps['jitter_p90_abs_diff_pp']} pp | {ps['ours_jitter_coverage_pct']}% ({ps['ours_jitter_valid_utts']}/{n_utts}) | 仅供对比 |",
        f"| **Shimmer (全句口径)** | 全句 Praat PointProcess | {ps['shimmer_median_abs_diff_pp']} pp | {ps['shimmer_p90_abs_diff_pp']} pp | {ps['ours_shimmer_coverage_pct']}% ({ps['ours_shimmer_valid_utts']}/{n_utts}) | 仅供对比 |",
        f"| **Boersma HNR** | Praat Harmonicity CC | **{ps['hnr_median_abs_diff_db']} dB** | {ps['hnr_p90_abs_diff_db']} dB | {ps['hnr_coverage_pct']}% ({ps['hnr_paired_utts']}/{n_utts}) | $\\le 3.0$ dB |",
        f"| **LPC $F_1$ / $F_2$ / $F_3$** | Praat Burg | **{ls['f1_median_abs_err_hz']} / {ls['f2_median_abs_err_hz']} / {ls['f3_median_abs_err_hz']} Hz** | {ls['f1_p90_abs_err_hz']} / {ls['f2_p90_abs_err_hz']} / {ls['f3_p90_abs_err_hz']} Hz | {ls['f1_mean_detect_rate_pct']}% / {ls['f2_mean_detect_rate_pct']}% / {ls['f3_mean_detect_rate_pct']}% | $\\le 100/150/250$ Hz |",
        f"| **HTK MFCC** | `librosa` 同参对齐 | **{ms['median_rel_frobenius_err']:.2e}** | max: **{ms['max_rel_frobenius_err']:.2e}** | 100.0% | $\\le 10^{-5}$ |",
        "",
        f"## 2. 相对 Praat 浊音漏检（FN = {fnb['total_fn']:,} 帧）精确归因拆分",
        "| 漏检来源（互斥顺序拆分） | 帧数 | 占总 FN 比例 |",
        "| :--- | ---: | ---: |",
        f"| **① VAD 筛选剔除 (`speech_mask == False`)** | **{fnb['dropped_by_vad']}** | **{fnb['dropped_by_vad_pct_of_fn']}%** |",
        f"| **② YIN 底噪地板拦截 (`E <= -55 dBFS`)** | {fnb['dropped_by_energy_floor_55dbfs']} | {fnb['dropped_by_energy_floor_pct_of_fn']}% |",
        f"| **③ YIN 周期门限拦截 (`min d'(tau) >= 0.15`)** | **{fnb['dropped_by_yin_threshold_015']}** | **{fnb['dropped_by_yin_threshold_pct_of_fn']}%** |",
        f"| **④ 帧边界有效样点不足或 F0 越界** | {fnb['dropped_by_edge_or_f0_range']} | {fnb['dropped_by_edge_or_range_pct_of_fn']}% |",
        "",
        "### YIN 门限敏感性诊断（`dev_5` 固定 VAD 下，仅作诊断参考，未改动冻结参数）",
        "| `yin_threshold` | 相对 Praat 浊音召回率 | 相对 Praat 浊音精确率 | 中位相对误差 | 毛误差率 (>20%) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for th_k, tv in f0s["yin_threshold_sensitivity_dev5"].items():
        md.append(
            f"| `{th_k}` | {tv['recall_vs_praat_pct']}% | {tv['precision_vs_praat_pct']}% | {tv['median_rel_err_pct']}% | {tv['gross_err_pct']}% |"
        )
    md += [
        "",
        "## 3. `dev_5` 三路采样率对照（独立统计 Jitter 与 Shimmer 覆盖率）",
        "| 变体 | $F_3$ 平均检出率 | Jitter 覆盖率 | Shimmer 覆盖率 |",
        "| :--- | ---: | ---: | ---: |",
        f"| `16k_full` | {sr3['16k_full']['f3_mean_detect_rate_pct']}% | {sr3['16k_full']['jitter_coverage_pct']}% | {sr3['16k_full']['shimmer_coverage_pct']}% |",
        f"| `16k_lp35` | {sr3['16k_lp35']['f3_mean_detect_rate_pct']}% | {sr3['16k_lp35']['jitter_coverage_pct']}% | {sr3['16k_lp35']['shimmer_coverage_pct']}% |",
        f"| `8k_lp35` | {sr3['8k_lp35']['f3_mean_detect_rate_pct']}% | {sr3['8k_lp35']['jitter_coverage_pct']}% | {sr3['8k_lp35']['shimmer_coverage_pct']}% |",
    ]
    md_path = output_dir / "dev5_verification_report.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="在冻结 dev_5 名单上运行正式 DSP 算子误差核验与补测诊断")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("DATA_ROOT", ".")))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--output-dir", type=Path, required=True)
    pids = parser.add_mutually_exclusive_group(required=True)
    pids.add_argument("--pids", nargs=5, help="Explicit frozen development PIDs")
    pids.add_argument("--dev-pids", type=Path, help="Local UTF-8 file containing five frozen PIDs")
    args = parser.parse_args()

    res = run_dev5_verification(
        manifest_path=args.manifest,
        data_root=args.data_root,
        config_path=args.config,
        output_dir=args.output_dir,
        dev5_pids=(args.dev_pids.read_text(encoding="utf-8-sig").split() if args.dev_pids else args.pids),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
