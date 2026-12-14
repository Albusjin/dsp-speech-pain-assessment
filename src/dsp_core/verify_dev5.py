"""在冻结的 dev_5 受试者名单上执行正式 DSP 算子误差核验（对照 Praat & librosa）与三路采样率对照审计。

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
    apply_sampling_variant,
    apply_window,
    frame_signal_with_meta,
    load_wav_pcm16_fullscale,
    prepare_dual_branches,
)
from src.utils.config import compute_config_hash, load_config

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
    if len(dev5_pids) != 5 or len(dev5_set) != 5:
        raise ValueError("Provide five distinct frozen development PIDs")

    with manifest_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # 仅取 dev_5 主监督队列（exclusion_reason == ""）
    dev_rows = [
        r for r in rows
        if r["pid"] in dev5_set and r.get("exclusion_reason", "").strip() == ""
    ]

    if {r["pid"] for r in dev_rows} != dev5_set:
        raise ValueError("Every frozen development PID must have eligible manifest rows")

    # 1. F0 vs Praat AC + 清浊混淆矩阵
    f0_rel_errs: list[float] = []
    f0_gross_count = 0
    vu_tp = vu_fp = vu_fn = vu_tn = 0

    # 2. Formants F1/F2/F3 vs Praat Burg + 检出率
    f1_abs_errs: list[float] = []
    f2_abs_errs: list[float] = []
    f3_abs_errs: list[float] = []
    f1_det_rates: list[float] = []
    f2_det_rates: list[float] = []
    f3_det_rates: list[float] = []

    # 3. Jitter / Shimmer / HNR vs Praat (句级对比)
    jitter_abs_pp: list[float] = []
    shimmer_abs_pp: list[float] = []
    hnr_abs_db: list[float] = []

    # 4. HTK MFCC vs librosa 相对 Frobenius 误差
    mfcc_rel_frob: list[float] = []

    # 5. 三路采样率 F3 与微扰对比（dev_5 全量主队列）
    sr_f3_det: dict[str, list[float]] = {"16k_full": [], "16k_lp35": [], "8k_lp35": []}
    sr_jitter_valid: dict[str, int] = {"16k_full": 0, "16k_lp35": 0, "8k_lp35": 0}
    f3_diff_16lp_vs_full: list[float] = []
    f3_diff_8lp_vs_16lp: list[float] = []

    for r in dev_rows:
        wav_path = data_root / r["wav_path"]
        sig, sr = load_wav_pcm16_fullscale(wav_path)
        src, vt, qc = prepare_dual_branches(sig, pre_emphasis_coeff=0.97)

        m25_src = frame_signal_with_meta(src, sr=sr, frame_ms=25.0, hop_ms=10.0)
        m25_vt = frame_signal_with_meta(vt, sr=sr, frame_ms=25.0, hop_ms=10.0)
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
        pert = extract_perturbation_and_hnr(
            src,
            sr=sr,
            yin_result=yin,
            clip_ratio=float(qc["clip_ratio"]),
        )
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

        # MFCC vs librosa exact check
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
        for tc, f_est, v_ours in zip(yin["frame_centers_sec"], yin["f0_hz_track"], yin["voiced_mask"]):
            f_ref = pitch.get_value_at_time(float(tc))
            v_ref = bool(f_ref is not None and not np.isnan(f_ref) and f_ref > 0)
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
            else:
                vu_tn += 1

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

        # Praat PointProcess Jitter/Shimmer & Harmonicity HNR
        try:
            harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=60.0)
            h_vals = harm.values[harm.values > -100.0]
            if h_vals.size > 0 and np.isfinite(pert["hnr_db"]):
                hnr_abs_db.append(abs(float(pert["hnr_db"]) - float(np.median(h_vals))))
        except Exception:
            pass

        if np.isfinite(pert["jitter_local"]) and np.isfinite(pert["shimmer_local"]):
            try:
                pp = call(snd, "To PointProcess (periodic, cc)", 60.0, 500.0)
                j_ref = call(pp, "Get jitter (local)", 0.0, 0.0, 0.0001, 0.02, 1.3)
                s_ref = call([snd, pp], "Get shimmer (local)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6)
                if j_ref is not None and np.isfinite(j_ref):
                    jitter_abs_pp.append(abs(float(pert["jitter_local"]) - float(j_ref)) * 100.0)
                if s_ref is not None and np.isfinite(s_ref):
                    shimmer_abs_pp.append(abs(float(pert["shimmer_local"]) - float(s_ref)) * 100.0)
            except Exception:
                pass

        # 三路采样率对比（F3 检出率 + 共同有效句 F3 频偏 + 微扰有效覆盖）
        f_var: dict[str, dict[str, Any]] = {}
        for vid in ("16k_full", "16k_lp35", "8k_lp35"):
            fv = extract_utterance_features(sig, sr=sr, config=cfg, variant_id=vid)
            f_var[vid] = fv
            sr_f3_det[vid].append(float(fv["f3_detect_rate"]))
            if np.isfinite(fv["jitter_local"]):
                sr_jitter_valid[vid] += 1

        if np.isfinite(f_var["16k_full"]["f3_median"]) and np.isfinite(f_var["16k_lp35"]["f3_median"]):
            f3_diff_16lp_vs_full.append(abs(float(f_var["16k_lp35"]["f3_median"]) - float(f_var["16k_full"]["f3_median"])))
        if np.isfinite(f_var["16k_lp35"]["f3_median"]) and np.isfinite(f_var["8k_lp35"]["f3_median"]):
            f3_diff_8lp_vs_16lp.append(abs(float(f_var["8k_lp35"]["f3_median"]) - float(f_var["16k_lp35"]["f3_median"])))

    n_utts = len(dev_rows)
    f0_arr = np.array(f0_rel_errs, dtype=np.float64)
    summary: dict[str, Any] = {
        "dev5_pids": dev5_pids,
        "config_hash": config_hash,
        "utterances_evaluated": n_utts,
        "f0_vs_praat": {
            "common_voiced_frames": int(f0_arr.size),
            "median_rel_err_pct": round(float(np.median(f0_arr) * 100.0), 3),
            "p90_rel_err_pct": round(float(np.percentile(f0_arr, 90) * 100.0), 3),
            "gross_err_gt20pct_rate_pct": round(float(f0_gross_count / max(f0_arr.size, 1) * 100.0), 3),
            "voiced_unvoiced_confusion": {
                "TP_both_voiced": vu_tp,
                "FP_ours_only": vu_fp,
                "FN_praat_only": vu_fn,
                "TN_both_unvoiced": vu_tn,
            },
        },
        "perturbation_hnr_vs_praat": {
            "jitter_utterances": len(jitter_abs_pp),
            "jitter_coverage_pct": round(len(jitter_abs_pp) / max(n_utts, 1) * 100.0, 2),
            "jitter_median_abs_diff_pp": round(float(np.median(jitter_abs_pp)), 3) if jitter_abs_pp else None,
            "jitter_p90_abs_diff_pp": round(float(np.percentile(jitter_abs_pp, 90)), 3) if jitter_abs_pp else None,
            "shimmer_utterances": len(shimmer_abs_pp),
            "shimmer_median_abs_diff_pp": round(float(np.median(shimmer_abs_pp)), 3) if shimmer_abs_pp else None,
            "shimmer_p90_abs_diff_pp": round(float(np.percentile(shimmer_abs_pp, 90)), 3) if shimmer_abs_pp else None,
            "hnr_utterances": len(hnr_abs_db),
            "hnr_median_abs_diff_db": round(float(np.median(hnr_abs_db)), 3) if hnr_abs_db else None,
            "hnr_p90_abs_diff_db": round(float(np.percentile(hnr_abs_db, 90)), 3) if hnr_abs_db else None,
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
            }
            for vid in ("16k_full", "16k_lp35", "8k_lp35")
        },
        "f3_shift_16k_lp35_vs_16k_full_median_hz": round(float(np.median(f3_diff_16lp_vs_full)), 2) if f3_diff_16lp_vs_full else None,
        "f3_shift_8k_lp35_vs_16k_lp35_median_hz": round(float(np.median(f3_diff_8lp_vs_16lp)), 2) if f3_diff_8lp_vs_16lp else None,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "dev5_verification_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 同步输出可读 Markdown 报告
    f0s = summary["f0_vs_praat"]
    ps = summary["perturbation_hnr_vs_praat"]
    ls = summary["lpc_formants_vs_praat_burg"]
    ms = summary["mfcc_vs_librosa"]
    sr3 = summary["three_way_sr_dev5_comparison"]

    md = [
        "# 冻结 `dev_5` 正式 DSP 算子误差核验报告",
        "",
        f"- **冻结受试者名单**：`{', '.join(dev5_pids)}`",
        f"- **评估样本**：`dev_5` 主监督队列全量 **{n_utts}** 条自然朗读句（零挑片）",
        f"- **配置摘要 `config_hash`**：`{config_hash}`",
        "",
        "## 1. 核心算子精度核验总表（对照 Praat & librosa）",
        "| 算子 | 对比标准 | 中位误差 | P90 误差 | 检出率 / 覆盖率 | 工程目标线 |",
        "| :--- | :--- | ---: | ---: | ---: | :--- |",
        f"| **60 ms YIN $F_0$** | Praat AC ({f0s['common_voiced_frames']} 共同浊音帧) | **{f0s['median_rel_err_pct']}%** | {f0s['p90_rel_err_pct']}% | 毛误差(>20%): **{f0s['gross_err_gt20pct_rate_pct']}%** | $\\le 3\\%$, 毛误差 $\\le 5\\%$ |",
        f"| **Jitter (local)** | Praat PointProcess (自然短句) | **{ps['jitter_median_abs_diff_pp']} pp** | {ps['jitter_p90_abs_diff_pp']} pp | {ps['jitter_coverage_pct']}% ({ps['jitter_utterances']}/{n_utts}) | 稳定元音 $\\le 0.3$ pp |",
        f"| **Shimmer (local)** | Praat PointProcess (自然短句) | **{ps['shimmer_median_abs_diff_pp']} pp** | {ps['shimmer_p90_abs_diff_pp']} pp | {ps['jitter_coverage_pct']}% ({ps['shimmer_utterances']}/{n_utts}) | 稳定元音 $\\le 1.0$ pp |",
        f"| **Boersma HNR** | Praat Harmonicity CC | **{ps['hnr_median_abs_diff_db']} dB** | {ps['hnr_p90_abs_diff_db']} dB | {round(ps['hnr_utterances']/max(n_utts,1)*100,1)}% | $\\le 3.0$ dB |",
        f"| **LPC $F_1$** | Praat Burg | **{ls['f1_median_abs_err_hz']} Hz** | {ls['f1_p90_abs_err_hz']} Hz | {ls['f1_mean_detect_rate_pct']}% | $\\le 100$ Hz |",
        f"| **LPC $F_2$** | Praat Burg | **{ls['f2_median_abs_err_hz']} Hz** | {ls['f2_p90_abs_err_hz']} Hz | {ls['f2_mean_detect_rate_pct']}% | $\\le 150$ Hz |",
        f"| **LPC $F_3$** | Praat Burg | **{ls['f3_median_abs_err_hz']} Hz** | {ls['f3_p90_abs_err_hz']} Hz | {ls['f3_mean_detect_rate_pct']}% | $\\le 250$ Hz |",
        f"| **HTK MFCC** | `librosa` 同参对齐 | **{ms['median_rel_frobenius_err']:.2e}** | max: **{ms['max_rel_frobenius_err']:.2e}** | 100.0% | $\\le 10^{-5}$ |",
        "",
        "## 2. 清浊音判定混淆表（手写 YIN vs Praat AC）",
        f"- 双方均浊音（TP）：**{f0s['voiced_unvoiced_confusion']['TP_both_voiced']}** | 仅手写浊音（FP）：{f0s['voiced_unvoiced_confusion']['FP_ours_only']}",
        f"- 仅 Praat 浊音（FN）：{f0s['voiced_unvoiced_confusion']['FN_praat_only']} | 双方均清/静音（TN）：**{f0s['voiced_unvoiced_confusion']['TN_both_unvoiced']}**",
        "",
        "## 3. `dev_5` 三路采样率对照（$F_3$ 检出率与微扰覆盖率）",
        "| 变体 | $F_3$ 平均检出率 | Jitter/Shimmer 有效覆盖率 |",
        "| :--- | ---: | ---: |",
        f"| `16k_full` | {sr3['16k_full']['f3_mean_detect_rate_pct']}% | {sr3['16k_full']['jitter_coverage_pct']}% |",
        f"| `16k_lp35` | {sr3['16k_lp35']['f3_mean_detect_rate_pct']}% | {sr3['16k_lp35']['jitter_coverage_pct']}% |",
        f"| `8k_lp35` | {sr3['8k_lp35']['f3_mean_detect_rate_pct']}% | {sr3['8k_lp35']['jitter_coverage_pct']}% |",
        "",
        f"- 共同有效句 $F_3$ 中位频偏：`16k_lp35` vs `16k_full` = **{summary['f3_shift_16k_lp35_vs_16k_full_median_hz']} Hz**；`8k_lp35` vs `16k_lp35` = **{summary['f3_shift_8k_lp35_vs_16k_lp35_median_hz']} Hz**。",
    ]
    md_path = output_dir / "dev5_verification_report.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="在冻结 dev_5 名单上运行正式 DSP 算子误差核验")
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
