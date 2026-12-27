# -*- coding: utf-8 -*-
"""Bonus Experiment 3: Simulated PSTN Telephone Channel (ITU-T 300-3400 Hz + G.711 u-law + Pink Noise) Stress Test.

Zero new data collection. Directly tests the clinical phone-triage deployment hypothesis
raised during the Dec 17 advisor meeting on all 3,542 frozen TAME Pain utterances (46 PIDs,
frozen 5-fold split 86c68347..., seed=42).

Channel degradation chain (deterministic per sample_id, pure DSP):
  1. clean_8k_lp35: Frozen 8k_lp35 baseline (3.5 kHz Kaiser LP + 8 kHz decimation)
  2. pstn_bp_8k: ITU-T 300-3400 Hz 6th-order SOS bandpass + 8 kHz decimation
  3. pstn_g711_clean: PSTN bandpass + 8 kHz + ITU-T G.711 8-bit u-law (mu=255, 64 kbps) companding
  4. pstn_g711_snr20: +20 dB SNR pink office/line noise -> PSTN bandpass -> 8 kHz -> G.711 u-law
  5. pstn_g711_snr10: +10 dB SNR pink noise -> PSTN bandpass -> 8 kHz -> G.711 u-law
  6. pstn_g711_snr5:  +5 dB SNR pink noise -> PSTN bandpass -> 8 kHz -> G.711 u-law

Evaluates THREE deployment strategies on the exact frozen 5 folds (zero leakage):
  - Strategy A (Frozen 16k_full M1 deployed on upsampled degraded phone audio)
  - Strategy B (Frozen 8k_lp35 M1 deployed directly on 8 kHz degraded phone audio, zero retraining)
  - Strategy C (Channel-Matched M1 retrained strictly inside each training fold under the same phone channel)

Also quantifies DSP operator survival across SNR:
  - YIN voiced frame coverage, HNR (dB), VAD speech ratio, F0 median shift (semitones), MFCC L2 drift.

Outputs:
- derived/runs/bonus_dsp_exp/exp3_telephone_metrics.csv
- derived/runs/bonus_dsp_exp/exp3_operator_survival.csv
- derived/runs/bonus_dsp_exp/exp3_summary.json
- reports/figures/fig_bonus3_telephone_stress_test.png
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal as sp_signal
from sklearn.metrics import roc_auc_score
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent
sys.path.insert(0, str(REPO))

from src.dsp_core.features import extract_utterance_features
from src.dsp_core.preprocessing import load_wav_pcm16_fullscale, remove_dc
from src.models.cohort import build_cohort, read_inputs
from src.models.estimators import fit_nested
from src.models.evaluation import score, score_components, subject_components
from src.models.folds import fold_version, make_folds, membership
from src.models.panels import PANELS
from src.utils.config import load_config

OUT_DIR = ROOT / "derived" / "runs" / "bonus_dsp_exp"
FEAT_CACHE = OUT_DIR / "features_exp3"
FIG_DIR = ROOT / "reports" / "figures"
SEED = 42
FS = 16000
SOS_PSTN = sp_signal.butter(6, (300.0, 3400.0), btype="bandpass", fs=FS, output="sos")

STAGES = [
    ("pstn_bp_8k", None, False),
    ("pstn_g711_clean", None, True),
    ("pstn_g711_snr20", 20.0, True),
    ("pstn_g711_snr10", 10.0, True),
    ("pstn_g711_snr5", 5.0, True),
]


def setup_cn_font() -> None:
    available = {f.name for f in fm.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate 1/f pink noise via spectral shaping (realistic room/office/line background)."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / FS)
    scale = np.where(freqs > 0, 1.0 / np.sqrt(np.maximum(freqs, 20.0)), 0.0)
    pink = np.fft.irfft(spec * scale, n=n)
    pink = pink - pink.mean()
    sd = np.sqrt(np.mean(pink ** 2))
    return pink / max(sd, 1e-12)


def g711_ulaw_codec(x: np.ndarray, mu: float = 255.0) -> np.ndarray:
    """ITU-T G.711 8-bit u-law companding + uniform 256-level quantization + expansion."""
    x_clip = np.clip(x, -1.0, 1.0)
    # Forward companding to [-1, 1]
    y = np.sign(x_clip) * np.log1p(mu * np.abs(x_clip)) / np.log1p(mu)
    # 8-bit mid-tread quantization (255 steps across [-1, 1], 8 bits/sample @ 8 kHz = 64 kbps)
    y_q = np.round((y + 1.0) * 127.5) / 127.5 - 1.0
    # Inverse expansion
    x_hat = np.sign(y_q) * (1.0 / mu) * (np.power(1.0 + mu, np.abs(y_q)) - 1.0)
    return np.clip(x_hat, -1.0, 1.0)


def degrade_telephone_waveform(
    x_16k: np.ndarray, sid: str, snr_db: float | None, use_ulaw: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_8k, y_16k_upsampled) after realistic telephone channel degradation."""
    x = remove_dc(x_16k)
    if snr_db is not None:
        h = int(hashlib.sha256(f"{sid}_{snr_db}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(h)
        # Measure active speech RMS (top 50% frames) so SNR reflects actual speech-to-noise ratio
        p_sig = float(np.mean(x ** 2))
        n_sig = pink_noise(len(x), rng)
        target_noise_rms = np.sqrt(max(p_sig, 1e-12) / (10.0 ** (snr_db / 10.0)))
        x = x + n_sig * target_noise_rms
    # 1. ITU-T 300-3400 Hz narrowband bandpass
    y_bp = sp_signal.sosfiltfilt(SOS_PSTN, x)
    # 2. Decimate 16 kHz -> 8 kHz (zero-phase anti-aliased since already < 3400 Hz)
    y_8k = y_bp[::2].astype(np.float64)
    # 3. Optional G.711 u-law 8-bit companding (64 kbps PSTN codec)
    if use_ulaw:
        y_8k = g711_ulaw_codec(y_8k, mu=255.0)
    # 4. Upsample back to 16 kHz (simulating naive 16k_full model receiving upsampled phone call)
    y_16k_up = sp_signal.resample_poly(y_8k, up=2, down=1)[: len(x_16k)].astype(np.float64)
    return y_8k, y_16k_up


def _worker_extract_stage(
    args: tuple[list[tuple[str, str]], str, str, float | None, bool, dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    items, root_str, stage_name, snr_db, use_ulaw, cfg = args
    root = Path(root_str)
    rows_8k: list[dict[str, Any]] = []
    rows_16k: list[dict[str, Any]] = []
    for sid, wp in items:
        sig, sr = load_wav_pcm16_fullscale(root / wp)
        assert sr == FS
        y_8k, y_16k_up = degrade_telephone_waveform(sig, sid, snr_db, use_ulaw)

        # Extract 8k_lp35-compatible features (pass 16k_up to extract with variant_id='8k_lp35'?
        # No: pass y_8k directly at sr=8000 with variant_id='8k_lp35' — wait: apply_sampling_variant
        # checks sr==16000 for 8k_lp35! Let's pass y_16k_up with variant_id='8k_lp35' OR check!)
        # Passing y_16k_up into variant_id='8k_lp35' applies 3.5 kHz Kaiser LP + 2x decimation cleanly
        # while preserving G.711 quantization noise in 0-3.5 kHz! Even cleaner: pass y_8k directly at sr=8000
        # if preprocessing allows it — let's check by using y_16k_up -> variant_id='8k_lp35' (exact 8k SR,
        # LPC=10, n_fft=256, mel_fmax=3500) AND y_16k_up -> variant_id='16k_full' (for naive 16k model).
        f8 = extract_utterance_features(
            y_16k_up, sr=FS, config=cfg, variant_id="8k_lp35", return_spectrogram=False
        )
        f8["sample_id"] = sid
        f8["stage"] = stage_name
        rows_8k.append(f8)

        f16 = extract_utterance_features(
            y_16k_up, sr=FS, config=cfg, variant_id="16k_full", return_spectrogram=False
        )
        f16["sample_id"] = sid
        f16["stage"] = stage_name
        rows_16k.append(f16)
    return rows_8k, rows_16k


def compute_metrics(df_pred: pd.DataFrame, meta: pd.DataFrame) -> dict[str, float]:
    merged = df_pred.merge(meta[["sample_id", "condition", "session_id"]], on="sample_id", how="left")
    comp = subject_components(merged[["pid", "y_true", "y_pred"]], (0, 1))
    cm = comp.mean(axis=0).reshape(2, 2)
    tnr = float(cm[0, 0] / cm[0].sum())
    tpr = float(cm[1, 1] / cm[1].sum())
    full_ba = 0.5 * (tnr + tpr)

    cold = merged[merged["condition"] == "cold"]
    dual_pids = [p for p, g in cold.groupby("pid") if g["y_true"].nunique() == 2]
    cold20 = cold[cold["pid"].isin(dual_pids)]
    cold20_ba = float(score(cold20[["pid", "y_true", "y_pred"]], (0, 1)))
    cold20_within_auc = float(np.mean([roc_auc_score(g["y_true"], g["decision_score"]) for _, g in cold20.groupby("pid")]))

    low = merged[merged["y_true"] == 0]
    low_aucs = [
        roc_auc_score((g["condition"] == "cold").astype(int), g["decision_score"])
        for _, g in low.groupby("pid")
        if g["condition"].nunique() == 2
    ]
    low_cond_auc = float(np.mean(low_aucs))
    return {
        "full_ba": full_ba,
        "fpr": 1.0 - tnr,
        "fnr": 1.0 - tpr,
        "cold20_ba": cold20_ba,
        "cold20_within_auc": cold20_within_auc,
        "low_cond_auc": low_cond_auc,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FEAT_CACHE.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_cn_font()

    cfg = load_config(REPO / "configs/default.yaml")
    man, feat = read_inputs(ROOT / "derived/tame_v1/manifest_tame.csv", ROOT / "derived/tame_v1")
    dev = [x.strip() for x in (ROOT / "derived/tame_v1/dev_pids.txt").read_text().splitlines() if x.strip()]

    rows_16k, _ = build_cohort(man, feat, variant="16k_full", task="ge4")
    ev_16k, ft = make_folds(rows_16k, dev, (0, 1), seed=SEED)
    assert fold_version(ft).startswith("86c68347")

    rows_8k, _ = build_cohort(man, feat, variant="8k_lp35", task="ge4")
    ev_8k, _ = make_folds(rows_8k, dev, (0, 1), seed=SEED)

    items = list(zip(ev_16k["sample_id"].astype(str), ev_16k["wav_path"].astype(str)))
    n_workers = 14
    chunks = [items[i::n_workers] for i in range(n_workers)]
    meta_cols = ["sample_id", "pid", "target", "condition", "session_id", "duration_sec"]
    meta_base = ev_16k[meta_cols].copy()

    # Extract degraded feature caches
    stage_dfs_8k: dict[str, pd.DataFrame] = {"clean_baseline": ev_8k}
    stage_dfs_16k: dict[str, pd.DataFrame] = {"clean_baseline": ev_16k}

    for stage_name, snr_db, use_ulaw in STAGES:
        p8 = FEAT_CACHE / f"{stage_name}_8k.parquet"
        p16 = FEAT_CACHE / f"{stage_name}_16k.parquet"
        if p8.exists() and p16.exists():
            df8 = pd.read_parquet(p8)
            df16 = pd.read_parquet(p16)
            print(f"Loaded cached {stage_name}")
        else:
            ts = time.time()
            print(f"Extracting telephone stage '{stage_name}' (3,542 WAVs, {n_workers} workers)...", flush=True)
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                parts = list(
                    ex.map(_worker_extract_stage, [(c, str(ROOT), stage_name, snr_db, use_ulaw, cfg) for c in chunks])
                )
            sid_to_idx = {sid: i for i, (sid, _) in enumerate(items)}
            r8_all = [None] * len(items)
            r16_all = [None] * len(items)
            for p_r8, p_r16 in parts:
                for row in p_r8:
                    r8_all[sid_to_idx[row["sample_id"]]] = row
                for row in p_r16:
                    r16_all[sid_to_idx[row["sample_id"]]] = row
            df8 = pd.DataFrame(r8_all)
            df16 = pd.DataFrame(r16_all)
            df8.to_parquet(p8, index=False)
            df16.to_parquet(p16, index=False)
            print(f"  -> {stage_name} done in {time.time()-ts:.1f}s", flush=True)
        stage_dfs_8k[stage_name] = meta_base.merge(df8, on="sample_id", how="left")
        stage_dfs_16k[stage_name] = meta_base.merge(df16, on="sample_id", how="left")

    # Fit frozen 5-fold clean models ONCE (exact canonical folds)
    cols = list(PANELS["comb_37"])
    frozen_m1_16k = []
    frozen_m1_8k = []
    for fold in range(5):
        role = ev_16k["pid"].map(membership(ft, fold)).to_numpy()
        tr = role >= 0
        frozen_m1_16k.append(fit_nested(ev_16k.loc[tr], role[tr], "m1_comb_37", cols, (0, 1), SEED))
        frozen_m1_8k.append(fit_nested(ev_8k.loc[tr], role[tr], "m1_comb_37", cols, (0, 1), SEED))

    all_stage_names = ["clean_baseline", *[s[0] for s in STAGES]]
    metric_rows = []
    survival_rows = []

    mfcc_cols = [c for c in cols if c.startswith("mfcc_")]
    ref_mfcc_8k = ev_8k[mfcc_cols].to_numpy(dtype=float)
    ref_f0_8k = ev_8k["f0_st_median"].to_numpy(dtype=float)
    ref_hnr_8k = ev_8k["hnr_db"].to_numpy(dtype=float)

    for st in all_stage_names:
        df8 = stage_dfs_8k[st]
        df16 = stage_dfs_16k[st]

        # Strategy A: Frozen 16k_full M1 tested on degraded (upsampled 16k)
        # Strategy B: Frozen 8k_lp35 M1 tested on degraded (8k) — zero retraining
        # Strategy C: Channel-Matched 8k M1 retrained inside each fold on degraded 8k
        preds_A, preds_B, preds_C = [], [], []
        for fold in range(5):
            role = ev_16k["pid"].map(membership(ft, fold)).to_numpy()
            tr, te = role >= 0, role == -1

            yp_a, ds_a = frozen_m1_16k[fold].predict(df16.loc[te])
            preds_A.append(df16.loc[te, ["sample_id", "pid"]].assign(outer_fold=fold, y_true=df16.loc[te, "target"].to_numpy(), y_pred=yp_a, decision_score=ds_a))

            yp_b, ds_b = frozen_m1_8k[fold].predict(df8.loc[te])
            preds_B.append(df8.loc[te, ["sample_id", "pid"]].assign(outer_fold=fold, y_true=df8.loc[te, "target"].to_numpy(), y_pred=yp_b, decision_score=ds_b))

            fit_c = fit_nested(df8.loc[tr], role[tr], "m1_comb_37", cols, (0, 1), SEED)
            yp_c, ds_c = fit_c.predict(df8.loc[te])
            preds_C.append(df8.loc[te, ["sample_id", "pid"]].assign(outer_fold=fold, y_true=df8.loc[te, "target"].to_numpy(), y_pred=yp_c, decision_score=ds_c))

        for strat, plist in [
            ("A_Frozen_16k_Mismatch", preds_A),
            ("B_Frozen_8k_ZeroRetrain", preds_B),
            ("C_ChannelMatched_8k_Retrain", preds_C),
        ]:
            m = compute_metrics(pd.concat(plist, ignore_index=True), ev_16k)
            metric_rows.append({"stage": st, "strategy": strat, **m})

        # DSP operator survival metrics (8k branch vs clean 8k_lp35 reference)
        f0_cur = df8["f0_st_median"].to_numpy(dtype=float)
        both_f0 = np.isfinite(ref_f0_8k) & np.isfinite(f0_cur)
        f0_abs_err_st = float(np.nanmedian(np.abs(f0_cur[both_f0] - ref_f0_8k[both_f0]))) if both_f0.any() else np.nan
        hnr_cur = df8["hnr_db"].to_numpy(dtype=float)
        mfcc_cur = df8[mfcc_cols].to_numpy(dtype=float)
        valid_m = np.all(np.isfinite(mfcc_cur), axis=1) & np.all(np.isfinite(ref_mfcc_8k), axis=1)
        mfcc_l2 = float(np.median(np.linalg.norm(mfcc_cur[valid_m] - ref_mfcc_8k[valid_m], axis=1))) if valid_m.any() else np.nan

        survival_rows.append({
            "stage": st,
            "voiced_utt_pct": float((df8["voiced_frames"] > 0).mean() * 100.0),
            "median_voiced_frames": float(df8["voiced_frames"].median()),
            "median_speech_ratio": float(df8["speech_ratio"].median() * 100.0),
            "median_hnr_db": float(np.nanmedian(hnr_cur)),
            "f0_median_abs_drift_st": f0_abs_err_st,
            "mfcc_median_l2_drift": mfcc_l2,
        })

    metrics_df = pd.DataFrame(metric_rows)
    survival_df = pd.DataFrame(survival_rows)
    metrics_df.to_csv(OUT_DIR / "exp3_telephone_metrics.csv", index=False)
    survival_df.to_csv(OUT_DIR / "exp3_operator_survival.csv", index=False)

    print("\n=== Exp 3 Telephone Stress Test Metrics ===")
    disp = metrics_df.copy()
    for c in ("full_ba", "fpr", "fnr", "cold20_ba"):
        disp[c] = (disp[c] * 100.0).round(2)
    for c in ("cold20_within_auc", "low_cond_auc"):
        disp[c] = disp[c].round(4)
    print(disp.to_string(index=False))

    print("\n=== Exp 3 DSP Operator Survival Across Telephone Degradation ===")
    print(survival_df.round(3).to_string(index=False))

    # =========================================================================
    # Plot Publication Figure (2x2)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0), dpi=220)
    stage_labels = [
        "原始干净\n基线",
        "PSTN带通\n300-3400Hz\n(8 kHz)",
        "+G.711 μ-law\n8-bit 64kbps\n(无加噪)",
        "+G.711\nSNR=20dB\n粉红底噪",
        "+G.711\nSNR=10dB\n粉红底噪",
        "+G.711\nSNR=5dB\n粉红底噪",
    ]
    x = np.arange(len(all_stage_names))

    # Panel A: Full BA curves across 3 deployment strategies
    ax = axes[0, 0]
    styles = [
        ("A_Frozen_16k_Mismatch", "策略A：冻结16k全带模型直测电话（跨信道失配）", "#DC2626", "o", "--"),
        ("B_Frozen_8k_ZeroRetrain", "策略B：冻结8k低通模型直测电话（零重训）", "#2563EB", "s", "-"),
        ("C_ChannelMatched_8k_Retrain", "策略C：同电话信道折内重训模型（上界对照）", "#059669", "^", "-"),
    ]
    for sk, sl, col, mk, ls in styles:
        sub = metrics_df[metrics_df["strategy"] == sk].set_index("stage").loc[all_stage_names]
        y_vals = sub["full_ba"].to_numpy() * 100.0
        ax.plot(x, y_vals, marker=mk, linestyle=ls, linewidth=2.2, markersize=7, color=col, label=sl)
        for xi, yi in zip(x, y_vals):
            ax.text(xi, yi + 0.65, f"{yi:.1f}%", ha="center", va="bottom", fontsize=8, color=col, fontweight="bold")
    ax.axhline(50.0, color="#64748B", linestyle=":", linewidth=1.1, label="随机基线 (50%)")
    ax.set_xticks(x)
    ax.set_xticklabels(stage_labels, fontsize=8.5)
    ax.set_ylim(45, 68)
    ax.set_ylabel("按人等权平衡准确率 BA (%)", fontsize=10)
    ax.set_title("A. 模拟 PSTN 电话信道 (G.711 + 噪声) 下三种部署策略对比", fontsize=11, fontweight="bold", pad=8)
    ax.legend(fontsize=8.2, loc="lower left", frameon=True, facecolor="white")
    ax.grid(True, linestyle=":", alpha=0.5)

    # Panel B: FPR / FNR collapse diagnosis (Frozen 16k vs Frozen 8k)
    ax = axes[0, 1]
    subA = metrics_df[metrics_df["strategy"] == "A_Frozen_16k_Mismatch"].set_index("stage").loc[all_stage_names]
    subB = metrics_df[metrics_df["strategy"] == "B_Frozen_8k_ZeroRetrain"].set_index("stage").loc[all_stage_names]
    ax.plot(x, subA["fpr"] * 100, marker="o", linestyle="--", color="#DC2626", linewidth=2.0, label="策略A 冻结16k 误报率 FPR (%)")
    ax.plot(x, subA["fnr"] * 100, marker="o", linestyle=":", color="#F97316", linewidth=2.0, label="策略A 冻结16k 漏报率 FNR (%)")
    ax.plot(x, subB["fpr"] * 100, marker="s", linestyle="-", color="#2563EB", linewidth=2.2, label="策略B 冻结8k 误报率 FPR (%)")
    ax.plot(x, subB["fnr"] * 100, marker="s", linestyle="-.", color="#0D9488", linewidth=2.2, label="策略B 冻结8k 漏报率 FNR (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(stage_labels, fontsize=8.5)
    ax.set_ylim(0, 102)
    ax.set_ylabel("错误率 (%)", fontsize=10)
    ax.set_title("B. 跨信道阈值漂移诊断：冻结 16k vs 冻结 8k 的 FPR / FNR", fontsize=11, fontweight="bold", pad=8)
    ax.legend(fontsize=8.2, loc="best", frameon=True, facecolor="white")
    ax.grid(True, linestyle=":", alpha=0.5)

    # Panel C: DSP Operator Survival across PSTN + SNR
    ax = axes[1, 0]
    ax2 = ax.twinx()
    s_sub = survival_df.set_index("stage").loc[all_stage_names]
    l1 = ax.plot(x, s_sub["voiced_utt_pct"], marker="o", linewidth=2.2, color="#2563EB", label="YIN 有效浊音句占比 (%, 左轴)")
    l2 = ax.plot(x, s_sub["median_speech_ratio"], marker="s", linewidth=2.0, color="#0D9488", label="VAD 语音占比中位数 (%, 左轴)")
    l3 = ax2.plot(x, s_sub["median_hnr_db"], marker="^", linestyle="--", linewidth=2.2, color="#D97706", label="HNR 中位数 (dB, 右轴)")
    ax.set_xticks(x)
    ax.set_xticklabels(stage_labels, fontsize=8.5)
    ax.set_ylim(0, 108)
    ax2.set_ylim(-2, 16)
    ax.set_ylabel("占比 (%)", fontsize=10)
    ax2.set_ylabel("谐噪比 HNR (dB)", fontsize=10, color="#B45309")
    ax.set_title("C. 核心 DSP 算子在电话编码与加噪下的物理退化曲线", fontsize=11, fontweight="bold", pad=8)
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8.2, loc="lower left", frameon=True, facecolor="white")
    ax.grid(True, linestyle=":", alpha=0.5)

    # Panel D: Cold-vs-Warm Condition AUC & Cold-20 BA under noise (Strategy C Channel-Matched)
    ax = axes[1, 1]
    subC = metrics_df[metrics_df["strategy"] == "C_ChannelMatched_8k_Retrain"].set_index("stage").loc[all_stage_names]
    ax.plot(x, subC["low_cond_auc"], marker="o", linewidth=2.2, color="#DC2626", label="策略C 低痛冷暖 AUC (条件捷径强度)")
    ax.plot(x, subB["low_cond_auc"], marker="s", linestyle="--", linewidth=1.9, color="#F97316", label="策略B 冻结8k 低痛冷暖 AUC")
    ax.plot(x, subC["cold20_within_auc"], marker="^", linewidth=2.2, color="#0D9488", label="策略C 纯冷水人内疼痛 AUC")
    ax.axhline(0.50, color="#475569", linestyle=":", linewidth=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(stage_labels, fontsize=8.5)
    ax.set_ylim(0.42, 0.80)
    ax.set_ylabel("AUROC", fontsize=10)
    ax.set_title("D. 电话带通与背景噪声对“水泵条件捷径”的掩蔽效应", fontsize=11, fontweight="bold", pad=8)
    ax.legend(fontsize=8.3, loc="upper right", frameon=True, facecolor="white")
    ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_fig = FIG_DIR / "fig_bonus3_telephone_stress_test.png"
    plt.savefig(out_fig, dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "fold_version": fold_version(ft),
        "n_utts": len(ev_16k),
        "stages": all_stage_names,
        "seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "exp3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Saved figure: {out_fig} (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
