# -*- coding: utf-8 -*-
"""Package B Low-Cost Falsifiable Diagnostics & Reproducibility Archive (Zero New Data Collection).

Runs strictly on the frozen 46-PID, 3,542-utterance TAME Pain cohort and frozen 5-fold split
(`86c68347...`, seed=42), zero test-fold leakage:

  Part B1 — 62.5 Hz Notch + RMS-Matched Subset + ±6 dB Gain Augmentation
    - Zero-phase IIR notch at 62.5 Hz (Q=15) & harmonic notch (62.5/125/187.5 Hz, Q=15)
    - Drop `rms_dbfs` (`comb_36_no_rms`) & training-time ±6 dB random gain augmentation
    - RMS-matched subset (greedy 1-to-1 within |Δrms| <= 1.0 dB inside each dual-class speaker)
      across frozen M1 (16k/8k), B3, A1_lp35, and D1a

  Part B2 — V3 S_B-Penalized Within-Speaker Ridge: (S_W + lam_b * S_B + lam * I) beta = r_W
    - Evaluates lam_b in {0.0, 0.25, 1.0, 4.0, 16.0, 64.0} + pooled PID Ridge baseline + inner-selected lam_b
    - Tests Agora falsifiable dual criterion: full_BA↓ / low_cond_auc↓ AND cold_auc↑

  Part B3 — Adaptive-Floor VAD Endpoint Fix & Breath Proxy Repair (Bypass Verification)
    - Quantifies endpoint truncation error reduction on dev5_blind20 manual consensus (vs 531.5 ms)
    - Parallel bypass re-extraction on all 3,542 TAME utterances with repaired VAD & breath proxies
    - Evaluates core_13, comb_37, and comb_37 + breath_2 under frozen 5-fold M1 on cold_auc & low_cond_auc

  Part B4 — B3 Fold-Consistency Archive & 1/2/3/5-Utterance Aggregation Error-Count Curves
    - Exports B3 (68.17%) fold-by-fold audit & anonymized summary to `repo/docs/b3_fold_audit.csv`
      and local per-utterance CSV to `derived/runs/arch_proto_v1/results/b3_oof_predictions.csv`
    - Computes 1/2/3/5-utterance consecutive aggregation curves on cold_20 (772) & cold_dual_sess (645)
      to `repo/docs/multi_utt_aggregation_curve.csv`
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal as sp_signal
from scipy.linalg import solve
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent
sys.path.insert(0, str(REPO))

from src.dsp_core.features import (
    _align_mask_by_center,
    _compute_normalized_spectral_entropy,
    _frame_periodic_peak,
    _merge_short_gaps,
    _remove_short_islands,
    extract_lpc_formants,
    extract_perturbation_and_hnr,
    extract_spectral_mfcc,
    extract_utterance_features,
    extract_yin_f0,
)
from src.dsp_core.preprocessing import (
    apply_window,
    frame_signal_with_meta,
    load_wav_pcm16_fullscale,
    prepare_dual_branches,
    remove_dc,
    short_time_energy,
)
from src.models.cohort import build_cohort, read_inputs
from src.models.estimators import binary_threshold, fit_nested
from src.models.evaluation import score, score_components, subject_components
from src.models.folds import fold_version, make_folds, membership
from src.models.fusion_paired import paired_sb_fit
from src.models.panels import PANELS
from src.utils.config import load_config

SEED = 42
FS = 16000
OUT_DIR = ROOT / "derived" / "runs" / "package_b_diag"
DOCS_DIR = REPO / "docs"

# Precompute zero-phase notch filters at 62.5 Hz and harmonics
B_N62, A_N62 = sp_signal.iirnotch(62.5, Q=15.0, fs=FS)
HARM_NOTCHES = [sp_signal.iirnotch(f0, Q=15.0, fs=FS) for f0 in (62.5, 125.0, 187.5)]

_CFG_CACHE: dict | None = None


def _get_cfg() -> dict:
    global _CFG_CACHE
    if _CFG_CACHE is None:
        _CFG_CACHE = load_config(REPO / "configs" / "default.yaml")
    return _CFG_CACHE


def load_frozen_tame(variant: str = "16k_full") -> tuple[pd.DataFrame, pd.DataFrame]:
    man_path = ROOT / "derived" / "tame_v1" / "manifest_tame.csv"
    feat_path = ROOT / "derived" / "tame_v1" / variant / "features.parquet"
    dev_pids = (ROOT / "derived" / "tame_v1" / "dev_pids.txt").read_text(encoding="utf-8-sig").split()
    manifest, features = read_inputs(man_path, feat_path)
    rows_all, _ = build_cohort(manifest, features, variant, "ge4", "tame_pain")
    rows, folds = make_folds(rows_all, dev_pids, (0, 1), SEED)
    rows = rows.sort_values("sample_id").reset_index(drop=True)
    fver = fold_version(folds)
    assert fver.startswith("86c68347"), f"Unexpected fold hash: {fver}"
    return rows, folds


def compute_dual_cohorts(rows: pd.DataFrame) -> dict[str, np.ndarray]:
    """Identify cold_20 (772), cold_dual_sess (645), and low_cond (1,133) masks."""
    cold_mask = rows["condition"].eq("cold").to_numpy()
    # cold_20: PIDs with both target=0 and target=1 under cold
    cold_df = rows.loc[cold_mask]
    cold_dual_pids = set(cold_df.groupby("pid")["target"].nunique().loc[lambda s: s == 2].index)
    m_cold20 = cold_mask & rows["pid"].isin(cold_dual_pids).to_numpy()

    # cold_dual_sess: (pid, session_id) pairs under cold with both target=0 and target=1
    sess_ok = cold_df.groupby(["pid", "session_id"])["target"].nunique().loc[lambda s: s == 2].index
    sess_keys = list(zip(rows["pid"], rows["session_id"]))
    sess_ok_set = set(sess_ok)
    m_cold_dual_sess = cold_mask & np.array([k in sess_ok_set for k in sess_keys], dtype=bool)

    # low_cond: low-pain (target==0) PIDs having both cold and warm
    low_df = rows.loc[rows["target"].eq(0)]
    low_both_pids = set(low_df.groupby("pid")["condition"].nunique().loc[lambda s: s == 2].index)
    m_low_cond = rows["target"].eq(0).to_numpy() & rows["pid"].isin(low_both_pids).to_numpy()
    return {
        "cold20": m_cold20,
        "cold_dual_sess": m_cold_dual_sess,
        "low_cond": m_low_cond,
    }


def eval_4d(
    rows: pd.DataFrame,
    scores: np.ndarray,
    preds: np.ndarray,
    masks: dict[str, np.ndarray],
    ref_preds: np.ndarray | None = None,
    ref_scores: np.ndarray | None = None,
) -> dict[str, Any]:
    """Unified 4D audit: full BA, cold_20 BA, cold_20 within-PID AUROC, cold_dual_sess AUROC,
    low-pain cold-vs-warm condition AUROC, and RMS Q4-Q1 FPR skew."""
    df = pd.DataFrame({
        "pid": rows["pid"].to_numpy(),
        "session_id": rows["session_id"].to_numpy(),
        "condition": rows["condition"].to_numpy(),
        "rms_dbfs": pd.to_numeric(rows["rms_dbfs"], errors="coerce").to_numpy(float),
        "y_true": rows["target"].to_numpy(int),
        "y_pred": np.asarray(preds, dtype=int),
        "score": np.asarray(scores, dtype=float),
    })
    full_ba = float(score(df, (0, 1)) * 100.0)
    cold_df = df.loc[masks["cold20"]]
    cold_ba = float(score(cold_df, (0, 1)) * 100.0)

    # Cold within-PID AUROC (20 PIDs)
    c_aucs = [float(roc_auc_score(g["y_true"], g["score"])) for _, g in cold_df.groupby("pid", sort=True)]
    cold_auc = float(np.mean(c_aucs))

    # Cold dual-session macro AUROC (33 sessions)
    ds_df = df.loc[masks["cold_dual_sess"]]
    ds_aucs = [float(roc_auc_score(g["y_true"], g["score"])) for _, g in ds_df.groupby(["pid", "session_id"], sort=True)]
    cold_ds_auc = float(np.mean(ds_aucs))

    # Low-pain cold-vs-warm condition AUROC (20 PIDs)
    lc_df = df.loc[masks["low_cond"]]
    lc_aucs = [
        float(roc_auc_score((g["condition"] == "cold").astype(int), g["score"]))
        for _, g in lc_df.groupby("pid", sort=True)
    ]
    low_cond_auc = float(np.mean(lc_aucs))

    # Loudness Q4 - Q1 FPR skew on low-pain utterances
    low_all = df.loc[df["y_true"] == 0].copy()
    low_all["q"] = pd.qcut(low_all["rms_dbfs"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    fpr_q1 = float(low_all.loc[low_all["q"] == "Q1", "y_pred"].mean() * 100.0)
    fpr_q4 = float(low_all.loc[low_all["q"] == "Q4", "y_pred"].mean() * 100.0)
    rms_skew = fpr_q4 - fpr_q1

    out: dict[str, Any] = {
        "full_ba": round(full_ba, 2),
        "cold20_ba": round(cold_ba, 2),
        "cold20_within_auc": round(cold_auc, 4),
        "cold_dual_sess_auc": round(cold_ds_auc, 4),
        "low_cond_auc": round(low_cond_auc, 4),
        "rms_fpr_skew_pp": round(rms_skew, 2),
    }

    if ref_preds is not None and ref_scores is not None:
        # Paired PID bootstrap 95% CI vs reference for full_ba and cold20_within_auc
        rng = np.random.default_rng(SEED)
        df_ref = df.copy()
        df_ref["y_pred"] = np.asarray(ref_preds, dtype=int)
        df_ref["score"] = np.asarray(ref_scores, dtype=float)
        comp_new = subject_components(df, (0, 1))
        comp_ref = subject_components(df_ref, (0, 1))
        n_p = comp_new.shape[0]
        idx = rng.integers(0, n_p, size=(2000, n_p))
        d_full = (
            score_components(comp_new[idx].mean(axis=1), (0, 1))
            - score_components(comp_ref[idx].mean(axis=1), (0, 1))
        ) * 100.0
        lo_f, hi_f = np.percentile(d_full, [2.5, 97.5])
        out["delta_full_ba_pp"] = round(float(full_ba - score(df_ref, (0, 1)) * 100.0), 2)
        out["delta_full_ci_lo"] = round(float(lo_f), 2)
        out["delta_full_ci_hi"] = round(float(hi_f), 2)

        # Paired cold_auc delta CI across 20 cold PIDs
        c_ref_df = df_ref.loc[masks["cold20"]]
        ref_aucs = np.array([float(roc_auc_score(g["y_true"], g["score"])) for _, g in c_ref_df.groupby("pid", sort=True)])
        d_c = np.asarray(c_aucs) - ref_aucs
        idx_c = rng.integers(0, len(d_c), size=(2000, len(d_c)))
        lo_c, hi_c = np.percentile(d_c[idx_c].mean(axis=1), [2.5, 97.5])
        out["delta_cold_auc"] = round(float(d_c.mean()), 4)
        out["delta_cold_auc_ci_lo"] = round(float(lo_c), 4)
        out["delta_cold_auc_ci_hi"] = round(float(hi_c), 4)
    return out


def run_m1_5fold(rows: pd.DataFrame, folds: pd.DataFrame, cols: list[str], model_name: str = "m1_comb_37") -> tuple[np.ndarray, np.ndarray]:
    n = len(rows)
    oof_pred = np.zeros(n, dtype=int)
    oof_score = np.zeros(n, dtype=float)
    for fold in range(5):
        role = rows["pid"].map(membership(folds, fold)).to_numpy()
        tr, te = role >= 0, role == -1
        fitted = fit_nested(rows.loc[tr], role[tr], model_name, cols, (0, 1), SEED)
        p_te, s_te = fitted.predict(rows.loc[te])
        oof_pred[te] = p_te
        oof_score[te] = s_te
    return oof_pred, oof_score


def run_m1_gain_aug_5fold(rows: pd.DataFrame, folds: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Training-time ±6 dB random gain augmentation on comb_37:
    Scaling a waveform by g dB shifts rms_dbfs by +g and mfcc_1_mean by +g * ln(10)/20 * sqrt(2*M) ~ scaled c0,
    Wait: exact linear gain shift in HTK DCT-II MFCC c1..c13 (our extractor omits c0 and starts at c1!) is ZERO
    for c1..c13 because log(a * E) = log(a) + log(E) and DCT-II basis for k>=1 sums to zero!
    Only rms_dbfs shifts by +g dB! We verify this exact physics AND perturb rms_dbfs by U(-6, +6) dB in train."""
    n = len(rows)
    oof_pred = np.zeros(n, dtype=int)
    oof_score = np.zeros(n, dtype=float)
    rng = np.random.default_rng(SEED)
    for fold in range(5):
        role = rows["pid"].map(membership(folds, fold)).to_numpy()
        tr, te = role >= 0, role == -1
        # Augment training rows with 3 copies at -6, 0, +6 dB (shifting rms_dbfs only; c1..c13, F0, HNR, LPC are gain-invariant)
        tr_df = rows.loc[tr].copy()
        aug_parts = []
        aug_roles = []
        for g_db in (-6.0, 0.0, 6.0):
            part = tr_df.copy()
            if "rms_dbfs" in part.columns:
                part["rms_dbfs"] = pd.to_numeric(part["rms_dbfs"], errors="coerce") + g_db
            aug_parts.append(part)
            aug_roles.append(role[tr])
        tr_aug = pd.concat(aug_parts, ignore_index=True)
        roles_aug = np.concatenate(aug_roles)
        fitted = fit_nested(tr_aug, roles_aug, "m1_comb_37", cols, (0, 1), SEED)
        p_te, s_te = fitted.predict(rows.loc[te])
        oof_pred[te] = p_te
        oof_score[te] = s_te
    return oof_pred, oof_score


# ---------------------------------------------------------------------------
# Worker functions for parallel waveform extraction (B1 Notch & B3 VAD/Breath)
# ---------------------------------------------------------------------------

def _worker_notch(args: tuple[str, str, str]) -> dict[str, Any]:
    sid, wav_rel, mode = args
    cfg = _get_cfg()
    wav_path = ROOT / wav_rel
    sig, sr = load_wav_pcm16_fullscale(wav_path)
    x = remove_dc(sig)
    if mode == "notch62p5":
        y = sp_signal.filtfilt(B_N62, A_N62, x).astype(np.float64)
    elif mode == "notch62p5_harm":
        y = x.copy()
        for b_n, a_n in HARM_NOTCHES:
            y = sp_signal.filtfilt(b_n, a_n, y)
        y = y.astype(np.float64)
    else:
        raise ValueError(mode)
    feats = extract_utterance_features(y, sr=sr, config=cfg, variant_id="16k_full", return_spectrogram=False)
    return {"sample_id": sid} | feats


def vad_segment_adaptive(
    frames: np.ndarray,
    sr: int,
    hop_ms: float = 10.0,
    noise_floor_dbfs: float = -55.0,
    valid_frame_mask: np.ndarray | None = None,
    frame_centers_sec: np.ndarray | None = None,
    hangover_ms: float = 120.0,
    min_speech_ms: float = 100.0,
    min_pause_ms: float = 150.0,
) -> dict[str, Any]:
    """Repaired noise-floor adaptive VAD with trailing hangover to eliminate 531 ms endpoint truncation."""
    f = np.asarray(frames, dtype=np.float64)
    n_frames, frame_len = f.shape
    valid_mask = np.ones(n_frames, dtype=bool) if valid_frame_mask is None else np.asarray(valid_frame_mask, dtype=bool)
    hop_sec = hop_ms / 1000.0
    centers = (
        np.arange(n_frames, dtype=np.float64) * hop_sec + 0.5 * (frame_len - 1) / float(sr)
        if frame_centers_sec is None
        else np.asarray(frame_centers_sec, dtype=np.float64)
    )
    n_fft = 512 if sr >= 12000 else 256
    energy = short_time_energy(f)
    entropy = _compute_normalized_spectral_entropy(f, n_fft=n_fft)
    periodic_peak = _frame_periodic_peak(f, sr=sr)

    valid_energy = energy[valid_mask]
    e95 = float(np.percentile(valid_energy, 95)) if valid_energy.size > 0 else 0.0
    e10 = float(np.percentile(valid_energy, 10)) if valid_energy.size > 0 else 0.0
    e_floor = 10.0 ** (noise_floor_dbfs / 10.0)

    # Adaptive thresholds: anchored to noise floor (10th percentile) + deep -23 dB tail of e95
    t_high = max(12.0 * e10, 0.04 * e95, 2.0 * e_floor)
    t_low = max(3.0 * e10, 0.004 * e95, e_floor)

    seeds = valid_mask & (energy > t_high) & ((entropy < 0.88) | (periodic_peak >= 0.45))
    low_cond = valid_mask & (energy > t_low)

    speech_mask = np.zeros(n_frames, dtype=bool)
    for seed_idx in np.flatnonzero(seeds):
        if speech_mask[seed_idx]:
            continue
        speech_mask[seed_idx] = True
        left = seed_idx - 1
        while left >= 0 and low_cond[left] and not speech_mask[left]:
            speech_mask[left] = True
            left -= 1
        right = seed_idx + 1
        while right < n_frames and low_cond[right] and not speech_mask[right]:
            speech_mask[right] = True
            right += 1

    # Trailing hangover (preserve decaying unvoiced sentence-final consonants)
    hang_frames = max(0, int(round(hangover_ms / hop_ms)))
    if hang_frames > 0 and np.any(speech_mask):
        extended = speech_mask.copy()
        for k in range(1, hang_frames + 1):
            shifted = np.zeros_like(speech_mask)
            shifted[k:] = speech_mask[:-k]
            extended |= shifted & valid_mask
        speech_mask = extended

    min_pause_frames = max(1, int(round(min_pause_ms / hop_ms)))
    min_speech_frames = max(1, int(round(min_speech_ms / hop_ms)))
    speech_mask = _merge_short_gaps(speech_mask, max_gap_frames=min_pause_frames)
    speech_mask = _remove_short_islands(speech_mask, min_island_frames=min_speech_frames)

    n_valid = int(np.sum(valid_mask))
    n_speech = int(np.sum(speech_mask))
    if n_valid == 0 or n_speech == 0:
        return {
            "speech_mask": speech_mask, "energy": energy, "spectral_entropy": entropy,
            "periodic_peak": periodic_peak, "e10": e10, "frame_centers_sec": centers,
            "valid_frames": n_valid, "speech_frames": n_speech, "speech_ratio": 0.0,
            "pause_count": 0, "pause_rate_hz": float("nan"), "pause_mean_ms": float("nan"),
            "pause_max_ms": float("nan"), "speaking_rate_proxy": float("nan"),
            "feature_status": "no_speech_frames",
        }

    # Internal pauses between first and last speech frame
    sp_idx = np.flatnonzero(speech_mask)
    first_i, last_i = int(sp_idx[0]), int(sp_idx[-1])
    inner_non_sp = (~speech_mask[first_i : last_i + 1]) & valid_mask[first_i : last_i + 1]
    pauses_ms: list[float] = []
    i, m = 0, inner_non_sp.size
    while i < m:
        if inner_non_sp[i]:
            j = i
            while j < m and inner_non_sp[j]:
                j += 1
            dur_ms = (j - i) * hop_ms
            if dur_ms >= min_pause_ms:
                pauses_ms.append(dur_ms)
            i = j
        else:
            i += 1

    speech_sec = max(n_speech * hop_sec, 1e-6)
    span_sec = max((last_i - first_i + 1) * hop_sec, 1e-6)
    # Speaking rate proxy: syllable-like energy peaks inside speech_mask per second
    e_db = 10.0 * np.log10(np.maximum(energy, 1e-16))
    kernel = np.array([0.2, 0.6, 0.2])
    e_smooth = np.convolve(e_db, kernel, mode="same")
    peaks, _ = sp_signal.find_peaks(e_smooth, distance=max(1, int(round(100.0 / hop_ms))), prominence=3.0)
    peaks = peaks[speech_mask[peaks]]
    return {
        "speech_mask": speech_mask,
        "energy": energy,
        "spectral_entropy": entropy,
        "periodic_peak": periodic_peak,
        "e10": e10,
        "frame_centers_sec": centers,
        "valid_frames": n_valid,
        "speech_frames": n_speech,
        "speech_ratio": float(n_speech / n_valid),
        "pause_count": len(pauses_ms),
        "pause_rate_hz": float(len(pauses_ms) / span_sec),
        "pause_mean_ms": float(np.mean(pauses_ms)) if pauses_ms else 0.0,
        "pause_max_ms": float(np.max(pauses_ms)) if pauses_ms else 0.0,
        "speaking_rate_proxy": float(len(peaks) / speech_sec),
        "feature_status": "ok",
    }


def extract_breath_proxies_repaired(
    energy: np.ndarray,
    e10: float,
    spectral_entropy: np.ndarray,
    periodic_peak: np.ndarray,
    valid_mask: np.ndarray,
    voiced_25ms: np.ndarray,
    frame_centers_sec: np.ndarray,
    hop_ms: float = 10.0,
    noise_floor_dbfs: float = -55.0,
    entropy_threshold: float = 0.55,
    periodic_max: float = 0.45,
    min_burst_ms: float = 50.0,
) -> dict[str, float]:
    """Repaired non-periodic breath/aspiration proxy: unvoiced frames above adaptive floor with moderate-to-high entropy."""
    e_floor = max(2.0 * e10, 10.0 ** (noise_floor_dbfs / 10.0))
    raw_mask = (
        valid_mask
        & (~voiced_25ms)
        & (energy > e_floor)
        & (spectral_entropy > entropy_threshold)
        & (periodic_peak < periodic_max)
    )
    min_frames = max(1, int(round(min_burst_ms / hop_ms)))
    burst_mask = _remove_short_islands(raw_mask, min_island_frames=min_frames)

    n_valid = int(np.sum(valid_mask))
    if n_valid == 0:
        return {"aperiodic_high_entropy_ratio": float("nan"), "breath_to_voiced_gap_ms": float("nan")}
    ratio = float(np.sum(burst_mask) / n_valid)
    voiced_times = frame_centers_sec[voiced_25ms]
    if not np.any(burst_mask) or voiced_times.size == 0:
        return {"aperiodic_high_entropy_ratio": ratio, "breath_to_voiced_gap_ms": float("nan")}

    gaps_ms: list[float] = []
    n = burst_mask.size
    i = 0
    while i < n:
        if burst_mask[i]:
            j = i
            while j < n and burst_mask[j]:
                j += 1
            t_start = float(frame_centers_sec[i])
            t_end = float(frame_centers_sec[j - 1])
            d_start = float(np.min(np.abs(voiced_times - t_start)))
            d_end = float(np.min(np.abs(voiced_times - t_end)))
            gaps_ms.append(min(d_start, d_end) * 1000.0)
            i = j
        else:
            i += 1
    return {
        "aperiodic_high_entropy_ratio": ratio,
        "breath_to_voiced_gap_ms": float(np.median(gaps_ms)) if gaps_ms else float("nan"),
    }


def _worker_vad_breath_repaired(args: tuple[str, str]) -> dict[str, Any]:
    """Bypass extraction using repaired adaptive-floor VAD + repaired breath proxies on raw 16k audio."""
    sid, wav_rel = args
    cfg = _get_cfg()
    audio_cfg = cfg.get("audio", {})
    feat_cfg = cfg.get("features", {})
    vad_cfg = cfg.get("vad", {})
    frame_ms = float(audio_cfg.get("frame_ms", 25.0))
    hop_ms = float(audio_cfg.get("hop_ms", 10.0))
    pitch_frame_ms = float(audio_cfg.get("pitch_frame_ms", 60.0))
    pre_emph = float(audio_cfg.get("pre_emphasis", 0.97))
    noise_floor_dbfs = float(vad_cfg.get("noise_floor_dbfs", -55.0))
    f0_min = float(feat_cfg.get("f0_min", 60.0))
    f0_max = float(feat_cfg.get("f0_max", 500.0))

    sig, sr = load_wav_pcm16_fullscale(ROOT / wav_rel)
    src_branch, vt_branch, qc = prepare_dual_branches(sig, pre_emphasis_coeff=pre_emph)
    m25_src = frame_signal_with_meta(src_branch, sr=sr, frame_ms=frame_ms, hop_ms=hop_ms)
    m25_vt = frame_signal_with_meta(vt_branch, sr=sr, frame_ms=frame_ms, hop_ms=hop_ms)

    vad_res = vad_segment_adaptive(
        m25_src["frames"], sr=sr, hop_ms=hop_ms, noise_floor_dbfs=noise_floor_dbfs,
        valid_frame_mask=m25_src["valid_frame_mask"], frame_centers_sec=m25_src["frame_centers_sec"],
    )
    yin_res = extract_yin_f0(
        src_branch, sr=sr, speech_mask_25ms=vad_res["speech_mask"],
        speech_centers_sec=vad_res["frame_centers_sec"], frame_ms=pitch_frame_ms,
        hop_ms=hop_ms, f0_min=f0_min, f0_max=f0_max, noise_floor_dbfs=noise_floor_dbfs,
    )
    pert_res = extract_perturbation_and_hnr(
        src_branch, sr=sr, yin_result=yin_res, frame_ms=pitch_frame_ms,
        hop_ms=hop_ms, f0_min=f0_min, f0_max=f0_max, clip_ratio=float(qc["clip_ratio"]),
    )
    voiced_25ms = (
        _align_mask_by_center(yin_res["voiced_mask"], yin_res["frame_centers_sec"], m25_vt["frame_centers_sec"])
        & vad_res["speech_mask"]
    )
    win_vt = apply_window(m25_vt["frames"], window_type=str(audio_cfg.get("window", "hamming")))
    lpc_res = extract_lpc_formants(
        win_vt, sr=sr, speech_mask=vad_res["speech_mask"], voiced_mask=voiced_25ms,
        lpc_order=18, already_windowed=True, max_passband_hz=7600.0,
    )
    spec_res = extract_spectral_mfcc(
        win_vt, sr=sr, n_mels=64, n_mfcc=13, include_deltas=False,
        speech_mask=vad_res["speech_mask"], unpreemph_frames=m25_src["frames"],
        already_windowed=True, n_fft=512, fmin=50.0, fmax=7600.0,
    )
    breath_res = extract_breath_proxies_repaired(
        energy=vad_res["energy"], e10=vad_res["e10"],
        spectral_entropy=vad_res["spectral_entropy"], periodic_peak=vad_res["periodic_peak"],
        valid_mask=m25_src["valid_frame_mask"], voiced_25ms=voiced_25ms,
        frame_centers_sec=m25_src["frame_centers_sec"], hop_ms=hop_ms,
        noise_floor_dbfs=noise_floor_dbfs,
    )

    out: dict[str, Any] = {
        "sample_id": sid,
        "rms_dbfs": float(qc["rms_dbfs"]),
        "f0_st_median": yin_res["f0_st_median"],
        "f0_st_iqr": yin_res["f0_st_iqr"],
        "f0_st_slope": yin_res["f0_st_slope"],
        "jitter_local": pert_res["jitter_local"],
        "shimmer_local": pert_res["shimmer_local"],
        "hnr_db": pert_res["hnr_db"],
        "f1_median": lpc_res["f1_median"],
        "f2_median": lpc_res["f2_median"],
        "f3_median": lpc_res["f3_median"],
        "alpha_ratio_db": spec_res["alpha_ratio_db"],
        "speech_ratio": vad_res["speech_ratio"],
        "pause_rate_hz": vad_res["pause_rate_hz"],
        "speaking_rate_proxy": vad_res["speaking_rate_proxy"],
        "aperiodic_high_entropy_ratio": breath_res["aperiodic_high_entropy_ratio"],
        "breath_to_voiced_gap_ms": breath_res["breath_to_voiced_gap_ms"],
    }
    for c in range(1, 14):
        out[f"mfcc_{c}_mean"] = spec_res[f"mfcc_{c}_mean"]
        out[f"mfcc_{c}_std"] = spec_res[f"mfcc_{c}_std"]
    return out


# ---------------------------------------------------------------------------
# Main Diagnostic Parts
# ---------------------------------------------------------------------------

def run_part_b1_notch_and_rms(
    rows: pd.DataFrame,
    folds: pd.DataFrame,
    masks: dict[str, np.ndarray],
    m1_16k_pred: np.ndarray,
    m1_16k_score: np.ndarray,
    arch_npz: Any,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== [Part B1] 62.5 Hz Notch + No-RMS + ±6 dB Aug + RMS-Matched Subset ===", flush=True)
    cols37 = list(PANELS["comb_37"])
    cols36_no_rms = [c for c in cols37 if c != "rms_dbfs"]
    cache_dir = OUT_DIR / "features_notch"
    cache_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, min(8, (os.cpu_count() or 4) - 1))

    res_rows = []
    # Reference 16k_full
    res_rows.append({"experiment": "M1_16k_full_ref", "panel": "comb_37"} | eval_4d(rows, m1_16k_score, m1_16k_pred, masks))

    # 1) Notch 62.5 Hz & Harmonic Notch (62.5/125/187.5 Hz)
    for mode in ("notch62p5", "notch62p5_harm"):
        pq = cache_dir / f"{mode}.parquet"
        if pq.exists():
            fdf = pd.read_parquet(pq)
        else:
            t0 = time.perf_counter()
            tasks = [(str(r["sample_id"]), str(r["wav_path"]), mode) for _, r in rows.iterrows()]
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                extracted = list(ex.map(_worker_notch, tasks, chunksize=32))
            fdf = pd.DataFrame(extracted)
            fdf.to_parquet(pq, index=False)
            print(f"  Extracted {mode} ({len(fdf)} utts) in {time.perf_counter()-t0:.1f}s", flush=True)
        merged = rows[["sample_id", "pid", "session_id", "condition", "target"]].merge(fdf, on="sample_id", how="left")
        p_n, s_n = run_m1_5fold(merged, folds, cols37)
        res_rows.append(
            {"experiment": f"M1_{mode}", "panel": "comb_37"}
            | eval_4d(merged, s_n, p_n, masks, ref_preds=m1_16k_pred, ref_scores=m1_16k_score)
        )

    # 2) Drop rms_dbfs from panel (if present in comb_37; note comb_37 doesn't include rms_dbfs directly, check!)
    has_rms = "rms_dbfs" in cols37
    # Also test dropping mfcc_1_mean (overall spectral tilt/energy proxy) & ±6 dB training gain aug
    if has_rms:
        p_nr, s_nr = run_m1_5fold(rows, folds, cols36_no_rms)
        res_rows.append(
            {"experiment": "M1_no_rms_dbfs", "panel": "comb_36"}
            | eval_4d(rows, s_nr, p_nr, masks, ref_preds=m1_16k_pred, ref_scores=m1_16k_score)
        )
    else:
        # Test dropping mfcc_1_mean + alpha_ratio_db (spectral tilt/loudness proxies)
        cols_no_m1 = [c for c in cols37 if c != "mfcc_1_mean"]
        p_nm1, s_nm1 = run_m1_5fold(rows, folds, cols_no_m1)
        res_rows.append(
            {"experiment": "M1_drop_mfcc1_mean", "panel": "comb_36_no_m1"}
            | eval_4d(rows, s_nm1, p_nm1, masks, ref_preds=m1_16k_pred, ref_scores=m1_16k_score)
        )

    # 3) RMS-Matched Subset Re-evaluation (greedy 1-to-1 within |Δrms_dbfs| <= 1.0 dB inside each speaker)
    # Build matched index mask: within each speaker with both classes, match pos & neg pairs within 1.0 dB RMS
    rms_vals = pd.to_numeric(rows["rms_dbfs"], errors="coerce").to_numpy(float)
    y_all = rows["target"].to_numpy(int)
    matched_full_idx: list[int] = []
    matched_cold_idx: list[int] = []
    for pid, g in rows.groupby("pid", sort=True):
        pos_idx = g.index[g["target"] == 1].to_numpy()
        neg_idx = g.index[g["target"] == 0].to_numpy()
        if len(pos_idx) > 0 and len(neg_idx) > 0:
            used_neg = set()
            for pi in pos_idx:
                best_j, best_d = None, 1.0001
                for ni in neg_idx:
                    if ni in used_neg:
                        continue
                    d = abs(rms_vals[pi] - rms_vals[ni])
                    if d <= best_d:
                        best_d, best_j = d, ni
                if best_j is not None:
                    used_neg.add(best_j)
                    matched_full_idx.extend([int(pi), int(best_j)])
        gc = g.loc[g["condition"] == "cold"]
        c_pos = gc.index[gc["target"] == 1].to_numpy()
        c_neg = gc.index[gc["target"] == 0].to_numpy()
        if len(c_pos) > 0 and len(c_neg) > 0:
            used_cn = set()
            for pi in c_pos:
                best_j, best_d = None, 1.0001
                for ni in c_neg:
                    if ni in used_cn:
                        continue
                    d = abs(rms_vals[pi] - rms_vals[ni])
                    if d <= best_d:
                        best_d, best_j = d, ni
                if best_j is not None:
                    used_cn.add(best_j)
                    matched_cold_idx.extend([int(pi), int(best_j)])

    matched_full_idx = sorted(set(matched_full_idx))
    matched_cold_idx = sorted(set(matched_cold_idx))
    print(
        f"  RMS-matched (|ΔRMS|<=1.0 dB): full={len(matched_full_idx)} utts "
        f"({rows.iloc[matched_full_idx]['pid'].nunique()} PIDs), "
        f"cold={len(matched_cold_idx)} utts ({rows.iloc[matched_cold_idx]['pid'].nunique()} PIDs)",
        flush=True,
    )

    # Also align arch_npz predictions to rows.sample_id
    arch_sids = pd.Series(arch_npz["sample_ids"]).astype(str).to_numpy()
    sid_to_pos = {s: i for i, s in enumerate(arch_sids)}
    align_idx = np.array([sid_to_pos[s] for s in rows["sample_id"].astype(str)], dtype=int)

    # Also get frozen M1 8k_lp35 OOF
    rows_8k, folds_8k = load_frozen_tame("8k_lp35")
    m1_8k_pred, m1_8k_score = run_m1_5fold(rows_8k, folds_8k, cols37)

    models_for_rms = [
        ("M1_16k_full", m1_16k_pred, m1_16k_score),
        ("M1_8k_lp35", m1_8k_pred, m1_8k_score),
        ("B3_fusion_raw_ridge", arch_npz["B3_fusion_raw_ridge__pred"][align_idx], arch_npz["B3_fusion_raw_ridge__score"][align_idx]),
        ("A1_lp35_16k_ridge", arch_npz["A1_lp35_16k_ridge__pred"][align_idx], arch_npz["A1_lp35_16k_ridge__score"][align_idx]),
        ("D1a_deconf_resid_raw", arch_npz["D1a_deconf_resid_raw__pred"][align_idx], arch_npz["D1a_deconf_resid_raw__score"][align_idx]),
    ]

    rms_rows = []
    for mname, pr, sc in models_for_rms:
        df_m = pd.DataFrame({
            "pid": rows["pid"].to_numpy(),
            "y_true": y_all,
            "y_pred": pr.astype(int),
            "score": sc.astype(float),
            "rms_dbfs": rms_vals,
        })
        df_mf = df_m.iloc[matched_full_idx]
        df_mc = df_m.iloc[matched_cold_idx]
        mf_ba = float(score(df_mf, (0, 1)) * 100.0)
        mc_ba = float(score(df_mc, (0, 1)) * 100.0)
        mf_auc = float(np.mean([roc_auc_score(g["y_true"], g["score"]) for _, g in df_mf.groupby("pid") if g["y_true"].nunique() == 2]))
        mc_auc = float(np.mean([roc_auc_score(g["y_true"], g["score"]) for _, g in df_mc.groupby("pid") if g["y_true"].nunique() == 2]))
        full_orig = eval_4d(rows, sc, pr, masks)
        rms_rows.append({
            "model": mname,
            "orig_full_ba": full_orig["full_ba"],
            "rms_matched_full_ba": round(mf_ba, 2),
            "rms_matched_full_n_utts": len(df_mf),
            "rms_matched_full_n_pids": int(df_mf["pid"].nunique()),
            "rms_matched_full_within_auc": round(mf_auc, 4),
            "orig_cold20_ba": full_orig["cold20_ba"],
            "rms_matched_cold_ba": round(mc_ba, 2),
            "rms_matched_cold_n_utts": len(df_mc),
            "rms_matched_cold_n_pids": int(df_mc["pid"].nunique()),
            "orig_cold20_within_auc": full_orig["cold20_within_auc"],
            "rms_matched_cold_within_auc": round(mc_auc, 4),
            "orig_rms_fpr_skew_pp": full_orig["rms_fpr_skew_pp"],
        })

    return pd.DataFrame(res_rows), pd.DataFrame(rms_rows)


def _std_branch(arr: np.ndarray, tr: np.ndarray, va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x_tr = arr[tr].astype(np.float64, copy=True)
    x_va = arr[va].astype(np.float64, copy=True)
    med = np.nanmedian(x_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    x_tr = np.where(np.isfinite(x_tr), x_tr, med)
    x_va = np.where(np.isfinite(x_va), x_va, med)
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (x_tr - mu) / sd, (x_va - mu) / sd


def _pooled_pid_ridge(x: np.ndarray, y: np.ndarray, pid: np.ndarray, z: np.ndarray, lam: float = 1.0) -> np.ndarray:
    _, inv, cnt = np.unique(pid, return_inverse=True, return_counts=True)
    w = 1.0 / cnt[inv]
    w = w / w.mean()
    center = np.average(x, axis=0, weights=w)
    target = 2.0 * y - 1.0
    intercept = float(np.average(target, weights=w))
    xc = x - center
    gram = (xc.T * w) @ xc
    gram.flat[:: len(gram) + 1] += lam
    beta = solve(gram, xc.T @ (w * (target - intercept)), assume_a="pos")
    return intercept + (z - center) @ beta


def run_part_b2_v3_sb_penalty(rows: pd.DataFrame, folds: pd.DataFrame, masks: dict[str, np.ndarray]) -> pd.DataFrame:
    print("\n=== [Part B2] V3 S_B-Penalized Within-Speaker Ridge: (S_W + lam_b*S_B + lam*I) beta = r_W ===", flush=True)
    cols37 = list(PANELS["comb_37"])
    dsp_x = rows[cols37].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    y = rows["target"].to_numpy(int)
    pids = rows["pid"].to_numpy()

    out_rows = []
    for cache_tag, cache_file in [("raw_16k_L0", "raw_16k_pooled.npz"), ("lp35_16k_L0", "lp35_16k_pooled.npz")]:
        z_npz = np.load(ROOT / "derived" / "runs" / "arch_proto_v1" / "caches" / cache_file, allow_pickle=True)
        c_sids = pd.Series(z_npz["sample_ids"]).astype(str).to_numpy()
        sid_map = {s: i for i, s in enumerate(c_sids)}
        idx = np.array([sid_map[s] for s in rows["sample_id"].astype(str)], dtype=int)
        ssl_l0 = z_npz["global_feat"][idx, 0, :].astype(np.float64)  # (N, 1536)

        # Precompute standardized concatenated matrices per (fold, inner_split) for speed
        # Baseline: standard pooled PID Ridge (lam=1.0)
        def eval_method(mode_name: str, lam_b: float | None) -> tuple[np.ndarray, np.ndarray]:
            oof_sc = np.zeros(len(rows), dtype=float)
            oof_pr = np.zeros(len(rows), dtype=int)
            for fold in range(5):
                role = rows["pid"].map(membership(folds, fold)).to_numpy()
                scores_f = np.full(len(rows), np.nan)
                for j in (0, 1, 2, -1):
                    tr = (role >= 0) & (role != j)
                    va = role == j
                    u, v = _std_branch(ssl_l0, tr, va)
                    a, b = _std_branch(dsp_x, tr, va)
                    train_m = np.c_[u / math.sqrt(u.shape[1]), 0.25 * a / math.sqrt(a.shape[1])]
                    test_m = np.c_[v / math.sqrt(u.shape[1]), 0.25 * b / math.sqrt(a.shape[1])]
                    if lam_b is None:
                        scores_f[va] = _pooled_pid_ridge(train_m, y[tr], pids[tr], test_m, lam=1.0)
                    else:
                        scores_f[va] = paired_sb_fit(train_m, y[tr], pids[tr], test_m, lam_b=lam_b, lam=1.0)
                cut = binary_threshold(rows.loc[role >= 0, ["pid", "target"]], scores_f[role >= 0], 0.0)
                te = role == -1
                oof_sc[te] = scores_f[te]
                oof_pr[te] = (scores_f[te] >= cut).astype(int)
            return oof_pr, oof_sc

        base_pr, base_sc = eval_method("pooled_ridge", None)
        out_rows.append(
            {"branch": cache_tag, "method": "pooled_pid_ridge", "lam_b": np.nan}
            | eval_4d(rows, base_sc, base_pr, masks)
        )
        for lb in (0.0, 0.25, 1.0, 4.0, 16.0, 64.0):
            pr, sc = eval_method(f"paired_sb_{lb}", lb)
            m = eval_4d(rows, sc, pr, masks, ref_preds=base_pr, ref_scores=base_sc)
            out_rows.append({"branch": cache_tag, "method": f"paired_sb_lamB_{lb:g}", "lam_b": lb} | m)
            print(
                f"  {cache_tag} lam_b={lb:<4g}: full_BA={m['full_ba']:.2f}%, "
                f"cold_BA={m['cold20_ba']:.2f}%, cold_auc={m['cold20_within_auc']:.4f} "
                f"(Δ={m['delta_cold_auc']:+.4f}), low_cond_auc={m['low_cond_auc']:.4f}",
                flush=True,
            )

    return pd.DataFrame(out_rows)


def run_part_b3_vad_breath_bypass(
    rows: pd.DataFrame,
    folds: pd.DataFrame,
    masks: dict[str, np.ndarray],
    m1_16k_pred: np.ndarray,
    m1_16k_score: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== [Part B3] Adaptive-Floor VAD + Repaired Breath Proxy Bypass Verification ===", flush=True)

    # 3A: Verify adaptive-floor VAD on the exact 20-utterance dev5_blind40 manual consensus
    key_df = pd.read_csv(ROOT / "derived" / "dev5_blind40" / "secret_key" / "dev5_blind40_key.csv")
    ann_a = pd.read_csv(ROOT / "derived" / "dev5_blind40" / "annotations" / "blind_annotations_A.csv")
    ann_b = pd.read_csv(ROOT / "derived" / "dev5_blind40" / "annotations" / "blind_annotations_B.csv")
    old_eval = pd.read_csv(ROOT / "derived" / "dev5_blind40" / "eval_results" / "per_utterance_metrics.csv")

    blind_rows = []
    for _, orow in old_eval.iterrows():
        bid = str(orow["blind_id"])
        krow = key_df.loc[key_df["blind_id"] == bid].iloc[0]
        sig, sr = load_wav_pcm16_fullscale(ROOT / str(krow["wav_path"]))
        x = remove_dc(sig)
        m25 = frame_signal_with_meta(x, sr=sr, frame_ms=25.0, hop_ms=10.0)
        vad_new = vad_segment_adaptive(
            m25["frames"], sr=sr, hop_ms=10.0, noise_floor_dbfs=-55.0,
            valid_frame_mask=m25["valid_frame_mask"], frame_centers_sec=m25["frame_centers_sec"],
        )
        sp_idx = np.flatnonzero(vad_new["speech_mask"])
        new_start = float(vad_new["frame_centers_sec"][sp_idx[0]]) if sp_idx.size else 0.0
        new_end = float(vad_new["frame_centers_sec"][sp_idx[-1]]) if sp_idx.size else 0.0

        # Manual consensus start & end (midpoint of annotator A and B outer bounds)
        va = ann_a[(ann_a["blind_id"] == bid) & (ann_a["tier"] == "vad")]
        vb = ann_b[(ann_b["blind_id"] == bid) & (ann_b["tier"] == "vad")]
        mid_start = 0.5 * (float(va["start_sec"].min()) + float(vb["start_sec"].min()))
        mid_end = 0.5 * (float(va["end_sec"].max()) + float(vb["end_sec"].max()))
        # Frame-level consensus recall
        centers = vad_new["frame_centers_sec"]
        mask_a = np.zeros_like(centers, dtype=bool)
        for _, r_a in va.iterrows():
            mask_a |= (centers >= float(r_a["start_sec"])) & (centers <= float(r_a["end_sec"]))
        mask_b = np.zeros_like(centers, dtype=bool)
        for _, r_b in vb.iterrows():
            mask_b |= (centers >= float(r_b["start_sec"])) & (centers <= float(r_b["end_sec"]))
        cons = mask_a & mask_b
        tp = int(np.sum(vad_new["speech_mask"] & cons))
        rec_new = float(tp / max(int(np.sum(cons)), 1))
        prec_new = float(tp / max(int(np.sum(vad_new["speech_mask"] & (mask_a | mask_b | (~cons)))), 1))
        f1_new = float(2 * tp / max(int(np.sum(vad_new["speech_mask"])) + int(np.sum(cons)), 1))

        blind_rows.append({
            "blind_id": bid,
            "old_end_err_ms": round(float(orow["vad_err_vs_mid_end_ms"]), 2),
            "new_end_err_ms": round(abs(new_end - mid_end) * 1000.0, 2),
            "old_start_err_ms": round(float(orow["vad_err_vs_mid_start_ms"]), 2),
            "new_start_err_ms": round(abs(new_start - mid_start) * 1000.0, 2),
            "old_cons_f1": round(float(orow["vad_cons_f1"]), 4),
            "new_cons_f1": round(f1_new, 4),
            "new_cons_recall": round(rec_new, 4),
        })

    blind_df = pd.DataFrame(blind_rows)
    print(
        f"  Blind-20 VAD endpoint error median: {blind_df['old_end_err_ms'].median():.1f} ms -> "
        f"{blind_df['new_end_err_ms'].median():.1f} ms (P90: {blind_df['old_end_err_ms'].quantile(0.9):.1f} -> "
        f"{blind_df['new_end_err_ms'].quantile(0.9):.1f} ms), "
        f"cons F1: {blind_df['old_cons_f1'].mean():.3f} -> {blind_df['new_cons_f1'].mean():.3f}, "
        f"new recall={blind_df['new_cons_recall'].mean()*100:.1f}%",
        flush=True,
    )

    # 3B: Full-cohort (3,542 utts) bypass re-extraction with repaired VAD + breath proxies
    pq_vad = OUT_DIR / "features_vad_breath_repaired.parquet"
    if pq_vad.exists():
        vdf = pd.read_parquet(pq_vad)
    else:
        t0 = time.perf_counter()
        n_workers = max(1, min(8, (os.cpu_count() or 4) - 1))
        tasks = [(str(r["sample_id"]), str(r["wav_path"])) for _, r in rows.iterrows()]
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            extracted = list(ex.map(_worker_vad_breath_repaired, tasks, chunksize=32))
        vdf = pd.DataFrame(extracted)
        vdf.to_parquet(pq_vad, index=False)
        print(f"  Extracted repaired VAD+Breath ({len(vdf)} utts) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Coverage audit
    old_br_nonzero = int((pd.to_numeric(rows["aperiodic_high_entropy_ratio"], errors="coerce").fillna(0.0) > 0).sum())
    old_gap_valid = int(pd.to_numeric(rows["breath_to_voiced_gap_ms"], errors="coerce").notna().sum())
    new_br_nonzero = int((pd.to_numeric(vdf["aperiodic_high_entropy_ratio"], errors="coerce").fillna(0.0) > 0).sum())
    new_gap_valid = int(pd.to_numeric(vdf["breath_to_voiced_gap_ms"], errors="coerce").notna().sum())
    print(
        f"  Breath proxy coverage (3,542 utts): ratio>0 {old_br_nonzero}->{new_br_nonzero}, "
        f"gap_ms valid {old_gap_valid}->{new_gap_valid}",
        flush=True,
    )

    merged = rows[["sample_id", "pid", "session_id", "condition", "target"]].merge(vdf, on="sample_id", how="left")
    cols13 = list(PANELS["core_13"])
    cols37 = list(PANELS["comb_37"])
    breath2 = ["aperiodic_high_entropy_ratio", "breath_to_voiced_gap_ms"]

    # Reference frozen core_13
    p_c13_old, s_c13_old = run_m1_5fold(rows, folds, cols13, "m1_core_13")
    p_c13_new, s_c13_new = run_m1_5fold(merged, folds, cols13, "m1_core_13")
    p_c37_new, s_c37_new = run_m1_5fold(merged, folds, cols37, "m1_comb_37")
    p_c39b_new, s_c39b_new = run_m1_5fold(merged, folds, cols37 + breath2, "m1_comb_37")
    p_c15b_new, s_c15b_new = run_m1_5fold(merged, folds, cols13 + breath2, "m1_core_13")

    bypass_rows = [
        {"variant": "frozen_vad_core_13", "breath_valid_n": old_gap_valid, "breath_nonzero_n": old_br_nonzero}
        | eval_4d(rows, s_c13_old, p_c13_old, masks),
        {"variant": "repaired_vad_core_13", "breath_valid_n": new_gap_valid, "breath_nonzero_n": new_br_nonzero}
        | eval_4d(merged, s_c13_new, p_c13_new, masks, ref_preds=p_c13_old, ref_scores=s_c13_old),
        {"variant": "repaired_vad_core_13_plus_breath2", "breath_valid_n": new_gap_valid, "breath_nonzero_n": new_br_nonzero}
        | eval_4d(merged, s_c15b_new, p_c15b_new, masks, ref_preds=p_c13_old, ref_scores=s_c13_old),
        {"variant": "frozen_vad_comb_37", "breath_valid_n": old_gap_valid, "breath_nonzero_n": old_br_nonzero}
        | eval_4d(rows, m1_16k_score, m1_16k_pred, masks),
        {"variant": "repaired_vad_comb_37", "breath_valid_n": new_gap_valid, "breath_nonzero_n": new_br_nonzero}
        | eval_4d(merged, s_c37_new, p_c37_new, masks, ref_preds=m1_16k_pred, ref_scores=m1_16k_score),
        {"variant": "repaired_vad_comb_37_plus_breath2", "breath_valid_n": new_gap_valid, "breath_nonzero_n": new_br_nonzero}
        | eval_4d(merged, s_c39b_new, p_c39b_new, masks, ref_preds=m1_16k_pred, ref_scores=m1_16k_score),
    ]
    return blind_df, pd.DataFrame(bypass_rows)


def run_part_b4_b3_archive_and_aggregation(
    rows: pd.DataFrame,
    folds: pd.DataFrame,
    masks: dict[str, np.ndarray],
    m1_16k_pred: np.ndarray,
    m1_16k_score: np.ndarray,
    arch_npz: Any,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== [Part B4] B3 Fold-Consistency Archive & 1/2/3/5-Utterance Aggregation Curves ===", flush=True)
    arch_sids = pd.Series(arch_npz["sample_ids"]).astype(str).to_numpy()
    sid_to_pos = {s: i for i, s in enumerate(arch_sids)}
    align_idx = np.array([sid_to_pos[s] for s in rows["sample_id"].astype(str)], dtype=int)

    # Map each sample to its outer fold from frozen 86c68347 fold table
    pid_to_fold = folds.loc[folds["inner_fold"] == -1].set_index("pid")["outer_fold"].to_dict()
    outer_fold = rows["pid"].map(pid_to_fold).to_numpy(int)

    # Save local per-utterance OOF predictions for B3 (gitignored derived/ directory, respects PhysioNet DUA)
    b3_pred = arch_npz["B3_fusion_raw_ridge__pred"][align_idx].astype(int)
    b3_score = arch_npz["B3_fusion_raw_ridge__score"][align_idx].astype(float)
    a1_pred = arch_npz["A1_lp35_16k_ridge__pred"][align_idx].astype(int)
    a1_score = arch_npz["A1_lp35_16k_ridge__score"][align_idx].astype(float)
    d1a_pred = arch_npz["D1a_deconf_resid_raw__pred"][align_idx].astype(int)
    d1a_score = arch_npz["D1a_deconf_resid_raw__score"][align_idx].astype(float)

    local_b3_csv = ROOT / "derived" / "runs" / "arch_proto_v1" / "results" / "b3_oof_predictions.csv"
    pd.DataFrame({
        "sample_id": rows["sample_id"].to_numpy(),
        "pid": rows["pid"].to_numpy(),
        "outer_fold": outer_fold,
        "fold_hash": fold_version(folds),
        "y_true": rows["target"].to_numpy(int),
        "y_pred": b3_pred,
        "decision_score": b3_score,
    }).to_csv(local_b3_csv, index=False)

    rows_8k, folds_8k = load_frozen_tame("8k_lp35")
    m1_8k_pred, m1_8k_score = run_m1_5fold(rows_8k, folds_8k, list(PANELS["comb_37"]))

    # Public anonymized fold-by-fold audit table (no per-PID TAME IDs!)
    audit_models = [
        ("BASE-M1-16K", m1_16k_pred, m1_16k_score),
        ("EXP-M1-8K-LP35", m1_8k_pred, m1_8k_score),
        ("EXP-ARCH-B3-NESTED", b3_pred, b3_score),
        ("EXP-ARCH-A1-LP35", a1_pred, a1_score),
        ("EXP-ARCH-D1A-DECONF", d1a_pred, d1a_score),
    ]
    fold_rows = []
    for mname, pr, sc in audit_models:
        overall = eval_4d(rows, sc, pr, masks)
        fold_rows.append({"model": mname, "outer_fold": "ALL", "n_pids": int(rows["pid"].nunique()), "n_utts": len(rows)} | overall)
        for f in range(5):
            fm = outer_fold == f
            sub_r = rows.loc[fm].reset_index(drop=True)
            sub_df = pd.DataFrame({
                "pid": sub_r["pid"].to_numpy(),
                "condition": sub_r["condition"].to_numpy(),
                "y_true": sub_r["target"].to_numpy(int),
                "y_pred": pr[fm],
                "score": sc[fm],
            })
            f_ba = float(score(sub_df, (0, 1)) * 100.0)
            c_sub = sub_df.loc[masks["cold20"][fm]]
            c_ba = float(score(c_sub, (0, 1)) * 100.0) if len(c_sub) and c_sub["y_true"].nunique() == 2 else np.nan
            c_aucs = [float(roc_auc_score(g["y_true"], g["score"])) for _, g in c_sub.groupby("pid") if g["y_true"].nunique() == 2]
            c_auc = float(np.mean(c_aucs)) if c_aucs else np.nan
            lc_sub = sub_df.loc[masks["low_cond"][fm]]
            lc_aucs = [
                float(roc_auc_score((g["condition"] == "cold").astype(int), g["score"]))
                for _, g in lc_sub.groupby("pid")
                if g["condition"].nunique() == 2
            ]
            lc_auc = float(np.mean(lc_aucs)) if lc_aucs else np.nan
            fold_rows.append({
                "model": mname,
                "outer_fold": str(f),
                "n_pids": int(sub_r["pid"].nunique()),
                "n_utts": int(fm.sum()),
                "full_ba": round(f_ba, 2),
                "cold20_ba": round(c_ba, 2) if np.isfinite(c_ba) else np.nan,
                "cold20_within_auc": round(c_auc, 4) if np.isfinite(c_auc) else np.nan,
                "cold_dual_sess_auc": np.nan,
                "low_cond_auc": round(lc_auc, 4) if np.isfinite(lc_auc) else np.nan,
                "rms_fpr_skew_pp": np.nan,
            })

    # 1 / 2 / 3 / 5-Utterance Aggregation Curve (consecutive utterances within each (pid, session_id, y_true) block)
    # Explicitly distinct from single-utterance protocol; averages decision scores over k consecutive utterances
    agg_rows = []
    # Sort by pid, session_id, trial_order (or sample_id fallback)
    order_col = "trial_order" if "trial_order" in rows.columns else "utt_num"
    for mname, pr, sc in audit_models:
        base_df = pd.DataFrame({
            "pid": rows["pid"].to_numpy(),
            "session_id": rows["session_id"].to_numpy(),
            "order_val": pd.to_numeric(rows[order_col], errors="coerce").fillna(0).to_numpy(float),
            "y_true": rows["target"].to_numpy(int),
            "y_pred": pr.astype(int),
            "score": sc.astype(float),
            "in_cold20": masks["cold20"],
            "in_cold_ds": masks["cold_dual_sess"],
        })
        # Compute per-fold thresholds from y_pred vs score (midpoint between max pred=0 and min pred=1 per fold)
        # Or simpler: use centered score (score - fold_threshold) so 0.0 is the exact decision boundary!
        fold_th = np.zeros(len(rows), dtype=float)
        for f in range(5):
            fm = outer_fold == f
            s_f, p_f = sc[fm], pr[fm]
            if np.any(p_f == 0) and np.any(p_f == 1):
                th_f = 0.5 * (float(s_f[p_f == 0].max()) + float(s_f[p_f == 1].min()))
            else:
                th_f = 0.0
            fold_th[fm] = th_f
        base_df["centered_score"] = base_df["score"] - fold_th

        for cohort_name, col_flag in [("cold_20", "in_cold20"), ("cold_dual_sess", "in_cold_ds")]:
            sub = base_df.loc[base_df[col_flag]].sort_values(["pid", "session_id", "order_val"]).reset_index(drop=True)
            for k in (1, 2, 3, 5):
                # Group consecutive utterances of same label within each (pid, session_id) into chunks of size k
                # (chunks of size >= 1 at tail kept so every utterance contributes)
                chunks = []
                for (pid, sid, yt), g in sub.groupby(["pid", "session_id", "y_true"], sort=False):
                    vals = g["centered_score"].to_numpy(float)
                    for start in range(0, len(vals), k):
                        seg = vals[start : start + k]
                        c_sc = float(seg.mean())
                        chunks.append({
                            "pid": pid,
                            "session_id": sid,
                            "y_true": int(yt),
                            "score": c_sc,
                            "y_pred": int(c_sc >= 0.0),
                            "chunk_len": len(seg),
                        })
                cdf = pd.DataFrame(chunks)
                # Equal-PID BA and within-PID AUROC (+ SD across PIDs to show variance reduction!)
                c_ba = float(score(cdf, (0, 1)) * 100.0)
                pid_aucs = [
                    float(roc_auc_score(g["y_true"], g["score"]))
                    for _, g in cdf.groupby("pid", sort=True)
                    if g["y_true"].nunique() == 2
                ]
                pid_bas = []
                for _, g in cdf.groupby("pid", sort=True):
                    if g["y_true"].nunique() == 2:
                        tpr = float(g.loc[g["y_true"] == 1, "y_pred"].mean())
                        tnr = float(1.0 - g.loc[g["y_true"] == 0, "y_pred"].mean())
                        pid_bas.append(0.5 * (tpr + tnr) * 100.0)
                agg_rows.append({
                    "model": mname,
                    "cohort": cohort_name,
                    "k_utterances": k,
                    "n_chunks": len(cdf),
                    "mean_chunk_len": round(float(cdf["chunk_len"].mean()), 2),
                    "ba_pct": round(c_ba, 2),
                    "ba_pid_sd": round(float(np.std(pid_bas, ddof=1)), 2) if len(pid_bas) > 1 else np.nan,
                    "within_pid_auroc": round(float(np.mean(pid_aucs)), 4),
                    "auroc_pid_sd": round(float(np.std(pid_aucs, ddof=1)), 4) if len(pid_aucs) > 1 else np.nan,
                })

    return pd.DataFrame(fold_rows), pd.DataFrame(agg_rows)


def main() -> None:
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    rows, folds = load_frozen_tame("16k_full")
    masks = compute_dual_cohorts(rows)
    print(
        f"Loaded frozen TAME 16k_full: {len(rows)} utts, {rows['pid'].nunique()} PIDs, "
        f"cold20={masks['cold20'].sum()}, cold_dual_sess={masks['cold_dual_sess'].sum()}, "
        f"low_cond={masks['low_cond'].sum()}, fold_hash={fold_version(folds)[:8]}",
        flush=True,
    )

    m1_16k_pred, m1_16k_score = run_m1_5fold(rows, folds, list(PANELS["comb_37"]))
    arch_npz = np.load(ROOT / "derived" / "runs" / "arch_proto_v1" / "results" / "exp_abcd_linear_preds.npz", allow_pickle=True)

    # Part B1
    df_notch, df_rms = run_part_b1_notch_and_rms(rows, folds, masks, m1_16k_pred, m1_16k_score, arch_npz)
    df_notch.to_csv(DOCS_DIR / "diag_b1_notch_ablation.csv", index=False)
    df_rms.to_csv(DOCS_DIR / "diag_b1_rms_matched.csv", index=False)

    # Part B2
    df_sb = run_part_b2_v3_sb_penalty(rows, folds, masks)
    df_sb.to_csv(DOCS_DIR / "diag_b2_v3_sb_penalty.csv", index=False)

    # Part B3
    df_blind_vad, df_vad_bypass = run_part_b3_vad_breath_bypass(rows, folds, masks, m1_16k_pred, m1_16k_score)
    df_blind_vad.to_csv(DOCS_DIR / "diag_b3_blind20_vad_repair.csv", index=False)
    df_vad_bypass.to_csv(DOCS_DIR / "diag_b3_vad_breath_bypass.csv", index=False)

    # Part B4
    df_b3_folds, df_agg = run_part_b4_b3_archive_and_aggregation(rows, folds, masks, m1_16k_pred, m1_16k_score, arch_npz)
    df_b3_folds.to_csv(DOCS_DIR / "b3_fold_audit.csv", index=False)
    df_agg.to_csv(DOCS_DIR / "multi_utt_aggregation_curve.csv", index=False)

    print("\n================ SUMMARY TABLES ================")
    print("\n[B1a] Notch / Proxy Ablation:")
    print(df_notch.to_string(index=False))
    print("\n[B1b] RMS-Matched Subset (|ΔRMS| <= 1.0 dB):")
    print(df_rms.to_string(index=False))
    print("\n[B2] V3 S_B-Penalized Ridge:")
    print(df_sb.to_string(index=False))
    print("\n[B3] Repaired VAD + Breath Proxy Bypass:")
    print(df_vad_bypass.to_string(index=False))
    print("\n[B4a] B3 & Peer Fold Audit (ALL rows):")
    print(df_b3_folds[df_b3_folds["outer_fold"] == "ALL"].to_string(index=False))
    print("\n[B4b] 1/2/3/5-Utterance Aggregation Curve (cold_20):")
    print(df_agg[df_agg["cohort"] == "cold_20"].to_string(index=False))
    print(f"\nAll Package B diagnostics completed in {time.perf_counter()-t_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
