# -*- coding: utf-8 -*-
"""Bonus Experiment 2: Direct Welch PSD Physical Audit & Pure-DSP Waveform Filter Intervention.

Zero new data collection. Runs strictly on the frozen 46-PID, 3,542-utterance TAME Pain cohort
and frozen 5-fold speaker split (86c68347..., seed=42).

Part A: Physical Welch PSD frequency-by-frequency audit (0-8000 Hz, 15.625 Hz resolution) comparing:
  1) Cold vs Warm on matched Low-pain utterances (20 PIDs, 1,133 utts) in quiet vs active speech frames
  2) High-pain vs Low-pain strictly within Cold condition (20 PIDs, 772 utts)
  -> Directly pinpoints the physical 0-500 Hz circulating water-pump confounding band!

Part B: Matched zero-phase DSP filter interventions applied directly to raw 16 kHz waveforms BEFORE
  frozen `dsp_handcrafted_v1` feature extraction (no global RMS normalization trap!):
  - raw_16k (frozen 16k_full anchor = 59.34%)
  - lp3500 (frozen 16k_lp35 anchor = 62.25%)
  - hp80 (6th-order SOS Butterworth 80 Hz HPF, zero-phase)
  - hp150 (6th-order SOS Butterworth 150 Hz HPF, zero-phase, per FUSION_V7_PLAN)
  - hp300 (6th-order SOS Butterworth 300 Hz HPF, zero-phase)
  - bp_300_3400 (ITU-T PSTN narrowband 300-3400 Hz SOS bandpass, zero-phase)
  - stft_suppress (single-utterance blind STFT spectral subtraction, floor=Q15, floor gain=0.08)

Evaluates every variant with:
  - Frozen M1 LinearSVC (comb_37, inner 3-fold tuning on frozen 86c68347... folds)
  - Quiet-frame 0-500 Hz shortcut probe (PID Ridge) to verify shortcut suppression
  - Full 4D audit: Full BA + paired PID bootstrap 95% CI, Cold-20 BA, Cold within-PID AUROC,
    Cold dual-session AUROC, Low-pain Cold-vs-Warm Condition AUROC, Volume FPR skew, Gender BA gap.

Outputs:
- derived/runs/bonus_dsp_exp/exp2_psd_audit.csv
- derived/runs/bonus_dsp_exp/exp2_filter_metrics.csv
- derived/runs/bonus_dsp_exp/exp2_filter_contrasts.csv
- derived/runs/bonus_dsp_exp/exp2_summary.json
- reports/figures/fig_bonus2_filter_intervention_psd.png
"""

from __future__ import annotations

import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal as sp_signal
from scipy.fft import rfft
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
from src.models.estimators import binary_threshold, fit_nested
from src.models.evaluation import score, score_components, subject_components
from src.models.folds import fold_version, make_folds, membership
from src.models.panels import PANELS
from src.utils.config import load_config

OUT_DIR = ROOT / "derived" / "runs" / "bonus_dsp_exp"
FEAT_CACHE = OUT_DIR / "features_exp2"
FIG_DIR = ROOT / "reports" / "figures"
SEED = 42
FS = 16000
N_FFT = 1024
FREQS = np.fft.rfftfreq(N_FFT, d=1.0 / FS)  # 513 bins, 0..8000 Hz, step 15.625 Hz

SOS_BANK = {
    "hp80": sp_signal.butter(6, 80.0, btype="high", fs=FS, output="sos"),
    "hp150": sp_signal.butter(6, 150.0, btype="high", fs=FS, output="sos"),
    "hp300": sp_signal.butter(6, 300.0, btype="high", fs=FS, output="sos"),
    "bp_300_3400": sp_signal.butter(6, (300.0, 3400.0), btype="bandpass", fs=FS, output="sos"),
}


def setup_cn_font() -> None:
    available = {f.name for f in fm.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"


def stft_suppress(x: np.ndarray) -> np.ndarray:
    """Single-utterance blind STFT spectral subtraction (matches fusion_v7_audio.py)."""
    _, _, z = sp_signal.stft(x, FS, nperseg=640, noverlap=480)
    p = np.abs(z) ** 2
    floor = np.quantile(p, 0.15, axis=1, keepdims=True)
    gain = np.maximum(1.0 - 2.0 * floor / (p + 1e-16), 0.08)
    _, y = sp_signal.istft(z * gain, FS, nperseg=640, noverlap=480)
    return y[: len(x)].astype(np.float64)


def apply_filter_variant(x: np.ndarray, mode: str) -> np.ndarray:
    x0 = remove_dc(x)
    if mode == "raw_16k":
        return x0
    if mode in SOS_BANK:
        return sp_signal.sosfiltfilt(SOS_BANK[mode], x0).astype(np.float64)
    if mode == "stft_suppress":
        return stft_suppress(x0)
    raise ValueError(f"Unknown mode: {mode}")


def quiet_and_speech_psd_db(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute 40 ms Hamming window absolute log-power spectra (dB) on bottom-20% quiet frames
    and active speech frames (energy >= 1% of max energy). Zero global RMS normalization."""
    n_win, hop = 640, 160
    if len(x) < n_win:
        x = np.pad(x, (0, n_win - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, n_win)[::hop]
    win = np.hamming(n_win)
    spec = rfft(frames * win, n=N_FFT, axis=1) / win.sum()
    pwr = (spec.real ** 2 + spec.imag ** 2)  # shape (T, 513)
    energy = np.mean(frames ** 2, axis=1)
    order = np.argsort(energy, kind="stable")
    k_quiet = max(1, len(order) // 5)
    quiet_idx = order[:k_quiet]
    speech_mask = energy >= max(energy.max() * 0.01, 1e-12)
    if not speech_mask.any():
        speech_mask = np.ones(len(energy), dtype=bool)
    q_db = 10.0 * np.log10(np.maximum(pwr[quiet_idx].mean(axis=0), 1e-16))
    s_db = 10.0 * np.log10(np.maximum(pwr[speech_mask].mean(axis=0), 1e-16))
    return q_db.astype(np.float32), s_db.astype(np.float32)


def _worker_psd_batch(args: tuple[list[tuple[str, str]], str]) -> tuple[list[str], np.ndarray, np.ndarray]:
    items, root_str = args
    root = Path(root_str)
    sids, q_list, s_list = [], [], []
    for sid, wp in items:
        sig, sr = load_wav_pcm16_fullscale(root / wp)
        assert sr == FS
        q_db, s_db = quiet_and_speech_psd_db(remove_dc(sig))
        sids.append(sid)
        q_list.append(q_db)
        s_list.append(s_db)
    return sids, np.stack(q_list), np.stack(s_list)


def _worker_extract_variant(
    args: tuple[list[tuple[str, str]], str, str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], np.ndarray]:
    items, root_str, mode, cfg = args
    root = Path(root_str)
    rows: list[dict[str, Any]] = []
    q_low_list = []
    low_bins = FREQS <= 500.0  # 33 bins: 0..500 Hz
    cfg_use = copy.deepcopy(cfg)
    if mode == "bp_300_3400":
        cfg_use.setdefault("features", {})["mel_fmax_full_hz"] = 3400.0
    for sid, wp in items:
        sig, sr = load_wav_pcm16_fullscale(root / wp)
        y = apply_filter_variant(sig, mode)
        feats = extract_utterance_features(
            y, sr=sr, config=cfg_use, variant_id="16k_full", return_spectrogram=False
        )
        feats["sample_id"] = sid
        feats["variant_id"] = mode
        rows.append(feats)
        q_db, _ = quiet_and_speech_psd_db(y)
        q_low_list.append(q_db[low_bins])
    return rows, np.stack(q_low_list)


def pid_ridge_oof(X: np.ndarray, ev: pd.DataFrame, ft: pd.DataFrame, lam: float = 1.0) -> pd.DataFrame:
    """Exact PID-equal-weighted Ridge on frozen 5 folds (for quiet 0-500 Hz shortcut probe)."""
    preds = []
    y_all = ev["target"].to_numpy(dtype=float)
    pids_all = ev["pid"].to_numpy()
    for fold in range(5):
        role = ev["pid"].map(membership(ft, fold)).to_numpy()
        tr, te = role >= 0, role == -1
        # Standardize inside training fold
        mu = X[tr].mean(axis=0)
        sd = X[tr].std(axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        Xtr = (X[tr] - mu) / sd
        Xte = (X[te] - mu) / sd
        # Inner OOF threshold on training fold
        inner_scores = np.empty(tr.sum())
        tr_idx = np.flatnonzero(tr)
        for j in (0, 1, 2):
            itr = role[tr_idx] != j
            iva = role[tr_idx] == j
            w = 1.0 / pd.Series(pids_all[tr_idx[itr]]).groupby(pids_all[tr_idx[itr]]).transform("size").to_numpy()
            w = w / w.sum() * len(w)
            A = np.column_stack([Xtr[itr], np.ones(itr.sum())])
            Aw = A * w[:, None]
            reg = np.diag([lam] * X.shape[1] + [0.0])
            coef = np.linalg.solve(A.T @ Aw + reg, Aw.T @ (2.0 * y_all[tr_idx[itr]] - 1.0))
            inner_scores[iva] = Xtr[iva] @ coef[:-1] + coef[-1]
        cut = binary_threshold(ev.loc[tr], inner_scores, 0.0)
        # Refit on full outer train
        w = 1.0 / pd.Series(pids_all[tr]).groupby(pids_all[tr]).transform("size").to_numpy()
        w = w / w.sum() * len(w)
        A = np.column_stack([Xtr, np.ones(tr.sum())])
        Aw = A * w[:, None]
        reg = np.diag([lam] * X.shape[1] + [0.0])
        coef = np.linalg.solve(A.T @ Aw + reg, Aw.T @ (2.0 * y_all[tr] - 1.0))
        ds = Xte @ coef[:-1] + coef[-1]
        yp = (ds >= cut).astype(int)
        preds.append(
            ev.loc[te, ["sample_id", "pid"]].assign(
                outer_fold=fold, y_true=ev.loc[te, "target"].to_numpy(), y_pred=yp, decision_score=ds
            )
        )
    return pd.concat(preds, ignore_index=True)


def normalize_gender(val: object) -> str:
    s = str(val).strip()
    if s in {"Man", "Male"}:
        return "Male"
    if s in {"Woman", "Female"}:
        return "Female"
    return "Other"


def compute_full_audit(df_pred: pd.DataFrame, meta: pd.DataFrame, rms_ref: pd.Series) -> dict[str, float]:
    merged = df_pred.merge(
        meta[["sample_id", "condition", "session_id", "gender_reported"]],
        on="sample_id",
        how="left",
    )
    merged["rms_ref"] = merged["sample_id"].map(rms_ref)
    merged["gender_grp"] = merged["gender_reported"].apply(normalize_gender)

    comp = subject_components(merged[["pid", "y_true", "y_pred"]], (0, 1))
    cm = comp.mean(axis=0).reshape(2, 2)
    tnr = float(cm[0, 0] / cm[0].sum())
    tpr = float(cm[1, 1] / cm[1].sum())
    full_ba = 0.5 * (tnr + tpr)

    # Cold-20 (772 utts)
    cold = merged[merged["condition"] == "cold"]
    dual_pids = [p for p, g in cold.groupby("pid") if g["y_true"].nunique() == 2]
    cold20 = cold[cold["pid"].isin(dual_pids)]
    cold20_ba = float(score(cold20[["pid", "y_true", "y_pred"]], (0, 1)))
    cold20_within_auc = float(np.mean([roc_auc_score(g["y_true"], g["decision_score"]) for _, g in cold20.groupby("pid")]))

    # Cold dual session (33 sessions, 645 utts)
    sess_aucs = [
        roc_auc_score(g["y_true"], g["decision_score"])
        for (_, _), g in cold.groupby(["pid", "session_id"])
        if g["y_true"].nunique() == 2
    ]
    cold_sess_auc = float(np.mean(sess_aucs))

    # Low-pain cold vs warm condition AUROC (20 PIDs, 1133 utts)
    low = merged[merged["y_true"] == 0]
    low_aucs = [
        roc_auc_score((g["condition"] == "cold").astype(int), g["decision_score"])
        for _, g in low.groupby("pid")
        if g["condition"].nunique() == 2
    ]
    low_cond_auc = float(np.mean(low_aucs))

    # Volume FPR skew (Q4 - Q1 low-pain FPR on reference raw rms quartiles)
    q = pd.qcut(merged["rms_ref"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])
    low_q1 = merged[(merged["y_true"] == 0) & (q == "Q1")]
    low_q4 = merged[(merged["y_true"] == 0) & (q == "Q4")]
    vol_fpr_skew = float((low_q4["y_pred"] == 1).mean() - (low_q1["y_pred"] == 1).mean()) * 100.0

    # Gender BA gap (Male - Female, PID-weighted)
    ba_m = float(score(merged.loc[merged["gender_grp"] == "Male", ["pid", "y_true", "y_pred"]], (0, 1)))
    ba_f = float(score(merged.loc[merged["gender_grp"] == "Female", ["pid", "y_true", "y_pred"]], (0, 1)))
    gender_gap = (ba_m - ba_f) * 100.0

    return {
        "full_ba": full_ba,
        "fpr": 1.0 - tnr,
        "fnr": 1.0 - tpr,
        "cold20_ba": cold20_ba,
        "cold20_within_auc": cold20_within_auc,
        "cold_sess_auc": cold_sess_auc,
        "low_cond_auc": low_cond_auc,
        "vol_fpr_skew_pp": vol_fpr_skew,
        "gender_gap_pp": gender_gap,
        "male_ba": ba_m,
        "female_ba": ba_f,
    }


def paired_pid_bootstrap(df_ref: pd.DataFrame, df_cmp: pd.DataFrame, seed: int = 42, reps: int = 2000) -> dict[str, float]:
    a = df_ref.sort_values("sample_id").reset_index(drop=True)
    b = df_cmp.sort_values("sample_id").reset_index(drop=True)
    a_parts = subject_components(a[["pid", "y_true", "y_pred"]], (0, 1))
    b_parts = subject_components(b[["pid", "y_true", "y_pred"]], (0, 1))
    n = len(a_parts)
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=reps)
    boot = score_components(counts @ b_parts / n, (0, 1)) - score_components(counts @ a_parts / n, (0, 1))
    valid = boot[np.isfinite(boot)]
    diff = float(score_components(b_parts.mean(axis=0), (0, 1)) - score_components(a_parts.mean(axis=0), (0, 1)))
    lo, hi = np.quantile(valid, [0.025, 0.975])
    return {"diff_pp": diff * 100.0, "ci_low_pp": float(lo * 100.0), "ci_high_pp": float(hi * 100.0)}


def run_m1_5fold(ev_feat: pd.DataFrame, ft: pd.DataFrame) -> pd.DataFrame:
    cols = list(PANELS["comb_37"])
    preds = []
    for fold in range(5):
        role = ev_feat["pid"].map(membership(ft, fold)).to_numpy()
        tr, te = role >= 0, role == -1
        fitted = fit_nested(ev_feat.loc[tr], role[tr], "m1_comb_37", cols, (0, 1), SEED)
        yp, ds = fitted.predict(ev_feat.loc[te])
        preds.append(
            ev_feat.loc[te, ["sample_id", "pid"]].assign(
                outer_fold=fold, y_true=ev_feat.loc[te, "target"].to_numpy(), y_pred=yp, decision_score=ds
            )
        )
    return pd.concat(preds, ignore_index=True)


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

    rows_lp35, _ = build_cohort(man, feat, variant="16k_lp35", task="ge4")
    ev_lp35, _ = make_folds(rows_lp35, dev, (0, 1), seed=SEED)
    rms_ref = ev_16k.set_index("sample_id")["rms_dbfs"]

    # =========================================================================
    # PART A: Physical Welch PSD Spectral Audit (raw 16 kHz)
    # =========================================================================
    print("Part A: Computing Welch PSD across 3,542 raw 16 kHz WAVs...")
    items = list(zip(ev_16k["sample_id"].astype(str), ev_16k["wav_path"].astype(str)))
    n_workers = 12
    chunks = [items[i::n_workers] for i in range(n_workers)]
    psd_cache_path = FEAT_CACHE / "raw_16k_psd.npz"
    if psd_cache_path.exists():
        z = np.load(psd_cache_path, allow_pickle=False)
        q_psd, s_psd = z["q_psd"], z["s_psd"]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            parts = list(ex.map(_worker_psd_batch, [(c, str(ROOT)) for c in chunks]))
        sid_to_idx = {sid: i for i, (sid, _) in enumerate(items)}
        q_psd = np.empty((len(items), len(FREQS)), dtype=np.float32)
        s_psd = np.empty((len(items), len(FREQS)), dtype=np.float32)
        for sids_p, q_p, s_p in parts:
            for j, sid in enumerate(sids_p):
                idx = sid_to_idx[sid]
                q_psd[idx] = q_p[j]
                s_psd[idx] = s_p[j]
        np.savez_compressed(psd_cache_path, q_psd=q_psd, s_psd=s_psd, freqs=FREQS)

    # Within-PID paired spectral difference & bin-wise AUROC
    # 1) Cold vs Warm on Low-pain utterances (20 PIDs, 1133 utts)
    low_mask = ev_16k["target"].to_numpy() == 0
    low_df = ev_16k.loc[low_mask].copy()
    low_df["row_idx"] = np.flatnonzero(low_mask)
    diff_cw_quiet, diff_cw_speech = [], []
    auc_cw_quiet, auc_cw_speech = [], []
    for pid, g in low_df.groupby("pid"):
        if g["condition"].nunique() != 2:
            continue
        ic = g.loc[g["condition"] == "cold", "row_idx"].to_numpy()
        iw = g.loc[g["condition"] == "warm", "row_idx"].to_numpy()
        diff_cw_quiet.append(q_psd[ic].mean(axis=0) - q_psd[iw].mean(axis=0))
        diff_cw_speech.append(s_psd[ic].mean(axis=0) - s_psd[iw].mean(axis=0))
        idx_all = np.concatenate([ic, iw])
        y_cw = np.concatenate([np.ones(len(ic)), np.zeros(len(iw))])
        auc_cw_quiet.append([roc_auc_score(y_cw, q_psd[idx_all, b]) for b in range(len(FREQS))])
        auc_cw_speech.append([roc_auc_score(y_cw, s_psd[idx_all, b]) for b in range(len(FREQS))])

    # 2) High-pain vs Low-pain strictly within Cold condition (20 PIDs, 772 utts)
    cold_mask = (ev_16k["condition"] == "cold").to_numpy()
    cold_df = ev_16k.loc[cold_mask].copy()
    cold_df["row_idx"] = np.flatnonzero(cold_mask)
    diff_hl_quiet, diff_hl_speech = [], []
    auc_hl_quiet, auc_hl_speech = [], []
    for pid, g in cold_df.groupby("pid"):
        if g["target"].nunique() != 2:
            continue
        ih = g.loc[g["target"] == 1, "row_idx"].to_numpy()
        il = g.loc[g["target"] == 0, "row_idx"].to_numpy()
        diff_hl_quiet.append(q_psd[ih].mean(axis=0) - q_psd[il].mean(axis=0))
        diff_hl_speech.append(s_psd[ih].mean(axis=0) - s_psd[il].mean(axis=0))
        idx_all = np.concatenate([ih, il])
        y_hl = np.concatenate([np.ones(len(ih)), np.zeros(len(il))])
        auc_hl_quiet.append([roc_auc_score(y_hl, q_psd[idx_all, b]) for b in range(len(FREQS))])
        auc_hl_speech.append([roc_auc_score(y_hl, s_psd[idx_all, b]) for b in range(len(FREQS))])

    psd_df = pd.DataFrame({
        "freq_hz": FREQS,
        "cw_quiet_diff_db": np.mean(diff_cw_quiet, axis=0),
        "cw_speech_diff_db": np.mean(diff_cw_speech, axis=0),
        "hl_quiet_diff_db": np.mean(diff_hl_quiet, axis=0),
        "hl_speech_diff_db": np.mean(diff_hl_speech, axis=0),
        "cw_quiet_auc": np.mean(auc_cw_quiet, axis=0),
        "cw_speech_auc": np.mean(auc_cw_speech, axis=0),
        "hl_quiet_auc": np.mean(auc_hl_quiet, axis=0),
        "hl_speech_auc": np.mean(auc_hl_speech, axis=0),
    })
    psd_df.to_csv(OUT_DIR / "exp2_psd_audit.csv", index=False)

    peak_cw_idx = int(np.argmax(np.abs(psd_df["cw_quiet_auc"] - 0.5)))
    peak_band_0_500 = psd_df[psd_df["freq_hz"] <= 500.0]
    print(
        f"Part A done ({time.time()-t0:.1f}s). Peak Cold-vs-Warm Quiet-Frame Bin: "
        f"{psd_df.loc[peak_cw_idx, 'freq_hz']:.1f} Hz (AUC={psd_df.loc[peak_cw_idx, 'cw_quiet_auc']:.3f}, "
        f"ΔdB={psd_df.loc[peak_cw_idx, 'cw_quiet_diff_db']:+.2f} dB). "
        f"Mean 0-500 Hz CW Quiet AUC = {peak_band_0_500['cw_quiet_auc'].mean():.3f} vs "
        f"Within-Cold Pain Speech AUC = {peak_band_0_500['hl_speech_auc'].mean():.3f}."
    )

    # =========================================================================
    # PART B: Matched Waveform Filter Interventions (Pure DSP)
    # =========================================================================
    new_modes = ["hp80", "hp150", "hp300", "bp_300_3400", "stft_suppress"]
    extracted_dfs: dict[str, pd.DataFrame] = {}
    q_low_bank: dict[str, np.ndarray] = {"raw_16k": q_psd[:, FREQS <= 500.0]}

    # Also compute q_low for lp3500 (same low band as raw_16k since Kaiser LPF has passband up to 3.5 kHz)
    q_low_bank["lp3500"] = q_psd[:, FREQS <= 500.0]

    meta_cols = ["sample_id", "pid", "target", "condition", "session_id", "gender_reported", "duration_sec"]
    meta_base = ev_16k[meta_cols].copy()

    for mode in new_modes:
        p_parq = FEAT_CACHE / f"{mode}_features.parquet"
        p_qlow = FEAT_CACHE / f"{mode}_qlow.npy"
        if p_parq.exists() and p_qlow.exists():
            fdf = pd.read_parquet(p_parq)
            ql = np.load(p_qlow)
            print(f"Loaded cached {mode}: {len(fdf)} rows")
        else:
            tm = time.time()
            print(f"Extracting DSP features for filter intervention '{mode}' (3,542 WAVs, {n_workers} workers)...")
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                parts = list(ex.map(_worker_extract_variant, [(c, str(ROOT), mode, cfg) for c in chunks]))
            sid_to_idx = {sid: i for i, (sid, _) in enumerate(items)}
            all_rows = [None] * len(items)
            ql = np.empty((len(items), int((FREQS <= 500.0).sum())), dtype=np.float32)
            for r_part, q_part in parts:
                for j, r in enumerate(r_part):
                    idx = sid_to_idx[r["sample_id"]]
                    all_rows[idx] = r
                    ql[idx] = q_part[j]
            fdf = pd.DataFrame(all_rows)
            fdf.to_parquet(p_parq, index=False)
            np.save(p_qlow, ql)
            print(f"  -> {mode} extracted in {time.time()-tm:.1f}s")
        extracted_dfs[mode] = meta_base.merge(fdf, on="sample_id", how="left")
        q_low_bank[mode] = ql

    all_variants: dict[str, pd.DataFrame] = {
        "raw_16k": ev_16k,
        "lp3500": ev_lp35,
        **extracted_dfs,
    }

    metric_rows = []
    pred_m1: dict[str, pd.DataFrame] = {}
    pred_qprobe: dict[str, pd.DataFrame] = {}

    for vname, vdf in all_variants.items():
        p1 = run_m1_5fold(vdf, ft)
        pred_m1[vname] = p1
        m1 = compute_full_audit(p1, ev_16k, rms_ref)
        voiced_med = float(vdf["voiced_frames"].median())
        voiced_nonzero = float((vdf["voiced_frames"] > 0).mean() * 100.0)
        metric_rows.append({
            "variant": vname,
            "model": "M1_DSP37_LinearSVC",
            **m1,
            "median_voiced_frames": voiced_med,
            "voiced_utterance_pct": voiced_nonzero,
        })

        # Quiet 0-500 Hz shortcut probe on same filtered waveform
        pq = pid_ridge_oof(q_low_bank[vname].astype(float), ev_16k, ft, lam=1.0)
        pred_qprobe[vname] = pq
        mq = compute_full_audit(pq, ev_16k, rms_ref)
        metric_rows.append({
            "variant": vname,
            "model": "Quiet_0_500Hz_Probe",
            **mq,
            "median_voiced_frames": voiced_med,
            "voiced_utterance_pct": voiced_nonzero,
        })

    # Verify exact frozen anchors
    assert abs(metric_rows[0]["full_ba"] - 0.5933532670921633) < 1e-6
    assert abs(metric_rows[2]["full_ba"] - 0.622473) < 1e-3

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(OUT_DIR / "exp2_filter_metrics.csv", index=False)

    # Paired bootstrap contrasts vs raw_16k
    contrasts = []
    for vname in ["lp3500", "hp80", "hp150", "hp300", "bp_300_3400", "stft_suppress"]:
        c_m1 = paired_pid_bootstrap(pred_m1["raw_16k"], pred_m1[vname], seed=SEED, reps=2000)
        contrasts.append({"model": "M1_DSP37_LinearSVC", "contrast": f"{vname} - raw_16k", **c_m1})
        c_qp = paired_pid_bootstrap(pred_qprobe["raw_16k"], pred_qprobe[vname], seed=SEED, reps=2000)
        contrasts.append({"model": "Quiet_0_500Hz_Probe", "contrast": f"{vname} - raw_16k", **c_qp})
    contrasts_df = pd.DataFrame(contrasts)
    contrasts_df.to_csv(OUT_DIR / "exp2_filter_contrasts.csv", index=False)

    print("\n=== Exp 2 Filter Intervention Summary ===")
    disp = metrics_df.copy()
    for c in ("full_ba", "cold20_ba"):
        disp[c] = (disp[c] * 100.0).round(2)
    for c in ("cold20_within_auc", "cold_sess_auc", "low_cond_auc"):
        disp[c] = disp[c].round(4)
    disp["vol_fpr_skew_pp"] = disp["vol_fpr_skew_pp"].round(2)
    disp["gender_gap_pp"] = disp["gender_gap_pp"].round(2)
    print(
        disp[
            ["variant", "model", "full_ba", "cold20_ba", "cold20_within_auc", "low_cond_auc", "vol_fpr_skew_pp", "gender_gap_pp", "median_voiced_frames"]
        ].to_string(index=False)
    )
    print("\n=== Exp 2 Contrasts vs raw_16k (pp, 95% CI) ===")
    print(contrasts_df.round(2).to_string(index=False))

    # =========================================================================
    # Plot Publication Figure (2x2)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=220)

    # Panel A: Welch PSD Bin-wise Within-PID AUROC (0-4000 Hz zoom + inset or 0-8000 Hz)
    ax = axes[0, 0]
    f_hz = psd_df["freq_hz"].to_numpy()
    ax.axvspan(0, 500, color="#FEE2E2", alpha=0.55, label="0–500 Hz 低频泵噪/混杂高危区")
    ax.axhline(0.50, color="#475569", linestyle="--", linewidth=1.0)
    ax.plot(f_hz, psd_df["cw_quiet_auc"], color="#DC2626", linewidth=1.8, label="冷 vs 温（低痛匹配，静音底噪帧）")
    ax.plot(f_hz, psd_df["cw_speech_auc"], color="#F97316", linewidth=1.5, alpha=0.85, label="冷 vs 温（低痛匹配，语音活动帧）")
    ax.plot(f_hz, psd_df["hl_speech_auc"], color="#0D9488", linewidth=1.6, label="高痛 vs 低痛（纯冷水内，语音活动帧）")
    ax.set_xlim(0, 4000)
    ax.set_ylim(0.38, 0.85)
    ax.set_xlabel("频率 (Hz, 聚焦 0–4000 Hz)", fontsize=10)
    ax.set_ylabel("逐频点受试者内 AUROC", fontsize=10)
    ax.set_title("A. 物理功率谱逐频点可分性：水温混杂 vs 纯冷水内疼痛", fontsize=11, fontweight="bold", pad=8)
    ax.legend(fontsize=8.3, loc="upper right", frameon=True, facecolor="white")
    ax.grid(True, linestyle=":", alpha=0.5)

    # Panel B: Welch PSD Spectral Difference (dB) Cold-Warm vs High-Low
    ax = axes[0, 1]
    ax.axvspan(0, 500, color="#FEE2E2", alpha=0.55)
    ax.axhline(0.0, color="#475569", linestyle="--", linewidth=1.0)
    ax.plot(f_hz, psd_df["cw_quiet_diff_db"], color="#DC2626", linewidth=1.8, label="冷 − 温 ΔPSD (低痛静音帧, dB)")
    ax.plot(f_hz, psd_df["cw_speech_diff_db"], color="#F97316", linewidth=1.4, alpha=0.85, label="冷 − 温 ΔPSD (低痛语音帧, dB)")
    ax.plot(f_hz, psd_df["hl_speech_diff_db"], color="#0D9488", linewidth=1.6, label="高痛 − 低痛 ΔPSD (纯冷水语音帧, dB)")
    ax.set_xlim(0, 4000)
    ax.set_xlabel("频率 (Hz)", fontsize=10)
    ax.set_ylabel("受试者内配对功率谱差 ΔPSD (dB)", fontsize=10)
    ax.set_title("B. 冷水低频底噪抬升的物理频谱证据（0–500 Hz）", fontsize=11, fontweight="bold", pad=8)
    ax.legend(fontsize=8.3, loc="upper right", frameon=True, facecolor="white")
    ax.grid(True, linestyle=":", alpha=0.5)

    # Panel C: Filter Intervention Trade-off (Full BA, Cold-20 BA, Low-Pain Condition AUC, Quiet 0-500 Hz Probe BA)
    ax = axes[1, 0]
    order_v = ["raw_16k", "hp80", "hp150", "hp300", "lp3500", "bp_300_3400", "stft_suppress"]
    v_labels = ["原始16k\n全带", "80Hz\n高通", "150Hz\n高通", "300Hz\n高通", "3.5kHz\n低通", "300-3400\n电话带通", "STFT\n盲谱减"]
    m1_sub = metrics_df[metrics_df["model"] == "M1_DSP37_LinearSVC"].set_index("variant").loc[order_v]
    qp_sub = metrics_df[metrics_df["model"] == "Quiet_0_500Hz_Probe"].set_index("variant").loc[order_v]
    x = np.arange(len(order_v))
    w = 0.27
    b1 = ax.bar(x - w, m1_sub["full_ba"] * 100, width=w, color="#2563EB", label="M1 DSP37 全集 BA (%)")
    b2 = ax.bar(x, m1_sub["cold20_ba"] * 100, width=w, color="#0D9488", label="M1 DSP37 纯冷水 BA (%)")
    b3 = ax.bar(x + w, qp_sub["full_ba"] * 100, width=w, color="#EF4444", alpha=0.82, label="静音 0–500Hz 捷径探针 BA (%)")
    ax.axhline(50.0, color="#64748B", linestyle="--", linewidth=1.0)
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(v_labels, fontsize=9)
    ax.set_ylim(44, 77)
    ax.set_ylabel("平衡准确率 BA (%)", fontsize=10)
    ax.set_title("C. 波形级 DSP 滤波干预：全集性能 vs 冷水性能 vs 低频捷径衰减", fontsize=11, fontweight="bold", pad=8)
    ax.legend(fontsize=8.2, loc="upper right", frameon=True, facecolor="white")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel D: Confounding Audit (Low-pain Cold-vs-Warm AUC & Volume FPR Skew across filters)
    ax = axes[1, 1]
    ax2 = ax.twinx()
    l1 = ax.plot(x, m1_sub["low_cond_auc"], marker="o", linewidth=2.2, color="#DC2626", label="M1 低痛冷暖 AUC (左轴, 越近0.5越干净)")
    l2 = ax.plot(x, qp_sub["low_cond_auc"], marker="s", linestyle="--", linewidth=1.8, color="#F97316", label="静音探针 低痛冷暖 AUC (左轴)")
    l3 = ax.plot(x, m1_sub["cold20_within_auc"], marker="^", linewidth=2.0, color="#0D9488", label="M1 纯冷水人内疼痛 AUC (左轴)")
    ax.axhline(0.50, color="#475569", linestyle=":", linewidth=1.1)
    l4 = ax2.bar(x, m1_sub["vol_fpr_skew_pp"], width=0.38, color="#6366F1", alpha=0.22, label="音量误报偏斜 Q4−Q1 (右轴, pp)")
    ax.set_xticks(x)
    ax.set_xticklabels(v_labels, fontsize=9)
    ax.set_ylim(0.42, 0.92)
    ax2.set_ylim(0, 50)
    ax.set_ylabel("AUROC", fontsize=10)
    ax2.set_ylabel("音量误报偏斜 Q4 − Q1 (百分点)", fontsize=10, color="#4F46E5")
    ax.set_title("D. 滤波干预对条件混杂 (低痛冷暖 AUC) 与音量偏斜的影响", fontsize=11, fontweight="bold", pad=8)
    lines = l1 + l2 + l3 + [l4]
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, fontsize=8, loc="upper right", frameon=True, facecolor="white")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_fig = FIG_DIR / "fig_bonus2_filter_intervention_psd.png"
    plt.savefig(out_fig, dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "fold_version": fold_version(ft),
        "n_utts": len(ev_16k),
        "peak_cw_quiet_freq_hz": float(psd_df.loc[peak_cw_idx, "freq_hz"]),
        "peak_cw_quiet_auc": float(psd_df.loc[peak_cw_idx, "cw_quiet_auc"]),
        "peak_cw_quiet_diff_db": float(psd_df.loc[peak_cw_idx, "cw_quiet_diff_db"]),
        "seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "exp2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Saved figure: {out_fig} (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
