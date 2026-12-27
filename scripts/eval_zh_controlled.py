# -*- coding: utf-8 -*-
"""Controlled Chinese Vowel (/a:/) + Fixed-Sentence Pain Evaluation & B-Side Handoff Pipeline.

Reads raw recordings from `../dataset-cn/` (read-only), performs deterministic 16 kHz mono PCM
conversion and verified 6+6=12 utterance segmentation, anonymizes unique speakers to `zh_s01..zh_sNN`
(enforcing strict zero speaker leakage in primary LOSO while preserving same-speaker AB/BA crossover
and retake recordings separately), extracts all 3 frozen DSP variants (`16k_full`, `16k_lp35`, `8k_lp35`),
and outputs:
  1) Local B-side SSL/Fusion handoff pack under `../derived/zh_controlled_v1/`:
       - `manifest_zh.csv` (INTERFACE_CONTRACT-compatible, `is_primary_cohort` flag)
       - `segments_16k/*.wav` (anonymized segment WAVs)
       - `16k_full/features.parquet`, `16k_lp35/features.parquet`, `8k_lp35/features.parquet`
  2) Public anonymized aggregate CSVs & 300-DPI figure under `docs/`:
       - `docs/zh_controlled_metrics.csv`
       - `docs/zh_controlled_speaker_shifts.csv`
       - `docs/zh_controlled_crossover.csv`
       - `docs/figures/fig_zh_controlled_eval.png`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import wavfile
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT))

from src.dsp_core.features import extract_utterance_features
from src.dsp_core.preprocessing import load_wav_pcm16_fullscale
from src.models.estimators import Fitted, binary_threshold, fit_nested
from src.models.folds import choose
from src.models.panels import PANELS
from src.models.run import file_digest
from src.utils.config import compute_config_hash, load_config

TASK_SLOTS = [
    ("vowel_a_1", "vowel_a"),
    ("vowel_a_2", "vowel_a"),
    ("vowel_a_3", "vowel_a"),
    ("sent_1", "sentence"),
    ("sent_2", "sentence"),
    ("sent_3", "sentence"),
]


def setup_cn_font() -> None:
    available = {f.name for f in fm.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "Arial Unicode MS"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"


def find_ffmpeg() -> str:
    win_default = Path(r"C:\Program Files\ffmpeg\bin\ffmpeg.EXE")
    if win_default.exists():
        return str(win_default)
    found = shutil.which("ffmpeg")
    if not found:
        raise FileNotFoundError("ffmpeg not found on PATH.")
    return found


def convert_16k(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [find_ffmpeg(), "-y", "-i", str(src), "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(dst)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def frame_rms_db(sig: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    hop = int(0.01 * sr)
    win = int(0.025 * sr)
    n_frames = max(1, (len(sig) - win) // hop + 1)
    if len(sig) < win:
        rms = np.array([20.0 * np.log10(np.sqrt(np.mean(sig ** 2)) + 1e-12)], dtype=float)
    else:
        idx = np.arange(win)[None, :] + (np.arange(n_frames) * hop)[:, None]
        frames = sig[idx]
        rms = 20.0 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-12)
    t = (np.arange(n_frames) * hop + win / 2) / sr
    return t, rms, hop, win


def smart_segment(
    sig: np.ndarray,
    sr: int,
    thr_ratio: float = 0.35,
    min_sil_s: float = 0.40,
    min_dur_s: float = 0.60,
    drop_below_p90_db: float = 15.0,
    min_start_s: float = 3.5,
) -> tuple[list[tuple[int, int]], float, float, float]:
    _, rms_db, hop, win = frame_rms_db(sig, sr)
    p10 = float(np.percentile(rms_db, 10))
    p90 = float(np.percentile(rms_db, 90))
    if p90 - p10 < 6.0:
        return [], p10, p90, p10
    thr = p10 + thr_ratio * (p90 - p10)
    active = rms_db > thr
    max_gap = int(min_sil_s / 0.01)
    segs: list[tuple[int, int]] = []
    i = 0
    while i < len(active):
        if not active[i]:
            i += 1
            continue
        s = i
        while i < len(active) and active[i]:
            i += 1
        e = i
        if segs and (s - segs[-1][1]) <= max_gap:
            segs[-1] = (segs[-1][0], e)
        else:
            segs.append((s, e))

    min_frames = int(min_dur_s / 0.01)
    pad = int(0.10 * sr)
    out = []
    for s, e in segs:
        if (s * hop) / sr < min_start_s:
            continue
        if (e - s) < min_frames:
            continue
        seg_rms = float(np.percentile(rms_db[s:e], 75))
        if seg_rms < p90 - drop_below_p90_db:
            continue
        out.append((max(0, s * hop - pad), min(len(sig), e * hop + win + pad)))
    return out, p10, p90, thr


def has_6plus6_split(cand: list[tuple[int, int]], sr: int, min_mid_gap_s: float = 2.4) -> tuple[bool, float]:
    if len(cand) != 12:
        return False, 0.0
    mid_gap = (cand[6][0] - cand[5][1]) / sr
    other_gaps = [(cand[i][0] - cand[i - 1][1]) / sr for i in range(1, 12) if i != 6]
    is_valid = (mid_gap >= min_mid_gap_s) and (mid_gap >= 0.85 * max(other_gaps))
    return is_valid, mid_gap


def parse_raw_filename(p: Path) -> dict:
    stem = p.stem
    retake_m = re.search(r"[（(](\d+)[)）]?$", stem)
    take = int(retake_m.group(1)) if retake_m else 1
    clean_stem = re.sub(r"[（(]\d+[)）]?$", "", stem).strip()
    parts = clean_stem.split()
    grp = parts[0].upper()
    person_key = parts[1].lower()
    # Flexibly parse gender ("男"/"女") and numeric pain score regardless of token order (e.g. "女 4" or "4 女")
    gender = "M"
    pain_score = 4.0
    stim_raw = parts[-1]
    for tok in parts[2:]:
        if tok in ("男", "女"):
            gender = "M" if tok == "男" else "F"
        elif re.match(r"^\d+(\.\d+)?$", tok):
            pain_score = float(tok)
    stim = "clip" if stim_raw.startswith("夹") else ("ice_water" if "冰" in stim_raw else stim_raw)
    return {
        "group_order": grp,
        "person_key": person_key,
        "take": take,
        "gender": gender,
        "pain_score": pain_score,
        "stimulus_type": stim,
        "raw_path": p,
    }


def load_tame_frozen_cohort(tame_derived: Path, tame_run_dir: Path, variant: str = "16k_full") -> pd.DataFrame:
    cohort = pd.read_csv(tame_run_dir / "cohort.csv")
    man = pd.read_csv(tame_derived / "manifest_tame.csv", usecols=["sample_id", "pain_binary_ge4"])
    feat = pd.read_parquet(tame_derived / variant / "features.parquet").drop(columns=["pid"], errors="ignore")
    df = cohort.loc[~cohort["development"].astype(bool), ["sample_id", "pid"]].merge(man, on="sample_id").merge(feat, on="sample_id")
    df["target"] = df["pain_binary_ge4"].astype(int)
    return df


def freeze_or_load_m1(
    tame_df: pd.DataFrame,
    panel_name: str,
    panel_cols: list[str],
    freeze_dir: Path,
    tag: str,
    seed: int = 42,
    session_cms: bool = False,
) -> tuple[Fitted, dict]:
    """Freeze English M1 strictly following src.models.external.freeze (inner 3-fold C & threshold selection)."""
    freeze_dir.mkdir(parents=True, exist_ok=True)
    model_path = freeze_dir / f"{tag}.joblib"
    meta_path = freeze_dir / f"{tag}.json"

    train_df = tame_df[["sample_id", "pid", "target"] + list(panel_cols)].copy()
    for col in panel_cols:
        train_df[col] = pd.to_numeric(train_df[col], errors="coerce")
    if session_cms:
        train_df[panel_cols] = train_df[panel_cols] - train_df.groupby("pid")[panel_cols].transform("mean")

    inner = choose(train_df, (0, 1), 3, seed, strict=True)
    if inner is None:
        inner = choose(train_df, (0, 1), 3, seed, strict=False)
    if inner is None:
        raise ValueError(f"freeze_or_load_m1({tag}): insufficient English training class support")
    roles = train_df["pid"].map({pid: i for i, pids in enumerate(inner) for pid in pids}).to_numpy()
    fitted = fit_nested(train_df, roles, f"m1_{panel_name}", panel_cols, (0, 1), seed)
    joblib.dump(fitted, model_path)
    meta = {
        "tag": tag,
        "panel": panel_name,
        "session_cms": session_cms,
        "seed": seed,
        "parameters": fitted.parameters,
        "model_sha256": file_digest(model_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    loaded = joblib.load(model_path)
    assert file_digest(model_path) == meta["model_sha256"]
    return loaded, meta


def nested_loso_predict(sub: pd.DataFrame, X_np: np.ndarray, yz: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Speaker-grouped nested LOSO with inner-LOSO C and threshold selection (zero test-speaker leakage)."""
    pids = sorted(sub["pid"].unique())
    c_grid = (0.05, 0.1, 0.5, 1.0, 5.0)
    sc_out = np.zeros(len(sub), dtype=float)
    pr_out = np.zeros(len(sub), dtype=int)
    for p_te in pids:
        te = (sub["pid"] == p_te).to_numpy()
        tr_idx = np.flatnonzero(~te)
        sub_tr = sub.iloc[tr_idx].copy()
        sub_tr["target"] = yz[tr_idx]
        tr_pids = sorted(sub_tr["pid"].unique())

        best_ba, best_c, best_th = -1.0, 0.5, 0.0
        for c_val in c_grid:
            inner_sc = np.zeros(len(tr_idx), dtype=float)
            for p_va in tr_pids:
                va_m = (sub_tr["pid"] == p_va).to_numpy()
                clf = make_pipeline(
                    SimpleImputer(strategy="median"),
                    StandardScaler(),
                    LogisticRegression(C=c_val, max_iter=5000, random_state=seed),
                )
                clf.fit(X_np[tr_idx[~va_m]], yz[tr_idx[~va_m]])
                inner_sc[va_m] = clf.decision_function(X_np[tr_idx[va_m]])
            th = binary_threshold(sub_tr, inner_sc, 0.0)
            inner_pr = (inner_sc >= th).astype(int)
            # Equal-speaker BA on inner OOF
            bas_in = []
            for p_va in tr_pids:
                m = (sub_tr["pid"] == p_va).to_numpy()
                y_m, p_m = yz[tr_idx[m]], inner_pr[m]
                tpr = float(p_m[y_m == 1].mean())
                tnr = float(1.0 - p_m[y_m == 0].mean())
                bas_in.append(0.5 * (tpr + tnr))
            mean_ba = float(np.mean(bas_in))
            if mean_ba > best_ba + 1e-12:
                best_ba, best_c, best_th = mean_ba, c_val, th

        clf_final = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=best_c, max_iter=5000, random_state=seed),
        )
        clf_final.fit(X_np[tr_idx], yz[tr_idx])
        sc_te = clf_final.decision_function(X_np[te])
        sc_out[te] = sc_te
        pr_out[te] = (sc_te >= best_th).astype(int)
    return sc_out, pr_out


def eval_predictions(df_sub: pd.DataFrame, scores: np.ndarray, preds: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict[str, float]:
    y = df_sub["pain_binary_ge4"].to_numpy(int)
    # Equal-speaker-weighted BA, FPR, FNR + speaker-cluster bootstrap 95% CIs
    fprs, fnrs, bas, w_aucs, ord_aucs, rms_aucs = [], [], [], [], [], []
    for pid, g in df_sub.groupby("pid", sort=True):
        idx = (df_sub["pid"] == pid).to_numpy()
        yp, pr, sc = y[idx], preds[idx], scores[idx]
        neg = yp == 0
        pos = yp == 1
        fpr_i = float(pr[neg].mean())
        fnr_i = float(1.0 - pr[pos].mean())
        tpr_i = 1.0 - fnr_i
        tnr_i = 1.0 - fpr_i
        fprs.append(fpr_i)
        fnrs.append(fnr_i)
        bas.append(0.5 * (tpr_i + tnr_i))
        w_aucs.append(float(roc_auc_score(yp, sc)))
        ord_aucs.append(float(roc_auc_score(yp, g["trial_order"])))
        rms_aucs.append(float(roc_auc_score(yp, g["rms_dbfs"])))

    bas_arr = np.asarray(bas, dtype=float)
    aucs_arr = np.asarray(w_aucs, dtype=float)
    rng = np.random.default_rng(seed)
    idx_b = rng.integers(0, len(bas_arr), size=(n_boot, len(bas_arr)))
    ba_ci_lo, ba_ci_hi = np.percentile(bas_arr[idx_b].mean(axis=1) * 100.0, [2.5, 97.5])
    auc_ci_lo, auc_ci_hi = np.percentile(aucs_arr[idx_b].mean(axis=1), [2.5, 97.5])

    return {
        "n_speakers": int(df_sub["pid"].nunique()),
        "n_utterances": int(len(df_sub)),
        "ba_pct": round(float(bas_arr.mean() * 100.0), 2),
        "ba_ci_low": round(float(ba_ci_lo), 2),
        "ba_ci_high": round(float(ba_ci_hi), 2),
        "fpr_pct": round(float(np.mean(fprs) * 100.0), 2),
        "fnr_pct": round(float(np.mean(fnrs) * 100.0), 2),
        "within_pid_auroc": round(float(aucs_arr.mean()), 4),
        "auc_ci_low": round(float(auc_ci_lo), 4),
        "auc_ci_high": round(float(auc_ci_hi), 4),
        "order_auroc": round(float(np.mean(ord_aucs)), 4),
        "rms_auroc": round(float(np.mean(rms_aucs)), 4),
    }


def render_zh_figure(
    metrics_df: pd.DataFrame,
    primary_df: pd.DataFrame,
    crossover_df: pd.DataFrame,
    frozen_m1_16k_comb37: Fitted,
    out_paths: list[Path],
) -> None:
    setup_cn_font()
    fig = plt.figure(figsize=(15.6, 5.2), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.02, 1.12], wspace=0.28)

    # --- Panel A: 5-Protocol BA Comparison ---
    ax0 = fig.add_subplot(gs[0, 0])
    protos = [
        ("zs_raw", "冻结M1\n16k直测"),
        ("zs_raw_8k_lp35", "冻结M1\n8k低通直测"),
        ("zs_cms", "冻结M1\n+会话CMS*"),
        ("loso_raw", "中文嵌套LOSO\n(单句)"),
        ("loso_cms", "中文嵌套LOSO\n+会话CMS*"),
    ]
    x = np.arange(len(protos))
    width = 0.20
    series_cfg = [
        ("vowel_a", "core_13", "元音 /a:/ · core_13", "#5B8E7D"),
        ("vowel_a", "comb_37", "元音 /a:/ · comb_37", "#1F7A8C"),
        ("sentence", "core_13", "朗读句 · core_13", "#E09F3E"),
        ("sentence", "comb_37", "朗读句 · comb_37", "#B33A2E"),
    ]
    for k, (task, panel, label, color) in enumerate(series_cfg):
        vals = []
        for pkey, _ in protos:
            m = metrics_df[
                (metrics_df["protocol"] == pkey)
                & (metrics_df["task_type"] == task)
                & (metrics_df["panel"] == panel)
            ]
            vals.append(float(m["ba_pct"].iloc[0]))
        offset = (k - 1.5) * width
        bars = ax0.bar(x + offset, vals, width=width * 0.88, label=label, color=color, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax0.text(b.get_x() + b.get_width() / 2, v + 0.65, f"{v:.0f}" if abs(v - round(v)) < 0.06 else f"{v:.1f}",
                     ha="center", va="bottom", fontsize=5.9, fontweight="bold", color="#222222")

    ax0.axhline(50.0, color="#666666", ls="--", lw=1.0, label="随机基线 (50.0%)")
    ax0.axhline(61.86, color="#2B4C7E", ls=":", lw=1.1, label="TAME 纯冷水探索参考 (61.9%)")
    ax0.set_xticks(x)
    ax0.set_xticklabels([lbl for _, lbl in protos], fontsize=7.9)
    ax0.set_ylim(15, 82)
    ax0.set_ylabel("按人等权平衡准确率 BA (%)", fontsize=9.5)
    ax0.set_title("(a) 冻结英文 M1 (16k/8k) 直测 vs 中文嵌套留一 (*非单句)", fontsize=10.0, fontweight="bold", pad=8)
    ax0.legend(loc="upper left", fontsize=6.9, ncol=2, frameon=True, facecolor="white", framealpha=0.92)
    ax0.grid(axis="y", alpha=0.25, linestyle="--")

    # --- Panel B: Per-Speaker Physical Shifts (Anonymized S01..S07) ---
    ax1 = fig.add_subplot(gs[0, 1])
    pids = sorted(primary_df["pid"].unique())
    short_labels = []
    hnr_shifts = []
    rate_shifts = []
    for p in pids:
        g = primary_df[primary_df["pid"] == p]
        grp = g["group_order"].iloc[0]
        short_labels.append(f"{p.replace('zh_', '').upper()}({grp})")
        gv = g[g["task_type"] == "vowel_a"]
        gs_t = g[g["task_type"] == "sentence"]
        hnr_shifts.append(float(gv[gv["pain_binary_ge4"] == 1]["hnr_db"].mean() - gv[gv["pain_binary_ge4"] == 0]["hnr_db"].mean()))
        rate_shifts.append(float(gs_t[gs_t["pain_binary_ge4"] == 1]["speaking_rate_proxy"].mean() - gs_t[gs_t["pain_binary_ge4"] == 0]["speaking_rate_proxy"].mean()))

    y_pos = np.arange(len(pids))
    ax1.barh(y_pos - 0.18, hnr_shifts, height=0.34, color="#1F7A8C", alpha=0.88, label="元音 /a:/ ΔHNR (dB)")
    ax1.barh(y_pos + 0.18, [r * 3.0 for r in rate_shifts], height=0.34, color="#D97B1F", alpha=0.88, label="朗读句 Δ语速 (×3)")
    ax1.axvline(0.0, color="#333333", lw=0.9)
    ax1.set_xlim(-5.4, 4.9)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(short_labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("受试者内偏移 (Pain − Normal)", fontsize=9.5)
    ax1.set_title(f"(b) {len(pids)} 名独立受试者声门 HNR 与朗读语速偏移", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.95)
    ax1.grid(axis="x", alpha=0.25, linestyle="--")
    if len(crossover_df) > 0:
        cpid = str(crossover_df["pid"].iloc[0]).replace("zh_", "").upper()
        def _cval(task_k: str, feat_k: str) -> tuple[float, float]:
            sub_c = crossover_df[(crossover_df["task_type"] == task_k) & (crossover_df["feature"] == feat_k)]
            return float(sub_c["delta_group_A_normal_to_pain"].iloc[0]), float(sub_c["delta_group_B_pain_to_normal"].iloc[0])
        f0_a, f0_b = _cval("vowel_a", "f0_st_median")
        hnr_a, hnr_b = _cval("vowel_a", "hnr_db")
        rt_a, rt_b = _cval("sentence", "speaking_rate_proxy")
        rms_a, rms_b = _cval("vowel_a", "rms_dbfs")
        ax1.text(
            0.97, 0.04,
            f"{cpid} 正反交叉:\n"
            f"/a:/ ΔF0: {f0_a:+.2f}/{f0_b:+.2f}\n"
            f"/a:/ ΔHNR: {hnr_a:+.2f}/{hnr_b:+.2f}\n"
            f"句 Δ语速: {rt_a:+.2f}/{rt_b:+.2f}\n"
            f"/a:/ ΔRMS: {rms_a:+.2f}/{rms_b:+.2f}(反)",
            transform=ax1.transAxes,
            fontsize=6.6,
            ha="right",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF8E7", edgecolor="#D9A441", alpha=0.95),
        )

    # --- Panel C: Why Frozen Raw M1 Fails (True Frozen Joblib Model & Learned Threshold) ---
    ax2 = fig.add_subplot(gs[0, 2])
    _, sc_raw = frozen_m1_16k_comb37.predict(primary_df)
    thr_m1 = float(frozen_m1_16k_comb37.threshold if frozen_m1_16k_comb37.threshold is not None else 0.0)
    df_plot = primary_df.copy()
    df_plot["sc_raw"] = sc_raw

    for i, p in enumerate(pids):
        gp = df_plot[df_plot["pid"] == p]
        for task, marker in [("vowel_a", "o"), ("sentence", "^")]:
            gt = gp[gp["task_type"] == task]
            for cond_val, col in [(0, "#2E7D5B"), (1, "#B33A2E")]:
                gc = gt[gt["pain_binary_ge4"] == cond_val]
                jitter_x = np.linspace(-0.14, 0.14, len(gc)) + (i + (-0.16 if task == "vowel_a" else 0.16))
                ax2.scatter(jitter_x, gc["sc_raw"], c=col, marker=marker, s=26, alpha=0.82, edgecolors="white", linewidths=0.35)

    # Legend proxies
    ax2.scatter([], [], c="#2E7D5B", marker="o", s=30, label="常态 · 元音 /a:/")
    ax2.scatter([], [], c="#B33A2E", marker="o", s=30, label="疼痛 · 元音 /a:/")
    ax2.scatter([], [], c="#2E7D5B", marker="^", s=32, label="常态 · 朗读句")
    ax2.scatter([], [], c="#B33A2E", marker="^", s=32, label="疼痛 · 朗读句")
    ax2.axhline(thr_m1, color="#333333", ls="--", lw=1.0, label=f"冻结 M1 阈值 ({thr_m1:+.2f})")
    ax2.set_xticks(np.arange(len(pids)))
    ax2.set_xticklabels([p.replace("zh_", "").upper() for p in pids], fontsize=8.5)
    ax2.set_ylabel("冻结英文 M1 (comb_37) 决策分数", fontsize=9.5)
    ax2.set_title("(c) 未校准跨语种直测的手机信道与任务偏置", fontsize=10.5, fontweight="bold", pad=8)
    ax2.legend(loc="lower left", fontsize=7.4, ncol=2, frameon=True, facecolor="white", framealpha=0.92)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    fig.tight_layout()
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "dataset-cn")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "derived" / "zh_controlled_v1")
    parser.add_argument("--tame-derived", type=Path, default=PROJECT_ROOT / "derived" / "tame_v1")
    parser.add_argument("--tame-run-dir", type=Path, default=PROJECT_ROOT / "derived" / "runs" / "real_tame_v1" / "cpu" / "ge4")
    parser.add_argument("--docs-dir", type=Path, default=REPO_ROOT / "docs")
    parser.add_argument("--reuse-features", action="store_true", help="Reuse existing manifest_zh.csv and extracted variant parquet files")
    parser.add_argument("--plot-only", action="store_true", help="Re-render figure from existing manifest_zh.csv, features.parquet, and frozen_m1 joblib")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    freeze_dir = out_dir / "frozen_m1"
    if args.plot_only and (out_dir / "manifest_zh.csv").exists():
        mdf = pd.read_csv(out_dir / "manifest_zh.csv")
        vdf = pd.read_parquet(out_dir / "16k_full" / "features.parquet")
        full_16k = mdf.merge(vdf.drop(columns=["pid", "dataset"], errors="ignore"), on="sample_id")
        prim = full_16k[full_16k["is_primary_cohort"]].reset_index(drop=True)
        tame_16k = load_tame_frozen_cohort(args.tame_derived, args.tame_run_dir, "16k_full")
        m1_comb37, _ = freeze_or_load_m1(tame_16k, "comb_37", list(PANELS["comb_37"]), freeze_dir, "m1_16k_full_comb_37")
        metrics_df = pd.read_csv(args.docs_dir / "zh_controlled_metrics.csv")
        crossover_df = pd.read_csv(args.docs_dir / "zh_controlled_crossover.csv")
        fig_paths = [
            args.docs_dir / "figures" / "fig_zh_controlled_eval.png",
            PROJECT_ROOT / "reports" / "figures" / "fig_zh_controlled_eval.png",
        ]
        render_zh_figure(metrics_df, prim, crossover_df, m1_comb37, fig_paths)
        print("Re-rendered fig_zh_controlled_eval.png cleanly.")
        return

    feat_by_variant: dict[str, pd.DataFrame] = {}
    if args.reuse_features and (out_dir / "manifest_zh.csv").exists():
        mdf = pd.read_csv(out_dir / "manifest_zh.csv")
        for variant in ("16k_full", "16k_lp35", "8k_lp35"):
            feat_by_variant[variant] = pd.read_parquet(out_dir / variant / "features.parquet")
        print(f"Reused manifest_zh.csv ({len(mdf)} total, {mdf['is_primary_cohort'].sum()} primary across {mdf['pid'].nunique()} unique speakers).")
    else:
        wav_dir = out_dir / "wav16k_full"
        seg_dir = out_dir / "segments_16k"
        seg_dir.mkdir(parents=True, exist_ok=True)

        raw_files = sorted([
            p for p in args.dataset_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".m4a", ".mp3", ".wav")
        ])
        parsed = [parse_raw_filename(f) for f in raw_files]

        # Step 1: Decode and segment each recording, keeping only valid 6+6=12 recordings
        valid_recs = []
        for idx_f, item in enumerate(parsed):
            tmp_wav = wav_dir / f"raw_{idx_f:02d}.wav"
            convert_16k(item["raw_path"], tmp_wav)
            sig, sr = load_wav_pcm16_fullscale(tmp_wav)
            segs, p10, p90, thr = smart_segment(sig, sr, min_start_s=3.5)
            ok, mid_gap = has_6plus6_split(segs, sr)
            if not ok and (p90 - p10) >= 6.0:
                found = False
                for min_st in (3.5, 1.5, 1.0, 0.5):
                    for tr in (0.35, 0.45, 0.50, 0.30, 0.55, 0.25, 0.60, 0.20):
                        for ms in (0.65, 0.55, 0.40, 0.75, 0.30, 0.25):
                            for md in (0.75, 0.60, 0.50):
                                cand, _, _, cthr = smart_segment(sig, sr, thr_ratio=tr, min_sil_s=ms, min_dur_s=md, min_start_s=min_st)
                                ok_c, mg_c = has_6plus6_split(cand, sr)
                                if ok_c:
                                    segs, thr, ok, mid_gap = cand, cthr, True, mg_c
                                    found = True
                                    break
                            if found:
                                break
                        if found:
                            break
                    if found:
                        break
            if not ok:
                print(f"[EXCLUDE] {item['raw_path'].name}: SNR={p90-p10:.1f} dB, valid_6plus6=False (segs={len(segs)})")
                continue
            item = dict(item)
            item["sig"] = sig
            item["sr"] = sr
            item["segs"] = segs
            item["snr_db"] = round(p90 - p10, 2)
            item["mid_gap_s"] = round(mid_gap, 2)
            valid_recs.append(item)

        # Step 2: Select 1 primary recording per unique person_key (latest take), and assign anonymized IDs zh_s01..zh_sNN
        by_person: dict[str, list[dict]] = {}
        for rec in valid_recs:
            by_person.setdefault(rec["person_key"], []).append(rec)

        primary_by_person: dict[str, dict] = {}
        for pkey, recs in by_person.items():
            recs_sorted = sorted(recs, key=lambda x: x["take"])
            primary_by_person[pkey] = recs_sorted[-1]

        ordered_pkeys = sorted(primary_by_person.keys(), key=lambda k: (primary_by_person[k]["group_order"], k))
        anon_map = {k: f"zh_s{i+1:02d}" for i, k in enumerate(ordered_pkeys)}

        pd.DataFrame([
            {"pid": anon_map[k], "local_key": k, "primary_group": primary_by_person[k]["group_order"], "n_valid_recordings": len(by_person[k])}
            for k in ordered_pkeys
        ]).to_csv(out_dir / "local_speaker_key_DO_NOT_COMMIT.csv", index=False)

        # Step 3: Write anonymized 16 kHz segment WAVs and INTERFACE_CONTRACT manifest_zh.csv
        manifest_rows = []
        for pkey in ordered_pkeys:
            anon_pid = anon_map[pkey]
            prim_rec = primary_by_person[pkey]
            for rec in sorted(by_person[pkey], key=lambda x: x["take"]):
                is_prim = (rec is prim_rec)
                grp = rec["group_order"]
                if is_prim:
                    role = "primary"
                    rec_tag = f"{anon_pid}_{grp.lower()}"
                elif grp != prim_rec["group_order"]:
                    role = "crossover_opposite_order"
                    rec_tag = f"{anon_pid}_crossover_{grp.lower()}"
                else:
                    role = f"retake_v{rec['take']}"
                    rec_tag = f"{anon_pid}_{role}_{grp.lower()}"

                sig, sr = rec["sig"], rec["sr"]
                cond_seq = (["normal"] * 6 + ["pain"] * 6) if grp == "A" else (["pain"] * 6 + ["normal"] * 6)
                for idx_s, ((a, b), cond) in enumerate(zip(rec["segs"], cond_seq)):
                    slot_name, task_type = TASK_SLOTS[idx_s % 6]
                    sample_id = f"{rec_tag}_{cond}_{slot_name}"
                    pcm16 = np.clip(sig[a:b] * 32767.0, -32768, 32767).astype(np.int16)
                    out_wav = seg_dir / f"{sample_id}.wav"
                    wavfile.write(out_wav, sr, pcm16)
                    pcm_sha1 = hashlib.sha1(pcm16.tobytes()).hexdigest()
                    target = 1 if cond == "pain" else 0
                    pscore = float(rec["pain_score"]) if target == 1 else 0.0
                    manifest_rows.append({
                        "sample_id": sample_id,
                        "dataset": "self_zh",
                        "pid": anon_pid,
                        "recording_id": rec_tag,
                        "wav_path": f"segments_16k/{sample_id}.wav",
                        "sr": sr,
                        "duration_sec": round((b - a) / sr, 3),
                        "language": "zh",
                        "group_order": grp,
                        "condition_raw": f"{grp}_{cond}",
                        "condition": cond,
                        "session_id": rec_tag,
                        "trial_order": idx_s + 1,
                        "utt_num": (idx_s % 6) + 1,
                        "prompt_id": f"zh_{slot_name}",
                        "task_type": task_type,
                        "rep": rec["take"],
                        "pcm_hash": pcm_sha1,
                        "pain_score_raw": pscore,
                        "pain_score": pscore,
                        "pain_binary_ge4": target,
                        "pain_class_3": (0 if pscore < 4 else (1 if pscore < 7 else 2)),
                        "gender_reported": rec["gender"],
                        "stimulus_type": rec["stimulus_type"],
                        "snr_db": rec["snr_db"],
                        "mid_transition_gap_s": rec["mid_gap_s"],
                        "quality_ok": True,
                        "is_primary_cohort": is_prim,
                        "cohort_role": role,
                        "exclusion_reason": "" if is_prim else role,
                    })

        mdf = pd.DataFrame(manifest_rows)
        mdf.to_csv(out_dir / "manifest_zh.csv", index=False)
        print(f"Saved manifest_zh.csv: {len(mdf)} total segments ({mdf['is_primary_cohort'].sum()} primary across {mdf['pid'].nunique()} unique speakers).")

        # Step 4: Extract all 3 frozen DSP variants (`16k_full`, `16k_lp35`, `8k_lp35`) for B-side fusion compatibility
        cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
        cfg_hash = compute_config_hash(cfg)
        for variant in ("16k_full", "16k_lp35", "8k_lp35"):
            rows_v = []
            for _, r in mdf.iterrows():
                sig, sr = load_wav_pcm16_fullscale(out_dir / r["wav_path"])
                feats = extract_utterance_features(sig, sr=sr, config=cfg, variant_id=variant, return_spectrogram=False)
                rows_v.append({
                    "sample_id": r["sample_id"],
                    "pid": r["pid"],
                    "dataset": "self_zh",
                    "variant_id": variant,
                    "config_hash": cfg_hash,
                } | feats)
            vdf = pd.DataFrame(rows_v)
            vdir = out_dir / variant
            vdir.mkdir(parents=True, exist_ok=True)
            vdf.to_parquet(vdir / "features.parquet", index=False)
            feat_by_variant[variant] = vdf
        print("Saved 16k_full, 16k_lp35, 8k_lp35 features.parquet for B-side SSL/Fusion handoff.")

    # Step 5: Run Primary Zero-Leakage Cohort Evaluations using True Frozen English M1 joblib + Nested LOSO
    full_16k = mdf.merge(feat_by_variant["16k_full"].drop(columns=["pid", "dataset"], errors="ignore"), on="sample_id")
    full_8k = mdf.merge(feat_by_variant["8k_lp35"].drop(columns=["pid", "dataset"], errors="ignore"), on="sample_id")
    prim = full_16k[full_16k["is_primary_cohort"]].reset_index(drop=True)
    prim_8k = full_8k[full_8k["is_primary_cohort"]].reset_index(drop=True)
    tame_16k = load_tame_frozen_cohort(args.tame_derived, args.tame_run_dir, "16k_full")
    tame_8k = load_tame_frozen_cohort(args.tame_derived, args.tame_run_dir, "8k_lp35")

    cols11 = list(PANELS["core_11"])
    cols13 = list(PANELS["core_13"])
    cols37 = list(PANELS["comb_37"])
    deb24 = cols11 + [f"mfcc_{k}_std" for k in range(1, 14)]
    panels = [("core_11", cols11), ("core_13", cols13), ("debiased_24", deb24), ("comb_37", cols37)]

    metric_rows = []
    frozen_meta_log = []
    frozen_m1_16k_comb37: Fitted | None = None

    for pname, pcols in panels:
        m1_raw, meta_16k = freeze_or_load_m1(tame_16k, pname, pcols, freeze_dir, f"m1_16k_full_{pname}", seed=42, session_cms=False)
        m1_8k, meta_8k = freeze_or_load_m1(tame_8k, pname, pcols, freeze_dir, f"m1_8k_lp35_{pname}", seed=42, session_cms=False)
        m1_cms, meta_cms = freeze_or_load_m1(tame_16k, pname, pcols, freeze_dir, f"m1_16k_full_{pname}_cms", seed=42, session_cms=True)
        frozen_meta_log.extend([meta_16k, meta_8k, meta_cms])
        if pname == "comb_37":
            frozen_m1_16k_comb37 = m1_raw

        for task in ("vowel_a", "sentence"):
            sub = prim[prim["task_type"] == task].reset_index(drop=True)
            sub_8k = prim_8k[prim_8k["task_type"] == task].reset_index(drop=True)
            sub_cms = sub.copy()
            for col in pcols:
                sub_cms[col] = pd.to_numeric(sub_cms[col], errors="coerce")
            sub_cms[pcols] = sub_cms[pcols] - sub_cms.groupby("pid")[pcols].transform("mean")
            yz = sub["pain_binary_ge4"].to_numpy(int)

            # 1) True Frozen English M1 (16k_full joblib, learned inner-fold C & threshold)
            pr_zsr, sc_zsr = m1_raw.predict(sub)
            metric_rows.append({"protocol": "zs_raw", "task_type": task, "panel": pname} | eval_predictions(sub, sc_zsr, pr_zsr))

            # 2) True Frozen English M1 (8k_lp35 joblib -> Chinese 8k_lp35 mobile closed-loop)
            pr_8k, sc_8k = m1_8k.predict(sub_8k)
            metric_rows.append({"protocol": "zs_raw_8k_lp35", "task_type": task, "panel": pname} | eval_predictions(sub_8k, sc_8k, pr_8k))

            # 3) Exploratory: Frozen English M1 + Session-Mean Centering (NON single-utterance, uses balanced session mean)
            pr_zsc, sc_zsc = m1_cms.predict(sub_cms)
            metric_rows.append({"protocol": "zs_cms", "task_type": task, "panel": pname} | eval_predictions(sub, sc_zsc, pr_zsc))

            # 4) Chinese Internal Nested LOSO Raw (single-utterance, inner-LOSO C & threshold)
            X_np = sub[pcols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            sc_lr, pr_lr = nested_loso_predict(sub, X_np, yz, seed=42)
            metric_rows.append({"protocol": "loso_raw", "task_type": task, "panel": pname} | eval_predictions(sub, sc_lr, pr_lr))

            # 5) Exploratory: Chinese Internal Nested LOSO + Session-Mean Centering (NON single-utterance)
            Xc_np = sub_cms[pcols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            sc_lc, pr_lc = nested_loso_predict(sub, Xc_np, yz, seed=42)
            metric_rows.append({"protocol": "loso_cms", "task_type": task, "panel": pname} | eval_predictions(sub, sc_lc, pr_lc))

    (freeze_dir / "frozen_m1_summary.json").write_text(json.dumps(frozen_meta_log, indent=2), encoding="utf-8")
    metrics_df = pd.DataFrame(metric_rows)

    # Step 6: Anonymized Per-Speaker Physical Shifts & AB/BA Crossover Audit
    shift_rows = []
    phys_cols = ["rms_dbfs", "f0_st_median", "f0_mean", "hnr_db", "jitter_local", "shimmer_local", "alpha_ratio_db", "speaking_rate_proxy", "duration_sec"]
    for p in sorted(prim["pid"].unique()):
        gp = prim[prim["pid"] == p]
        for task in ("vowel_a", "sentence"):
            gt = gp[gp["task_type"] == task]
            row = {
                "pid": p,
                "group_order": gt["group_order"].iloc[0],
                "gender": gt["gender_reported"].iloc[0],
                "stimulus_type": gt["stimulus_type"].iloc[0],
                "pain_nrs": float(gt["pain_score"].max()),
                "task_type": task,
            }
            for col in phys_cols:
                mp = float(gt[gt["pain_binary_ge4"] == 1][col].mean())
                mn = float(gt[gt["pain_binary_ge4"] == 0][col].mean())
                row[f"delta_{col}"] = round(mp - mn, 4)
            shift_rows.append(row)
    shifts_df = pd.DataFrame(shift_rows)

    crossover_rows = []
    cross_pids = full_16k.loc[full_16k["cohort_role"] == "crossover_opposite_order", "pid"].unique()
    for cp in cross_pids:
        ga = full_16k[(full_16k["pid"] == cp) & (full_16k["group_order"] == "A")]
        gb = full_16k[(full_16k["pid"] == cp) & (full_16k["group_order"] == "B")]
        for task in ("vowel_a", "sentence"):
            gta, gtb = ga[ga["task_type"] == task], gb[gb["task_type"] == task]
            for col in ("rms_dbfs", "f0_st_median", "hnr_db", "jitter_local", "alpha_ratio_db", "speaking_rate_proxy"):
                da = float(gta[gta["pain_binary_ge4"] == 1][col].mean() - gta[gta["pain_binary_ge4"] == 0][col].mean())
                db = float(gtb[gtb["pain_binary_ge4"] == 1][col].mean() - gtb[gtb["pain_binary_ge4"] == 0][col].mean())
                crossover_rows.append({
                    "pid": cp,
                    "task_type": task,
                    "feature": col,
                    "delta_group_A_normal_to_pain": round(da, 4),
                    "delta_group_B_pain_to_normal": round(db, 4),
                    "mean_delta": round(0.5 * (da + db), 4),
                    "direction_consistent": bool(da * db > 0),
                })
    crossover_df = pd.DataFrame(crossover_rows)

    docs_dir: Path = args.docs_dir
    docs_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(docs_dir / "zh_controlled_metrics.csv", index=False)
    shifts_df.to_csv(docs_dir / "zh_controlled_speaker_shifts.csv", index=False)
    crossover_df.to_csv(docs_dir / "zh_controlled_crossover.csv", index=False)

    fig_paths = [
        docs_dir / "figures" / "fig_zh_controlled_eval.png",
        PROJECT_ROOT / "reports" / "figures" / "fig_zh_controlled_eval.png",
    ]
    render_zh_figure(metrics_df, prim, crossover_df, frozen_m1_16k_comb37, fig_paths)
    print("\n=== Primary Metrics Summary ===")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved anonymized CSVs to {docs_dir} and figure to {fig_paths[0]}")


if __name__ == "__main__":
    main()
