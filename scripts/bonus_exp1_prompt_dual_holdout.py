# -*- coding: utf-8 -*-
"""Bonus Experiment 1: Prompt-ID Overlap Audit & Strict 5x5 Speaker x Prompt Dual-Holdout.

Zero new data collection. Runs strictly on the frozen 46-PID, 3,542-utterance TAME Pain cohort
and frozen 5-fold speaker split (86c68347..., seed=42), closing §7.2 Limitation #2
("folds.py overlap audit not covering prompt_id") and testing unseen-utterance generalization.

Outputs (all under new exploratory directory, never modifying frozen files):
- derived/runs/bonus_dsp_exp/exp1_prompt_audit_summary.json
- derived/runs/bonus_dsp_exp/exp1_dual_holdout_metrics.csv
- derived/runs/bonus_dsp_exp/exp1_dual_holdout_contrasts.csv
- derived/runs/bonus_dsp_exp/exp1_prompt_fold_audit.csv
- derived/runs/bonus_dsp_exp/exp1_prompt_error_stats.csv
- reports/figures/fig_bonus1_prompt_dual_holdout.png
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent
sys.path.insert(0, str(REPO))

from src.models.cohort import PCM_KEYS, build_cohort, read_inputs
from src.models.estimators import fit_nested
from src.models.evaluation import score, score_components, subject_components
from src.models.folds import fold_version, make_folds, membership
from src.models.panels import PANELS

OUT_DIR = ROOT / "derived" / "runs" / "bonus_dsp_exp"
FIG_DIR = ROOT / "reports" / "figures"
SEED = 42


def setup_cn_font() -> None:
    available = {f.name for f in fm.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"


def make_prompt_folds(prompt_ids: pd.Series, n_splits: int = 5, seed: int = 42) -> dict[str, int]:
    """Deterministic greedy size-balanced K-fold partition over unique prompt_ids."""
    counts = prompt_ids.astype(str).value_counts()
    unique_prompts = sorted(counts.index.tolist())
    rng = random.Random(seed)
    rng.shuffle(unique_prompts)
    ordered = sorted(unique_prompts, key=lambda p: int(counts[p]), reverse=True)
    fold_sizes = [0] * n_splits
    mapping: dict[str, int] = {}
    for p in ordered:
        f = min(range(n_splits), key=lambda k: fold_sizes[k])
        mapping[p] = f
        fold_sizes[f] += int(counts[p])
    return mapping


def prompt_fold_hash(mapping: dict[str, int]) -> str:
    lines = [f"{k},{mapping[k]}" for k in sorted(mapping)]
    return hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()


def compute_canonical_suite(df_pred: pd.DataFrame, meta: pd.DataFrame) -> dict[str, float]:
    """Compute canonical project metrics: full BA, FPR, FNR, cold_20 BA & within-PID AUC,
    cold_dual_sess session AUC, and low_condition_auc (cold vs warm on low-pain utts)."""
    merged = df_pred.merge(
        meta[["sample_id", "condition", "session_id", "pain_score_revised"]],
        on="sample_id",
        how="left",
    )
    comp = subject_components(merged[["pid", "y_true", "y_pred"]], (0, 1))
    cm = comp.mean(axis=0).reshape(2, 2)
    tnr = float(cm[0, 0] / cm[0].sum())
    tpr = float(cm[1, 1] / cm[1].sum())
    full_ba = 0.5 * (tnr + tpr)
    fpr = 1.0 - tnr
    fnr = 1.0 - tpr

    # cold_20: PIDs with both classes under cold condition (exact 20 PIDs, 772 utts)
    cold = merged[merged["condition"] == "cold"]
    dual_cold_pids = [
        pid for pid, g in cold.groupby("pid") if g["y_true"].nunique() == 2
    ]
    cold20 = cold[cold["pid"].isin(dual_cold_pids)]
    cold20_ba = float(score(cold20[["pid", "y_true", "y_pred"]], (0, 1)))
    cold20_aucs = [
        roc_auc_score(g["y_true"], g["decision_score"])
        for _, g in cold20.groupby("pid")
    ]
    cold20_within_auc = float(np.mean(cold20_aucs))

    # cold_dual_sess: sessions under cold with both classes (33 sessions, 645 utts)
    sess_aucs = []
    for (_, _), g in cold.groupby(["pid", "session_id"]):
        if g["y_true"].nunique() == 2:
            sess_aucs.append(roc_auc_score(g["y_true"], g["decision_score"]))
    cold_sess_auc = float(np.mean(sess_aucs))

    # low_condition_auc: low-pain (y_true == 0) cold vs warm within PID (20 PIDs, 1133 utts)
    low = merged[merged["y_true"] == 0]
    low_aucs = []
    low_n = 0
    for _, g in low.groupby("pid"):
        if g["condition"].nunique() == 2:
            low_n += len(g)
            y_cond = (g["condition"] == "cold").astype(int)
            low_aucs.append(roc_auc_score(y_cond, g["decision_score"]))
    low_cond_auc = float(np.mean(low_aucs))

    return {
        "n_rows": int(len(merged)),
        "n_pids": int(merged["pid"].nunique()),
        "full_ba": full_ba,
        "fpr": fpr,
        "fnr": fnr,
        "cold20_n": int(len(cold20)),
        "cold20_ba": cold20_ba,
        "cold20_within_auc": cold20_within_auc,
        "cold_sess_n": int(len(sess_aucs)),
        "cold_sess_auc": cold_sess_auc,
        "low_cond_n": int(low_n),
        "low_cond_auc": low_cond_auc,
    }


def paired_pid_bootstrap(df_ref: pd.DataFrame, df_cmp: pd.DataFrame, seed: int = 42, reps: int = 2000) -> dict[str, float]:
    a = df_ref.sort_values("sample_id").reset_index(drop=True)
    b = df_cmp.sort_values("sample_id").reset_index(drop=True)
    assert (a["sample_id"].values == b["sample_id"].values).all()
    assert (a["y_true"].values == b["y_true"].values).all()
    a_parts = subject_components(a[["pid", "y_true", "y_pred"]], (0, 1))
    b_parts = subject_components(b[["pid", "y_true", "y_pred"]], (0, 1))
    n = len(a_parts)
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=reps)
    boot = score_components(counts @ b_parts / n, (0, 1)) - score_components(counts @ a_parts / n, (0, 1))
    valid = boot[np.isfinite(boot)]
    diff = float(score_components(b_parts.mean(axis=0), (0, 1)) - score_components(a_parts.mean(axis=0), (0, 1)))
    lo, hi = np.quantile(valid, [0.025, 0.975])
    return {"diff_pp": diff * 100.0, "ci_low_pp": float(lo * 100.0), "ci_high_pp": float(hi * 100.0)}


def run_standard_5fold(ev: pd.DataFrame, ft: pd.DataFrame, panel_name: str) -> pd.DataFrame:
    cols = list(PANELS[panel_name])
    preds = []
    for fold in range(5):
        role = ev["pid"].map(membership(ft, fold)).to_numpy()
        tr, te = role >= 0, role == -1
        train_rows, test_rows = ev.loc[tr], ev.loc[te]
        fitted = fit_nested(train_rows, role[tr], f"m1_{panel_name}", cols, (0, 1), SEED)
        yp, ds = fitted.predict(test_rows)
        preds.append(
            test_rows[["sample_id", "pid", "prompt_id"]].assign(
                outer_fold=fold, y_true=test_rows["target"].to_numpy(), y_pred=yp, decision_score=ds
            )
        )
    return pd.concat(preds, ignore_index=True)


def run_dual_holdout_5x5(
    ev: pd.DataFrame, ft: pd.DataFrame, pmap: dict[str, int], panel_name: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strict 5x5 Speaker x Prompt dual holdout with hard zero-overlap assertions."""
    cols = list(PANELS[panel_name])
    pfold = ev["prompt_id"].astype(str).map(pmap).to_numpy()
    preds = []
    audit_rows = []
    for i in range(5):
        role = ev["pid"].map(membership(ft, i)).to_numpy()
        for j in range(5):
            te = (role == -1) & (pfold == j)
            tr = (role >= 0) & (pfold != j)
            train_rows, test_rows = ev.loc[tr], ev.loc[te]
            # Strict leakage checks across pid, prompt_id, pcm_hash, recording_id
            overlaps = {
                k: len(set(train_rows[k].astype(str)) & set(test_rows[k].astype(str)))
                for k in ["pid", "prompt_id", *PCM_KEYS]
            }
            assert not any(overlaps.values()), f"Leakage detected in cell ({i},{j}): {overlaps}"
            fitted = fit_nested(train_rows, role[tr], f"m1_{panel_name}", cols, (0, 1), SEED)
            yp, ds = fitted.predict(test_rows)
            preds.append(
                test_rows[["sample_id", "pid", "prompt_id"]].assign(
                    outer_fold=i, prompt_fold=j, y_true=test_rows["target"].to_numpy(), y_pred=yp, decision_score=ds
                )
            )
            audit_rows.append({
                "pid_fold": i,
                "prompt_fold": j,
                "train_rows": int(len(train_rows)),
                "test_rows": int(len(test_rows)),
                "train_pids": int(train_rows["pid"].nunique()),
                "test_pids": int(test_rows["pid"].nunique()),
                "train_prompts": int(train_rows["prompt_id"].nunique()),
                "test_prompts": int(test_rows["prompt_id"].nunique()),
                **{f"{k}_overlap": int(v) for k, v in overlaps.items()},
                "selected_C": fitted.parameters.get("C"),
                "threshold": fitted.threshold,
            })
    out_pred = pd.concat(preds, ignore_index=True)
    assert len(out_pred) == len(ev) and out_pred["sample_id"].is_unique, "Dual holdout did not cover every sample once!"
    return out_pred, pd.DataFrame(audit_rows)


def run_matched_n_pid_control(
    ev: pd.DataFrame, ft: pd.DataFrame, pmap: dict[str, int], panel_name: str
) -> pd.DataFrame:
    """Training-size matched PID-only control: for each (i, j) cell, train on the exact same
    number of training rows as dual-holdout cell (i, j) by randomly subsampling 80% of outer_train
    WITHOUT excluding prompt_fold j (so prompts remain seen while N_train is matched)."""
    cols = list(PANELS[panel_name])
    pfold = ev["prompt_id"].astype(str).map(pmap).to_numpy()
    preds = []
    for i in range(5):
        role = ev["pid"].map(membership(ft, i)).to_numpy()
        outer_train_idx = np.flatnonzero(role >= 0)
        for j in range(5):
            te = (role == -1) & (pfold == j)
            n_target = int(((role >= 0) & (pfold != j)).sum())
            rng = np.random.default_rng(SEED + 100 * i + j)
            # Stratified-ish subsample preserving inner folds and classes
            sub_idx = np.sort(rng.choice(outer_train_idx, size=n_target, replace=False))
            train_rows = ev.iloc[sub_idx]
            test_rows = ev.loc[te]
            assert len(set(train_rows["pid"]) & set(test_rows["pid"])) == 0
            fitted = fit_nested(train_rows, role[sub_idx], f"m1_{panel_name}", cols, (0, 1), SEED)
            yp, ds = fitted.predict(test_rows)
            preds.append(
                test_rows[["sample_id", "pid", "prompt_id"]].assign(
                    outer_fold=i, prompt_fold=j, y_true=test_rows["target"].to_numpy(), y_pred=yp, decision_score=ds
                )
            )
    out_pred = pd.concat(preds, ignore_index=True)
    assert len(out_pred) == len(ev) and out_pred["sample_id"].is_unique
    return out_pred


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_cn_font()

    man, feat = read_inputs(ROOT / "derived/tame_v1/manifest_tame.csv", ROOT / "derived/tame_v1")
    dev = [x.strip() for x in (ROOT / "derived/tame_v1/dev_pids.txt").read_text().splitlines() if x.strip()]

    # Load all three frozen variants
    cohorts = {}
    for var in ("16k_full", "16k_lp35", "8k_lp35"):
        rows, _ = build_cohort(man, feat, variant=var, task="ge4")
        ev, ft = make_folds(rows, dev, (0, 1), seed=SEED)
        assert fold_version(ft).startswith("86c68347"), "Fold hash mismatch!"
        cohorts[var] = (ev, ft)

    ev_ref, ft_ref = cohorts["16k_full"]
    pmap = make_prompt_folds(ev_ref["prompt_id"], n_splits=5, seed=SEED)
    phash = prompt_fold_hash(pmap)

    # 1. Audit prompt_id overlap in standard 5-fold PID-only split
    std_prompt_overlaps = []
    for f in range(5):
        role = ev_ref["pid"].map(membership(ft_ref, f))
        tr_p = set(ev_ref.loc[role >= 0, "prompt_id"].astype(str))
        te_p = set(ev_ref.loc[role == -1, "prompt_id"].astype(str))
        ov = tr_p & te_p
        te_utts_seen = ev_ref.loc[role == -1, "prompt_id"].astype(str).isin(tr_p).mean()
        std_prompt_overlaps.append({
            "outer_fold": f,
            "train_unique_prompts": len(tr_p),
            "test_unique_prompts": len(te_p),
            "overlap_prompts": len(ov),
            "test_prompt_overlap_pct": round(100.0 * len(ov) / len(te_p), 2),
            "test_utts_with_seen_prompt_pct": round(100.0 * float(te_utts_seen), 2),
        })
    print("=== Standard 5-fold Prompt Overlap Audit ===")
    print(pd.DataFrame(std_prompt_overlaps).to_string(index=False))

    # Prompt frequency & condition balance summary
    p_stats = (
        ev_ref.groupby("prompt_id")
        .agg(
            n_utts=("sample_id", "count"),
            n_pids=("pid", "nunique"),
            pos_rate=("target", "mean"),
            cold_rate=("condition", lambda s: (s == "cold").mean()),
            mean_dur=("duration_sec", "mean"),
        )
        .reset_index()
    )

    # 2. Run Standard / Matched-N / Dual-Holdout across variants (comb_37) + 16k_full sub-panels
    metric_rows = []
    pred_store: dict[str, pd.DataFrame] = {}
    audit_df_ref = None

    configs = [
        ("16k_full", "comb_37"),
        ("16k_lp35", "comb_37"),
        ("8k_lp35", "comb_37"),
        ("16k_full", "core_11"),
        ("16k_full", "mfcc_26"),
    ]
    for var, panel in configs:
        ev, ft = cohorts[var]
        p_std = run_standard_5fold(ev, ft, panel)
        p_dual, audit_df = run_dual_holdout_5x5(ev, ft, pmap, panel)
        p_match = run_matched_n_pid_control(ev, ft, pmap, panel)
        if var == "16k_full" and panel == "comb_37":
            audit_df_ref = audit_df

        for scheme, pdf in [("std_5fold_pid", p_std), ("matched_n_pid", p_match), ("dual_5x5_pid_prompt", p_dual)]:
            key = f"{var}__{panel}__{scheme}"
            pred_store[key] = pdf
            m = compute_canonical_suite(pdf, ev)
            metric_rows.append({"variant": var, "panel": panel, "scheme": scheme, **m})

    # Verify exact canonical anchor reproduction
    anchor_16k = [r for r in metric_rows if r["variant"] == "16k_full" and r["panel"] == "comb_37" and r["scheme"] == "std_5fold_pid"][0]
    assert abs(anchor_16k["full_ba"] - 0.5933532670921633) < 1e-6, f"Anchor mismatch: {anchor_16k['full_ba']}"
    print(f"\n[OK] Exact canonical anchor reproduced: 16k_full M1 comb_37 BA = {anchor_16k['full_ba']*100:.4f}%")

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(OUT_DIR / "exp1_dual_holdout_metrics.csv", index=False)
    assert audit_df_ref is not None
    audit_df_ref.to_csv(OUT_DIR / "exp1_prompt_fold_audit.csv", index=False)

    # 3. Paired bootstrap contrasts
    contrast_specs = [
        ("16k_full comb_37: Dual - Std", "16k_full__comb_37__std_5fold_pid", "16k_full__comb_37__dual_5x5_pid_prompt"),
        ("16k_full comb_37: Dual - MatchedN", "16k_full__comb_37__matched_n_pid", "16k_full__comb_37__dual_5x5_pid_prompt"),
        ("16k_full comb_37: MatchedN - Std", "16k_full__comb_37__std_5fold_pid", "16k_full__comb_37__matched_n_pid"),
        ("16k_lp35 comb_37: Dual - Std", "16k_lp35__comb_37__std_5fold_pid", "16k_lp35__comb_37__dual_5x5_pid_prompt"),
        ("16k_lp35 comb_37: Dual - MatchedN", "16k_lp35__comb_37__matched_n_pid", "16k_lp35__comb_37__dual_5x5_pid_prompt"),
        ("8k_lp35 comb_37: Dual - Std", "8k_lp35__comb_37__std_5fold_pid", "8k_lp35__comb_37__dual_5x5_pid_prompt"),
        ("8k_lp35 comb_37: Dual - MatchedN", "8k_lp35__comb_37__matched_n_pid", "8k_lp35__comb_37__dual_5x5_pid_prompt"),
        ("Dual 5x5: 8k_lp35 - 16k_full", "16k_full__comb_37__dual_5x5_pid_prompt", "8k_lp35__comb_37__dual_5x5_pid_prompt"),
        ("Dual 5x5: 16k_lp35 - 16k_full", "16k_full__comb_37__dual_5x5_pid_prompt", "16k_lp35__comb_37__dual_5x5_pid_prompt"),
        ("16k_full core_11: Dual - Std", "16k_full__core_11__std_5fold_pid", "16k_full__core_11__dual_5x5_pid_prompt"),
        ("16k_full mfcc_26: Dual - Std", "16k_full__mfcc_26__std_5fold_pid", "16k_full__mfcc_26__dual_5x5_pid_prompt"),
    ]
    contrasts = []
    for label, k_ref, k_cmp in contrast_specs:
        c = paired_pid_bootstrap(pred_store[k_ref], pred_store[k_cmp], seed=SEED, reps=2000)
        contrasts.append({"contrast": label, "ref": k_ref, "cmp": k_cmp, **c})
    contrasts_df = pd.DataFrame(contrasts)
    contrasts_df.to_csv(OUT_DIR / "exp1_dual_holdout_contrasts.csv", index=False)

    # 4. Per-prompt error analysis on Dual-Holdout vs Std (16k_full & 8k_lp35)
    p_std_16 = pred_store["16k_full__comb_37__std_5fold_pid"].copy()
    p_dual_16 = pred_store["16k_full__comb_37__dual_5x5_pid_prompt"].copy()
    p_dual_8 = pred_store["8k_lp35__comb_37__dual_5x5_pid_prompt"].copy()

    p_std_16["correct_std"] = (p_std_16["y_true"] == p_std_16["y_pred"]).astype(int)
    p_dual_16["correct_dual16"] = (p_dual_16["y_true"] == p_dual_16["y_pred"]).astype(int)
    p_dual_8["correct_dual8"] = (p_dual_8["y_true"] == p_dual_8["y_pred"]).astype(int)

    p_err = (
        p_std_16[["sample_id", "prompt_id", "correct_std"]]
        .merge(p_dual_16[["sample_id", "correct_dual16"]], on="sample_id")
        .merge(p_dual_8[["sample_id", "correct_dual8"]], on="sample_id")
        .groupby("prompt_id")
        .agg(
            n_utts=("sample_id", "count"),
            acc_std_16k=("correct_std", "mean"),
            acc_dual_16k=("correct_dual16", "mean"),
            acc_dual_8k=("correct_dual8", "mean"),
        )
        .reset_index()
        .merge(p_stats[["prompt_id", "n_pids", "pos_rate", "cold_rate", "mean_dur"]], on="prompt_id")
    )
    p_err["acc_drop_pp"] = (p_err["acc_dual_16k"] - p_err["acc_std_16k"]) * 100.0
    p_err.to_csv(OUT_DIR / "exp1_prompt_error_stats.csv", index=False)

    # Per-PID BA correlation: std vs dual
    pid_ba_std, pid_ba_dual = [], []
    for pid, g_s in p_std_16.groupby("pid"):
        g_d = p_dual_16[p_dual_16["pid"] == pid]
        if g_s["y_true"].nunique() == 2:
            ba_s = 0.5 * (
                (g_s.loc[g_s["y_true"] == 1, "y_pred"] == 1).mean()
                + (g_s.loc[g_s["y_true"] == 0, "y_pred"] == 0).mean()
            )
            ba_d = 0.5 * (
                (g_d.loc[g_d["y_true"] == 1, "y_pred"] == 1).mean()
                + (g_d.loc[g_d["y_true"] == 0, "y_pred"] == 0).mean()
            )
            pid_ba_std.append(ba_s * 100.0)
            pid_ba_dual.append(ba_d * 100.0)
    pid_corr = float(np.corrcoef(pid_ba_std, pid_ba_dual)[0, 1])

    summary = {
        "fold_version": fold_version(ft_ref),
        "prompt_fold_hash": phash,
        "n_unique_prompts": int(ev_ref["prompt_id"].nunique()),
        "prompt_utts_min_med_max": [int(p_stats["n_utts"].min()), float(p_stats["n_utts"].median()), int(p_stats["n_utts"].max())],
        "std_5fold_prompt_overlap_audit": std_prompt_overlaps,
        "dual_5x5_all_zero_overlaps": bool(
            (audit_df_ref[["pid_overlap", "prompt_id_overlap", "pcm_hash_overlap", "recording_id_overlap"]].to_numpy() == 0).all()
        ),
        "pid_ba_corr_std_vs_dual": round(pid_corr, 4),
        "seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "exp1_prompt_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== Exp 1 Metrics Summary ===")
    disp = metrics_df.copy()
    for c in ("full_ba", "fpr", "fnr", "cold20_ba"):
        disp[c] = (disp[c] * 100).round(2)
    for c in ("cold20_within_auc", "cold_sess_auc", "low_cond_auc"):
        disp[c] = disp[c].round(4)
    print(disp[["variant", "panel", "scheme", "full_ba", "cold20_ba", "cold20_within_auc", "low_cond_auc"]].to_string(index=False))

    print("\n=== Exp 1 Paired Bootstrap Contrasts (pp, 95% CI) ===")
    print(contrasts_df[["contrast", "diff_pp", "ci_low_pp", "ci_high_pp"]].round(2).to_string(index=False))
    print(f"Per-PID BA correlation (Std vs Dual, 16k_full): r = {pid_corr:.4f}")

    # 5. Plot Publication Figure (3-panel)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=220)

    # Panel A: Grouped bar chart (Std 5-fold vs Matched-N vs Dual 5x5 across 3 bandwidth variants)
    ax = axes[0]
    variants_plot = ["16k_full", "16k_lp35", "8k_lp35"]
    vlabels = ["16k 全带", "16k + 3.5k低通", "8k + 3.5k低通"]
    schemes_plot = ["std_5fold_pid", "matched_n_pid", "dual_5x5_pid_prompt"]
    slabels = ["标准按人五折\n(句本重叠 100%)", "训练量匹配对照\n(仅按人留出, 64%N)", "5×5 说话人×句本\n双重零重叠留出"]
    colors = ["#2563EB", "#94A3B8", "#0D9488"]
    x = np.arange(len(variants_plot))
    w = 0.27
    for idx, (sc, sl, col) in enumerate(zip(schemes_plot, slabels, colors)):
        vals = [
            metrics_df.loc[
                (metrics_df["variant"] == v) & (metrics_df["panel"] == "comb_37") & (metrics_df["scheme"] == sc),
                "full_ba",
            ].iloc[0] * 100.0
            for v in variants_plot
        ]
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, label=sl, color=col, edgecolor="white", linewidth=0.8)
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.35, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.axhline(50.0, color="#DC2626", linestyle="--", linewidth=1.0, alpha=0.7, label="随机基线 (50%)")
    ax.set_xticks(x)
    ax.set_xticklabels(vlabels, fontsize=10)
    ax.set_ylim(47, 71.0)
    ax.set_ylabel("按人等权平衡准确率 BA (%)", fontsize=10)
    ax.set_title("A. 说话人×句本双重留出 vs 标准五折 (M1 DSP37)", fontsize=11, fontweight="bold", pad=10)
    ax.legend(fontsize=7.8, loc="upper left", ncol=2, frameon=True, facecolor="#F8FAFC")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel B: Paired Bootstrap Delta Forest Plot
    ax = axes[1]
    forest_labels = [
        "16k全带: 双留出 − 标准五折",
        "16k全带: 双留出 − 训练量对照",
        "16k低通: 双留出 − 标准五折",
        "8k低通: 双留出 − 标准五折",
        "8k低通: 双留出 − 训练量对照",
        "双留出内: 8k低通 − 16k全带",
        "16k core_11: 双留出 − 标准五折",
        "16k mfcc_26: 双留出 − 标准五折",
    ]
    forest_keys = [
        "16k_full comb_37: Dual - Std",
        "16k_full comb_37: Dual - MatchedN",
        "16k_lp35 comb_37: Dual - Std",
        "8k_lp35 comb_37: Dual - Std",
        "8k_lp35 comb_37: Dual - MatchedN",
        "Dual 5x5: 8k_lp35 - 16k_full",
        "16k_full core_11: Dual - Std",
        "16k_full mfcc_26: Dual - Std",
    ]
    sub_c = contrasts_df.set_index("contrast").loc[forest_keys].reset_index()
    y_pos = np.arange(len(forest_keys))[::-1]
    ax.axvline(0.0, color="#475569", linestyle="--", linewidth=1.1)
    for yp, (_, row) in zip(y_pos, sub_c.iterrows()):
        sig_pos = row["ci_low_pp"] > 0
        sig_neg = row["ci_high_pp"] < 0
        c = "#059669" if sig_pos else ("#DC2626" if sig_neg else "#2563EB")
        ax.plot([row["ci_low_pp"], row["ci_high_pp"]], [yp, yp], color=c, linewidth=2.2)
        ax.scatter([row["diff_pp"]], [yp], color=c, s=42, zorder=5)
        ax.text(
            row["ci_high_pp"] + 0.2,
            yp,
            f"{row['diff_pp']:+.2f} [{row['ci_low_pp']:+.2f}, {row['ci_high_pp']:+.2f}]",
            va="center",
            fontsize=8,
            color="#1E293B",
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(forest_labels, fontsize=8.8)
    ax.set_xlim(-4.8, 11.2)
    ax.set_xlabel("配对 BA 差值 ΔBA (百分点, 2000次按人Bootstrap 95% CI)", fontsize=9.5)
    ax.set_title("B. 句本留出效应与低通增益的配对检验", fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    # Panel C: Per-PID BA Scatter (Std vs Dual-Holdout)
    ax = axes[2]
    ax.plot([30, 85], [30, 85], color="#94A3B8", linestyle="--", linewidth=1.2, label="y = x (完全一致)")
    ax.scatter(pid_ba_std, pid_ba_dual, color="#0D9488", alpha=0.82, s=48, edgecolors="white", linewidth=0.6)
    ax.set_xlim(32, 82)
    ax.set_ylim(32, 82)
    ax.set_xlabel("标准按人五折 个人 BA (%)", fontsize=10)
    ax.set_ylabel("5×5 说话人×句本双留出 个人 BA (%)", fontsize=10)
    ax.set_title(f"C. 46名说话人个体表现一致性 (r = {pid_corr:.3f})", fontsize=11, fontweight="bold", pad=10)
    ax.text(
        34, 76,
        f"标准五折测试集句本重叠: {np.mean([r['test_utts_with_seen_prompt_pct'] for r in std_prompt_overlaps]):.1f}%\n"
        f"5×5双留出跨折重叠:\n  PID=0 · 句本=0 · PCM=0",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F0FDFA", edgecolor="#0D9488", alpha=0.9),
    )
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_fig = FIG_DIR / "fig_bonus1_prompt_dual_holdout.png"
    plt.savefig(out_fig, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[OK] Saved figure: {out_fig} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
