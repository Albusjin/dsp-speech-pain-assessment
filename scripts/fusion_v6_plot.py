"""Publication aggregates only. Run from the project root on Windows."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DOC = Path("docs")
OUT = DOC/"figures"
NAVY, MUTED, TEAL, RUST, PALE = "#19354b", "#566f80", "#00796c", "#b44a23", "#e3ebee"
mpl.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False,
                     "text.color": NAVY, "xtick.color": MUTED, "ytick.color": NAVY,
                     "axes.labelcolor": MUTED, "axes.titlecolor": NAVY, "font.size": 10})


def style(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)


def save(fig, name):
    fig.savefig(OUT/f"{name}.png", dpi=180, facecolor="white")
    plt.close(fig)


def results():
    df = pd.read_csv(DOC/"fusion_v6_metrics.csv").set_index(["cohort", "model"])
    cases = [("v5_spectral_stack", "第五轮 · 八路学习权重"),
             ("v5_spectral_stack_avg", "第五轮 · 八路等权"),
             ("lp_ssl", "仅低通预训练表示"),
             ("clean_stack", "第六轮 · 主模型"),
             ("clean_dsp", "主模型去掉预训练分支"),
             ("only_0", "低能量帧 · 仅 0–500 Hz"),
             ("drop_0", "低能量帧 · 去掉 0–500 Hz"),
             ("screened", "低能量帧 · 训练折内屏蔽"),
             ("clean20", "谱减 · 20 ms"),
             ("lp_ssl_0.1", "低通预训练 · 弱正则"),
             ("rank_oof", "内折分数配对排序")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 6.6))
    fig.subplots_adjust(left=.205, right=.985, top=.79, bottom=.15, wspace=.10)
    fig.text(.024, .923, "同一组模型在三种评价下的表现", fontsize=19, weight="bold")
    fig.text(.024, .866, "跨说话人五折  /  圆点为折外估计，横线为按人重采样 95% 区间", color=MUTED)
    specs = [("full", "BA", "全集 BA（%）", [45, 55, 65, 75], (40, 90)),
             ("cold", "BA", "冷水 BA（%）", [40, 50, 60, 70], (36, 82)),
             ("cold", "within_auc", "冷水人内 AUROC", [.35, .45, .55, .65], (.30, .84))]
    for j, (ax, (group, metric, title, ticks, limits)) in enumerate(zip(axes, specs)):
        style(ax)
        ax.set_xlim(limits)
        ax.set_ylim(len(cases)-.5, -.5)
        ax.set_yticks(range(len(cases)), [v[1] for v in cases] if not j else [])
        ax.set_xticks(ticks)
        ax.set_title(title, loc="left", weight="bold", pad=13)
        ax.grid(axis="y", color=PALE)
        ax.axvline(.5 if j == 2 else 50, color="#9cadb2", ls="--", lw=1)
        ax.axhspan(2.54, 3.46, color="#e3f5f1", zorder=0)
        for i, (name, _) in enumerate(cases):
            row = df.loc[group, name]
            key = "auc" if j == 2 else "BA"
            c = TEAL if i == 3 else RUST if i in (5, 6) else NAVY
            ax.hlines(i, row[key+"_lo"], row[key+"_hi"], color=c, lw=1.5)
            ax.scatter(row[metric], i, color=c, s=35, zorder=4)
            ax.text(.985, i, format(row[metric], ".3f" if j == 2 else ".2f"),
                    transform=ax.get_yaxis_transform(), ha="right", va="center", color=c,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
    fig.text(.024, .04, "全集 46 人、3,542 句。冷水限同一条件下两档评分均有记录的 20 人、772 句。虚线表示随机水平。", color=MUTED)
    save(fig, "fusion_v6")


def conditions():
    line = pd.read_csv(DOC/"fusion_v6_lines.csv")
    diag = pd.read_csv(DOC/"fusion_v6_diagnostics.csv").set_index("model")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.subplots_adjust(top=.75, bottom=.22, left=.072, right=.97, wspace=.46)
    fig.text(.025, .91, "实验条件在录音中留下了哪些线索？", size=18, weight="bold")
    fig.text(.025, .843, "20 名受试者在冷、温水下均有低分记录。先在同一人内比较，再对人取平均。", color=MUTED)
    for ax in (a, b):
        style(ax)
    s = line[(line.measure == "level") & line.hz.le(200)]
    a.set_title("低分录音的局部峰值差异", loc="left", weight="bold", pad=14)
    a.axhline(0, color=MUTED, lw=.8)
    a.axvspan(40, 50, color="#f8e4d9")
    a.plot(s.hz, s.low_cold_minus_warm, color=NAVY, lw=1.35)
    a.set_ylabel("冷水减温水（dB）")
    a.set_xlabel("频率（Hz）")
    a.set_xlim(20, 200)
    a.text(.97, .94, "色带为外层训练选出的 40–50 Hz", transform=a.transAxes, ha="right", color=RUST, fontsize=9)
    b.set_title("低分被误判为中高分的比例", loc="left", weight="bold", pad=14)
    keys = ["v5_spectral_stack", "clean_stack", "only_0", "drop_0", "screened"]
    b.set_yticks(range(5), ["第五轮八路融合", "第六轮主模型", "仅 0–500 Hz", "去掉 0–500 Hz", "训练折内屏蔽"])
    b.set_xlim(0, 92)
    b.set_ylim(4.6, -.6)
    b.set_xlabel("误报率（%）")
    for i, k in enumerate(keys):
        w, c = diag.loc[k, ["warm_FPR", "cold_FPR"]]
        b.hlines(i, w, c, lw=2, color="#bfced6")
        for val, color, dx in ((w, RUST, -6), (c, TEAL, 6)):
            b.scatter(val, i, s=52, color=color, zorder=3)
            b.text(val+dx, i, f"{val:.1f}", color=color, va="center", ha="center", fontsize=9)
    b.text(.68, 1.052, "● 温水", color=RUST, transform=b.transAxes)
    b.text(.86, 1.052, "● 冷水", color=TEAL, transform=b.transAxes)
    fig.text(.025, .042, "低分包含 NRS 1–3。只有 3 人在两种条件下报过完全相同的分值，仍可能存在评分差异。", color=MUTED)
    save(fig, "fusion_v6_conditions")


if __name__ == "__main__":
    results()
    conditions()
