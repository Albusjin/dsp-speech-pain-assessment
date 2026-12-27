"""Rebuild matched-intervention plots from public aggregate tables only."""
import numpy as np
import pandas as pd

from scripts.fusion_v6_plot import DOC, NAVY, RUST, TEAL, PALE, MUTED, save, style, plt

VIEWS = ["raw", "hp80", "hp150", "hp300", "phone", "suppress", "voiced"]
LABELS = ["原波形", "高通 80 Hz", "高通 150 Hz", "高通 300 Hz", "300–3400 Hz", "谱抑制", "浊音门控"]


def panel(ax, df, keys, title, value, stem, limits, ticks, chance, labels=None):
    style(ax)
    ax.set_ylim(len(keys)-.5, -.5)
    ax.set_yticks(range(len(keys)), labels if labels else [])
    ax.set_xlim(limits)
    ax.set_xticks(ticks)
    ax.set_title(title, loc="left", weight="bold", pad=14)
    ax.grid(axis="y", color=PALE)
    ax.axvline(chance, ls="--", lw=.9, color="#a6b3bc")
    ax.axhspan(1.55, 2.45, color="#dcf3ee", zorder=0)
    for i, k in enumerate(keys):
        g = df.loc[k]
        c = TEAL if i == 2 else NAVY
        ax.hlines(i, g[stem+"_lo"], g[stem+"_hi"], color=c, lw=1.45)
        ax.scatter(g[value], i, s=32, color=c, zorder=3)
        ax.text(1.02, i, format(g[value], ".2f" if value == "BA" else ".3f"),
                transform=ax.get_yaxis_transform(), va="center", color=c, fontsize=10, weight="bold")


def main():
    m = pd.read_csv(DOC/"fusion_v7_metrics.csv").set_index(["cohort", "model"])
    d = pd.read_csv(DOC/"fusion_v7_diagnostics.csv").set_index("model")
    keys = [k+"_stack" for k in VIEWS]
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 5.35))
    fig.subplots_adjust(left=.112, right=.945, bottom=.18, top=.73, wspace=.44)
    fig.text(.023, .904, "两类特征同时接受波形处理后，分类与条件线索如何变化？", weight="bold", size=18)
    fig.text(.023, .833, "七路学习权重融合   /   各行独立重训   /   绿色为预先指定的高通处理   /   横线为按人重采样 95% 区间", color=MUTED)
    panel(axes[0], m.loc["full"], keys, "全集 BA（%）", "BA", "BA", (40, 82), [40, 50, 60, 70, 80], 50, LABELS)
    panel(axes[1], m.loc["cold"], keys, "冷水 BA（%）", "BA", "BA", (35, 79), [40, 50, 60, 70], 50)
    panel(axes[2], m.loc["cold"], keys, "冷水人内疼痛 AUROC", "within_auc", "auc", (.25, .76), [.3, .4, .5, .6, .7], .5)
    panel(axes[3], d, keys, "低分人内冷暖 AUROC", "low_condition_auc", "cond", (.36, 1), [.4, .5, .6, .7, .8, .9], .5)
    fig.text(.023, .046, "前两列评估分类，第三列衡量同一人在冷水中的评分排序。末列以冷水为正，越接近 0.5，疼痛分数对水温的区分越弱。", color=MUTED)
    save(fig, "fusion_v7")

    f = pd.read_csv(DOC/"fusion_v7_stress.csv").set_index(["cohort", "model"]).loc["full"]
    p = pd.read_csv(DOC/"fusion_v7_probe.csv").set_index("model")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.3, 5.2))
    fig.subplots_adjust(left=.13, right=.965, bottom=.18, top=.72, wspace=.16)
    fig.text(.024, .898, "固定模型的信道敏感性与独立水温分类", size=18, weight="bold")
    fig.text(.024, .824, "左图比较相同测试波形下的两种训练方式。右图仅在双条件均有低分的 20 人中训练并评估冷暖分类器。", color=MUTED)
    y = np.arange(len(keys))
    for ax in (a, b):
        style(ax)
        ax.set_ylim(6.5, -.5)
        ax.set_yticks(y, LABELS if ax is a else [])
        ax.grid(axis="y", color=PALE)
        ax.axhspan(1.55, 2.45, color="#dcf3ee", zorder=0)
    for ax, x1, x2, lab1, lab2, xlabel, chance in [
            (a, m.loc["full"].loc[keys, "BA"], f.loc[["fixed_"+v for v in VIEWS], "BA"],
             "同处理重训", "固定原模型", "全集疼痛分类 BA（%）", 50),
            (b, p.loc[[v+"_ssl" for v in VIEWS], "condition_auc"],
             p.loc[[v+"_quiet" for v in VIEWS], "condition_auc"],
             "预训练 L0", "低能量谱", "同人低分冷暖 AUROC", .5)]:
        ax.axvline(chance, color=MUTED, ls="--", lw=.9)
        ax.hlines(y, x1, x2, color="#adc0cb", lw=2)
        ax.scatter(x1, y, color=TEAL, label=lab1, s=45, zorder=3)
        ax.scatter(x2, y, facecolors="none", edgecolors=RUST, label=lab2, s=85, lw=1.6, zorder=4)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.), frameon=False, ncol=2)
        ax.set_xlabel(xlabel)
        ax.margins(x=.07)
    fig.text(.024, .035, "右图评估特征能否识别水温。探针分数未进入疼痛分类器。虚线为随机水平。", color=MUTED)
    save(fig, "fusion_v7_checks")


if __name__ == "__main__":
    main()
