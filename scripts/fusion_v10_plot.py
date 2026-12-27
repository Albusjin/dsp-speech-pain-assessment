"""Rebuild both figures using only the public aggregate CSVs."""
import numpy as np
import pandas as pd
from scripts.fusion_v6_plot import DOC, NAVY, RUST, TEAL, MUTED, PALE, save, style, plt


def cold():
    table = pd.read_csv(DOC/"fusion_v10_metrics.csv").set_index("model")
    d = pd.read_csv(DOC/"fusion_v10_contrasts.csv").iloc[0]
    assert (d.model, d.reference) == ("cold_seven", "cold_ssl")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6))
    fig.subplots_adjust(left=.27, right=.97, top=.73, bottom=.205, wspace=.12)
    fig.text(.032, .91, "只在冷水中训练和测试，加入手工频谱能改善排序吗？", weight="bold", size=18)
    fig.text(.032, .838, "测试固定为同一批 20 人、772 句冷水录音    /    点为折外估计，横线为按人重采样的 95% 区间", color=MUTED, size=11)
    keys = ["cold_ssl", "cold_seven", "cold_dsp", "cold_noquiet", "paired_seven", "all_seven"]
    labels = ["纯冷水  ·  仅 L0", "纯冷水  ·  L0 + 六组 DSP", "纯冷水  ·  仅六组 DSP",
              "纯冷水  ·  七路去掉低能量谱", "20 人冷暖混合  ·  七路", "46 人冷暖混合  ·  七路"]
    for j, (ax, key, title, ticks, end) in enumerate(zip(axes, ["cold_auc", "cold_BA"],
            ["同人高低分排序 AUROC", "冷水平衡准确率（%）"],
            [[.4, .45, .5, .55, .6, .65], [40, 45, 50, 55, 60, 65, 70]], [.716, 77])):
        style(ax)
        ax.set_xlim(ticks[0]-.05*(ticks[-1]-ticks[0]), end)
        ax.set_xticks(ticks)
        ax.set_ylim(6.5, -.5)
        ax.set_yticks([0, 1, 2, 3, 5, 6], labels if not j else [], size=11)
        ax.set_title(title, loc="left", weight="bold", pad=13)
        ax.axhspan(-.46, 1.46, color="#e5f5f1", zorder=0)
        ax.axhline(4, color=PALE)
        ax.axvline(.5 if not j else 50, color=MUTED, ls="--", lw=1)
        for i, k in zip([0, 1, 2, 3, 5, 6], keys):
            r = table.loc[k]
            c = TEAL if i == 1 else NAVY if i < 4 else RUST
            ax.hlines(i, r[key+"_lo"], r[key+"_hi"], color=c, lw=2)
            ax.scatter(r[key], i, color=c, s=44, zorder=3)
            ax.text(.985, i, format(r[key], ".4f" if not j else ".2f"),
                    transform=ax.get_yaxis_transform(), va="center", ha="right", color=c, weight="bold")
    fig.text(.032, .054, f"主比较    七路减仅 L0 的人内 AUROC 差为 {d.cold_auc:+.4f}   "
             f"（95% 区间  {d.cold_auc_lo:+.4f} 至 {d.cold_auc_hi:+.4f}）", weight="bold", size=11, color=TEAL)
    save(fig, "fusion_v10")


def bands():
    data = pd.read_csv(DOC/"fusion_v10_bands.csv")
    corr = pd.read_csv(DOC/"fusion_v10_correlations.csv")
    r = corr.query("comparison == 'low_cold_warm' and panel == 'local'").r.item()
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.5))
    fig.subplots_adjust(left=.078, right=.966, top=.714, bottom=.25, wspace=.13)
    fig.text(.032, .91, "低能量帧的低频谱差主要出现在哪种比较中？", size=18, weight="bold")
    fig.text(.032, .835, f"每幅图按 20 人等权平均    /    左图中，独立处理的首尾片段与全句低能量谱差的相关系数为 {r:.3f}", color=MUTED, size=11)
    for j, (ax, mode, title) in enumerate(zip(axes, ["low_cold_warm", "cold_high_low"],
            ["固定低分档，冷水减温水", "固定冷水，中高分减低分"])):
        style(ax)
        q = data[data.comparison.eq(mode)]
        sub = q[q.panel.eq("quiet")]
        x = sub.hz_start.to_numpy()+15.625
        ax.set_xlim(0, 500)
        ax.set_xticks([0, 100, 200, 300, 400, 500])
        ax.set_xlabel("频率（Hz）")
        ax.set_ylim(-3.8, 1.75)
        ax.set_yticks([-3, -2, -1, 0, 1])
        if not j:
            ax.set_ylabel("对数功率差（dB）")
        ax.set_title(title, loc="left", weight="bold", pad=12)
        ax.grid(axis="y", color=PALE)
        ax.axhline(0, color=MUTED, lw=1)
        ax.fill_between(x, sub.simultaneous_lo, sub.simultaneous_hi, color="#d9efea", label="全句 16 带同时区间")
        ax.plot(x, sub.db, "o-", color=TEAL, ms=4, lw=2, label="全句低能量帧")
        ax.plot(x, q[q.panel.eq("local")].db, "s--", color=RUST, ms=3, lw=1.5, label="仅首尾各 100 ms")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(.5, .02), columnspacing=3, fontsize=11)
    save(fig, "fusion_v10_bands")


if __name__ == "__main__":
    cold()
    bands()
