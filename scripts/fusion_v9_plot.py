"""Plot matched DSP ablations using the public seed table."""
import numpy as np
import pandas as pd

from scripts.fusion_v6_plot import DOC, NAVY, RUST, TEAL, PALE, MUTED, save, style, plt


def main():
    table = pd.read_csv(DOC/"fusion_v9_seeds.csv").set_index(["variant", "metric"])
    seeds = ["42", "142", "242", "342", "442"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.4))
    fig.subplots_adjust(left=.105, right=.977, top=.735, bottom=.19, wspace=.23)
    fig.text(.028, .91, "加入整句 DSP 后，全集分类与同人疼痛排序的变化方向相反", weight="bold", size=18)
    fig.text(.028, .84, "双层 LoRA  /  每一行比较同一训练目标、同一随机种子下的两个网络  /  差值均为加入 DSP 后减去加入前", color=MUTED)
    specs = [("full_BA", "全集 BA 变化（百分点）", [-2, 0, 2, 4, 6, 8, 10], TEAL),
             ("cold_auc", "冷水人内 AUROC 变化", [-.08, -.06, -.04, -.02, 0, .02], RUST),
             ("condition_auc", "低分冷暖 AUROC 变化", [-.02, 0, .02, .04, .06, .08], NAVY)]
    for i, (ax, (key, title, ticks, color)) in enumerate(zip(axes, specs)):
        style(ax)
        ax.set_title(title, loc="left", pad=12, weight="bold")
        ax.set_xlim(ticks[0], ticks[-1])
        ax.set_xticks(ticks)
        ax.set_ylim(10.6, -.6)
        ax.set_yticks([0, 1, 2, 3, 4, 6, 7, 8, 9, 10], seeds*2 if i == 0 else [])
        ax.grid(axis="x", color=PALE)
        ax.axvline(0, color=MUTED, lw=1.2)
        ax.axhline(5, color=PALE)
        for j, name in enumerate(("speech", "rank")):
            delta = table.loc[(name+"_dsp", key), seeds]-table.loc[(name, key), seeds]
            y = np.arange(5)+j*6
            ax.hlines(y, 0, delta, lw=1.7, color=color)
            ax.scatter(delta, y, color=color, s=35, zorder=3)
    for y, label in ((.615, "二分类"), (.322, "二分类\n加排序")):
        fig.text(.025, y, label, weight="bold", va="center", size=11)
    fig.text(.028, .05, "左列为 46 人全集。中列比较同人在冷水中的高低评分，右列比较同人低分时的冷水与温水。五个种子共用同一队列和折表。", color=MUTED)
    save(fig, "fusion_v9")


if __name__ == "__main__":
    main()
