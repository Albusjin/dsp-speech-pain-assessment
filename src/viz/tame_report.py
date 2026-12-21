"""Render aggregate TAME report figures from the accepted local output tree."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap

from src.models.evaluation import score, subject_components

root = Path("outputs")
abl = root / "b-real-ablations-v1"
stats = root / "b-real-tame-statistics-v1"
dest = root / "b-report-v1"
dest.mkdir(exist_ok=True)
cpu = json.loads((root / "releases/b-cpu-1.3.0-receipt.json").read_text())
gpu = json.loads((root / "b-cpu-formal-verification/formal_cuda_crosscheck.json").read_text())
assert cpu["input_version"] == gpu["input_version"] == "tame-frozen-v1"
assert cpu["exit_code"] == 0 and gpu["cpu_m1_match"]
blue, teal, rust, ink = "#306598", "#087D76", "#B55431", "#19344D"
plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "font.size": 11,
                     "text.color": ink, "axes.labelcolor": ink, "axes.edgecolor": "#BBCBD4",
                     "xtick.color": ink, "ytick.color": ink, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "ytick.major.size": 0})


def page(title, labels, footer, left=.17):
    fig, axes = plt.subplots(1, len(labels), figsize=(12, 5.6))
    fig.subplots_adjust(left=left, right=.965, bottom=.19, top=.75, wspace=.29)
    fig.text(.04, .885, title, fontsize=19, weight="bold")
    fig.text(.04, .045, footer, fontsize=10)
    for ax, label in zip(axes, labels):
        ax.set_title(label, pad=14, fontsize=12, weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DFE8EC")
    return fig, axes


def save(fig, name):
    book.savefig(fig)
    fig.savefig(dest / f"{name}.png", dpi=300)
    fig.savefig(dest / f"{name}.svg")
    plt.close(fig)


def effects():
    fig, axes = page("冷水与温水条件下的个体内声学差异",
                     ["基频中位数（半音）", "谐噪比（dB）", "语音占比（百分点）"],
                     "同手配对后按人汇总冷减温差值。点为中位数，线为按人重采样 2,000 次的 95% 区间，p 值经 Holm 校正。")
    for y, suffix in enumerate(["", "_without_dev"]):
        table = pd.read_csv(stats / f"condition_effects{suffix}.csv").set_index("feature")
        for ax, key in zip(axes, ["f0_st_median", "hnr_db", "speech_ratio"]):
            row = table.loc[key]
            assert row.n_pids == [51, 46][y] and row.family == "Holm"
            scale = 100 if key == "speech_ratio" else 1
            color = [blue, teal][y]
            ax.hlines(y, row.ci_low*scale, row.ci_high*scale, color=color, lw=3)
            ax.scatter(row["median"]*scale, y, color=color, zorder=3, s=70)
            ax.text(.5, y+.22, f'{row["median"]*scale:+.3f}    p = {row.p_adjusted:.4f}',
                    transform=ax.get_yaxis_transform(), ha="center")
    for ax in axes:
        ax.axvline(0, color=ink, ls=":", lw=1)
        ax.set_ylim(1.55, -.45)
        ax.set_yticks([0, 1], ["全队列  51 人", "排除开发组  46 人"] if ax is axes[0] else [])
    save(fig, "01_effects")


def models():
    metrics = pd.DataFrame(cpu["aggregates"]["cpu"]["metrics.csv"]).pivot(
        index="model", columns="task", values="value")
    for task, result in gpu["tasks"].items():
        assert result["folds_complete"] == 5
        for model, value in result["metrics"].items():
            if model == "m1_comb_37":
                assert abs(value - metrics.loc[model, task]) < 1e-12
            metrics.loc[model, task] = value
    order = ["m0_constant", "m0_duration", "m1_comb_37", "m2_rf", "m2_xgb", "m3", "m4"]
    names = ["M0  常数", "M0  时长", "M1  线性组合", "M2  随机森林", "M2  XGBoost", "M3  谱图 CNN", "M4  融合"]
    fig, axes = page("陌生说话人的五折预测表现",
                     ["二分类平衡准确率（%）", "回归 MAE（NRS 分）", "三分类 Macro-F1"],
                     "46 人，3,542 句，按人等权。分类指标越高越好，MAE 越低越好。M1 使用 37 维组合特征。")
    for ax, task, limits in zip(axes, ["ge4", "nrs", "three"], [(48, 67), (1.95, 2.39), (.24, .37)]):
        ax.set_xlim(limits)
        ax.set_ylim(6.6, -.6)
        ax.set_yticks(range(7), names if ax is axes[0] else [])
        for y, model in enumerate(order):
            value = metrics.loc[model, task] * (100 if task == "ge4" else 1)
            if pd.isna(value):
                ax.text(.5, y, "未运行", transform=ax.get_yaxis_transform(), ha="center", va="center")
                continue
            ax.scatter(value, y, color=[ink, ink, blue, blue, blue, teal, teal][y], s=55)
            ax.annotate(format(value, ".2f" if task == "ge4" else ".3f"), (value, y),
                        xytext=(8, 0), textcoords="offset points", va="center")
    save(fig, "02_models")
    return metrics


def ablations():
    names = ["A1   16 k 限带 − 全带", "8 k 限带 − 全带", "8 k − 16 k（均限带）",
             "A2   低分校准 − 绝对值", "A3   R1 − R0", "R2 − R0"]
    fig, axes = page("采样率、个人校准与呼吸处理的成对差值",
                     ["平衡准确率（百分点）", "MAE（NRS 分）", "Macro-F1（百分点）"],
                     "按 46 人成对重采样 2,000 次，横线为 95% 区间。A1、A3 各 3,542 句，A2 温水低分备选为 3,195 句。", .21)
    for ax, task in zip(axes, ["ge4", "nrs", "three"]):
        ax.axvline(0, color=ink, lw=1, ls="--")
        ax.set_ylim(5.55, -.55)
        ax.set_yticks(range(6), names if ax is axes[0] else [])
        y = 0
        for stage, color in zip(["a1", "a2-warm-low", "a3"], [blue, rust, teal]):
            rows = pd.read_csv(abl / stage / task / "model_differences.csv")
            for row in rows.itertuples():
                if row.reference_model == "m1_R1":
                    continue
                assert row.bootstrap_valid == 2000 and row.n_pids == 46
                scale = 1 if task == "nrs" else 100
                ax.hlines(y, row.ci_low*scale, row.ci_high*scale, color=color, lw=2.5)
                ax.scatter(row.difference*scale, y, color=color, s=50)
                y += 1
        assert y == 6
    save(fig, "03_ablations")


def diagnostics(metrics):
    fig, axes = page("M1 的分类混淆与回归误差",
                     ["二分类", "三分类", "各评分的平均绝对误差"],
                     "16 kHz 全带，46 人，3,542 句。矩阵行是真值、列是预测，按人等权后逐行归一化。右图在每个真值内按人等权。", .08)
    for ax, task, labels in zip(axes, ["ge4", "three", "nrs"], [(0, 1), (0, 1, 2), ()]):
        rows = pd.read_csv(abl / "a1" / task / "predictions.csv")
        rows = rows.loc[rows.variant_id.eq("16k_full") & rows.model.eq("m1_comb_37")]
        assert rows.sample_id.nunique() == len(rows) == 3542 and rows.pid.nunique() == 46
        assert rows.fold_version.eq(gpu["tasks"]["ge4"]["fold_version"]).all()
        assert abs(score(rows, labels) - metrics.loc["m1_comb_37", task]) < 1e-12
        ax.grid(False)
        if labels:
            matrix = subject_components(rows, labels).mean(axis=0).reshape(len(labels), -1)
            matrix /= matrix.sum(axis=1, keepdims=True)
            ax.imshow(matrix, vmin=0, vmax=1, cmap=LinearSegmentedColormap.from_list("rates", ["#EDF6FA", "#114775"]))
            ticks = ["1–3", "4–10"] if task == "ge4" else ["1–3", "4–6", "7–10"]
            ax.set_xticks(labels, ticks)
            ax.set_yticks(labels, ticks)
            for (i, j), value in np.ndenumerate(matrix):
                ax.text(j, i, f"{value:.1%}", ha="center", va="center", color="white" if value > .5 else ink)
        else:
            errors = rows.assign(error=(rows.y_true - rows.y_pred).abs())
            means = errors.groupby(["y_true", "pid"]).error.mean().groupby(level=0).mean()
            ax.bar(means.index, means, color=teal, width=.68)
            ax.set_xticks(means.index)
            ax.set_xlabel("真实 NRS 评分")
            ax.grid(axis="y", color="#DFE8EC")
    save(fig, "04_errors")


if __name__ == "__main__":
    with PdfPages(dest / "TAME.pdf") as book:
        effects()
        results = models()
        ablations()
        diagnostics(results)
