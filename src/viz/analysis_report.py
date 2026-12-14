"""Rebuild analysis figures from saved statistics and predictions."""

import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.cohort import TASKS
from src.models.evaluation import READ_IDS, subject_components
from src.models.panels import CORE

INK = "#20323B"
TEAL = "#167571"
ORANGE = "#BC5A36"
GREY = "#A7B5BC"
DISPLAY = {"f0_st_median": "Median F0", "hnr_db": "Harmonics-to-noise ratio",
           "speech_ratio": "Speech proportion", "alpha_ratio_db": "Alpha ratio"}


def axis(width=4.2, height=3.0):
    figure, ax = plt.subplots(figsize=(width, height), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    return figure, ax


def save(figure, directory, name):
    figure.savefig(directory / f"{name}.pdf")
    figure.savefig(directory / f"{name}.svg")
    figure.savefig(directory / f"{name}.png", dpi=300)
    figure.savefig(directory / f"{name}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(figure)


def interval_point(ax, value, low, high, position, *, horizontal=False, color=TEAL):
    if np.isfinite(low) and np.isfinite(high):
        if horizontal:
            ax.hlines(position, low, high, color=color, lw=1.8)
        else:
            ax.vlines(position, low, high, color=color, lw=1.8)
    if np.isfinite(value):
        x, y = (value, position) if horizontal else (position, value)
        ax.scatter(x, y, s=34, color=color, zorder=3)


def condition_figures(source, dest, scope):
    data = pd.read_csv(source / "person_differences.csv")
    effects = pd.read_csv(source / "condition_effects.csv")
    slopes = pd.read_csv(source / "rating_slopes.csv")
    for feature, effect in effects.set_index("feature").iterrows():
        rows = data.loc[data.feature.eq(feature)]
        if rows.empty:
            continue
        name = DISPLAY.get(feature, feature)
        figure, ax = axis()
        ax.axhline(0, color=GREY, lw=0.8)
        ax.scatter(np.zeros(len(rows)) + np.linspace(-0.12, 0.12, len(rows)),
                   rows.difference, color=GREY, s=13, alpha=0.7, linewidths=0)
        interval_point(ax, effect["median"], effect.ci_low, effect.ci_high, 1)
        ax.set(xlim=(-0.42, 1.42), xticks=[0, 1], xticklabels=["Each participant", "Median and 95% CI"],
               title=f"{name} | {len(rows)} paired participants\n{scope}",
               ylabel=f"Cold minus warm ({CORE[feature]})")
        save(figure, dest, f"condition_{feature}")
    for feature, effect in slopes.set_index("feature").iterrows():
        if not np.isfinite(effect.slope):
            continue
        figure, ax = axis(height=1.75)
        ax.axvline(0, color=GREY, lw=0.8)
        interval_point(ax, effect.slope, effect.ci_low, effect.ci_high, 0, horizontal=True)
        ax.set(ylim=(-0.5, 0.5), yticks=[], title=(
            f"{DISPLAY[feature]} | {int(effect.same_condition_pids)} participants with variation\n{scope}"),
            xlabel=f"Change per NRS point ({CORE[feature]})")
        ax.spines["left"].set_visible(False)
        save(figure, dest, f"rating_slope_{feature}")


def predictor_figures(source, dest, name, scope):
    all_rows = pd.read_csv(source / "predictions.csv", dtype=READ_IDS)
    rows = all_rows.loc[all_rows.model.eq(name)]
    if rows.empty or rows.variant_id.nunique() != 1:
        raise ValueError("prediction figures require one selected model and variant")
    for task, part in rows.groupby("task"):
        labels = TASKS[task]
        figure, ax = axis()
        count = part.pid.nunique()
        if labels:
            matrix = subject_components(part, labels).mean(axis=0).reshape(len(labels), len(labels))
            denom = matrix.sum(axis=1, keepdims=True)
            normalized = np.divide(matrix, denom, out=np.full_like(matrix, np.nan), where=denom != 0)
            ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
            for (i, j), value in np.ndenumerate(normalized):
                ax.text(j, i, f"{value:.0%}" if np.isfinite(value) else "NA",
                        color="white" if value > 0.64 else INK, ha="center", va="center")
            ax.set(xlabel="Predicted class", ylabel="True class",
                   xticks=labels, yticks=labels, xticklabels=labels, yticklabels=labels,
                   title=f"{name} | {count} participants\n{scope}")
            save(figure, dest, f"confusion_{task}")
        else:
            limits = (min(0, part.y_pred.min()), max(10, part.y_pred.max()))
            ax.plot(limits, limits, color=GREY, lw=0.9)
            ax.scatter(part.y_true, part.y_pred, color=TEAL, s=11, alpha=0.48, linewidths=0)
            ax.set(xlim=limits, ylim=limits, xlabel="Recorded NRS", ylabel="Predicted NRS",
                   title=f"{name} | {count} participants\n{scope}")
            save(figure, dest, "regression_oof")
            errs = part.assign(error=(part.y_pred - part.y_true).abs()).groupby("pid").error.mean().sort_values()
            figure, ax = axis()
            ax.scatter(np.arange(1, len(errs) + 1), errs, color=TEAL, s=15)
            ax.set(xlabel="Participant rank", ylabel="Mean absolute error (NRS points)",
                   title=f"{name} | {count} participants\n{scope}")
            save(figure, dest, "regression_error_by_participant")


def ablation_figure(sources, dest, scope):
    if not sources:
        return
    references = {"a1": "16k_full", "a2": "m1_absolute", "a3": "m1_R0"}
    descriptions = {"m1_calibrated": "Calibrated vs absolute", "m1_R1": "Exclude breath in training vs R0",
                    "m1_R2": "Add automatic proxies vs R0"}
    rows = []
    for experiment, source in sources.items():
        differences = pd.read_csv(source / "model_differences.csv")
        if experiment == "a1":
            differences = differences.loc[differences.reference_variant.eq(references[experiment])]
        else:
            differences = differences.loc[differences.reference_model.eq(references[experiment])]
        for row in differences.itertuples():
            label = (f"{row.variant_id} vs 16k_full" if experiment == "a1" else descriptions[row.model])
            rows.append({"metric": row.metric, "name": f"{experiment.upper()}  {label}",
                         "difference": row.difference, "low": row.ci_low, "high": row.ci_high,
                         "pids": row.n_pids})
    for metric, table in pd.DataFrame(rows).groupby("metric"):
        figure, ax = axis(width=6.6, height=max(2.5, 0.33 * len(table) + 1.4))
        ax.axvline(0, color=GREY, lw=0.8)
        for pos, row in enumerate(table.itertuples()):
            interval_point(ax, row.difference, row.low, row.high, pos, horizontal=True)
        ax.set(yticks=np.arange(len(table)),
               yticklabels=[f"{row.name}  (n={row.pids})" for row in table.itertuples()],
               xlabel=f"Difference in {metric.replace('_', ' ')} (paired 95% CI)",
               title=f"Ablation comparisons | {scope}")
        ax.invert_yaxis()
        save(figure, dest, f"ablation_{metric}")


def external_figures(source, dest, scope):
    effects = source / "cross_dataset_effects.csv"
    if effects.exists():
        for feature, rows in pd.read_csv(effects).groupby("feature"):
            figure, ax = axis(height=2.0)
            ax.axvline(0, color=GREY, lw=0.8)
            for i, row in enumerate(rows.itertuples()):
                interval_point(ax, row.median, row.ci_low, row.ci_high, i, horizontal=True,
                               color=TEAL if row.dataset == "tame_pain" else ORANGE)
            names = {"tame_pain": "English", "self_collected": "Chinese"}
            ax.set(ylim=(-0.5, len(rows) - 0.5), yticks=np.arange(len(rows)),
                   yticklabels=[f"{names[row.dataset]} (n={row.n_pids})" for row in rows.itertuples()],
                   title=f"{DISPLAY[feature]}\n{scope}",
                   xlabel=f"Median cold minus warm ({CORE[feature]})")
            save(figure, dest, f"cross_dataset_{feature}")
    coverage = pd.read_csv(source / "coverage.csv")
    if "fpr" in coverage:
        report = coverage.iloc[0]
        figure, ax = axis(height=2.0)
        for pos, name in enumerate(("fpr", "specificity")):
            interval_point(ax, report[name], report[f"{name}_ci_low"], report[f"{name}_ci_high"],
                           pos, horizontal=True)
        ax.set(xlim=(-0.04, 1.04), ylim=(-0.5, 1.5), yticks=[0, 1],
               yticklabels=["Low-score false alarm", "Specificity"], xticks=np.linspace(0, 1, 6),
               title=f"Chinese fixed sentences\n{int(report.low_pids)} low-score participants | {scope}",
               xlabel="Participant-weighted proportion (95% CI)")
        save(figure, dest, "chinese_low_score")
        predictions = pd.read_csv(source / "predictions.csv", dtype=READ_IDS)
        figure, ax = axis()
        weights = 1 / predictions.groupby("pid").pid.transform("size")
        ax.hist(predictions.decision_score, bins=12, weights=weights / weights.sum(), color=TEAL)
        ax.set(xlabel="Frozen model decision score", ylabel="Participant-weighted proportion",
               title=f"Chinese fixed sentences | {scope}")
        save(figure, dest, "chinese_decision_scores")


def attribution_figure(source, dest, scope):
    table = pd.read_csv(source / "tree_shap_families.csv")
    for (task, model), rows in table.groupby(["task", "model"]):
        rows = rows.sort_values("mean_abs_shap")
        figure, ax = axis(height=2.5)
        ax.barh(rows.feature_family, rows.mean_abs_shap, color=TEAL)
        ax.set(xlabel="Participant-mean absolute TreeSHAP", title=f"{model} / {task}\n{scope}")
        save(figure, dest, f"attribution_{task}_{model}")


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    for name in ("stats", "predictions", "a1", "a2", "a3", "external", "tree-shap"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--model", default="m1_comb_39")
    parser.add_argument("--scope", required=True, help="Displayed data provenance, e.g. synthetic validation")
    args = parser.parse_args()
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 9,
                         "axes.titlesize": 10, "axes.linewidth": 0.8, "axes.labelcolor": INK,
                         "text.color": INK, "svg.fonttype": "none", "pdf.fonttype": 42})
    args.output.mkdir(parents=True, exist_ok=False)
    if args.stats:
        condition_figures(args.stats, args.output, args.scope)
    if args.predictions:
        predictor_figures(args.predictions, args.output, args.model, args.scope)
    ablation_figure({key: getattr(args, key) for key in ("a1", "a2", "a3") if getattr(args, key)},
                    args.output, args.scope)
    if args.external:
        external_figures(args.external, args.output, args.scope)
    if args.tree_shap:
        attribution_figure(args.tree_shap, args.output, args.scope)


if __name__ == "__main__":
    cli()
