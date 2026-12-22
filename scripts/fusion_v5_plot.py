"""Generate the fifth-round comparison from aggregate CSVs."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def draw(folder):
    df = pd.read_csv(folder/"fusion_v5_metrics.csv").set_index(["stage", "cohort", "model"])
    cases = [("spectra", "baseline", "L0 + DSP37"),
             ("bands", "band_stack", "Five-band fusion"),
             ("adv", "adv_stack", "Adversarial fusion"),
             ("spectra", "spectral_only", "Spectral DSP only"),
             ("spectra", "spectral_stack", "Learned fusion"),
             ("spectra", "spectral_stack_avg", "Equal-weight fusion")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.3), sharey=True)
    fig.subplots_adjust(top=.74, left=.185, right=.985, bottom=.2, wspace=.10)
    for ax, (key, title, lim) in zip(axes, [
            ("full", "Unseen speakers", (58, 81)), ("crossed", "Unseen speakers + prompts", (58, 81)),
            ("cold", "Cold subset", (46, 77))]):
        ax.set_xlim(*lim)
        ax.set_ylim(5.5, -.5)
        ax.set_title(title, fontsize=11, loc="left", pad=12, weight="bold")
        ax.axvline(70, color="#b55a27", linestyle="--", linewidth=1.1)
        ax.set_yticks(np.arange(6), [v[2] for v in cases], fontsize=11)
        ax.set_xticks([50, 55, 60, 65, 70] if key=="cold" else [60, 65, 70, 75])
        for i, (stage, name, _) in enumerate(cases):
            idx = ("crossed", "full", name) if key == "crossed" else (stage, key, name)
            if idx not in df.index:
                ax.text(lim[0]+2, i, "Not tested", va="center", color="#718393", fontsize=9)
                continue
            r = df.loc[idx]
            color = "#007567" if i >= 3 else "#315f8c"
            ax.hlines(i, r.lower_pct, r.upper_pct, color=color, lw=1.8)
            ax.scatter(r.BA_pct, i, s=46, color=color, zorder=3)
            ax.text(lim[1]-.2, i, f"{r.BA_pct:.2f}", va="center", ha="right", weight="bold", color=color)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", lw=.6, color="#e5eaf0")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    fig.text(.026, .90, "TAME Pain    /    Balanced accuracy (%)", fontsize=19, weight="bold", color="#183549")
    fig.text(.026, .825, "46 speakers, 3,542 utterances   ·   Cold subset: 20 speakers, 772 utterances   ·   NRS ≥ 4",
             fontsize=11, color="#465e72")
    fig.text(.026, .055, "Bars show unadjusted 95% intervals from 2,000 speaker resamples. The dashed line marks 70%.",
             fontsize=10, color="#465e72")
    fig.savefig(folder/"figures/fusion_v5.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    draw(Path("docs"))
