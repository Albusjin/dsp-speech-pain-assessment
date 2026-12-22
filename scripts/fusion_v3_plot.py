"""Plot the aggregate V3 receipt, without access to individual predictions."""
import matplotlib.pyplot as plt
import numpy as np


def draw(report, dest):
    order = ["ssl", "baseline", "replace_formants", "relative", "contour", "dsp_plus",
             "delta", "peak", "dynamic", "joint_no_dsp", "joint", "lowpass_ssl", "lowpass",
             "dual_band", "adv_only", "emotion", "emotion_dsp", "add_adv", "add_emotion", "joint_emotion"]
    labels = ["Wav2Vec2 L0", "L0 + DSP37  (baseline)", "Replace F1–3 with ratios",
              "+ formant ratios", "+ DSP contours", "+ ratios and contours",
              "+ L0 half difference", "+ L0 upper tail", "+ both L0 dynamics",
              "L0 + dynamics, no DSP", "Joint  (primary)", "Low-pass L0", "Low-pass L0 + DSP37",
              "Both bands + DSP37", "Arousal / dominance / valence", "Emotion embedding",
              "Emotion embedding + DSP37", "+ emotion scores", "+ emotion embedding",
              "Joint + emotion embedding"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 8.8), sharey=True)
    fig.subplots_adjust(left=.246, right=.985, top=.87, bottom=.12, wspace=.1)
    for ax, key, title in zip(axes, ("full", "cold"), ("All speakers", "Cold subset")):
        info = report[key]
        scores = {r["model"]: r["BA"] for r in info["metrics"]}
        pairs = {r["model"]: r for r in info["contrasts"] if r["reference"] == "baseline"}
        items = [k for k in order if k in scores]
        base = 100*scores["baseline"]
        y = np.arange(len(items))
        lo = [100*pairs[k]["low"] for k in pairs]
        hi = [100*pairs[k]["high"] for k in pairs]
        xmin, xmax = min(-1., min(lo))-.8, max(1., max(hi))+.8
        span = xmax-xmin
        ax.set_xlim(xmin, xmax+.24*span)
        ax.set_ylim(len(y)-.5, -.5)
        ax.set_yticks(y, labels[:len(y)], fontsize=10)
        ax.set_title(f"{title}    /    n = {info['n_pids']}    /    baseline {base:.2f}%",
                     loc="left", fontsize=12, pad=15)
        ax.axvline(0, color="#53687a", lw=1, ls="--")
        for i, k in enumerate(items):
            c = "#087861" if k == "joint" else "#315f8c"
            if k in ("joint", "baseline"):
                ax.axhspan(i-.48, i+.48, color="#dcf2e9" if k == "joint" else "#edf2f6", zorder=-2)
            if k in pairs:
                d = pairs[k]
                ax.plot([100*d["low"], 100*d["high"]], [i, i], lw=1.7, color=c)
                ax.scatter(100*d["delta"], i, color=c, s=34, zorder=3)
            ax.text(xmax+.21*span, i, f"{scores[k]:.2%}", va="center", ha="right",
                    fontsize=10, weight="bold" if k in ("joint", "baseline") else "normal", color=c)
        ticks = ax.get_xticks()
        ax.set_xticks(ticks[(ticks >= xmin) & (ticks <= xmax)])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=6)
        ax.set_xlabel("BA change vs. baseline (percentage points)", labelpad=9)
        main = pairs["joint"]
        print(title, "joint", f"{scores['joint']:.2%}",
              "delta %+.2f pp [%+.2f, %+.2f]" % tuple(100*main[t] for t in ("delta", "low", "high")))
    fig.text(.025, .952, "TAME Pain   /   Can within-utterance changes improve prediction?",
             fontsize=17, weight="bold", color="#183549")
    fig.text(.025, .023, "Dots and bars show paired BA changes and unadjusted 95% intervals (2,000 speaker resamples)."
             "   Right columns show absolute BA.", fontsize=10, color="#456075")
    fig.savefig(dest/"comparison.png", dpi=160)
    plt.show()
    plt.close(fig)


if __name__ == "__main__" and "report" not in globals():
    import json
    import sys
    from pathlib import Path
    folder = Path(sys.argv[1])
    draw(json.loads((folder/"receipt.json").read_text(encoding="utf8")), folder)
