"""Main result figure: test accuracy against the selection rate q.

Usage:
    python scripts/plot_results.py
Reads results/eval_test.json and writes figures/accuracy_vs_q.png.
"""

import json

import _path  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8})   # figures are drawn at the paper's 5.5 in text width
from qdrobust import config

# condition: (label, color, marker, line style); the two invariant references are dashed
STYLES = {
    "boundary": ("Boundary augmentation", "#257de0", "o", "-"),
    "ordinary": ("Ordinary LSTM", "#f47230", "s", "-"),
    "duplication": ("Duplication augmentation", "#00b894", "^", "-"),
    "canonical": ("Canonical preprocessing", "#222222", "", "--"),
    "cnn": ("Raster CNN", "#888888", "", ":"),
}
PANELS = [("F", "Strokes split at selected points"),
          ("D", "Points duplicated, no split (control)")]


def main():
    summary = json.loads((config.RESULTS_DIR / "eval_test.json").read_text())["summary"]
    qs = [0.0] + config.EVAL_QS       # q = 0 is the original drawing
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.9), sharey=True, layout="constrained")
    for ax, (kind, title) in zip(axes, PANELS):
        for condition, (label, color, marker, line) in STYLES.items():
            entries = [summary[condition]["clean/accuracy"]]
            entries += [summary[condition][f"q{q:.2f}/{kind}/accuracy"] for q in config.EVAL_QS]
            ax.errorbar(qs, [100 * e["mean"] for e in entries],
                        yerr=[100 * e["std"] for e in entries], label=label, color=color,
                        marker=marker, linestyle=line, ms=4, lw=1.5, elinewidth=0.8, capsize=1.5)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("Selection rate q")
        ax.set_xticks(qs, [f"{q:g}" for q in qs])
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Test accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(config.FIGURES_DIR / "accuracy_vs_q.png", dpi=200, bbox_inches="tight")
    print("Wrote figures/accuracy_vs_q.png")


if __name__ == "__main__":
    main()
