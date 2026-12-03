"""Plot a pilot selection file or individual main-run summary JSON files."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

# pylint: disable=unused-import
if not __package__:
    import _path  # add the repository root when run as a script


def plot(runs, title, output):
    fig, axes = plt.subplots(
        2,
        len(runs),
        figsize=(2.9 * len(runs) + 1.25, 5.4),
        sharex="col",
        sharey="row",
        squeeze=False,
    )
    colors = {"train": "#66788A", "val": "#126552"}
    for column, run in enumerate(runs):
        settings, rows = run["settings"], run["history"]
        epochs = [row["epoch"] for row in rows]
        for axis, metric in zip(axes[:, column], ("loss", "acc")):
            for split, style in (("train", "--"), ("val", "-")):
                values = [row[f"{split}_{metric}"] for row in rows]
                axis.plot(epochs, values, color=colors[split], linestyle=style, lw=1.9)
            best = next(row for row in rows if row["epoch"] == run["best_epoch"])
            axis.plot(
                best["epoch"],
                best[f"val_{metric}"],
                marker="o",
                color=colors["val"],
                ms=6,
                markeredgecolor="white",
            )
            axis.grid(axis="y", alpha=0.18)
            axis.spines[["top", "right"]].set_visible(False)
            axis.xaxis.set_major_locator(MaxNLocator(5, integer=True))
            axis.set_xlim(0.8, max(epochs) + 0.3)
        condition = settings["condition"]
        name = "CNN" if condition == "cnn" else condition.capitalize()
        axes[0, column].set_title(
            f"{name} · seed {settings['seed']}\n"
            f"LR {settings['lr']:g}   |   dropout {settings['dropout']:.2f}",
            loc="left",
            fontsize=10,
            pad=9,
        )
        axes[1, column].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Mean cross-entropy")
    axes[1, 0].set_ylabel("Accuracy")
    axes[1, 0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.suptitle(title, ha="left", x=0.065, fontsize=16, weight="bold")
    handles = [
        Line2D([], [], c=colors["train"], ls="--", label="Training"),
        Line2D([], [], c=colors["val"], label="Clean validation"),
        Line2D(
            [], [], c=colors["val"], marker="o", ls="", label="Lowest validation loss"
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads(path.read_text()) for path in args.inputs]
    pilot = len(reports) == 1 and "runs" in reports[0]
    if not pilot and any("runs" in r for r in reports):
        parser.error("Give one pilot file or one or more individual run summaries")
    plot(
        reports[0]["runs"] if pilot else reports,
        "Ordinary LSTM pilot" if pilot else "Training and clean validation",
        args.output,
    )


if __name__ == "__main__":
    main()
