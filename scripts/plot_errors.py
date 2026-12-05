"""Confusion matrices and error examples on the test set.

Usage:
    python scripts/plot_errors.py
Writes figures/confusion_test.png and figures/error_examples.png.
"""

import _path  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qdrobust import config
from qdrobust.data import load_split
from qdrobust.evaluate import q_key
from qdrobust.transforms import points_to_strokes
from qdrobust.variants import eval_masks

EXAMPLE_Q = 0.25
EXAMPLE_SEED = config.SEEDS[0]
PANELS = [("Ordinary LSTM, original", "ordinary", "clean"),
          ("Ordinary LSTM, q = 1", "ordinary", q_key("F", 1.0)),
          ("Boundary augmentation, q = 1", "boundary", q_key("F", 1.0))]


def load_predictions(condition: str, seed: int) -> dict:
    path = config.RESULTS_DIR / "predictions" / "test" / f"{condition}_seed{seed}.npz"
    return dict(np.load(path))


def confusion(condition: str, key: str) -> np.ndarray:
    """Row-normalized confusion matrix in percent, pooled over seeds and replicates."""
    counts = np.zeros((config.NUM_CLASSES, config.NUM_CLASSES))
    for seed in config.SEEDS:
        p = load_predictions(condition, seed)
        for pred in np.atleast_2d(p[key]):
            np.add.at(counts, (p["label"], pred), 1)
    return 100 * counts / counts.sum(axis=1, keepdims=True)


def plot_confusion() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), sharey=True, layout="constrained")
    for ax, (title, condition, key) in zip(axes, PANELS):
        matrix = confusion(condition, key)
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100)
        for i, j in np.argwhere(matrix >= 5):    # label only the cells that matter
            ax.text(j, i, f"{matrix[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if matrix[i, j] > 55 else "#222222")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(config.NUM_CLASSES), config.CATEGORIES, rotation=90, fontsize=9)
        ax.set_yticks(range(config.NUM_CLASSES), config.CATEGORIES, fontsize=9)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    fig.colorbar(image, ax=axes, shrink=0.8, label="% of true category")
    fig.savefig(config.FIGURES_DIR / "confusion_test.png", dpi=200, bbox_inches="tight")


def plot_examples() -> None:
    """First drawing per category that only the added pen lifts break (clean and D correct)."""
    test = load_split("test")
    ordinary = load_predictions("ordinary", EXAMPLE_SEED)
    boundary = load_predictions("boundary", EXAMPLE_SEED)
    D, F = ordinary[q_key("D", EXAMPLE_Q)][0], ordinary[q_key("F", EXAMPLE_Q)][0]
    label = ordinary["label"]
    broken = (ordinary["clean"] == label) & (D == label) & (F != label)

    fig, axes = plt.subplots(2, 5, figsize=(10, 4.9), layout="constrained")
    for c, ax in enumerate(axes.flat):
        i = int(np.flatnonzero(broken & (label == c))[0])
        d = test[i]
        J = eval_masks(d.ends, i, EXAMPLE_Q)[0]
        if len(J) != ordinary[q_key("n_split", EXAMPLE_Q)][0, i]:
            raise SystemExit(f"FAILED: mask for drawing {i} does not match the predictions")
        for stroke in points_to_strokes(d.points, d.ends):
            ax.plot(stroke[:, 0], stroke[:, 1], color="#333333", lw=1.3)
        ax.plot(d.points[J, 0], d.points[J, 1], "o", color="#2a78d6", ms=4)
        ax.set_title(f"True: {config.CATEGORIES[c]}\n"
                     f"Ordinary: {config.CATEGORIES[F[i]]}\n"
                     f"Boundary aug.: "
                     f"{config.CATEGORIES[boundary[q_key('F', EXAMPLE_Q)][0, i]]}", fontsize=9)
        ax.set(xlim=(-8, 263), ylim=(263, -8), aspect="equal")
        ax.axis("off")
    fig.savefig(config.FIGURES_DIR / "error_examples.png", dpi=200, bbox_inches="tight")


def main():
    plot_confusion()
    plot_examples()
    print("Wrote figures/confusion_test.png and figures/error_examples.png")


if __name__ == "__main__":
    main()
