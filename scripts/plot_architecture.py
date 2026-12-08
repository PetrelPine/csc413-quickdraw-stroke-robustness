"""
Architecture diagram of the stroke-sequence LSTM and the raster CNN.

Usage:
    python scripts/plot_architecture.py

Writes figures/architecture.png. Parameter counts are read from the actual models in
qdrobust/lstm.py and qdrobust/cnn.py, so the figure stays in sync with the code.
"""

import _path  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from qdrobust import config
from qdrobust.cnn import RasterCNN
from qdrobust.lstm import StrokeLSTM

INK = "black"
SEQ = "white"
RASTER = "white"
OUT = "white"
BOX_W, BOX_H = 1.45, 0.95


def count(module) -> int:
    """
    Number of trainable parameters in a module.

    Args:
        module: a torch module.
    Returns:
        The number of trainable parameters.
    """

    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def lstm_counts() -> dict:
    """
    Trainable parameters of each StrokeLSTM part.

    Returns:
        {"layer1": ..., "layer2": ..., "head": ..., "total": ...}
    """

    model = StrokeLSTM()
    layer = {0: 0, 1: 0}
    for name, p in model.lstm.named_parameters():
        layer[int(name[-1])] += p.numel()      # weight_ih_l0, bias_hh_l1, ...
    return {"layer1": layer[0], "layer2": layer[1], "head": count(model.head),
            "total": count(model)}


def cnn_counts() -> dict:
    """
    Trainable parameters of each RasterCNN part.

    Returns:
        {"conv1": ..., "conv2": ..., "conv3": ..., "head": ..., "total": ...}
    """

    model = RasterCNN()
    return {"conv1": count(model.conv1), "conv2": count(model.conv2),
            "conv3": count(model.conv3), "head": count(model.linear), "total": count(model)}


def box(ax, x: float, y: float, title: str, body: str, shape: str, color: str) -> None:
    """
    Draw one block of the diagram centered at (x, y).

    Args:
        ax: the axes to draw on.
        x, y: center of the box.
        title: bold first line.
        body: smaller lines under the title.
        shape: tensor shape leaving the block, printed under the box.
        color: fill color.
    """

    ax.add_patch(FancyBboxPatch((x - BOX_W / 2, y - BOX_H / 2), BOX_W, BOX_H,
                                boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec=INK, lw=1.0))
    ax.text(x, y + 0.2, title, ha="center", va="center", fontsize=8.5, weight="bold", color=INK)
    ax.text(x, y - 0.13, body, ha="center", va="center", fontsize=7.2, color=INK, linespacing=1.3)
    ax.text(x, y - BOX_H / 2 - 0.15, shape, ha="center", va="top", fontsize=7.2,
            color=INK, family="monospace")


def arrow(ax, x0: float, x1: float, y: float, label: str = "") -> None:
    """
    Draw a horizontal arrow between two neighboring boxes, with an optional label above it.

    Args:
        ax: the axes to draw on.
        x0, x1: centers of the boxes it connects.
        y: height of the row.
        label: text above the arrow, e.g. "dropout".
    """

    ax.add_patch(FancyArrowPatch((x0 + BOX_W / 2, y), (x1 - BOX_W / 2, y),
                                 arrowstyle="-|>", mutation_scale=10, color=INK, lw=1.0))
    if label:
        ax.text((x0 + x1) / 2, y + 0.08, label, ha="center", va="bottom", fontsize=6.3,
                color=INK, style="italic")


def recurrence(ax, x: float, y: float) -> None:
    """
    Draw a loop over an LSTM box to show that it repeats for t = 1, ..., T.

    Args:
        ax: the axes to draw on.
        x, y: center of the LSTM box.
    """

    ax.add_patch(FancyArrowPatch((x + 0.3, y + BOX_H / 2), (x - 0.3, y + BOX_H / 2),
                                 connectionstyle="arc3,rad=0.9", arrowstyle="-|>",
                                 mutation_scale=8, color=INK, lw=0.9))
    ax.text(x, y + BOX_H / 2 + 0.33, r"$(h_t, c_t)$, $t = 1, \ldots, T$", ha="center",
            va="bottom", fontsize=6.5, color=INK)


def main() -> None:
    """
    Draw both models and save the figure.
    """

    lstm, cnn = lstm_counts(), cnn_counts()
    h, k = config.HIDDEN_SIZE, config.NUM_CLASSES
    p = config.DROPOUT

    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0.45, 5.45)
    ax.axis("off")
    xs = [0.85 + 1.96 * i for i in range(6)]
    drop = f"dropout\n{p:g}"

    # (a) stroke-sequence LSTM
    y = 3.85
    ax.text(0.15, 5.3, f"(a) Stroke-sequence LSTM ({lstm['total']:,} parameters)",
            fontsize=9.5, weight="bold", color=INK)
    box(ax, xs[0], y, "Drawing", "points $(x_t, y_t)$", "T points", SEQ)
    box(ax, xs[1], y, "Encode", r"$\Delta x/255,\ \Delta y/255$" "\nstroke-end flag $b_t$",
        "T × 3", SEQ)
    box(ax, xs[2], y, "LSTM layer 1", f"3 → {h}\n{lstm['layer1']:,} params", f"T × {h}", SEQ)
    box(ax, xs[3], y, "LSTM layer 2", f"{h} → {h}\n{lstm['layer2']:,} params", f"T × {h}", SEQ)
    box(ax, xs[4], y, "Last state $h_T$", "last valid step", f"{h}", SEQ)
    box(ax, xs[5], y, "Linear head", f"{h} → {k} logits\n{lstm['head']:,} params", f"{k}", OUT)
    arrow(ax, xs[0], xs[1], y)
    arrow(ax, xs[1], xs[2], y, "pad +\npack")
    arrow(ax, xs[2], xs[3], y, drop)
    arrow(ax, xs[3], xs[4], y)
    arrow(ax, xs[4], xs[5], y, drop)
    recurrence(ax, xs[2], y)
    recurrence(ax, xs[3], y)

    # (b) raster CNN
    y = 1.45
    ax.text(0.15, 2.5, f"(b) Raster CNN ({cnn['total']:,} parameters)",
            fontsize=9.5, weight="bold", color=INK)
    box(ax, xs[0], y, "Rasterize", "binary 256 × 256\n4 × 4 block average", "1 × 64 × 64", RASTER)
    box(ax, xs[1], y, "Conv 1 + pool", f"3 × 3, 1 → 32, ReLU\n{cnn['conv1']:,} params",
        "32 × 32 × 32", RASTER)
    box(ax, xs[2], y, "Conv 2 + pool", f"3 × 3, 32 → 64, ReLU\n{cnn['conv2']:,} params",
        "64 × 16 × 16", RASTER)
    box(ax, xs[3], y, "Conv 3", f"3 × 3, 64 → 128, ReLU\n{cnn['conv3']:,} params",
        "128 × 16 × 16", RASTER)
    box(ax, xs[4], y, "Avg. pool", "global mean", "128", RASTER)
    box(ax, xs[5], y, "Linear head", f"128 → {k} logits\n{cnn['head']:,} params", f"{k}", OUT)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, a, b, y, drop if b == xs[5] else "")

    out = config.FIGURES_DIR / "architecture.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"LSTM {lstm}\nCNN {cnn}\nWrote {out}")


if __name__ == "__main__":
    main()
