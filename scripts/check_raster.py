"""Checks for qdrobust/raster.py.

Usage:
    python scripts/check_raster.py [--plot]
Hand-made drawings first, then real test drawings: the original, duplicated and
fragmented versions must give the same image.
"""

import argparse

import _path  # noqa: F401
import numpy as np
from qdrobust import config
from qdrobust.data import load_split
from qdrobust.raster import bresenham, draw_canvas, rasterize
from qdrobust.transforms import duplicate, eligible_points, fragment, item_rng, select_points


def check(condition, message):
    if not condition:
        raise SystemExit(f"FAILED: {message}")


def drawing(strokes):
    """List of strokes [[(x, y), ...], ...] -> (points, ends)."""
    points = np.array([p for s in strokes for p in s], dtype=np.int64)
    ends = np.array([i == len(s) - 1 for s in strokes for i in range(len(s))])
    return points, ends


def hand_made_checks():
    check(bresenham(0, 0, 5, 2) == [(0, 0), (1, 0), (2, 1), (3, 1), (4, 2), (5, 2)], "bresenham")

    # L shape (1,1) -> (5,1) -> (5,4), split / duplicated at (5,1): same 8 pixels.
    pts, ends = drawing([[(1, 1), (5, 1), (5, 4)]])
    canvas = draw_canvas(pts, ends)
    check(canvas.sum() == 8, "L shape")
    check(np.array_equal(canvas, draw_canvas(*fragment(pts, ends, [1]))), "fragment")
    check(np.array_equal(canvas, draw_canvas(*duplicate(pts, ends, [1]))), "duplicate")

    # Pen lift between (3,1) and (5,1), plus a single-point stroke at (7,4).
    canvas = draw_canvas(*drawing([[(1, 1), (3, 1)], [(5, 1), (5, 4)], [(7, 4)]]))
    check(canvas[1, 4] == 0, "line drawn across a pen lift")
    check(canvas[4, 7] == 1, "single-point stroke missing")

    img = rasterize(pts, ends)
    check(img.shape == (1, 64, 64) and img[0, 0, 0] == 3 / 16, "4 x 4 averaging")
    print("Hand-made checks OK")


def real_data_checks(n):
    test = load_split("test")
    idx = np.random.default_rng(0).choice(len(test), size=n, replace=False)
    for i in idx:
        d = test[i]
        base = rasterize(d.points, d.ends)
        elig = eligible_points(d.ends)
        uniforms = item_rng(config.EVAL_MASK_SEED, int(i)).random(len(elig))
        for q in config.EVAL_QS:
            J = select_points(elig, uniforms, q)
            check(np.array_equal(base, rasterize(*duplicate(d.points, d.ends, J))),
                  f"key_id {d.key_id}, q={q}: duplicate")
            check(np.array_equal(base, rasterize(*fragment(d.points, d.ends, J))),
                  f"key_id {d.key_id}, q={q}: fragment")
    print(f"{n} test drawings x {len(config.EVAL_QS)} q values: identical rasters OK")
    return test


def plot_examples(test):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, config.NUM_CLASSES, figsize=(15, 2))
    for c, ax in enumerate(axes):
        d = next(d for d in test if d.label == c)
        ax.imshow(rasterize(d.points, d.ends)[0], cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(config.CATEGORIES[c])
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "raster_examples.png", dpi=150)
    print("Saved figures/raster_examples.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=200, help="number of real test drawings")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    hand_made_checks()
    test = real_data_checks(args.n)
    if args.plot:
        plot_examples(test)
    print("All raster checks passed.")


if __name__ == "__main__":
    main()
