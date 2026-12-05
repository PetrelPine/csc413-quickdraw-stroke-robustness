"""Test accuracy by category, point-count bin and stroke-count bin.

Usage:
    python scripts/breakdown.py
Reads results/predictions/test/*.npz and writes results/breakdown_test.md.
"""

import json

import _path  # noqa: F401
import numpy as np
from qdrobust import config
from qdrobust.evaluate import q_key

QS = [None, 0.25, 1.00]    # None = original drawings, otherwise F_J(U) at rate q


def load_predictions(condition: str, seed: int) -> dict:
    path = config.RESULTS_DIR / "predictions" / "test" / f"{condition}_seed{seed}.npz"
    return dict(np.load(path))


def make_groups(p: dict) -> dict[str, np.ndarray]:
    """Group name -> bool mask over the test drawings (bins use the original drawing)."""
    groups = {name: p["label"] == i for i, name in enumerate(config.CATEGORIES)}
    for unit, values, bins in [("points", p["n_points"], config.POINT_BINS),
                               ("strokes", p["n_strokes"], config.STROKE_BINS)]:
        for low, high in bins:
            name = f"{low}+ {unit}" if high is None else f"{low}-{high} {unit}"
            groups[name] = (values >= low) & (values <= (high or np.inf))
    return groups


def correct(p: dict, q: float | None) -> np.ndarray:
    """Share of mask replicates predicted correctly, per drawing."""
    if q is None:
        return (p["clean"] == p["label"]).astype(float)
    return (p[q_key("F", q)] == p["label"]).mean(axis=0)


def main():
    summary = json.loads((config.RESULTS_DIR / "eval_test.json").read_text())["summary"]
    preds = {c: [load_predictions(c, s) for s in config.SEEDS] for c in config.CONDITIONS}
    groups = make_groups(preds["ordinary"][0])

    lines = ["# Accuracy by group on 5000 test drawings", "",
             "Percentages; mean ± sample standard deviation across seeds."]
    for q in QS:
        scores = {c: np.array([correct(p, q) for p in preds[c]]) for c in config.CONDITIONS}
        key = "clean/accuracy" if q is None else f"q{q:.2f}/F/accuracy"
        for c in config.CONDITIONS:
            if not np.isclose(scores[c].mean(), summary[c][key]["mean"]):
                raise SystemExit(f"FAILED: {c} {key} does not match eval_test.json")

        title = "Original drawings" if q is None else f"Added boundaries, q = {q:.2f}"
        lines += ["", f"## {title}", "", "| Group | n | " + " | ".join(config.CONDITIONS) + " |",
                  "|---|---:|" + "---:|" * len(config.CONDITIONS)]
        for name, mask in groups.items():
            cells = []
            for c in config.CONDITIONS:
                acc = 100 * scores[c][:, mask].mean(axis=1)    # one accuracy per seed
                cells.append(f"{acc.mean():.1f} ± {acc.std(ddof=1):.1f}")
            lines.append(f"| {name} | {mask.sum()} | " + " | ".join(cells) + " |")

    text = "\n".join(lines) + "\n"
    (config.RESULTS_DIR / "breakdown_test.md").write_text(text, encoding="utf-8")
    print("Wrote results/breakdown_test.md")


if __name__ == "__main__":
    main()
