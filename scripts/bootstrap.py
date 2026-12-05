"""Paired 95% bootstrap intervals for differences between conditions on the test set.

Usage:
    python scripts/bootstrap.py
Reads results/predictions/test/*.npz and writes results/bootstrap_test.md.
"""

import json

import _path  # noqa: F401
import numpy as np
from qdrobust import config
from qdrobust.evaluate import q_key

RESAMPLES = 10_000

# (metric, condition A, condition B): the difference reported is A - B.
COMPARISONS = [
    ("F/accuracy", "boundary", "duplication"),   # main comparison
    ("F/accuracy", "boundary", "ordinary"),
    ("F/accuracy", "boundary", "canonical"),
    ("D/accuracy", "boundary", "duplication"),
    ("B", "boundary", "duplication"),
]


def drawing_scores(condition: str, metric: str, q: float) -> np.ndarray:
    """One score per test drawing, averaged over mask replicates and seeds: (5000,)."""
    scores = []
    for seed in config.SEEDS:
        p = np.load(config.RESULTS_DIR / "predictions" / "test" / f"{condition}_seed{seed}.npz")
        if metric == "clean/accuracy":
            scores.append(p["clean"] == p["label"])
        elif metric == "B":
            scores.append((p[q_key("D", q)] != p[q_key("F", q)]).mean(axis=0))
        else:
            kind = metric[0]             # "D" or "F"
            scores.append((p[q_key(kind, q)] == p["label"]).mean(axis=0))
    return np.mean(scores, axis=0)


def bootstrap_interval(diff: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """95% interval for the mean of per-drawing differences, resampling whole drawings."""
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = [diff[rng.integers(0, n, size=n)].mean() for _ in range(RESAMPLES)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def main():
    summary = json.loads((config.RESULTS_DIR / "eval_test.json").read_text())["summary"]
    rows = [("clean/accuracy", "boundary", "ordinary", None),
            ("clean/accuracy", "boundary", "duplication", None)]
    rows += [(m, a, b, q) for m, a, b in COMPARISONS for q in config.EVAL_QS]

    lines = ["# Paired bootstrap on 5000 test drawings", "",
             "Difference A - B in percentage points, averaged over seeds and mask replicates.",
             f"95% percentile intervals from {RESAMPLES:,} resamples of the original drawings.", "",
             "| Metric | q | A | B | A - B | 95% interval |", "|---|---:|---|---|---:|---:|"]
    for metric, a, b, q in rows:
        diff = drawing_scores(a, metric, q) - drawing_scores(b, metric, q)
        key = metric if q is None else f"q{q:.2f}/{metric}"
        expected = summary[a][key]["mean"] - summary[b][key]["mean"]
        if not np.isclose(diff.mean(), expected):
            raise SystemExit(f"FAILED: {key} {a} - {b} does not match eval_test.json")
        low, high = bootstrap_interval(diff)
        lines.append(f"| {metric} | {'-' if q is None else f'{q:.2f}'} | {a} | {b} "
                     f"| {100 * diff.mean():+.2f} | [{100 * low:+.2f}, {100 * high:+.2f}] |")

    text = "\n".join(lines) + "\n"
    (config.RESULTS_DIR / "bootstrap_test.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
