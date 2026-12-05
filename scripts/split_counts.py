"""
Table of realized split counts and unchanged-drawing fractions on an evaluated split.

Usage:
    python scripts/split_counts.py [--split val|test]

Reads results/eval_<split>.json and writes results/split_counts_<split>.md. The masks are
shared by every model and seed, so these statistics must agree across all runs.
"""

import argparse
import json

import _path  # noqa: F401
import numpy as np
from qdrobust import config

def check(condition: bool, name: str, message: str) -> None:
    """
    Check a condition and raise an error with a message if it fails.

    Args:
        condition: The condition to check.
        name: The name of the check being performed.
        message: The error message to display if the check fails.
    """

    if not condition:
        raise SystemExit(f"Check {name} failed: {message}")

def shared_value(per_seed: dict, key: str) -> float:
    """
    Read a mask statistic that every run has to agree on.

    Args:
        per_seed: the "per_seed" entry of an eval JSON file, {condition: {seed: metrics}}.
        key: metric name, e.g. "q0.25/mean_splits".
    Returns:
        The common value.
    """

    values = [metrics[key] for seeds in per_seed.values() for metrics in seeds.values()]
    check(np.allclose(values, values[0]), "shared masks", f"{key} differs between runs")
    return values[0]

def main() -> None:
    """
    Write the split-count table for one split.
    """
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--split", choices=["val", "test"], default="test", help="Split to report")
    args = arg.parse_args()

    path = config.RESULTS_DIR / f"eval_{args.split}.json"
    report = json.loads(path.read_text(encoding="utf-8"))

    lines = [
        f"# Realized splits on {report['count']} {args.split} drawings",
        "",
        "Averaged over drawings and mask replicates (one replicate at q = 1). The same masks",
        "are used by every model and seed. An unchanged drawing had no point selected.",
        "",
        "| q | Mean splits per drawing | Unchanged drawings |",
        "|---:|---:|---:|",
    ]
    for q in config.EVAL_QS:
        splits = shared_value(report["per_seed"], f"q{q:.2f}/mean_splits")
        unchanged = shared_value(report["per_seed"], f"q{q:.2f}/unchanged_fraction")
        lines.append(f"| {q:.2f} | {splits:.2f} | {100 * unchanged:.2f}% |")

    out = config.RESULTS_DIR / f"split_counts_{args.split}.md"
    text = "\n".join(lines) + "\n"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
