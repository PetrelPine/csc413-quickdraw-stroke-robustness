"""
Checks for qdrobust/evaluate.py.

Usage:
    python scripts/check_evaluate.py [--n 64]

Hand-made predictions with known metric values first, then the prediction pipeline on real
validation drawings with untrained models: canonical and CNN inputs must not react to added
boundaries, so their clean, D and F predictions have to be identical.
"""

import argparse

import _path  # noqa: F401
import numpy as np
import torch
from qdrobust import config
from qdrobust.data import load_split
from qdrobust.evaluate import (
    build_variants, macro_f1, new_error_rate, predict_run, q_key, run_metrics, summarize_seeds
)
from qdrobust.training import RunSettings, build_model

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

def hand_made_checks() -> None:
    """
    Hand-made checks for qdrobust/evaluate.py.

    Metrics on tiny arrays whose values are worked out by hand.
    """

    label = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 1, 1])

    # class 0: tp 1, predicted 1, true 2 -> 2/3; class 1: tp 2, predicted 3, true 2 -> 4/5
    check(np.isclose(macro_f1(pred, label, 2), (2 / 3 + 4 / 5) / 2),
          "macro_f1", "wrong value")

    # the clean predictions are correct on drawings 0, 1 and 2
    clean = np.array([0, 0, 1, 0])
    check(np.isclose(new_error_rate(clean, pred, label), 1 / 3),
          "new_error_rate", "wrong value")
    check(np.isnan(new_error_rate(1 - label, pred, label)),
          "new_error_rate", "should be undefined when nothing was originally correct")

    # two replicates, where 1 of the 8 F predictions differs from D, clean and the label
    preds = {"label": label, "clean": label}
    for q in config.EVAL_QS:
        preds[q_key("D", q)] = np.stack([label, label])
        preds[q_key("F", q)] = np.stack([label, pred])
        preds[q_key("n_split", q)] = np.array([[0, 1, 2, 3], [0, 1, 2, 3]])
    m = run_metrics(preds)
    check(np.isclose(m["q0.10/B"], 1 / 8), "B", "wrong value")
    check(np.isclose(m["q0.10/F/accuracy"], 7 / 8), "accuracy", "not averaged over replicates")
    check(np.isclose(m["q0.10/F/accuracy_drop"], 1 / 8), "accuracy_drop", "wrong value")
    check(np.isclose(m["q0.10/F/flip_rate"], 1 / 8), "flip_rate", "wrong value")
    check(np.isclose(m["q0.10/unchanged_fraction"], 1 / 4), "unchanged", "wrong value")

    # sample standard deviation across seeds
    s = summarize_seeds([{"x": 1.0}, {"x": 2.0}, {"x": 3.0}])["x"]
    check(s["mean"] == 2.0 and s["std"] == 1.0 and s["n"] == 3,
          "summarize", "wrong mean or sample standard deviation")

def real_data_checks(n: int) -> None:
    """
    Real-data checks for qdrobust/evaluate.py, using untrained models.

    Args:
        n: number of drawings to check
    """

    drawings = load_split("val")[:n]
    variants = build_variants(drawings)
    for q, v in variants.items():
        expected = 1 if q >= 1.0 else config.EVAL_REPLICATES
        check(v["n_split"].shape == (expected, len(drawings)),
              "variants", f"q={q:.2f}: wrong shape")

    for condition in config.CONDITIONS:
        torch.manual_seed(0)
        model = build_model(RunSettings(condition, 16, config.LR, config.DROPOUT)).eval()
        preds = predict_run(model, condition, drawings, variants, "cpu")
        for q in config.EVAL_QS:
            D, F = preds[q_key("D", q)], preds[q_key("F", q)]
            check(D.shape == F.shape == preds[q_key("n_split", q)].shape,
                  "shapes", f"{condition}, q={q:.2f}: wrong shape")
            if condition in ("canonical", "cnn"):
                check((D == preds["clean"]).all() and (F == preds["clean"]).all(),
                      "invariance",
                      f"{condition}, q={q:.2f}: predictions changed with boundaries")
        print(f"    {condition}: ok")

    print(f"{len(drawings)} validation drawings checked: all ok.")

def main() -> None:
    """
    Run the hand-made checks and the real-data checks.
    """
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--n", type=int, default=64, help="Number of drawings to check")
    args = arg.parse_args()

    torch.set_num_threads(2)
    hand_made_checks()
    print("Hand-made checks passed.")
    real_data_checks(args.n)
    print("Real-data checks passed.")
    print("All checks passed.")


if __name__ == "__main__":
    main()
