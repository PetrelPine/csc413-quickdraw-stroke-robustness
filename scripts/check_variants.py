"""
Checks for qdrobust/variants.py.

Usage:
    python scripts/check_variants.py [--n 200]

Hand-made drawings first, then real test drawings: training views must be deterministic,
paired across the duplication and boundary conditions, refreshed each epoch and mixed at
roughly MIX_PROB; evaluation masks must be nested in q, shared across calls, and hit the
requested selection rate.
"""

import argparse

import _path # noqa: F401
import numpy as np
from qdrobust import config
from qdrobust.data import load_split
from qdrobust.transforms import (
    canonicalize, drawn_segments, eligible_points, same_sequence
)
from qdrobust.variants import eval_masks, eval_pairs, prepare_input, train_view

SEED = config.SEEDS[0]
EPOCHS = range(5)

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

def drawing(strokes: list[list[tuple[int, int]]]) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert [[(x, y), ...], ...] to (points, ends), where ends is a bool array
    with one entry per point, True at the last point of each stroke.

    Args:
        strokes: list of strokes, each stroke is a list of (x, y) tuples
    Returns:
        A tuple (points, ends) where points is a numpy array of shape (N, 2) and
        ends is a boolean array of shape (N,)

    Example:
        drawing([[(0, 0), (1, 1)], [(2, 2)]]) returns points [[0, 0], [1, 1], [2, 2]]
        and ends [False, True, True].
    """

    points = np.array([p for s in strokes for p in s], dtype=np.int64)
    ends = np.array([i == len(s) - 1 for s in strokes for i in range(len(s))])
    return points, ends

def hand_made_checks() -> None:
    """
    Hand-made checks for qdrobust/variants.py.

    Tiny drawings with known answers: drawings with no eligible point, unknown conditions,
    and a long stroke that is transformed in some epochs and left alone in others.
    """

    # a drawing with no eligible point is unchanged under every condition and epoch
    points, ends = drawing([[(1, 1), (3, 1)]])
    for condition in config.CONDITIONS:
        for epoch in range(3):
            view = train_view(points, ends, condition, SEED, epoch, 0)
            check(same_sequence(view, (points, ends)),
                  "no eligible", f"{condition}, epoch {epoch}: drawing changed")
        check(same_sequence(prepare_input(points, ends, condition), (points, ends)),
              "no eligible", f"prepare_input changed the drawing for {condition}")

    # ...and has empty evaluation masks
    masks = eval_masks(ends, 0, 0.5)
    check(len(masks) == config.EVAL_REPLICATES and all(len(J) == 0 for J in masks),
          "no eligible", "evaluation masks should all be empty")

    # unknown conditions are rejected
    try:
        train_view(points, ends, "bogus", SEED, 0, 0)
    except ValueError:
        pass
    else:
        check(False, "condition", "unknown condition should raise ValueError")

    # ordinary and cnn return the input untouched; canonical returns C(U)
    points, ends = drawing([[(1, 1), (3, 1)], [(3, 1), (5, 1)]])
    for condition in ("ordinary", "cnn"):
        check(same_sequence(train_view(points, ends, condition, SEED, 0, 0), (points, ends)),
              condition, "view should be the original drawing")
    check(same_sequence(train_view(points, ends, "canonical", SEED, 0, 0),
                        canonicalize(points, ends)),
          "canonical", "view should be C(U)")
    check(same_sequence(prepare_input(points, ends, "canonical"), canonicalize(points, ends)),
          "canonical", "prepare_input should apply C")
    check(same_sequence(prepare_input(points, ends, "boundary"), (points, ends)),
          "prepare_input", "non-canonical conditions should not change the input")

    # a long stroke is transformed in some epochs and left alone in others
    points, ends = drawing([[(i, i) for i in range(60)]])
    for condition in ("duplication", "boundary"):
        lengths = [len(train_view(points, ends, condition, SEED, e, 0)[0]) for e in range(20)]
        check(any(n > len(points) for n in lengths),
              "mixture", f"{condition}: no epoch was transformed")
        check(any(n == len(points) for n in lengths),
              "mixture", f"{condition}: every epoch was transformed")

def real_data_checks(n: int) -> None:
    """
    Real-data checks for qdrobust/variants.py.

    Args:
        n: number of drawings to check
    """

    test = load_split("test")
    idx = np.random.default_rng(0).choice(len(test), size=n, replace=False)
    qs = sorted(config.EVAL_QS)

    changed, changed_fraction = [], []
    epoch_differs, long_drawings = 0, 0
    realized = {q: [] for q in qs if q < 1.0}
    replicates_differ, replicate_candidates = 0, 0

    for i in idx:
        i = int(i)
        d = test[i]
        U = (d.points, d.ends)
        eligible = eligible_points(d.ends)
        base_segments = drawn_segments(*U)
        base_canonical = canonicalize(*U)
        tag = f"key {d.key_id}"
        many = len(eligible) >= 20      # P(empty mask at q = 0.25) is below 0.4%

        # training views
        views = []
        for epoch in EPOCHS:
            dv = train_view(*U, "duplication", SEED, epoch, i)
            fv = train_view(*U, "boundary", SEED, epoch, i)
            check(same_sequence(dv, train_view(*U, "duplication", SEED, epoch, i)),
                  "train_view", f"{tag}: duplication view is not deterministic")
            check(same_sequence(fv, train_view(*U, "boundary", SEED, epoch, i)),
                  "train_view", f"{tag}: boundary view is not deterministic")

            # paired: same coin flip and mask, so same coordinates and flags differ at |J|
            added = len(dv[0]) - len(U[0])
            check(np.array_equal(dv[0], fv[0]),
                  "paired", f"{tag}, epoch {epoch}: coordinates differ between conditions")
            check(int((dv[1] != fv[1]).sum()) == added,
                  "paired", f"{tag}, epoch {epoch}: flags should differ at exactly |J| positions")
            check(0 <= added <= len(eligible),
                  "paired", f"{tag}, epoch {epoch}: bad number of added points")

            # the drawing itself never changes
            check(drawn_segments(*dv) == base_segments,
                  "segments", f"{tag}, epoch {epoch}: duplication view changed the drawing")
            check(drawn_segments(*fv) == base_segments,
                  "segments", f"{tag}, epoch {epoch}: boundary view changed the drawing")

            # the other conditions
            check(same_sequence(train_view(*U, "ordinary", SEED, epoch, i), U),
                  "ordinary", f"{tag}: ordinary view changed the drawing")
            check(same_sequence(train_view(*U, "cnn", SEED, epoch, i), U),
                  "cnn", f"{tag}: cnn view changed the drawing")
            check(same_sequence(train_view(*U, "canonical", SEED, epoch, i), base_canonical),
                  "canonical", f"{tag}: canonical view is not C(U)")
            views.append(dv)

            if many:
                changed.append(added > 0)
                if added > 0:
                    changed_fraction.append(added / len(eligible))

        if many:
            long_drawings += 1
            epoch_differs += any(not same_sequence(views[0], v) for v in views[1:])

        # evaluation masks
        masks = {q: eval_masks(d.ends, i, q) for q in qs}
        for q in qs:
            again = eval_masks(d.ends, i, q)
            check(len(again) == len(masks[q]) and
                  all(np.array_equal(a, b) for a, b in zip(masks[q], again)),
                  "eval_masks", f"{tag}, q={q:.2f}: masks are not deterministic")
            if q >= 1.0:
                check(len(masks[q]) == 1 and np.array_equal(masks[q][0], eligible),
                      "eval_masks", f"{tag}: q=1.0 should give one mask with every eligible point")
            else:
                check(len(masks[q]) == config.EVAL_REPLICATES,
                      "eval_masks", f"{tag}, q={q:.2f}: wrong number of replicates")
                if len(eligible):
                    realized[q].append(np.mean([len(J) / len(eligible) for J in masks[q]]))

        # masks are nested in q, replicate by replicate
        for lo, hi in zip(qs[:-1], qs[1:]):
            for r, J_lo in enumerate(masks[lo]):
                J_hi = masks[hi][r] if hi < 1.0 else masks[hi][0]
                check(set(J_lo.tolist()) <= set(J_hi.tolist()),
                      "nested", f"{tag}: mask at q={lo:.2f} not inside mask at q={hi:.2f}, "
                                f"replicate {r}")

        # replicates are independent draws
        if many:
            replicate_candidates += 1
            ms = masks[0.5]
            replicates_differ += any(not np.array_equal(ms[0], m) for m in ms[1:])

        # paired evaluation variants
        for q in qs:
            for J, D, F in eval_pairs(*U, i, q):
                check(np.array_equal(D[0], F[0]) and len(D[0]) == len(U[0]) + len(J),
                      "eval_pairs", f"{tag}, q={q:.2f}: D and F coordinates or lengths differ")
                check(int((D[1] != F[1]).sum()) == len(J),
                      "eval_pairs", f"{tag}, q={q:.2f}: flags should differ at |J| positions")
                check(drawn_segments(*D) == base_segments and drawn_segments(*F) == base_segments,
                      "eval_pairs", f"{tag}, q={q:.2f}: variants changed the drawing")
                check(same_sequence(canonicalize(*D), base_canonical) and
                      same_sequence(canonicalize(*F), base_canonical),
                      "eval_pairs", f"{tag}, q={q:.2f}: C(D) or C(F) differs from C(U)")

    # aggregate statistics
    if len(changed) >= 50:
        rate = float(np.mean(changed))
        check(0.4 <= rate <= 0.6,
              "mixture", f"transformed fraction {rate:.3f} is not near {config.MIX_PROB}")
        fraction = float(np.mean(changed_fraction))
        check(0.2 <= fraction <= 0.3,
              "train q", f"selected fraction {fraction:.3f} is not near {config.TRAIN_Q}")
        print(f"    Training views: transformed {rate:.3f} of the time, "
              f"{fraction:.3f} of eligible points selected.")

    check(long_drawings == 0 or epoch_differs > 0.9 * long_drawings,
          "epochs", "masks are not refreshed across epochs")

    for q, values in realized.items():
        mean = float(np.mean(values))
        check(abs(mean - q) < 0.05,
              "eval q", f"realized selection rate {mean:.3f} is not near q={q:.2f}")
        print(f"    Evaluation q={q:.2f}: mean selected fraction {mean:.3f}.")

    check(replicate_candidates == 0 or replicates_differ > 0.9 * replicate_candidates,
          "replicates", "evaluation replicates are not independent")

    print(f"{n} test drawings checked: all ok.")

def main() -> None:
    """
    Run the hand-made checks and the real-data checks.
    """
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--n", type=int, default=200, help="Number of drawings to check")
    args = arg.parse_args()

    hand_made_checks()
    print("Hand-made checks passed.")
    real_data_checks(args.n)
    print("Real-data checks passed.")
    print("All checks passed.")


if __name__ == "__main__":
    main()
