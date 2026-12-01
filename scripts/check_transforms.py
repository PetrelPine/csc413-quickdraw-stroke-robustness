"""
Checks for qdrobust/transforms.py.

Usage:
    python scripts/check_transforms.py [--n 200]

TODO
"""

import argparse

import _path  # noqa: F401
import numpy as np
from qdrobust.transforms import *
from qdrobust.data import load_split
from qdrobust.raster import rasterize
from qdrobust import config

def check(condition: bool, check: str, message: str):
    """
    Check a condition and raise an error with a message if it fails.
    """

    if not condition:
        raise SystemExit(f"Check {check} failed: {message}")

def drawing(strokes: list[list[tuple[int, int]]]) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert [[(x, y), ...], ...] to (points, ends), where ends is a bool array
    with one entry per point, True at the last point of each stroke.

    >>> drawing([[(0, 0), (1, 1)], [(2, 2)]])
    (array([[0, 0], [1, 1], [2, 2]]), array([False, True, True]))
    """

    points = np.array([p for s in strokes for p in s], dtype=np.int64)
    ends = np.array([i == len(s) - 1 for s in strokes for i in range(len(s))])
    return points, ends

def pts(*args: int) -> np.ndarray:
    """
    Convert a list of points [(x, y), ...] to a numpy array.
    
    >>> pts((0, 0), (1, 1), (2, 2))
    array([[0, 0], [1, 1], [2, 2]], dtype=np.int64)
    """
    return np.array(args, dtype=np.int64)

def hand_made_checks() -> None:
    """
    Hand-made checks for qdrobust/transforms.py. 

    Sanity checks for the drawing and pts functions.
    """
    
    # first, check that drawing and pts work as expected
    points, ends = drawing([[(0, 0), (1, 1)], [(2, 2)]])
    check(np.array_equal(points, pts((0, 0), (1, 1), (2, 2))),
          "drawing", "points do not match expected")
    check(np.array_equal(ends, np.array([False, True, True], dtype=np.bool_)),
          "drawing", "ends do not match expected")

    # fragment / duplicate on one L-shaped stroke, split at (5, 1)
    points, ends = drawing([[(1, 1), (5, 1), (5, 4)]])
    frag_points, frag_ends = fragment(points, ends, [1])
    dup_points, dup_ends = duplicate(points, ends, [1])
    expected = pts((1, 1), (5, 1), (5, 1), (5, 4))

    check(np.array_equal(frag_points, expected), 
          "fragment", "fragmented points do not match expected")
    check(np.array_equal(dup_points, expected), 
          "duplicated", "duplicated points do not match expected")
    check(np.array_equal(frag_ends, np.array([False, True, False, True], dtype=np.bool_)), 
          "fragment", "fragmented ends do not match expected")
    check(np.array_equal(dup_ends, np.array([False, False, False, True], dtype=np.bool_)),  
          "duplicated", "duplicated ends do not match expected")

    # eligible points: interior points of strokes, i.e. not the first or last point of a stroke
    _, ends = drawing([[(1, 1), (3, 1), (5, 1)]])
    eligible = eligible_points(ends)
    check(np.array_equal(eligible, np.array([1], dtype=np.int64)), 
          "eligible", "3-point stroke should have 1 eligible point (the middle one)")

    _, ends = drawing([[(1, 1), (3, 1)], [(5, 1), (7, 1)]])
    eligible = eligible_points(ends)
    check(np.array_equal(eligible, np.array([], dtype=np.int64)), 
          "eligible", "2-point strokes should have no eligible points")

    _, ends = drawing([[(1, 1), (3, 1), (5, 1)], [(7, 1), (9, 1), (11, 1)]])
    eligible = eligible_points(ends)
    check(np.array_equal(eligible, np.array([1, 4], dtype=np.int64)), 
          "eligible", "expected 2 eligible points (the middle ones)")

    _, ends = drawing([[(1, 1)]])
    check(eligible_points(ends).tolist() == [], 
          "eligible", "1-point stroke should have no eligible points")

    _, ends = drawing([[(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]])
    check(eligible_points(ends).tolist() == [1, 2, 3], 
          "eligible", "5-point stroke")

    _, ends = drawing([[(1, 1), (3, 1), (5, 1)], [(7, 1), (8, 1), (9, 1)]])
    check(eligible_points(ends).tolist() == [1, 4], 
          "eligible", "two 3-point strokes")

    _, ends = drawing([[(1, 1), (3, 1)], [(5, 1)], [(7, 1), (8, 1), (9, 1)]])
    check(eligible_points(ends).tolist() == [4], 
          "eligible", "mixed stroke lengths")

    # empty J leaves the drawing unchanged
    points, ends = drawing([[(1, 1), (5, 1), (5, 4)], [(7, 7)]])
    for f in (fragment, duplicate):
        check(same_sequence(f(points, ends, []), (points, ends)),
              "empty J", f"{f.__name__} with empty J changed the drawing")

    # canonicalize: strokes sharing an exact endpoint are joined
    cp, ce = canonicalize(*drawing([[(1, 1), (3, 1)], [(3, 1), (5, 1)]]))
    check(np.array_equal(cp, pts((1, 1), (3, 1), (5, 1))),
          "canonicalize", "joined strokes: points do not match expected")
    check(ce.tolist() == [False, False, True],
          "canonicalize", "joined strokes: ends do not match expected")

    # canonicalize: unequal endpoints are never joined
    cp, ce = canonicalize(*drawing([[(1, 1), (3, 1)], [(3, 2), (5, 2)]]))
    check(len(cp) == 4 and num_strokes(ce) == 2,
          "canonicalize", "strokes with unequal endpoints must not be joined")

    # canonicalize: a chain of strokes is joined repeatedly
    cp, ce = canonicalize(*drawing([[(0, 0), (1, 0)], [(1, 0), (2, 0)], [(2, 0), (3, 0)]]))
    check(len(cp) == 4 and num_strokes(ce) == 1,
          "canonicalize", "chain of three strokes should become one stroke")

    # canonicalize: consecutive duplicate coordinates inside a stroke collapse
    cp, ce = canonicalize(*drawing([[(2, 2), (2, 2), (4, 4)]]))
    check(np.array_equal(cp, pts((2, 2), (4, 4))),
          "canonicalize", "duplicate point inside a stroke should collapse")

    # canonicalize: idempotent
    for strokes in ([[(1, 1), (3, 1)], [(3, 1), (5, 1)]],
                    [[(0, 0), (1, 0)], [(1, 0), (2, 0)], [(2, 0), (3, 0)]],
                    [[(2, 2), (2, 2), (4, 4)]],
                    [[(1, 1), (5, 1), (5, 4)], [(7, 7)]]):
        once = canonicalize(*drawing(strokes))
        check(same_sequence(canonicalize(*once), once),
              "canonicalize", f"not idempotent on {strokes}")

    # F_J and C: splitting then canonicalizing recovers the canonical original
    points, ends = drawing([[(1, 1), (5, 1), (5, 4)]])
    check(same_sequence(canonicalize(*fragment(points, ends, [1])), canonicalize(points, ends)),
          "canonicalize", "C(F(U)) != C(U)")
    check(same_sequence(canonicalize(*duplicate(points, ends, [1])), canonicalize(points, ends)),
          "canonicalize", "C(D(U)) != C(U)")

def real_data_checks(n: int) -> None:
    """
    Real-data checks for qdrobust/transforms.py.

    Args:
        n: number of drawings to check
    """

    test = load_split("test")
    idx = np.random.choice(len(test), size=n, replace=False)
    c_changes_original = 0

    for i in idx:
        drawing = test[i]
        U = (drawing.points, drawing.ends)
        eligible = eligible_points(U[1])
        uniforms = item_rng(config.EVAL_MASK_SEED, int(i)).random(size=len(eligible))

        check(np.array_equal(uniforms, item_rng(config.EVAL_MASK_SEED, int(i))
                             .random(size=len(eligible))),
              "item_rng", f"key {i}: item_rng is not deterministic")

        base_segments = drawn_segments(*U)
        base_raster = rasterize(*U)
        base_canonical = canonicalize(*U)
        c_changes_original += not same_sequence(base_canonical, U)

        previous_J = set()
        for q in config.EVAL_QS:
            tag = f"key {i}, q={q:.2f}"

            J = select_points(eligible, uniforms, q)
            check(previous_J <= set(J), "select_points", f"{tag}: masks not nested")

            previous_J = set(J)
            if q >= 1.0:
                check(np.array_equal(J, eligible), "select_points", 
                      f"{tag}: q=1.0 should select all eligible points")

            D = duplicate(*U, J)
            F = fragment(*U, J)

            # check if drawing is unchanged
            check(drawn_segments(*D) == base_segments, 
                  "duplicate", f"{tag}: duplicate changed the drawing")
            check(drawn_segments(*F) == base_segments, 
                  "fragment", f"{tag}: fragment changed the drawing")
            check(np.array_equal(base_raster, rasterize(*D)), 
                  "duplicate", f"{tag}: duplicate changed the rasterization")
            check(np.array_equal(base_raster, rasterize(*F)),
                  "fragment", f"{tag}: fragment changed the rasterization")

            # paired control: same coords and length, only the end flags differ
            check(np.array_equal(D[0], F[0]),
                  "duplicate/fragment", f"{tag}: duplicate and fragment points differ")
            check(len(D[0]) == len(F[0]) == len(U[0]) + len(J),
                  "duplicate/fragment", f"{tag}: duplicate and fragment lengths differ")
            check(int((D[1] != F[1]).sum()) == len(J),
                  "duplicate/fragment", f"{tag}: duplicate and fragment ends should differ at |J| positions")
            check(num_strokes(D[1]) == num_strokes(U[1]),
                  "duplicate/fragment", f"{tag}: duplicate stroke counts differ")
            check(num_strokes(F[1]) == num_strokes(U[1]) + len(J),
                  "duplicate/fragment", f"{tag}: fragment stroke counts differ")

            # model input: only the third feature col differs
            eD, eF = encode(*D), encode(*F)
            check(np.array_equal(eD[:, :2], eF[:, :2]),
                  "duplicate/fragment", f"{tag}: duplicate and fragment x/y coords differ")
            check(int((eD[:, 2] != eF[:, 2]).sum()) == len(J),
                  "duplicate/fragment", f"{tag}: duplicate and fragment pen states should differ at |J| positions")
            check(np.array_equal(eD[:, 3:], eF[:, 3:]),
                  "duplicate/fragment", f"{tag}: duplicate and fragment other features differ")

            # canonicalization makes the three vers identical
            check(same_sequence(canonicalize(*D), base_canonical), 
                  "canonicalization", f"{tag}: duplicate not canonical")
            check(same_sequence(canonicalize(*F), base_canonical),
                  "canonicalization", f"{tag}: fragment not canonical")

    print(f"{n} test drawings x {len(config.EVAL_QS)} q values checked: all ok.")
    print(f"    Canonicalization changed {c_changes_original} of the original drawings.")

def coim
def main() -> None:
    """
    Main function to run hand-made checks.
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



