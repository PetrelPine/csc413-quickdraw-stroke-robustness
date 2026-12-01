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

def check(condition: bool, message: str):
    """
    Check a condition and raise an error with a message if it fails.
    """

    if not condition:
        raise SystemExit(f"Check failed: {message}")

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
    check(np.array_equal(points, pts((0, 0), (1, 1), (2, 2))), "drawing() failed")
    check(np.array_equal(ends, np.array([False, True, True], dtype=np.bool_)), "drawing() failed")   

    # fragment / duplicate on one L-shaped stroke, split at (5, 1)
    points, ends = drawing([[(1, 1), (5, 1), (5, 4)]])
    frag_points, frag_ends = fragment(points, ends, [1])
    dup_points, dup_ends = duplicate(points, ends, [1])
    expected = pts((1, 1), (5, 1), (5, 1), (5, 4))

    check(np.array_equal(frag_points, expected), 
          "fragmented points do not match expected")
    check(np.array_equal(dup_points, expected), 
          "duplicated points do not match expected")
    check(np.array_equal(frag_ends, np.array([False, True, False, True], dtype=np.bool_)), 
          "fragmented ends do not match expected")
    check(np.array_equal(dup_ends, np.array([False, False, False, True], dtype=np.bool_)),  
          "duplicated ends do not match expected")

    # eligible points: interior points of strokes, i.e. not the first or last point of a stroke
    _, ends = drawing([[(1, 1), (3, 1), (5, 1)]])
    eligible = eligible_points(ends)
    check(np.array_equal(eligible, np.array([1], dtype=np.int64)), 
          "eligible points do not match expected")

def main() -> None:
    """
    Main function to run hand-made checks.
    """
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--n", type=int, default=200, help="Number of drawings to check")
    args = arg.parse_args()

    hand_made_checks()
    print("All checks passed.")
    
if __name__ == "__main__":
    main()



