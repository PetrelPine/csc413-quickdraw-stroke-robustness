"""
Checks for qdrobust/transforms.py.

Usage:
    python scripts/check_transforms.py [--n 200]

TODO

"""

import numpy as np

def check(condition, message):
    if not condition:
        raise

def drawing(strokes: list[list[tuple[int, int]]]) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a list of strokes [[(x, y), ...], ...] to (points, ends) format.
    """