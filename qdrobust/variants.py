"""Paired training views and evaluation variants of a drawing (numpy only).

Training: ordinary and cnn use the original drawing U; duplication uses D_J(U) and boundary
uses F_J(U) with probability MIX_PROB (otherwise U); canonical always uses C(U). The coin flip
and the mask are keyed by (seed, epoch, idx) only, not by condition, so the duplication and
boundary conditions see the same coin flip and the same J for every original.

Evaluation: EVAL_REPLICATES sets of uniform values per original, thresholded at q, give masks
that are nested in q and shared across models and seeds.
"""

from __future__ import annotations

import numpy as np

from . import config
from .transforms import (
    canonicalize, duplicate, eligible_points, fragment, item_rng, select_points,
)


def train_view(points: np.ndarray, ends: np.ndarray, condition: str,
               seed: int, epoch: int, idx: int) -> tuple[np.ndarray, np.ndarray]:
    """
    The version of drawing ``idx`` that ``condition`` trains on in this epoch.

    Args:
        points, ends: the original drawing U.
        condition: one of config.CONDITIONS.
        seed, epoch, idx: run seed, epoch number and drawing index; they key the random mask.
    Returns:
        (points, ends) of the drawing to feed the model.
    """
    if condition not in config.CONDITIONS:
        raise ValueError(f"Unknown condition {condition!r}. Must be one of {config.CONDITIONS}.")
    if condition in ("ordinary", "cnn"):
        return points, ends
    if condition == "canonical":
        return canonicalize(points, ends)

    # duplication / boundary: draw the coin flip and the uniforms unconditionally and in a
    # fixed order, so both conditions consume the generator identically.
    rng = item_rng(seed, epoch, idx)
    use_transformed = rng.random() < config.MIX_PROB
    eligible = eligible_points(ends)
    uniforms = rng.random(len(eligible))

    if not use_transformed:
        return points, ends

    J = select_points(eligible, uniforms, config.TRAIN_Q)
    transform = duplicate if condition == "duplication" else fragment
    return transform(points, ends, J)


def prepare_input(points: np.ndarray, ends: np.ndarray, condition: str
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Preprocessing applied to an evaluation input: C for the canonical condition."""
    if condition == "canonical":
        return canonicalize(points, ends)
    return points, ends


def eval_masks(ends: np.ndarray, idx: int, q: float) -> list[np.ndarray]:
    """
    Selected-point masks J for drawing ``idx`` at rate ``q``, one per replicate.

    The uniforms depend only on (EVAL_MASK_SEED, idx), so masks are identical for every model
    and seed and nested in q. q >= 1 selects every eligible point and returns a single mask.
    """

    eligible = eligible_points(ends)
    if q >= 1.0:
        return [eligible.copy()]
    
    uniforms = item_rng(config.EVAL_MASK_SEED, idx).random((config.EVAL_REPLICATES, 
                                                            len(eligible)))
    return [select_points(eligible, uniforms[r], q) 
            for r in range(config.EVAL_REPLICATES)]

def eval_pairs(points: np.ndarray, ends: np.ndarray, idx: int, q: float
               ) -> list[tuple[np.ndarray, tuple[np.ndarray, np.ndarray], 
               tuple[np.ndarray, np.ndarray]]]:
    """
    The paired test variants: one ``(J, D_J(U), F_J(U))`` per replicate of eval_masks.

    D_J(U) and F_J(U) have identical coordinates and lengths and differ only in end flags.
    """
    return [(J, duplicate(points, ends, J), fragment(points, ends, J))
            for J in eval_masks(ends, idx, q)]
