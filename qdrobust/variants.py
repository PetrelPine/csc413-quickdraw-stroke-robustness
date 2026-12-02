from __future__ import annotations
import numpy as np
from . import config
from .transforms import *

def train_view(points: np.ndarray, ends: np.ndarray, condition: str,
               seed: int, epoch: int, idx: int) -> tuple[np.ndarray, np.ndarray]:
    """
    TODO
    """
    if condition not in config.CONDITIONS:
        raise ValueError(f"Unknown condition {condition}. Must be one of \
                         {config.CONDITIONS}.")
    if condition in ("ordinary", "cnn"):
        return points, ends
    if condition == "canonical":
        return canonicalize(points, ends)

    rng = item_rng(seed, epoch, idx)
    use_transformed = rng.random() < config.MIX_PROB
    eligible = eligible(ends)
    uniforms = rng.random(len(eligible))

    if not use_transformed:
        return points, ends

    J = select_points(eligible, uniforms, config.TRAIN_Q)
    transform = duplicate if condition == "duplicate" else fragment
    return transform(points, ends, J)

def eval_masks(ends: np.ndarray, idx: int, q: float) -> list[np.ndarray]:
    """
    TODO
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
    TODO
    """
    return [(J, duplicate(points, ends, J), fragment(points, ends, J))
            for J in eval_masks(ends, idx, q)]
