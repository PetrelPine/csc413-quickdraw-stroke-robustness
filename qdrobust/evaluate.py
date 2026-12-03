"""Evaluate trained checkpoints on clean drawings and paired transformed variants.

For every run this produces predictions for the clean originals and, per q in EVAL_QS and per
mask replicate, for D_J(U) and F_J(U). Metrics are computed per replicate, averaged over
replicates within a run, then summarized across seeds (proposal, Section 5).

A drawing's position in the split keys its evaluation mask, so always pass a whole split in
its stored order (a prefix is fine for debugging).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from . import config
from .data import Drawing
from .raster import rasterize
from .training import RunSettings, build_model, collate
from .transforms import encode, num_strokes
from .variants import eval_pairs, prepare_input

EVAL_BATCH_SIZE = 512


def q_key(kind: str, q: float) -> str:
    """
    Name of an array in a predictions file.

    Args:
        kind: "D", "F" or "n_split".
        q: selection rate.
    Returns:
        The array name, e.g. q_key("F", 0.25) gives "F_q0.25".
    """
    return f"{kind}_q{q:.2f}"


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------

def build_variants(drawings: list[Drawing]) -> dict:
    """
    Build the paired variants that every model is evaluated on.

    Args:
        drawings: a split in its stored order.
    Returns:
        {q: {"n_split", "D", "F"}}. "D" and "F" are lists (one per replicate) of lists of
        (points, ends), one per drawing. "n_split" is an int array of shape
        (replicates, drawings) holding |J|.
    """
    variants = {}
    for q in config.EVAL_QS:
        pairs = [eval_pairs(d.points, d.ends, i, q) for i, d in enumerate(drawings)]
        replicates = range(len(pairs[0]))
        variants[q] = {
            "n_split": np.array([[len(p[r][0]) for p in pairs] for r in replicates]),
            "D": [[p[r][1] for p in pairs] for r in replicates],
            "F": [[p[r][2] for p in pairs] for r in replicates],
        }
    return variants


def load_model(path: Path, device: str) -> tuple[torch.nn.Module, RunSettings]:
    """
    Rebuild the model stored in a best.pt checkpoint.

    Args:
        path: checkpoint file written by training.fit.
        device: PyTorch device to load onto.
    Returns:
        (model in evaluation mode, the settings it was trained with).
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["categories"] != config.CATEGORIES:
        raise ValueError(f"{path}: checkpoint was trained with different categories")
    settings = RunSettings(**checkpoint["settings"])
    model = build_model(settings).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model.eval(), settings


@torch.no_grad()
def predict(model: torch.nn.Module, drawings: list[tuple[np.ndarray, np.ndarray]],
            condition: str, device: str) -> np.ndarray:
    """
    Predict a class for each drawing, after the condition's preprocessing.

    Args:
        model: a model in evaluation mode.
        drawings: list of (points, ends) pairs.
        condition: one of config.CONDITIONS.
        device: PyTorch device the model is on.
    Returns:
        An int array with one predicted class per drawing.
    """
    features = rasterize if condition == "cnn" else encode
    predictions = []
    for start in range(0, len(drawings), EVAL_BATCH_SIZE):
        batch = [
            (torch.from_numpy(features(*prepare_input(points, ends, condition))), 0)
            for points, ends in drawings[start:start + EVAL_BATCH_SIZE]
        ]
        inputs, lengths, _ = collate(batch)
        inputs = inputs.to(device)
        logits = model(inputs) if lengths is None else model(inputs, lengths)
        predictions.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(predictions)


def predict_run(model: torch.nn.Module, condition: str, drawings: list[Drawing],
                variants: dict, device: str) -> dict:
    """
    Collect all predictions for one trained model.

    Args:
        model: a model in evaluation mode.
        condition: one of config.CONDITIONS.
        drawings: the same split that was passed to build_variants.
        variants: the output of build_variants.
        device: PyTorch device the model is on.
    Returns:
        A dict of arrays ready for np.savez.
    """
    originals = [(d.points, d.ends) for d in drawings]
    out = {
        "key_id": np.array([d.key_id for d in drawings]),
        "label": np.array([d.label for d in drawings]),
        "n_points": np.array([len(d.points) for d in drawings]),
        "n_strokes": np.array([num_strokes(d.ends) for d in drawings]),
        "clean": predict(model, originals, condition, device),
    }
    for q, v in variants.items():
        out[q_key("n_split", q)] = v["n_split"]
        for kind in ("D", "F"):
            out[q_key(kind, q)] = np.stack(
                [predict(model, replicate, condition, device) for replicate in v[kind]]
            )
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def accuracy(pred: np.ndarray, label: np.ndarray) -> float:
    """
    Share of correct predictions.

    Args:
        pred, label: predicted and true classes.
    Returns:
        The accuracy in [0, 1].
    """
    return float(np.mean(pred == label))


def macro_f1(pred: np.ndarray, label: np.ndarray,
             num_classes: int = config.NUM_CLASSES) -> float:
    """
    Unweighted mean of the per-class F1 scores.

    Args:
        pred, label: predicted and true classes.
        num_classes: number of classes to average over.
    Returns:
        The macro-F1. A class that is never present nor predicted scores 0.
    """
    scores = []
    for c in range(num_classes):
        tp = np.sum((pred == c) & (label == c))
        denominator = np.sum(pred == c) + np.sum(label == c)      # 2tp + fp + fn
        scores.append(2 * tp / denominator if denominator else 0.0)
    return float(np.mean(scores))


def new_error_rate(clean: np.ndarray, pred: np.ndarray, label: np.ndarray) -> float:
    """
    Share of originally correct drawings that become wrong after transformation.

    Args:
        clean: predictions on the original drawings.
        pred: predictions on the transformed drawings.
        label: true classes.
    Returns:
        The rate, or NaN if no original prediction was correct.
    """
    correct = clean == label
    if not correct.any():
        return float("nan")
    return float(np.mean(pred[correct] != label[correct]))


def run_metrics(preds: dict) -> dict:
    """
    All metrics for one run, averaged over mask replicates.

    Args:
        preds: the output of predict_run.
    Returns:
        A flat {metric name: value} dict, e.g. "q0.25/F/accuracy" or "q0.25/B".
    """
    label, clean = preds["label"], preds["clean"]
    clean_accuracy = accuracy(clean, label)
    metrics = {"clean/accuracy": clean_accuracy, "clean/macro_f1": macro_f1(clean, label)}
    for q in config.EVAL_QS:
        tag = f"q{q:.2f}"
        for kind in ("D", "F"):
            replicates = preds[q_key(kind, q)]
            values = {
                "accuracy": [accuracy(p, label) for p in replicates],
                "macro_f1": [macro_f1(p, label) for p in replicates],
                "accuracy_drop": [clean_accuracy - accuracy(p, label) for p in replicates],
                "flip_rate": [float(np.mean(p != clean)) for p in replicates],
                "new_error_rate": [new_error_rate(clean, p, label) for p in replicates],
            }
            for name, per_replicate in values.items():
                metrics[f"{tag}/{kind}/{name}"] = float(np.mean(per_replicate))

        # B(q): how often the paired D and F predictions disagree
        D, F = preds[q_key("D", q)], preds[q_key("F", q)]
        n_split = preds[q_key("n_split", q)]
        metrics[f"{tag}/B"] = float(np.mean(D != F))
        metrics[f"{tag}/mean_splits"] = float(np.mean(n_split))
        metrics[f"{tag}/unchanged_fraction"] = float(np.mean(n_split == 0))
    return metrics


def summarize_seeds(per_seed: list[dict]) -> dict:
    """
    Summarize each metric across seeds.

    Args:
        per_seed: one run_metrics dict per seed.
    Returns:
        {metric: {"mean", "std", "n"}}. std is the sample standard deviation and is None
        for a single seed.
    """
    summary = {}
    for name in per_seed[0]:
        values = np.array([m[name] for m in per_seed], dtype=float)
        mean = float(values.mean())
        std = float(values.std(ddof=1)) if len(values) > 1 else None
        summary[name] = {"mean": None if np.isnan(mean) else mean,
                         "std": None if std is None or np.isnan(std) else std,
                         "n": len(values)}
    return summary
