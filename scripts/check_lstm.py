"""Verify packed final states, paired inputs, optimizer groups and saved pilot checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# pylint: disable=unused-import
if not __package__:
    import _path  # add the repository root when run as a script

from qdrobust import config
from qdrobust.data import Drawing, load_split
from qdrobust.lstm import StrokeLSTM
from qdrobust.training import (
    DrawingDataset,
    RunSettings,
    build_model,
    collate,
    optimizer_for,
    run_epoch,
)
from train import PILOT_RESULT, pilot_subset


def check_packing():
    torch.manual_seed(41)
    model = StrokeLSTM().eval()
    assert sum(p.numel() for p in model.parameters()) == 201_482
    named = dict(model.named_parameters())
    groups = optimizer_for(model, config.LR).param_groups
    for name, parameter in named.items():
        (decay,) = [
            g["weight_decay"]
            for g in groups
            if any(p is parameter for p in g["params"])
        ]
        assert decay == (0 if "bias" in name else config.WEIGHT_DECAY)
    lengths = torch.tensor([4, 11, 1])
    batch = torch.randn(3, 11, 3)
    with torch.no_grad():
        logits = model(batch, lengths)
        for i, length in enumerate(lengths):
            expected = model(batch[i : i + 1, :length], lengths[i : i + 1])
            torch.testing.assert_close(logits[i], expected[0])
            batch[i, length:] = 123
        torch.testing.assert_close(model(batch, lengths), logits)
    print("Parameter count, weight decay, batch order and padding checks passed.")


def check_views():
    points = np.tile([[10, 20], [30, 40]], (256, 1))
    ends = np.zeros(len(points), dtype=bool)
    ends[-1] = True
    d = Drawing("test-example", 0, points, ends)
    datasets = {
        c: DrawingDataset([d], RunSettings(c, 16, 0.001, 0.2), training=True)
        for c in ("duplication", "boundary")
    }
    for epoch in range(1, 21):
        for ds in datasets.values():
            ds.epoch = epoch
        dup, boundary = [ds[0][0] for ds in datasets.values()]
        torch.testing.assert_close(dup[:, :2], boundary[:, :2])
        if len(dup) > config.MAX_POINTS:
            assert (dup[:, 2] != boundary[:, 2]).sum() == len(dup) - len(points)
            inputs, lengths, _ = collate([(dup, 0), (boundary, 0)])
            assert lengths.tolist() == [len(dup)] * 2
            with torch.no_grad():
                assert StrokeLSTM().eval()(inputs, lengths).shape == (
                    2,
                    config.NUM_CLASSES,
                )
            break
    else:
        raise AssertionError(
            "Expected a paired augmentation exceeding the original length limit"
        )
    print("Paired views retain matching coordinates and full transformed lengths.")


def check_checkpoints(selection: Path, runs_dir: Path):
    report = json.loads(selection.read_text())
    val = pilot_subset(load_split("val"), report["val_per_class"])
    for run in report["runs"]:
        settings = RunSettings(**run["settings"])
        folder = f"lr{settings.lr:g}_drop{settings.dropout:g}"
        ckpt = torch.load(
            runs_dir / "pilot" / folder / "best.pt",
            map_location="cpu",
            weights_only=True,
        )
        assert (
            ckpt["settings"] == run["settings"] and ckpt["epoch"] == run["best_epoch"]
        )
        assert ckpt["categories"] == config.CATEGORIES
        model = build_model(settings)
        model.load_state_dict(ckpt["model_state"])
        loader = DataLoader(
            DrawingDataset(val, settings, training=False),
            batch_size=config.BATCH_SIZE,
            collate_fn=collate,
        )
        loss, acc = run_epoch(model, loader, "cpu")
        best = run["history"][run["best_epoch"] - 1]
        assert abs(loss - best["val_loss"]) < 1e-5 and acc == best["val_acc"]
        print(
            f"{folder} checkpoint reproduced validation CE {loss:.4f} and accuracy {acc:.1%}."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", action="store_true")
    parser.add_argument("--selection", type=Path, default=PILOT_RESULT)
    parser.add_argument("--runs-dir", type=Path, default=config.RUNS_DIR)
    args = parser.parse_args()
    torch.set_num_threads(2)
    check_packing()
    check_views()
    if args.checkpoints:
        check_checkpoints(args.selection, args.runs_dir)
