"""Shared optimizer, minibatch ordering, clean validation and checkpoint selection."""

import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from . import config
from .cnn import RasterCNN
from .data import Drawing
from .lstm import StrokeLSTM
from .raster import rasterize
from .transforms import encode
from .variants import prepare_input, train_view


@dataclass(frozen=True)
class RunSettings:
    condition: str
    seed: int
    lr: float
    dropout: float
    epochs: int = config.MAX_EPOCHS


class DrawingDataset(Dataset):
    def __init__(self, drawings: list[Drawing], settings: RunSettings, training: bool):
        self.drawings = drawings
        self.settings = settings
        self.epoch = 1
        self.paired = training and settings.condition in ("duplication", "boundary")
        self.cached = None
        if not self.paired:
            features = rasterize if settings.condition == "cnn" else encode
            self.cached = [
                torch.from_numpy(
                    features(*prepare_input(d.points, d.ends, settings.condition))
                )
                for d in drawings
            ]

    def __len__(self):
        return len(self.drawings)

    def __getitem__(self, index):
        d = self.drawings[index]
        if self.cached is not None:
            return self.cached[index], d.label
        points, ends = train_view(
            d.points,
            d.ends,
            self.settings.condition,
            self.settings.seed,
            self.epoch,
            index,
        )
        return torch.from_numpy(encode(points, ends)), d.label


def collate(batch):
    inputs, labels = zip(*batch)
    if inputs[0].ndim == 3:  # Raster examples have shape (1, 64, 64).
        return torch.stack(inputs), None, torch.tensor(labels)
    lengths = torch.tensor([len(x) for x in inputs])
    return pad_sequence(inputs, batch_first=True), lengths, torch.tensor(labels)


def optimizer_for(model, lr):
    weights, biases = [], []
    for name, parameter in model.named_parameters():
        (biases if "bias" in name else weights).append(parameter)
    return torch.optim.AdamW(
        [
            {"params": weights, "weight_decay": config.WEIGHT_DECAY},
            {"params": biases, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=config.BETAS,
        eps=config.EPS,
    )


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    loss_sum = correct = count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for inputs, lengths, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs) if lengths is None else model(inputs, lengths)
            loss = nn.functional.cross_entropy(logits, labels)
            if optimizer is not None:
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), config.GRAD_CLIP, error_if_nonfinite=True
                )
                optimizer.step()
            count += len(labels)
            loss_sum += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
    return loss_sum / count, correct / count


def build_model(settings):
    cls = RasterCNN if settings.condition == "cnn" else StrokeLSTM
    return cls(settings.dropout)


def fit(train, val, settings: RunSettings, run_dir: Path, device="cpu"):
    """Run one condition from scratch. A new directory protects previously recorded runs."""
    if (
        settings.condition not in config.CONDITIONS
        or not train
        or not val
        or settings.epochs < 1
    ):
        raise ValueError(
            "Expected a known condition, nonempty splits and a positive epoch budget"
        )
    run_dir.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(settings.seed)
    model = build_model(settings).to(device)
    optimizer = optimizer_for(model, settings.lr)
    train_data = DrawingDataset(train, settings, training=True)
    # A dedicated generator makes the shuffle independent of model/dropout RNG consumption.
    generator = torch.Generator().manual_seed(settings.seed)
    train_loader = DataLoader(
        train_data,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        generator=generator,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        DrawingDataset(val, settings, training=False),
        batch_size=config.BATCH_SIZE,
        collate_fn=collate,
    )
    best_loss, best_epoch = math.inf, 0
    history = []
    with (run_dir / "history.csv").open("w", newline="") as stream:
        for epoch in range(1, settings.epochs + 1):
            start = time.perf_counter()
            train_data.epoch = epoch
            train_loss, train_acc = run_epoch(model, train_loader, device, optimizer)
            val_loss, val_acc = run_epoch(model, val_loader, device)
            if not math.isfinite(val_loss):
                raise ValueError(f"Non-finite validation loss in epoch {epoch}")
            row = dict(
                epoch=epoch,
                updates=epoch * len(train_loader),
                train_loss=train_loss,
                train_acc=train_acc,
                val_loss=val_loss,
                val_acc=val_acc,
                seconds=time.perf_counter() - start,
            )
            if epoch == 1:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            history.append(row)
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                checkpoint = dict(
                    settings=asdict(settings),
                    model_state=model.state_dict(),
                    epoch=epoch,
                    val_loss=val_loss,
                    categories=config.CATEGORIES,
                )
                temp = run_dir / "best.tmp"
                torch.save(checkpoint, temp)
                temp.replace(run_dir / "best.pt")
            print(
                f"{run_dir.name} epoch {epoch:2d} · train-CE {train_loss:.4f} · "
                f"val-CE {val_loss:.4f} · val-acc {val_acc:.1%} · {row['seconds']:.1f}s",
                flush=True,
            )
            if epoch - best_epoch >= config.PATIENCE:
                break
    summary = dict(
        settings=asdict(settings),
        train_count=len(train),
        val_count=len(val),
        best_epoch=best_epoch,
        best_val_loss=best_loss,
        updates=history[-1]["updates"],
        device=str(device),
        torch_version=str(torch.__version__),
        threads=torch.get_num_threads(),
        history=history,
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
