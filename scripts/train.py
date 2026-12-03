"""Run the ordinary-LSTM pilot or train a main condition using the frozen selection."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

# pylint: disable=unused-import
if not __package__:
    import _path  # add the repository root when run as a script

from qdrobust import config
from qdrobust.data import load_split
from qdrobust.training import RunSettings, fit

PILOT_SEED = 16
PILOT_TRAIN_PER_CLASS = 256
PILOT_VAL_PER_CLASS = 100
PILOT_EPOCHS = 10
PILOT_RESULT = config.RESULTS_DIR / "lstm_pilot.json"


def pilot_subset(drawings, per_class):
    """Hash keys with a fixed seed, take the lowest ranks per class, retain source order."""
    chosen = set()
    for label in range(config.NUM_CLASSES):
        group = [d.key_id for d in drawings if d.label == label]
        if len(group) < per_class:
            raise ValueError(f"Class {label} has too few drawings for this pilot")
        group.sort(key=lambda k: hashlib.sha256(f"{PILOT_SEED}/{k}".encode()).digest())
        chosen.update(group[:per_class])
    return [d for d in drawings if d.key_id in chosen]


def run_pilot(train, val, args):
    train = pilot_subset(train, PILOT_TRAIN_PER_CLASS)
    val = pilot_subset(val, PILOT_VAL_PER_CLASS)
    if args.selection.exists():
        raise FileExistsError(
            f"Selection already exists: {args.selection}. Use a fresh --selection path."
        )
    runs = []
    for lr in config.PILOT_LRS:
        for dropout in config.PILOT_DROPOUTS:
            settings = RunSettings("ordinary", PILOT_SEED, lr, dropout, PILOT_EPOCHS)
            run_dir = args.runs_dir / "pilot" / f"lr{lr:g}_drop{dropout:g}"
            runs.append(fit(train, val, settings, run_dir, args.device))

    # On an exact tie retain as many initial settings as possible, then prefer initial LR.
    def rank(run):
        s = run["settings"]
        changed_lr = s["lr"] != config.LR
        return (
            run["best_val_loss"],
            int(changed_lr) + int(s["dropout"] != config.DROPOUT),
            changed_lr,
        )

    best = min(runs, key=rank)
    result = dict(
        train_per_class=PILOT_TRAIN_PER_CLASS,
        val_per_class=PILOT_VAL_PER_CLASS,
        seed=PILOT_SEED,
        epochs=PILOT_EPOCHS,
        selected={k: best["settings"][k] for k in ("lr", "dropout")},
        runs=runs,
    )
    for name, subset in (("train", train), ("val", val)):
        result[f"{name}_ids_sha256"] = hashlib.sha256(
            "\n".join(d.key_id for d in subset).encode()
        ).hexdigest()
    args.selection.parent.mkdir(exist_ok=True, parents=True)
    with args.selection.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print("Selected", result["selected"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pilot", "main"])
    parser.add_argument("--condition", choices=config.CONDITIONS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=config.SEEDS)
    parser.add_argument(
        "--device", default="cpu", help="PyTorch device, e.g. cpu or cuda"
    )
    parser.add_argument("--threads", type=int, default=2, help="PyTorch CPU threads")
    parser.add_argument(
        "--selection",
        type=Path,
        default=PILOT_RESULT,
        help="pilot JSON output or frozen main-run input",
    )
    parser.add_argument("--runs-dir", type=Path, default=config.RUNS_DIR)
    args = parser.parse_args()
    if args.mode == "pilot" and (args.condition or args.seeds):
        parser.error("The pilot fixes the condition to ordinary and seed to 16")
    torch.set_num_threads(args.threads)
    train, val = load_split("train"), load_split("val")
    if args.mode == "pilot":
        run_pilot(train, val, args)
        return
    condition = args.condition or "ordinary"
    if condition == "cnn":
        lr, dropout = config.LR, config.DROPOUT
    else:
        selected = json.loads(args.selection.read_text())["selected"]
        lr, dropout = selected["lr"], selected["dropout"]
    for seed in args.seeds or config.SEEDS:
        settings = RunSettings(condition, seed, lr, dropout)
        fit(
            train, val, settings, args.runs_dir / condition / f"seed{seed}", args.device
        )


if __name__ == "__main__":
    main()
