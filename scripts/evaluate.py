"""
Evaluate every finished run on clean and paired transformed drawings.

Usage:
    python scripts/evaluate.py [--split val|test]

Use the validation split while debugging and the test split for the final evaluation. A run
counts as finished once its summary.json exists. Writes per-drawing predictions to
results/predictions/<split>/ (ignored by git), per-seed metrics and seed summaries to
results/eval_<split>.json, and a headline table to results/eval_<split>.md.
"""

import argparse
import json
from pathlib import Path

import _path  # noqa: F401
import numpy as np
import torch
from qdrobust import config
from qdrobust.data import load_split
from qdrobust.evaluate import (
    build_variants, load_model, predict_run, run_metrics, summarize_seeds
)

def cell(entry: dict) -> str:
    """
    Format one table cell.

    Args:
        entry: a {"mean", "std", "n"} summary of one metric.
    Returns:
        "mean ± std" in percent, only the mean for one seed, or "n/a" if undefined.
    """

    if entry["mean"] is None:
        return "n/a"
    text = f"{100 * entry['mean']:.2f}"
    return text if entry["std"] is None else f"{text} ± {100 * entry['std']:.2f}"

def markdown_table(summary: dict, split: str, count: int) -> str:
    """
    Build the headline results table, one section per q.

    Args:
        summary: {condition: summarize_seeds output}.
        split: name of the evaluated split.
        count: number of drawings evaluated.
    Returns:
        The table as markdown text.
    """

    lines = [
        f"# Evaluation on {count} {split} drawings",
        "",
        "Percentages; mean ± sample standard deviation across seeds, after averaging over mask",
        "replicates. D = duplication control, F = added boundaries, "
        "B = D/F prediction disagreement.",
    ]
    for q in config.EVAL_QS:
        tag = f"q{q:.2f}"
        lines += [
            "",
            f"## q = {q:.2f}",
            "",
            "| Condition | Seeds | Clean acc | D acc | F acc | F macro-F1 | F flips "
            "| F new errors | B |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for condition, s in summary.items():
            columns = ["clean/accuracy", f"{tag}/D/accuracy", f"{tag}/F/accuracy",
                       f"{tag}/F/macro_f1", f"{tag}/F/flip_rate", f"{tag}/F/new_error_rate",
                       f"{tag}/B"]
            cells = " | ".join(cell(s[c]) for c in columns)
            lines.append(f"| {condition} | {s['clean/accuracy']['n']} | {cells} |")
    return "\n".join(lines) + "\n"

def find_runs(runs_dir: Path, conditions: list[str]) -> list[tuple[str, int, Path]]:
    """
    List the finished runs and report the missing ones.

    Args:
        runs_dir: directory holding <condition>/seed<seed>/ folders.
        conditions: conditions to look for.
    Returns:
        A list of (condition, seed, checkpoint path).
    """

    runs = []
    for condition in conditions:
        for seed in config.SEEDS:
            run_dir = runs_dir / condition / f"seed{seed}"
            if (run_dir / "summary.json").exists() and (run_dir / "best.pt").exists():
                runs.append((condition, seed, run_dir / "best.pt"))
            else:
                print(f"skipping {condition} seed {seed}: no finished run in {run_dir}")
    return runs

def main() -> None:
    """
    Evaluate the finished runs and write the predictions, metrics and table.
    """
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--split", choices=["val", "test"], default="val",
                     help="Split to evaluate")
    arg.add_argument("--runs-dir", type=Path, default=config.RUNS_DIR,
                     help="Directory with the trained runs")
    arg.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR,
                     help="Directory for the results")
    arg.add_argument("--conditions", nargs="+", choices=config.CONDITIONS,
                     default=config.CONDITIONS, help="Conditions to evaluate")
    arg.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                     help="PyTorch device")
    arg.add_argument("--limit", type=int,
                     help="Only the first N drawings, for smoke tests: splits are stored by "
                          "category, so the metrics are not representative")
    args = arg.parse_args()

    runs = find_runs(args.runs_dir, args.conditions)
    if not runs:
        raise SystemExit("No finished runs to evaluate.")

    drawings = load_split(args.split)[:args.limit]
    print(f"Building variants for {len(drawings)} {args.split} drawings...")
    variants = build_variants(drawings)

    prediction_dir = args.out_dir / "predictions" / args.split
    prediction_dir.mkdir(parents=True, exist_ok=True)

    per_seed = {}
    for condition, seed, path in runs:
        model, settings = load_model(path, args.device)
        if (settings.condition, settings.seed) != (condition, seed):
            raise SystemExit(f"{path}: checkpoint is {settings.condition} seed {settings.seed}")
        preds = predict_run(model, condition, drawings, variants, args.device)
        np.savez_compressed(prediction_dir / f"{condition}_seed{seed}.npz", **preds)
        metrics = run_metrics(preds)
        per_seed.setdefault(condition, {})[seed] = metrics
        print(f"{condition} seed {seed}: clean {metrics['clean/accuracy']:.1%}, "
              f"F(q=1) {metrics['q1.00/F/accuracy']:.1%}, B(q=1) {metrics['q1.00/B']:.1%}")

    summary = {c: summarize_seeds(list(seeds.values())) for c, seeds in per_seed.items()}
    suffix = args.split + (f"_first{args.limit}" if args.limit else "")
    json_path = args.out_dir / f"eval_{suffix}.json"
    table_path = args.out_dir / f"eval_{suffix}.md"

    # NaN is not valid JSON, so an undefined new-error rate is stored as null
    report = dict(split=args.split, count=len(drawings), per_seed=per_seed, summary=summary)
    text = json.dumps(report, indent=2).replace("NaN", "null")
    json_path.write_text(text + "\n", encoding="utf-8")
    table_path.write_text(markdown_table(summary, args.split, len(drawings)), encoding="utf-8")
    print(f"Wrote {json_path} and {table_path}")


if __name__ == "__main__":
    main()
