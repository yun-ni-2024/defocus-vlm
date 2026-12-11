"""Letter and digit scores of evaluation results (src/eval/char_classes.py).

Reads predictions.csv of each given result folder and prints a CSV table to standard output:
one row per method, group of steps and character class. By default the score is the character
accuracy split into letters and digits (mean over the steps of a group, as the evaluation averages);
with --f1 it is recall, precision and F1. Runs on a laptop, no GPU or model needed.

Usage:
  python scripts/char_classes.py assets/results/baseline_a assets/results/c_real assets/results/d_text
  python scripts/char_classes.py --groups 0-5,6-11,12-14,15-19 assets/results/*
  python scripts/char_classes.py --f1 --groups 0-4,5-14,15-19 assets/results/*
Without --groups every step is its own group.
"""
import argparse
import csv
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.eval.char_classes import (CLASSES, accuracy_per_image, accuracy_per_step,  # noqa: E402
                                   counts_per_step, group_counts, scores)


def parse_groups(text):
    """Parse a list of step ranges.

    Args:
        text: e.g. "0-4,5-14,15-19"; a single number is a group of one step.

    Returns:
        List of (first_step, last_step) pairs.
    """
    groups = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        groups.append((int(lo), int(hi or lo)))
    return groups


def print_accuracy(folders, groups_text, out):
    """Write the accuracy table: one row per method, group of steps and class.

    Args:
        folders: result folders (pathlib.Path).
        groups_text: the --groups argument, or None for one group per step.
        out: csv.writer.

    Returns:
        None.
    """
    out.writerow(["method", "steps", "class", "images", "accuracy"])
    for folder in folders:
        per_step = accuracy_per_step(accuracy_per_image(folder / "predictions.csv"))
        steps_seen = sorted({s for s, _ in per_step})
        groups = parse_groups(groups_text) if groups_text else [(s, s) for s in steps_seen]
        for lo, hi in groups:
            for cls in CLASSES:
                # the steps of the group that have images with this class
                cells = [per_step[(s, cls)] for s in range(lo, hi + 1) if (s, cls) in per_step]
                steps = str(lo) if lo == hi else f"{lo}-{hi}"
                # mean over the steps, as the evaluation averages its accuracy
                mean = f"{sum(m for m, _ in cells) / len(cells):.3f}" if cells else ""
                out.writerow([folder.name, steps, cls, sum(n for _, n in cells), mean])


def main():
    """Count, group and print the table."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", help="result folders, each with a predictions.csv")
    ap.add_argument("--groups", default=None, help="step ranges such as 0-4,5-14,15-19 (default: each step)")
    ap.add_argument("--f1", action="store_true", help="recall, precision and F1 instead of accuracy")
    args = ap.parse_args()

    out = csv.writer(sys.stdout, lineterminator="\n")
    if not args.f1:
        print_accuracy(list(map(pathlib.Path, args.results)), args.groups, out)
        return
    out.writerow(["method", "steps", "class", "truth_matched", "truth_total", "pred_matched", "pred_total",
                  "recall", "precision", "f1"])
    for folder in map(pathlib.Path, args.results):
        counts = counts_per_step(folder / "predictions.csv")
        # default: one group per step that occurs in the results
        groups = parse_groups(args.groups) if args.groups else [(s, s) for s in sorted({s for s, _ in counts})]
        grouped = group_counts(counts, groups)
        for lo, hi in groups:
            for cls in CLASSES:
                n = grouped[((lo, hi), cls)]
                steps = str(lo) if lo == hi else f"{lo}-{hi}"
                # empty cells where a score is undefined (no ground-truth characters of the class)
                fmt = ["" if v is None else f"{v:.3f}" for v in scores(n)]
                out.writerow([folder.name, steps, cls, *n, *fmt])


if __name__ == "__main__":
    main()
