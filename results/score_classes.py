import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from rapidfuzz.distance import Levenshtein


def main():
    parser = argparse.ArgumentParser(description="Compute class accuracy from archived or new predictions.")
    parser.add_argument("runs", nargs="+", type=Path, help="Run folders containing predictions.csv")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    for run in args.runs:
        scores = defaultdict(list)
        with (run / "predictions.csv").open(encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                truth, pred = (re.sub(r"\s+", "", row[key]) for key in ("truth", "prediction"))
                edits = defaultdict(int)
                for op, i, j in Levenshtein.editops(truth, pred):
                    char = pred[j] if op == "insert" else truth[i]
                    if char.isalpha():
                        edits["letters"] += 1
                    elif char.isdigit():
                        edits["digits"] += 1
                for kind, predicate in (("letters", str.isalpha), ("digits", str.isdigit)):
                    count = sum(map(predicate, truth))
                    if count:
                        score = max(0.0, 1 - edits[kind] / count)
                        scores[kind, int(row["step"])].append(score)
                        scores[kind, "all"].append(score)
        for kind in ("letters", "digits"):
            output = args.output / kind / f"{run.name}.csv"
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("w", encoding="utf-8", newline="") as target:
                writer = csv.writer(target, lineterminator="\n")
                writer.writerow(("step", "n", "mean"))
                steps = sorted(step for group, step in scores if group == kind and step != "all")
                for step in [*steps, "all"]:
                    values = scores[kind, step]
                    if values:
                        writer.writerow((step, len(values), f"{mean(values):.6f}"))


if __name__ == "__main__":
    main()
