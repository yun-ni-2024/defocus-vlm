"""Letter and digit accuracy per defocus step, computed from saved transcriptions.

Reads predictions.csv of each given run folder and writes letters/<run>.csv and digits/<run>.csv: one
row per step with the number of photographs that contain the class and their mean accuracy, and a last
row "all" over every such photograph. Needs only rapidfuzz, no data and no GPU.

Run from the repository root: python results/score_classes.py assets/results/d_text [more run folders]
"""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from rapidfuzz.distance import Levenshtein


def main():
    """Score every run folder named on the command line and write its two CSV files.

    For one photograph, the accuracy of a class is 1 - edits / characters of that class in the truth,
    clipped at 0. A deleted or substituted character counts for the class of the true character, an
    inserted one for its own class. Whitespace is ignored.
    """
    parser = argparse.ArgumentParser(description="Compute class accuracy from archived or new predictions.")
    parser.add_argument("runs", nargs="+", type=Path, help="Run folders containing predictions.csv")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    for run in args.runs:
        scores = defaultdict(list)
        with (run / "predictions.csv").open(encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                truth, pred = (re.sub(r"\s+", "", row[key]) for key in ("truth", "prediction"))
                # assign each edit of the cheapest alignment to a character class
                edits = defaultdict(int)
                for op, i, j in Levenshtein.editops(truth, pred):
                    char = pred[j] if op == "insert" else truth[i]
                    if char.isalpha():
                        edits["letters"] += 1
                    elif char.isdigit():
                        edits["digits"] += 1
                # a photograph without any digit (or letter) does not count for that class
                for kind, predicate in (("letters", str.isalpha), ("digits", str.isdigit)):
                    count = sum(map(predicate, truth))
                    if count:
                        score = max(0.0, 1 - edits[kind] / count)
                        scores[kind, int(row["step"])].append(score)
                        scores[kind, "all"].append(score)
        # one file per class: the steps in order, then the mean over all photographs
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
