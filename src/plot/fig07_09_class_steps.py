"""Letter and digit accuracy of the five methods against the defocus step (two figures).

Figures 7 (letters) and 9 (digits) of the report. Writes assets/figures/fig07_letters_steps.{pdf,png,svg}
and assets/figures/fig09_digits_steps.{pdf,png,svg}, each one column wide with 10 pt text, in the style
of fig06_deconv_steps.py. The score is the character accuracy split by
class, as in the evaluation: the ground truth and the prediction, without whitespace, are aligned by
edit distance, and each edit is charged to the class of the character it concerns (a substitution or
deletion to the ground-truth character, an insertion to the inserted character; inserted punctuation
to neither). Per image, accuracy = max(0, 1 - errors of the class / characters of the class); a step
averages its images, and images without digits are left out of the digit figure. Bands are 95%
bootstrap intervals over the images of a step (1000 resamples, seed 0).
Data: assets/results/<run>/predictions.csv.

Run: python src/plot/fig07_09_class_steps.py (from the repository root; needs numpy, matplotlib, rapidfuzz and LaTeX with mathptmx)
"""
import csv
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parent))
from save import save  # noqa: E402  writes assets/figures/<name>.{pdf,png,svg}

RESULTS = Path(__file__).resolve().parents[2] / "assets" / "results"
# run name -> (label in the report, colour, line style, marker); colours follow the method, as on
# the poster (the report names the learned Wiener (c) and the adapted encoder (d))
SERIES = {
    "baseline_a": (r"(a)~\textsc{Frozen}", "#4a4a4a", (0, (1.5, 1.5)), "o"),
    "b_wiener": (r"(b)~\textsc{Wiener}", "#3a6ea5", (0, (5, 2)), "v"),
    "d_text": (r"(c)~\textsc{Learned Wiener}", "#c08a12", "-", "D"),
    "c_real_text": (r"(d)~\textsc{Adapted encoder}", "#2e8b67", (0, (5, 2, 1.5, 2)), "s"),
    "e1_ctext": (r"(e)~\textsc{Hybrid}", "#b2302f", "-", "o"),
}
CLASSES = ("letters", "digits")


def class_accuracy(pred, truth):
    """Character accuracy of one image, split into letters and digits.

    Args:
        pred: the model's transcription.
        truth: the correct transcription.

    Returns:
        Dict {class: accuracy in [0, 1], or None when the ground truth has no character of the class}.
    """
    t, p = re.sub(r"\s+", "", truth), re.sub(r"\s+", "", pred)
    errors = {cls: 0 for cls in CLASSES}
    # one minimal alignment; each edit is charged to the class of the character it concerns
    for op in Levenshtein.editops(t, p):
        c = p[op.dest_pos] if op.tag == "insert" else t[op.src_pos]
        if c.isalnum():
            errors["digits" if c.isdigit() else "letters"] += 1
    total = {cls: sum((c.isdigit()) == (cls == "digits") for c in t) for cls in CLASSES}
    return {cls: max(0.0, 1.0 - errors[cls] / total[cls]) if total[cls] else None for cls in CLASSES}


def per_step(run, cls, n_boot=2000, seed=0):
    """Mean class accuracy per step with a bootstrap interval over the images of the step.

    Args:
        run: name of the folder under assets/results.
        cls: "letters" or "digits".
        n_boot: number of bootstrap resamples.
        seed: seed of the random generator, so the figure is reproducible.

    Returns:
        (steps, mean, low, high) as numpy arrays.
    """
    with open(RESULTS / run / "predictions.csv", encoding="utf-8", newline="") as fh:
        rows = [(int(r["step"]), class_accuracy(r["prediction"], r["truth"])[cls]) for r in csv.DictReader(fh)]
    rng = np.random.default_rng(seed)
    steps = sorted({s for s, v in rows if v is not None})
    mean, low, high = [], [], []
    for s in steps:
        v = np.array([a for st, a in rows if st == s and a is not None])
        mean.append(v.mean())
        # resample whole images with replacement and recompute the mean
        boot = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(1)
        low.append(np.percentile(boot, 2.5))
        high.append(np.percentile(boot, 97.5))
    return np.array(steps), np.array(mean), np.array(low), np.array(high)


def draw(cls):
    """Draw one figure for one character class and save it to assets/figures/.

    Args:
        cls: "letters" or "digits".
    """
    fig, ax = plt.subplots(figsize=(3.28, 1.8))
    for run, (label, color, ls, marker) in SERIES.items():
        step, mean, lo, hi = per_step(run, cls)
        # bootstrap interval as a light band, then the mean as a line with small markers
        ax.fill_between(step, lo, hi, color=color, alpha=0.15, lw=0)
        lw = 1.6 if run == "e1_ctext" else 1.1
        ax.plot(step, mean, color=color, ls=ls, lw=lw, marker=marker, ms=2.8, mew=0, label=label)
        print(f"{cls:7s} {run:12s} all {mean.mean():.3f}  step19 {mean[-1]:.3f}")
    # legend in a band above the plot, set on the figure so the plot keeps the full width
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=10,
               frameon=False, handlelength=1.3, columnspacing=0.6, labelspacing=0.1,
               handletextpad=0.3, borderaxespad=0.05)
    ax.set_xlim(-0.3, 19.3)
    # reference level only: 70% is the pass mark of HDC2021 (scored there with a different reader)
    ax.axhline(0.7, color="#9a9994", lw=0.7, ls=(0, (4, 3)), zorder=0)
    lx = 0.2 if cls == "letters" else 8.6
    ax.annotate("HDC pass", (lx, 0.68), ha="left", va="top", fontsize=10, color="#7a7974")
    ax.set_ylim(0.0, 1.03)
    ax.set_xticks([0, 3, 6, 9, 12, 15, 19])
    ax.set_yticks([0.0, 0.5, 0.7, 1.0])
    ax.set_xlabel("Defocus step")
    ax.set_ylabel("Letter accuracy" if cls == "letters" else "Digit accuracy")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=10)
    fig.tight_layout(pad=0.15, rect=(0, 0, 1, 0.70))
    save(fig, "fig07_letters_steps" if cls == "letters" else "fig09_digits_steps")


def main():
    """Draw the letter and the digit figure."""
    # paper-style serif text at the size of the report body
    # text set by LaTeX in Times, so the method names can use the report's small caps
    plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{mathptmx}",
                         "font.family": "serif", "font.size": 10})
    for cls in CLASSES:
        draw(cls)


if __name__ == "__main__":
    main()
