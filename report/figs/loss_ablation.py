"""Validation accuracy while training (c) Learned Wiener with three losses: pixel MSE, feature MSE, text loss.

Writes figs/loss_ablation.pdf next to this script, one column wide, with text set by LaTeX in Times
(mathptmx) at 10 pt to match the report body. All three runs start from the ordinary Wiener filter
(K = 3e-3) and use the same filter, optimiser and 2,000 iterations; only the loss differs.

Data: assets/d_{pixel,feature,text}/training/<run>/log.csv (rows with a val_accuracy entry).

Run: python figs/loss_ablation.py   (from the report folder; needs numpy and matplotlib)
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

ASSETS = Path(__file__).resolve().parents[2] / "assets"
# run folder -> (legend label, colour, line style, marker)
RUNS = {
    "d_pixel/training/train_d_pixel": ("pixel MSE", "#7a7974", (0, (1.5, 1.5)), "o"),
    "d_feature/training/train_d_feature": ("feature MSE", "#3a6ea5", (0, (5, 2)), "s"),
    "d_text/training/train_d_text_2k": ("text loss", "#c08a12", "-", "D"),
}


def load(run):
    """Validation accuracy of one training run.

    Args:
        run: path of the run folder below assets/.

    Returns:
        (iterations, accuracies) as two lists, at the iterations where validation was run.
    """
    with open(ASSETS / run / "log.csv", encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["val_accuracy"]]
    return [int(r["iteration"]) for r in rows], [float(r["val_accuracy"]) for r in rows]


def main():
    """Draw one validation curve per loss and save the PDF."""
    # LaTeX with mathptmx: the same Times text and maths as the report body, at its 10 pt size
    plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{mathptmx}",
                         "font.family": "serif", "font.size": 10})
    fig, ax = plt.subplots(figsize=(3.28, 1.2))
    for run, (label, color, ls, marker) in RUNS.items():
        it, acc = load(run)
        ax.plot(it, acc, color=color, ls=ls, lw=1.2, marker=marker, ms=2.8, mew=0, label=label)
    # light frame, few ticks, as in the other figures
    ax.set_xlim(0, 2000)
    ax.set_xticks([0, 500, 1000, 1500, 2000])
    ax.set_ylim(0.38, 0.95)
    ax.set_yticks([0.4, 0.6, 0.8])
    ax.set_xlabel("Training iteration")
    ax.set_ylabel("Accuracy")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=10, length=2)
    # legend in one row above the plot
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=10, frameon=False,
               handlelength=1.6, columnspacing=1.0, handletextpad=0.3, borderaxespad=0.05)
    fig.tight_layout(pad=0.15, rect=(0, 0, 1, 0.84))
    out = Path(__file__).with_name("loss_ablation.pdf")
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
