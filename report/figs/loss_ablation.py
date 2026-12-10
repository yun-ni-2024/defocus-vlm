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
import numpy as np

ASSETS = Path(__file__).resolve().parents[2] / "assets"
# run folder -> (legend label, colour, marker); the colour and marker name the loss
RUNS = {
    "d_pixel/training/train_d_pixel": ("pixel MSE", "#7a7974", "o"),
    "d_feature/training/train_d_feature": ("feature MSE", "#3a6ea5", "s"),
    "d_text/training/train_d_text_2k": ("text loss", "#c08a12", "D"),
}
SMOOTH = 25     # training-loss entries (logged every 10 iterations) in the moving average


def load(run):
    """Validation accuracy and training loss of one training run.

    Args:
        run: path of the run folder below assets/.

    Returns:
        (val_iters, val_acc, loss_iters, rel_loss): validation accuracy where validation was run, and
        the training loss smoothed by a moving average and divided by its first smoothed value, so
        losses of different units share one axis and all start at 1.
    """
    with open(ASSETS / run / "log.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    val = [r for r in rows if r["val_accuracy"]]
    tr = [r for r in rows if r["loss"]]
    it = np.array([int(r["iteration"]) for r in tr])
    loss = np.array([float(r["loss"]) for r in tr])
    # moving average over SMOOTH entries, kept where the window is full
    smooth = np.convolve(loss, np.ones(SMOOTH) / SMOOTH, mode="valid")
    start = smooth[0]
    return ([int(r["iteration"]) for r in val], [float(r["val_accuracy"]) for r in val],
            it[SMOOTH - 1:], smooth / start)


def main():
    """Draw one validation curve per loss and save the PDF."""
    # LaTeX with mathptmx: the same Times text and maths as the report body, at its 10 pt size
    plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{mathptmx}",
                         "font.family": "serif", "font.size": 10})
    fig, ax = plt.subplots(figsize=(3.28, 1.45))
    lax = ax.twinx()
    for run, (label, color, marker) in RUNS.items():
        vit, acc, lit, rel = load(run)
        # validation accuracy on the left axis (solid, markers), relative training loss on the right (thin, dotted)
        ax.plot(vit, acc, color=color, lw=1.2, marker=marker, ms=2.8, mew=0, label=label, zorder=3)
        lax.plot(lit, rel, color=color, lw=0.8, ls=(0, (1, 1.2)), zorder=2)
    # light frame, few ticks, as in the other figures
    ax.set_xlim(0, 2000)
    ax.set_xticks([0, 500, 1000, 1500, 2000])
    ax.set_ylim(0.38, 0.95)
    ax.set_yticks([0.4, 0.6, 0.8])
    ax.set_xlabel("Training iteration")
    ax.set_ylabel("Accuracy")
    lax.set_ylim(0.4, 1.15)
    lax.set_yticks([0.4, 0.7, 1.0])
    lax.set_ylabel("Training loss (rel.)")
    for a in (ax, lax):
        a.spines["top"].set_visible(False)
        a.tick_params(labelsize=10, length=2)
    ax.set_zorder(lax.get_zorder() + 1)
    ax.patch.set_visible(False)
    # legend above the plot: colours name the loss, line styles name the quantity
    acc_h = plt.Line2D([], [], color="#4a4a4a", lw=1.2, marker="o", ms=2.8, mew=0)
    loss_h = plt.Line2D([], [], color="#4a4a4a", lw=0.8, ls=(0, (1, 1.2)))
    handles, labels = ax.get_legend_handles_labels()
    blank = plt.Line2D([], [], lw=0)
    # filled column by column: row 1 holds the three losses, row 2 the two quantities
    order_h = [handles[0], acc_h, handles[1], loss_h, handles[2], blank]
    order_l = [labels[0], "accuracy", labels[1], "training loss", labels[2], ""]
    fig.legend(order_h, order_l, loc="upper center",
               ncol=3, fontsize=10, frameon=False, handlelength=1.6, columnspacing=1.0,
               handletextpad=0.3, labelspacing=0.1, borderaxespad=0.05)
    fig.tight_layout(pad=0.15, rect=(0, 0, 1, 0.74))
    out = Path(__file__).with_name("loss_ablation.pdf")
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
