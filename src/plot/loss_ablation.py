"""Validation accuracy while training (c) Learned Wiener with three losses: pixel MSE, feature MSE, text loss.

The runs and their curves for panel (i) of Figure 11, used by fig11_ablation.py. All three runs start from the ordinary Wiener filter
(K = 3e-3) and use the same filter, optimiser and 2,000 iterations; only the loss differs.

Data: assets/d_{pixel,feature,text}/training/<run>/log.csv (rows with a val_accuracy entry).
"""
import csv
from pathlib import Path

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
