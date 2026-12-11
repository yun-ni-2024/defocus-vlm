"""Figure: why the text loss was chosen. Every loss goes down; only the text loss raises accuracy.

Two columns, method (d) (learned Wiener filter) and method (c) (LoRA adapter). Bottom row: the
validation accuracy during training. Top row: the loss the run optimises, relative to its value at
the start.
  (d): on the same 400 validation photographs at every saved checkpoint (val_losses.csv next to each
       run's log.csv, from scripts/audit_losses.py). The per-batch training loss of (d) is dominated
       by which photographs a batch holds (2 pairs, losses that differ many times between blur
       steps), which hides the change of about 10%; on fixed photographs there is no such noise.
  (c): the training loss (moving average); it falls far enough to be seen through the batch noise.
The x axis counts training image pairs, since the (d) text-loss run sums 4 batches per step (8 pairs)
and the other runs use 2 pairs per step. Colour is the loss, the same in both columns (a lighter shade
for the smaller learning rate). Data: assets/<config>/training/<run>/.
"""
import csv
import pathlib

import matplotlib.pyplot as plt
import numpy as np

from src.plot import style

# colour per loss (checked for colour-blind separation); the two visual-token runs of (d) share a hue
PIXEL, TOKEN, TOKEN_LIGHT, TEXT = "#2a78d6", "#eb6834", "#f4a582", "#1baf7a"

# one entry per run: (label, run folder under assets/, image pairs per iteration, colour, loss column
# of val_losses.csv that the run optimises)
D_RUNS = [
    ("pixel MSE", "d_pixel/training/train_d_pixel", 2, PIXEL, "pixel"),
    ("visual-token MSE, lr 1e-2", "d_feature/training/train_d_feature", 2, TOKEN, "feature"),
    ("visual-token MSE, lr 3e-3", "d_feature/training/train_d_feature_lr3e-3", 2, TOKEN_LIGHT, "feature"),
    ("text cross-entropy", "d_text/training/train_d_text_2k", 8, TEXT, "text"),
]
C_RUNS = [
    ("visual-token MSE (distillation)", "c_real/training/train_c_real_lr5e-4_8k", 2, TOKEN, None),
    ("text cross-entropy", "c_real_text/training/train_c_real_text_8k", 2, TEXT, None),
]
ASSETS = pathlib.Path(__file__).resolve().parents[2] / "assets"

# iterations averaged for the starting training loss, and the moving-average window (in logged rows,
# 10 iterations each)
START_ITERATIONS = 100
WINDOW = 25


def read_log(path):
    """Training loss and validation accuracy of one run.

    Args:
        path: log.csv written by the training loop (columns iteration, loss, ..., val_accuracy).

    Returns:
        (loss_it, loss, val_it, val): numpy arrays; rows without a loss or an accuracy are skipped.
    """
    loss_it, loss, val_it, val = [], [], [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            it = int(row["iteration"])
            if row["loss"]:
                loss_it.append(it)
                loss.append(float(row["loss"]))
            if row["val_accuracy"]:
                val_it.append(it)
                val.append(float(row["val_accuracy"]))
    return np.array(loss_it), np.array(loss), np.array(val_it), np.array(val)


def relative_loss(loss_it, loss):
    """Moving average of the training loss divided by its value at the start of training.

    Args:
        loss_it: iterations of the logged losses.
        loss: logged losses.

    Returns:
        (it, rel): iterations at the centre of each full averaging window, and the smoothed loss
        divided by the mean loss of the first START_ITERATIONS iterations.
    """
    start = loss[loss_it <= START_ITERATIONS].mean()
    kernel = np.ones(WINDOW) / WINDOW
    smooth = np.convolve(loss, kernel, mode="valid")
    centre = loss_it[WINDOW // 2: WINDOW // 2 + len(smooth)]
    return centre, smooth / start


def val_loss_curve(path, column):
    """Mean of one loss on the validation photographs at every saved checkpoint, relative to the start.

    Args:
        path: val_losses.csv (columns filter = it<N>, step, font, number, accuracy, pixel, feature, text).
        column: the loss to average.

    Returns:
        (it, rel): checkpoint iterations in increasing order, and the mean loss divided by the mean
        loss at iteration 0.
    """
    sums, counts = {}, {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            it = int(row["filter"].removeprefix("it"))
            sums[it] = sums.get(it, 0.0) + float(row[column])
            counts[it] = counts.get(it, 0) + 1
    its = sorted(sums)
    means = np.array([sums[i] / counts[i] for i in its])
    return np.array(its), means / means[0]


def draw_column(ax_loss, ax_val, runs, start_label, fixed_images):
    """Draw the loss and accuracy curves of one method.

    Args:
        ax_loss: axis for the relative loss.
        ax_val: axis for the validation accuracy.
        runs: list of (label, run folder under assets/, pairs per iteration, colour, loss column).
        start_label: text for the horizontal line at the starting accuracy.
        fixed_images: True draws the loss on the validation photographs (val_losses.csv; runs without
            that file are left out of the loss panel), False the moving-average training loss.

    Returns:
        None.
    """
    start_acc = None
    for label, folder, pairs, color, column in runs:
        loss_it, loss, val_it, val = read_log(ASSETS / folder / "log.csv")
        # loss panel
        if fixed_images:
            path = ASSETS / folder / "val_losses.csv"
            if path.exists():
                it, rel = val_loss_curve(path, column)
                ax_loss.plot(it * pairs, rel, color=color, linewidth=1.8, marker="o", markersize=3, label=label)
        else:
            it, rel = relative_loss(loss_it, loss)
            ax_loss.plot(it * pairs, rel, color=color, linewidth=1.6, label=label)
        # accuracy panel, with the final accuracy next to the end of the line
        ax_val.plot(val_it * pairs, val, color=color, linewidth=1.8, marker="o", markersize=3, label=label)
        start_acc = val[0]
        ax_val.annotate(f"{val[-1]:.2f}", xy=(val_it[-1] * pairs, val[-1]), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8, color=style.INK)
    # the starting point (all runs of a method start from the same model)
    ax_val.axhline(start_acc, color=style.INK_SECONDARY, linewidth=0.8, linestyle=(0, (2, 2)), zorder=0)
    ax_val.text(0.98, start_acc, f"{start_label} {start_acc:.2f}", transform=ax_val.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=8, color=style.INK_SECONDARY)
    ax_val.set_ylabel("Validation accuracy")
    ax_val.set_xlabel("Training image pairs")
    ax_loss.axhline(1.0, color=style.GRID, linewidth=0.8, zorder=0)
    ax_loss.set_ylabel("Loss / loss at start")
    ax_val.legend(fontsize=8, loc="center right")


def draw_losses(out_path):
    """Draw the two-by-two figure and save it.

    Args:
        out_path: file to write; the suffix (.pdf, .png) picks the format.

    Returns:
        The output path.
    """
    style.apply()
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex="col", gridspec_kw={"height_ratios": [1, 1.3]})
    draw_column(axes[0, 0], axes[1, 0], D_RUNS, "start: ordinary Wiener", fixed_images=True)
    draw_column(axes[0, 1], axes[1, 1], C_RUNS, "start: frozen VLM", fixed_images=False)
    axes[0, 0].set_title("(d) learned Wiener: own loss on the 400 validation photographs", loc="left",
                         color=style.INK, fontsize=10.5)
    axes[0, 1].set_title("(c) LoRA adapter: training loss (moving average)", loc="left", color=style.INK,
                         fontsize=10.5)
    axes[1, 0].set_title("(d) learned Wiener: validation accuracy", loc="left", color=style.INK, fontsize=10.5)
    axes[1, 1].set_title("(c) LoRA adapter: validation accuracy", loc="left", color=style.INK, fontsize=10.5)
    axes[0, 1].set_ylabel("")
    axes[1, 1].set_ylabel("")
    fig.tight_layout(h_pad=1.2, w_pad=3)
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
