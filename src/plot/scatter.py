"""Figure: letter accuracy against digit accuracy, each method as a path from light to heavy blur.

The x axis is the comparison (letters), the y axis the generalisation to characters that are not in
the training set (digits). Each method has one point per group of blur steps (the groups of the
result tables), joined by arrows from light to heavy blur, so the figure shows both where a method
lies and how it falls off as the blur grows. A point is the mean over the steps of the group of the
per-step accuracy, as in the evaluation. The dotted diagonal marks equal letter and digit accuracy:
a method below it reads digits worse than letters.
"""
import pathlib

import matplotlib.pyplot as plt
import numpy as np

from src.eval.char_classes import accuracy_per_image
from src.plot import style

# the methods of this figure: those of the main figures except the frozen VLM, whose path only
# shows that it reads nothing beyond step 6
METHODS = [m for m in style.MAIN if m != "baseline_a"]

# groups of blur steps, as in the result tables (first and last step, both included)
GROUPS = [(0, 5), (6, 11), (12, 14), (15, 19)]

# where each method's label sits relative to its last (heaviest-blur) point, in points (dx, dy), and
# its alignment; chosen by eye for the current results so that labels do not overlap
LABEL_POS = {
    "b_wiener": ((-8, 0), "right"),
    "c_real_text": ((8, 0), "left"),
    "d_text": ((8, 0), "left"),
    "e_cd_text": ((-8, 4), "right"),
    "e2_ctext": ((8, -4), "left"),
    "e1_ctext": ((8, 0), "left"),
}


def group_means(images, cls):
    """Mean accuracy of one class for each group of steps.

    Args:
        images: list from accuracy_per_image().
        cls: "digits" or "letters".

    Returns:
        List of floats, one per group in GROUPS: the mean over the group's steps of the mean
        accuracy of the step's images (images without the class are left out).
    """
    by_step = {}
    for img in images:
        if img[cls] is not None:
            by_step.setdefault(img["step"], []).append(img[cls])
    step_mean = {s: float(np.mean(v)) for s, v in by_step.items()}
    return [float(np.mean([step_mean[s] for s in range(lo, hi + 1) if s in step_mean])) for lo, hi in GROUPS]


def draw_scatter(results_dir, out_path, methods=None):
    """Draw the letters-against-digits paths and save the figure.

    Args:
        results_dir: folder with one result folder per method (assets/results/).
        out_path: file to write; the suffix (.pdf, .png) picks the format.
        methods: result folder names to draw, default METHODS; the sharp reference is added.

    Returns:
        The output path.
    """
    style.apply()
    results_dir = pathlib.Path(results_dir)
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    # equal letter and digit accuracy
    ax.plot([0, 1.05], [0, 1.05], color=style.GRID, linestyle=":", linewidth=1.2, zorder=0)
    for name in list(style.REFERENCE) + list(methods or METHODS):
        path = results_dir / name / "predictions.csv"
        if not path.exists():
            continue
        images = accuracy_per_image(path)
        xs, ys = group_means(images, "letters"), group_means(images, "digits")
        look = style.REFERENCE.get(name) or style.METHODS[name]
        if name in style.REFERENCE:
            # the ceiling: one grey point at the mean over all groups (its groups all lie near 1)
            ax.plot(np.mean(xs), np.mean(ys), marker="o", markersize=8, color=look["color"], linestyle="none",
                    zorder=2)
            ax.annotate(look["short"], xy=(np.mean(xs), np.mean(ys)), xytext=(-4, 12), textcoords="offset points",
                        ha="right", va="center", fontsize=8.5, color=style.INK)
            continue
        # the path from light to heavy blur: arrows between consecutive groups
        for k in range(len(GROUPS) - 1):
            ax.annotate("", xy=(xs[k + 1], ys[k + 1]), xytext=(xs[k], ys[k]),
                        arrowprops=dict(arrowstyle="-|>", color=look["color"], linewidth=1.6,
                                        linestyle=look["linestyle"], shrinkA=4, shrinkB=4, mutation_scale=11),
                        zorder=2)
        # one marker per group, growing with the blur, so the direction is readable without colour
        sizes = np.linspace(4, 9, len(GROUPS)) * (1.4 if look["marker"] == "*" else 1)
        for x, y, size in zip(xs, ys, sizes):
            ax.plot(x, y, marker=look["marker"], markersize=size, color=look["color"], markeredgecolor="white",
                    markeredgewidth=0.6, linestyle="none", zorder=3)
        (dx, dy), ha = LABEL_POS.get(name, ((8, 0), "left"))
        ax.annotate(look["short"], xy=(xs[-1], ys[-1]), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    va="center", fontsize=9, color=style.INK)
    # what the points are
    ax.text(0.02, 0.98, "points per method: steps 0-5, 6-11, 12-14, 15-19\n"
                        "(arrows and growing markers: lighter to heavier blur)",
            transform=ax.transAxes, va="top", fontsize=8, color=style.INK_SECONDARY)
    ax.set_xlabel("Letter accuracy (comparison)")
    ax.set_ylabel("Digit accuracy (generalisation: no digits in training)")
    ax.set_xlim(0.4, 1.03)
    ax.set_ylim(-0.02, 1.04)
    ax.set_title("Letters against digits as the blur grows (test)", loc="left", color=style.INK, fontsize=10.5)
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
