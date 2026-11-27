"""Figure: F1 (or recall, or precision) of letters and of digits per blur step, one panel each.

The training set has no digits and the test set does; this figure shows which methods still read
digits. The scores are pooled over the images of a step (src/eval/char_classes.py), with a bootstrap
95% confidence interval over those images. F1 is the default: recall alone rewards writing many
digits, which the frozen VLM does under heavy blur.
"""
import pathlib

import matplotlib.pyplot as plt
import numpy as np

from src.eval.char_classes import counts_per_image, scores
from src.plot import style

TITLES = {"letters": "Letters", "digits": "Digits (none in the training set)"}
# short names for the labels at the line ends (the legend has the full names)
YLABELS = {"f1": "F1 of characters read", "recall": "Characters read (recall)",
           "precision": "Characters written correctly (precision)"}
SHORT = {"baseline_a": "(a)", "c_real": "(c) feature", "c_real_text": "(c) text", "d_text": "(d)",
         "baseline_sharp": "sharp"}


def score_with_ci(images, cls, metric, n_boot=1000, seed=0):
    """One score of one character class per step, with a bootstrap confidence interval.

    Args:
        images: list from counts_per_image().
        cls: "digits" or "letters".
        metric: "f1", "recall" or "precision".
        n_boot: number of bootstrap resamples of the images of each step.
        seed: seed of the random generator, so the figure is reproducible.

    Returns:
        (steps, value, low, high): numpy arrays, one entry per step; low and high bound the
        central 95% of the resampled values.
    """
    pick = {"recall": 0, "precision": 1, "f1": 2}[metric]
    rng = np.random.default_rng(seed)
    steps = sorted({img["step"] for img in images})
    value, low, high = [], [], []
    for s in steps:
        # the four counters of this class for each image of the step: (images, 4)
        n = np.array([img[cls] for img in images if img["step"] == s], dtype=float)
        value.append(scores(n.sum(0))[pick])
        # resample whole images with replacement and recompute the pooled score
        idx = rng.integers(0, len(n), size=(n_boot, len(n)))
        boot = [scores(n[i].sum(0))[pick] for i in idx]
        low.append(np.percentile(boot, 2.5))
        high.append(np.percentile(boot, 97.5))
    return np.array(steps), np.array(value), np.array(low), np.array(high)


def spread_labels(ys, gap):
    """Move label positions apart so that no two are closer than `gap`, keeping their order.

    Args:
        ys: list of desired y positions.
        gap: smallest allowed distance between two labels.

    Returns:
        List of adjusted y positions, in the same order as `ys`.
    """
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    # push each label up until it clears the one below it
    for k in range(1, len(order)):
        below, here = order[k - 1], order[k]
        out[here] = max(out[here], out[below] + gap)
    return out


def draw(results_dir, out_path, metric="f1"):
    """Draw the two-panel figure and save it.

    Args:
        results_dir: folder with one result folder per method (assets/results/).
        out_path: file to write; the suffix (.pdf, .png) picks the format.
        metric: "f1" (default), "recall" or "precision".

    Returns:
        The output path.
    """
    style.apply()
    results_dir = pathlib.Path(results_dir)
    # per-image counts of every method that has results, reference included
    series = {**style.REFERENCE, **style.METHODS}
    images = {name: counts_per_image(results_dir / name / "predictions.csv")
              for name in series if (results_dir / name / "predictions.csv").exists()}

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, cls in zip(axes, ("letters", "digits")):
        ends = {}
        for name, look in series.items():
            if name not in images:
                continue
            steps, rec, lo, hi = score_with_ci(images[name], cls, metric)
            if name in style.REFERENCE:
                # the ceiling: a thin dashed line, no interval, behind the methods
                ax.plot(steps, rec, color=look["color"], linestyle=look["linestyle"], linewidth=1.5,
                        label=look["label"], zorder=1)
            else:
                ax.fill_between(steps, lo, hi, color=look["color"], alpha=0.15, linewidth=0, zorder=2)
                ax.plot(steps, rec, color=look["color"], marker=look["marker"], label=look["label"],
                        markeredgecolor="white", markeredgewidth=0.6, zorder=3)
            ends[name] = rec[-1]
        # names at the right end of the lines, moved apart where they would overlap
        names = list(ends)
        ys = spread_labels([ends[n] for n in names], gap=0.055)
        for n, y in zip(names, ys):
            ax.annotate(SHORT[n], xy=(steps[-1], ends[n]), xytext=(steps[-1] + 0.6, y),
                        color=style.INK, fontsize=8.5, va="center", annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=style.GRID, linewidth=0.8, shrinkA=0, shrinkB=2))
        ax.set_title(TITLES[cls], loc="left", color=style.INK)
        ax.set_xlabel("Blur step (test set)")
        ax.set_xlim(-0.5, steps[-1] + 0.5)
        ax.set_xticks(range(0, steps[-1] + 1, 2))
        ax.set_ylim(0, 1.03)
    axes[0].set_ylabel(YLABELS[metric])
    # one legend for both panels, above them
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.06), fontsize=9)
    fig.tight_layout(w_pad=4)
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
