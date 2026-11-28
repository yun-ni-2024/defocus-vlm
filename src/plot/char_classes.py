"""Figure: letter and digit scores per blur step, one panel each, for a list of methods.

The training set has no digits and the test set does: the letters panel compares the methods, the
digits panel shows which of them generalise to characters never seen in training. The default score
is the character accuracy split into letters and digits (src/eval/char_classes.py), averaged over the
images of a step; F1, recall or precision (pooled over the images) can be drawn instead. The shaded
band is a bootstrap 95% confidence interval over the images of the step.
"""
import pathlib

import matplotlib.pyplot as plt
import numpy as np

from src.eval.char_classes import accuracy_per_image, counts_per_image, scores
from src.plot import style

TITLES = {"letters": "Letters", "digits": "Digits (none in the training set)"}
YLABELS = {"accuracy": "Character accuracy", "f1": "F1 of characters read", "recall": "Characters read (recall)",
           "precision": "Characters written correctly (precision)"}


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


def accuracy_with_ci(images, cls, n_boot=1000, seed=0):
    """Mean accuracy of one character class per step, with a bootstrap confidence interval.

    Args:
        images: list from accuracy_per_image().
        cls: "digits" or "letters".
        n_boot: number of bootstrap resamples of the images of each step.
        seed: seed of the random generator, so the figure is reproducible.

    Returns:
        (steps, value, low, high): numpy arrays, one entry per step; images without characters of
        the class are left out.
    """
    rng = np.random.default_rng(seed)
    steps = sorted({img["step"] for img in images if img[cls] is not None})
    value, low, high = [], [], []
    for s in steps:
        v = np.array([img[cls] for img in images if img["step"] == s and img[cls] is not None])
        value.append(v.mean())
        # resample whole images with replacement and recompute the mean
        boot = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(1)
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


def load_images(results_dir, names, metric="accuracy"):
    """Per-image scores or counts of the methods that have results.

    Args:
        results_dir: folder with one result folder per method (assets/results/).
        names: result folder names to load (methods and references).
        metric: "accuracy" loads per-image accuracies, any other metric per-image counts.

    Returns:
        Dict {name: list from accuracy_per_image() or counts_per_image()}; names without results
        are left out.
    """
    results_dir = pathlib.Path(results_dir)
    per_image = accuracy_per_image if metric == "accuracy" else counts_per_image
    return {n: per_image(results_dir / n / "predictions.csv")
            for n in names if (results_dir / n / "predictions.csv").exists()}


def draw_panel(ax, cls, images, names, metric="accuracy", band=True, label_gap=0.055):
    """Draw one character class for several methods into an axis.

    Args:
        ax: matplotlib axis.
        cls: "letters" or "digits".
        images: dict from load_images().
        names: methods and references to draw, in legend order (keys of style.METHODS or
            style.REFERENCE); names missing from `images` are skipped.
        metric: "accuracy", "f1", "recall" or "precision".
        band: draw the bootstrap 95% interval of each method as a shaded band.
        label_gap: smallest vertical distance between two line-end labels (axis units).

    Returns:
        None.
    """
    ends = {}
    for name in names:
        if name not in images:
            continue
        look = style.REFERENCE.get(name) or style.METHODS[name]
        if metric == "accuracy":
            steps, value, lo, hi = accuracy_with_ci(images[name], cls)
        else:
            steps, value, lo, hi = score_with_ci(images[name], cls, metric)
        if name in style.REFERENCE:
            # the ceiling: a thin dashed line, no interval, behind the methods
            ax.plot(steps, value, color=look["color"], linestyle=look["linestyle"], linewidth=1.5,
                    label=look["label"], zorder=1)
        else:
            if band:
                ax.fill_between(steps, lo, hi, color=look["color"], alpha=0.12, linewidth=0, zorder=2)
            ax.plot(steps, value, color=look["color"], linestyle=look["linestyle"], marker=look["marker"],
                    label=look["label"], markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        ends[name] = (steps[-1], value[-1])
    # names at the right end of the lines, moved apart where they would overlap
    order = list(ends)
    ys = spread_labels([ends[n][1] for n in order], gap=label_gap)
    for n, y in zip(order, ys):
        x_end, y_end = ends[n]
        short = (style.REFERENCE.get(n) or style.METHODS[n])["short"]
        ax.annotate(short, xy=(x_end, y_end), xytext=(x_end + 0.6, y), color=style.INK, fontsize=8.5,
                    va="center", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=style.GRID, linewidth=0.8, shrinkA=0, shrinkB=2))
    ax.set_xlabel("Blur step (test set)")
    ax.set_xlim(-0.5, 19.5)
    ax.set_xticks(range(0, 20, 2))
    ax.set_ylim(0, 1.03)


def draw(results_dir, out_path, metric="accuracy", methods=None):
    """Draw letters and digits side by side and save the figure.

    Args:
        results_dir: folder with one result folder per method (assets/results/).
        out_path: file to write; the suffix (.pdf, .png) picks the format.
        metric: "accuracy" (default), "f1", "recall" or "precision".
        methods: result folder names to draw, default style.MAIN; the sharp reference is added.

    Returns:
        The output path.
    """
    style.apply()
    names = list(style.REFERENCE) + list(methods or style.MAIN)
    images = load_images(results_dir, names, metric)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, cls in zip(axes, ("letters", "digits")):
        draw_panel(ax, cls, images, names, metric)
        ax.set_title(TITLES[cls], loc="left", color=style.INK)
    axes[0].set_ylabel(YLABELS[metric])
    # one legend for both panels, above them
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.12), fontsize=9)
    fig.tight_layout(w_pad=4)
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
