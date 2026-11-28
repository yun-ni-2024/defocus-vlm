"""Main figures: letter accuracy and digit accuracy per blur step, one figure each.

The letters figure compares the methods; the digits figure shows which of them generalise to
characters that are not in the training set. Both show the methods of style.MAIN and the sharp
photographs as a ceiling, with the character accuracy split by class (src/eval/char_classes.py).
"""
import pathlib

import matplotlib.pyplot as plt

from src.plot import style
from src.plot.char_classes import draw_panel, load_images

TITLES = {"letters": "Letters: which method reads better",
          "digits": "Digits (none in the training set): which methods generalise"}
YLABELS = {"letters": "Letter accuracy", "digits": "Digit accuracy"}


def draw_main(results_dir, out_dir, band=True, formats=("pdf", "png")):
    """Draw the two main figures and save them.

    Args:
        results_dir: folder with one result folder per method (assets/results/).
        out_dir: folder for the figures, written as main_letters.<fmt> and main_digits.<fmt>.
        band: draw the bootstrap 95% interval of each method as a shaded band.
        formats: file formats to write.

    Returns:
        List of written paths.
    """
    style.apply()
    names = list(style.REFERENCE) + style.MAIN
    images = load_images(results_dir, names)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for cls in ("letters", "digits"):
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        draw_panel(ax, cls, images, names, band=band)
        ax.set_title(TITLES[cls], loc="left", color=style.INK)
        ax.set_ylabel(YLABELS[cls])
        # legend below the plot, so it covers no line
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8.5)
        for fmt in formats:
            path = out_dir / f"main_{cls}.{fmt}"
            fig.savefig(path)
            written.append(path)
        plt.close(fig)
    return written
