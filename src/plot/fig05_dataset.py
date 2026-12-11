"""HDC2021 photograph pairs at four defocus steps: focused (top row) and defocused (bottom row).

Figure 5 of the report. Writes assets/figures/fig05_dataset.{pdf,png,svg}, one column wide with 10 pt text set by LaTeX in Times
(mathptmx). Each column is one test sample at steps 0, 6, 12 and 19. Every image has the size and
aspect ratio of the panels of fig10_example.py (413 x 212), cropped around the text of the focused
photograph; the defocused photograph uses the same crop.

Data: the eight photographs (sample 1 of the HDC2021 test set), kept in cache/photos/ and fetched from
Zenodo record 5713637 by fetch_photos.py when missing (about 50 MB, no full download).
Run: python src/plot/fig05_dataset.py (from the repository root; needs numpy, matplotlib, Pillow and LaTeX with mathptmx)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetch_photos import fetch, photo_path  # noqa: E402  fetches the shown photographs from Zenodo
from save import save  # noqa: E402  writes assets/figures/<name>.{pdf,png,svg}
STEPS = (0, 6, 12, 19)
ASPECT = 413 / 212      # width / height of every panel, as in fig10_example.py
MARGIN = 110            # pixels kept around the text


def load(step, cam):
    """One photograph with its 99.5th percentile scaled to white.

    Args:
        step: defocus step.
        cam: CAM01 (focused) or CAM02 (defocused).

    Returns:
        2-D float array in [0, 1].
    """
    # fetched once from Zenodo if it is not there yet
    if not photo_path(step, cam).exists():
        fetch(steps=STEPS)
    a = np.asarray(Image.open(photo_path(step, cam))).astype(float)
    return np.clip(a / np.percentile(a, 99.5), 0, 1)


def text_crop(sharp):
    """Crop box (top, bottom, left, right) of the given aspect ratio around the text of a sharp photograph.

    Args:
        sharp: focused photograph from load().

    Returns:
        Tuple of four pixel indices.
    """
    # dark pixels are strokes; the box is their extent plus a margin, widened to the panel aspect
    dark = sharp < 0.5
    rows = np.where(dark.mean(1) > 0.003)[0]
    cols = np.where(dark.mean(0) > 0.003)[0]
    top, bottom = rows.min() - MARGIN, rows.max() + MARGIN
    left, right = cols.min() - MARGIN, cols.max() + MARGIN
    cy, cx = (top + bottom) / 2, (left + right) / 2
    w = max(right - left, (bottom - top) * ASPECT)
    h = w / ASPECT
    t, l = int(round(cy - h / 2)), int(round(cx - w / 2))
    t, l = max(t, 0), max(l, 0)
    return t, t + int(round(h)), l, l + int(round(w))


def main():
    """Draw the four pairs and save the PDF."""
    # LaTeX with mathptmx: the same Times text as the report body, at its 10 pt size
    plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{mathptmx}",
                         "font.family": "serif", "font.size": 10})
    # panels of the width of fig10_example.py: same figure width, side margins and spacing
    panel_w = 3.28 * 0.99 / (4 + 3 * 0.05)
    panel_h = panel_w / ASPECT
    title_h, gap = 0.17, 0.03
    height = title_h + 2 * panel_h + gap + 0.01
    fig, axes = plt.subplots(2, 4, figsize=(3.28, height))
    fig.subplots_adjust(left=0.005, right=0.995, wspace=0.05, top=1 - title_h / height, bottom=0.01 / height,
                        hspace=gap / panel_h)
    for k, step in enumerate(STEPS):
        sharp, blurred = load(step, "CAM01"), load(step, "CAM02")
        t, b, l, r = text_crop(sharp)
        for row, img in enumerate((sharp, blurred)):
            ax = axes[row, k]
            ax.imshow(img[t:b, l:r], cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_linewidth(0.4)
        axes[0, k].set_title(f"Step {step}", fontsize=10, pad=2)
    save(fig, "fig05_dataset")


if __name__ == "__main__":
    main()
