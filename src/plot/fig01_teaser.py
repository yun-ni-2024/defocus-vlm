"""Motivating example: the frozen VLM reads an in-focus photograph exactly and invents words out of focus.

Figure 1 of the report. Writes assets/figures/fig01_teaser.{pdf,png,svg}, one column wide with 10 pt text set by LaTeX in Times
(mathptmx). Left: the in-focus photograph (CAM01) of test sample 1 at defocus step 7; right: the same
text from the defocused camera (CAM02). Under each image is the transcription of frozen Qwen2-VL-2B,
read from assets/results/{baseline_sharp,baseline_a}/predictions.csv, with misread characters in red
(the minimal edit alignment of the metric, as in fig10_example.py).

Data: the two original HDC2021 photographs, kept in cache/photos/ and fetched from Zenodo by
fetch_photos.py when missing (about 10 MB of the test set, no full download).
Run: python src/plot/fig01_teaser.py (from the repository root; needs numpy, matplotlib, Pillow, rapidfuzz and LaTeX with mathptmx)
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetch_photos import fetch, photo_path  # noqa: E402  fetches the shown photographs from Zenodo
from save import save  # noqa: E402  writes assets/figures/<name>.{pdf,png,svg}

RESULTS = HERE.parents[1] / "assets" / "results"
FILE = "focusStep_7_timesR_size_30_sample_0001.tif"
CROP = (272, 287, 2013, 1144)   # left, top, right, bottom: the three text lines with a 60-pixel margin
PANELS = (("CAM01", "baseline_sharp", "In focus"),
          ("CAM02", "baseline_a", "Out of focus"))


def photo(camera):
    """Load one photograph, crop it to the text and scale its 99.5th percentile to white.

    Args:
        camera: CAM01 (in focus) or CAM02 (defocused).

    Returns:
        2-D float array in [0, 1].
    """
    # the photograph of sample 1 at step 7, fetched once from Zenodo if it is not there yet
    if not photo_path(7, camera).exists():
        fetch(steps=(7,))
    a = np.asarray(Image.open(photo_path(7, camera))).astype(float)
    left, top, right, bottom = CROP
    return np.clip(a[top:bottom, left:right] / np.percentile(a, 99.5), 0, 1)


def transcription(run):
    """Transcription of the shown photograph by one run, with the characters the metric counts as wrong.

    Args:
        run: result folder under assets/results.

    Returns:
        List of lines, each a list of (character, wrong) pairs.
    """
    with open(RESULTS / run / "predictions.csv", encoding="utf-8", newline="") as fh:
        rec = next(r for r in csv.DictReader(fh) if r["file"] == FILE)
    pred, truth = rec["prediction"], rec["truth"]
    # align without whitespace, as the metric does; replaced or inserted characters are wrong
    p_idx = [i for i, c in enumerate(pred) if not c.isspace()]
    ops = Levenshtein.editops("".join(truth.split()), "".join(pred[i] for i in p_idx))
    wrong = {p_idx[op.dest_pos] for op in ops if op.tag in ("replace", "insert")}
    lines, cur = [], []
    for i, c in enumerate(pred):
        if c == "\n":
            lines.append(cur)
            cur = []
        else:
            cur.append((c, i in wrong))
    lines.append(cur)
    return lines


def write_lines(fig, ax, lines, char_w, line_h):
    """Write a transcription centred under an axes, one character at a time, misread characters in red.

    matplotlib's LaTeX text ignores colour commands, so each character is placed separately; the
    typewriter font is monospaced, so character i of a line sits i character widths from the left.

    Args:
        fig: the figure.
        ax: axes under which to write.
        lines: output of transcription().
        char_w: width of one typewriter character, in inches.
        line_h: line height, in inches.
    """
    box = ax.get_position()
    w_in, h_in = fig.get_size_inches()
    for k, line in enumerate(lines):
        y = box.y0 - (0.06 + (k + 1) * line_h) / h_in
        # each line centred under the photograph
        x0 = (box.x0 + box.x1) / 2 - len(line) * char_w / w_in / 2
        for i, (c, bad) in enumerate(line):
            if c == " ":
                continue
            fig.text(x0 + i * char_w / w_in, y, r"\texttt{" + c + "}", ha="left", va="bottom",
                     fontsize=10, color="#d6312f" if bad else "black")


def main():
    """Draw the two photographs with their transcriptions and save the PDF."""
    # LaTeX with mathptmx: the same Times text as the report body, at its 10 pt size
    plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{mathptmx}",
                         "font.family": "serif", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(3.28, 1.45))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.36, wspace=0.06)
    # width of one typewriter character, measured on ten of them
    probe = fig.text(0, 0, r"\texttt{MMMMMMMMMM}", fontsize=10)
    fig.canvas.draw()
    char_w = probe.get_window_extent().width / fig.dpi / 10
    probe.remove()
    for ax, (camera, run, title) in zip(axes, PANELS):
        ax.imshow(photo(camera), cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_linewidth(0.4)
        ax.set_title(title, fontsize=10, pad=2)
        # the VLM's transcription under the photograph
        write_lines(fig, ax, transcription(run), char_w, 0.15)
    save(fig, "fig01_teaser")


if __name__ == "__main__":
    main()
