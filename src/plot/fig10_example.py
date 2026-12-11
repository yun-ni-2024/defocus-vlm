"""Qualitative example at defocus step 17: four images (figure) and the five transcriptions (table).

Figure 10 and Table 2 of the report. Writes
  assets/figures/fig10_example.{pdf,png,svg}   one column wide, four images side by side, labelled (i)-(iv) in 10 pt Times:
                     (i) the defocused photograph, (ii) the output of (b) Wiener, (iii) the output of
                     (c) Learned Wiener, (iv) the focused photograph. The images are cropped from the
                     poster figure assets/inputs/fig10_views.png, which shows this photograph.
  assets/figures/table2_example.tex           a tabular with a ground-truth row and one row per method (a)-(e), misread characters in red,
                     read from assets/results/<run>/predictions.csv and aligned to the ground truth with
                     the same minimal edit alignment as the metric.

Run: python src/plot/fig10_example.py (from the repository root; needs numpy, matplotlib, Pillow, rapidfuzz and LaTeX with mathptmx)
"""
import csv
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parent))
from save import FIGURES, save  # noqa: E402  writes assets/figures/<name>.{pdf,png,svg}

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "assets" / "results"
POSTER = HERE.parents[1] / "assets" / "inputs" / "fig10_views.png"
FILE = "focusStep_17_timesR_size_30_sample_0011.tif"   # the photograph shown, test step 17
# crop boxes (left, top, right, bottom) of the four image panels in the poster figure
# all 413 x 212 pixels, so the four panels are drawn at the same size (a few pixels trimmed from the
# edges of the first three, which are wider in the poster)
BOXES = [(7, 132, 420, 344), (457, 132, 870, 344), (908, 132, 1321, 344), (1353, 132, 1766, 344)]
# table row label -> result run; letters follow the report's method names
RUNS = {"(a)": "baseline_a", "(b)": "b_wiener", "(c)": "d_text", "(d)": "c_real_text", "(e)": "e1_ctext"}
LATEX_SPECIAL = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "%": r"\%", "&": r"\&",
                 "#": r"\#", "_": r"\_", "$": r"\$", "^": r"\^{}", "~": r"\~{}"}


def draw_images():
    """Crop the four panels from the poster figure and lay them out in one row with (i)-(iv)."""
    # LaTeX with mathptmx: the same Times text as the report body, at its 10 pt size
    plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{mathptmx}",
                         "font.family": "serif", "font.size": 10})
    poster = Image.open(POSTER).convert("L")
    fig, axes = plt.subplots(1, 4, figsize=(3.28, 0.62))
    for ax, box, tag in zip(axes, BOXES, ("(i)", "(ii)", "(iii)", "(iv)")):
        ax.imshow(np.asarray(poster.crop(box)), cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_linewidth(0.4)
        ax.set_xlabel(tag, fontsize=10, labelpad=2)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.27, wspace=0.05)
    save(fig, "fig10_example")


def marked(pred, truth):
    """Typeset a prediction with the characters the alignment counts as wrong in red.

    Args:
        pred: the model's transcription, lines separated by newlines.
        truth: the correct transcription.

    Returns:
        LaTeX string, lines joined by " / ", misread or inserted characters wrapped in \\red{}.
    """
    # align without whitespace, as the metric does, and note which prediction characters are wrong
    p_chars = [(i, c) for i, c in enumerate(pred) if not c.isspace()]
    t_strip = re.sub(r"\s+", "", truth)
    p_strip = "".join(c for _, c in p_chars)
    wrong = set()
    for op in Levenshtein.editops(t_strip, p_strip):
        if op.tag in ("replace", "insert"):
            wrong.add(p_chars[op.dest_pos][0])
    # rebuild the prediction line by line, escaping LaTeX and colouring the wrong characters
    lines, cur = [], []
    for i, c in enumerate(pred):
        if c == "\n":
            lines.append("".join(cur))
            cur = []
            continue
        s = LATEX_SPECIAL.get(c, c)
        cur.append(r"\red{" + s + "}" if i in wrong else s)
    lines.append("".join(cur))
    return " / ".join(lines)


def write_table():
    """Write a tabular with the ground-truth row and one row per method to assets/figures/table2_example.tex."""
    rows, truth = [], None
    for label, run in RUNS.items():
        with open(RESULTS / run / "predictions.csv", encoding="utf-8", newline="") as fh:
            rec = next(r for r in csv.DictReader(fh) if r["file"] == FILE)
        truth = rec["truth"]
        rows.append(f"{label} & \\texttt{{{marked(rec['prediction'], truth)}}}\\\\")
    head = "Truth & \\texttt{" + " / ".join(truth.split("\n")) + "}\\\\\n\\midrule"
    out = FIGURES / "table2_example.tex"
    # the whole tabular, so the report can \input it outside an alignment
    body = "\\begin{tabular}{@{}ll@{}}\n\\toprule\n" + head + "\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    out.write_text(body, encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    draw_images()
    write_table()
