"""Main poster figure: letter and digit accuracy per blur step, one panel each, side by side.

The letters panel compares the methods; the digits panel (no digits in the training set) shows which of
them generalise to characters never seen in training. Five methods are drawn, named and coloured as in
the poster's Methods table: (a) Frozen VLM, (b) Wiener, (c) Adapted encoder, (d) Learned Wiener and
(e) Hybrid (our full method, E1 in the repository). Accuracy is the character accuracy split by class
(src/eval/char_classes.py), averaged over the 40 test photographs of each step; the shaded band is a
bootstrap 95% interval over those photographs.

Sizes are for the poster: the figure is drawn at the width it is printed at (13.8 in), so its text is
at least as large as the poster's smallest text.
"""
import csv
import os
import pathlib
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.plot import style
from src.plot.char_classes import accuracy_with_ci, load_images, spread_labels

# result folder -> (name in the legend, label at the end of the line, colour, marker, filled marker,
# line style). Styled after a systems-paper figure set (assets/routepruner.pdf): muted colours of the
# poster table's hues, a different dash pattern per method so lines stay apart in grey print, small
# markers (hollow for baselines, filled for learned methods), legend in a thin box, no line-end labels.
POSTER = {
    "baseline_a": ("(a) Frozen VLM", "(a)", "#4a4a4a", "o", False, (0, (1.5, 1.5))),
    "b_wiener": ("(b) Wiener", "(b)", "#3a6ea5", "v", False, (0, (5, 2))),
    "c_real_text": ("(c) Adapted encoder", "(c)", "#2e8b67", "s", True, (0, (5, 2, 1.5, 2))),
    "d_text": ("(d) Learned Wiener", "(d)", "#c08a12", "D", True, "-"),
    "e1_ctext": ("(e) Hybrid", "(e)", "#b2302f", "o", True, "-"),
}
# Figure 2, the third panel: the deconvolution methods of (b), scored on all characters (the evaluation's
# own score, as in David's Method B write-up). Wiener keeps its Figure 1 look; the other three get muted
# colours of other hues. Same tuple layout as POSTER.
# method letter -> its colour, for the method labels in the takeaways
METHOD_COLOURS = {v[1].strip("()"): v[2] for v in POSTER.values()}
DECONV = {
    "b_wiener": ("Wiener", "", "#3a6ea5", "v", True, "-"),
    "b_dpir": ("DPIR", "", "#7a5ea8", "s", False, (0, (5, 2))),
    "b_admm_tv": ("ADMM-TV", "", "#5f8a9c", "D", False, (0, (5, 2, 1.5, 2))),
    "b_ram": ("RAM", "", "#a0785a", "^", False, (0, (2.5, 1.5))),
}

# geometry in inches, as printed: three panels of equal size in one row, 13.8 in wide in total
WIDTH = 13.8
# Times has a smaller x-height than the poster's Arial (0.448 vs 0.519 em) and the left column is set in
# 28 pt Arial, so the figure's text is 30 pt Times to look about as large; SCALE stretches every
# text-dependent distance (margins, legend, table rows) from the 20 pt layout it was designed at
FONT = 30                            # points; tick labels, legend, axis labels, caption
SCALE = FONT / 20
LEFT, RIGHT = 1.12, 0.15             # y-axis label and tick labels; room for the last x tick label
GAP_12 = 0.28                        # between the two panels of a row
PLOT_H = 2.4                         # height of the plot areas
BOTTOM = 1.0                         # tick labels and x-axis label under the plots
LEGEND_FONT = FONT - 3               # legend entries
HEIGHT = 30.0                        # drawing canvas; everything is placed from its top down and the saved
                                     # figure is cropped to the content (savefig bbox "tight")
# two frames, styled like the draw.io frames of the poster (pale fill, coloured border, title in the
# border colour), in colours used nowhere else on the poster (it already uses blue, green, yellow,
# orange, red and grey): "Evaluation" a warm cream (an editor-theme background, not the butter yellow of the poster's
# filter boxes), "Example" teal
FRAME_PAD = 0.22                     # inner margin of a frame
FRAME_TITLE_H = 0.55                 # room for a frame's title
FRAME_GAP = 0.2                      # between the two frames
PANEL_TITLE_H = 0.45                 # a one-line title under each plot
EVAL_STYLE = ("#f7f3ea", "#cbb68e", "#8a6a35")      # fill, border, title colour
EXAMPLE_STYLE = ("#f4fafa", "#86bcc2", "#2c6b73")
TITLE_FONT = 24
PASS_LEVEL = 0.70                    # HDC2021: a step is passed at a mean score of at least 70%


def load_overall(results_dir, names):
    """Per-image character accuracy over all characters (predictions.csv, column "accuracy").

    Args:
        results_dir: folder with one result folder per method (assets/results/).
        names: result folder names.

    Returns:
        Dict {name: list of {"step": int, "all": float}}, the shape accuracy_with_ci() expects.
    """
    out = {}
    for n in names:
        with open(pathlib.Path(results_dir) / n / "predictions.csv", encoding="utf-8", newline="") as f:
            out[n] = [{"step": int(r["step"]), "all": float(r["accuracy"])} for r in csv.DictReader(f)]
    return out


def draw_panel(ax, cls, images, band, series=POSTER, emphasise="e1_ctext"):
    """Draw one score for several methods into an axis.

    Args:
        ax: matplotlib axis.
        cls: key of the score in each image record: "letters", "digits" or "all".
        images: dict from load_images() or load_overall().
        band: draw the bootstrap 95% interval of each method as a shaded band.
        series: result folder -> (legend name, end label, colour, marker, filled, line style).
        emphasise: result folder drawn slightly heavier and on top.

    Returns:
        None.
    """
    for name, (label, _, colour, marker, filled, dash) in series.items():
        steps, value, lo, hi = accuracy_with_ci(images[name], cls)
        if band:
            ax.fill_between(steps, lo, hi, color=colour, alpha=0.08, linewidth=0, zorder=2)
        # thin lines and small markers; the emphasised method slightly heavier and on top
        top = name == emphasise
        ax.plot(steps, value, color=colour, linestyle=dash, marker=marker, label=label,
                linewidth=(2.0 if top else 1.5) * 1.3, markersize=(5.5 if top else 4.5) * 1.35,
                markerfacecolor=colour if filled else "white", markeredgecolor=colour, markeredgewidth=1.4,
                zorder=4 if top else 3)
    # short outward ticks, as in the reference figures
    ax.tick_params(direction="out", length=4, width=0.8)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.8)
        ax.spines[side].set_color(style.INK)
    # HDC2021 pass level (a step passes at a mean score of 70%; the challenge scores Tesseract on the
    # middle line, so the protocol differs from ours) as a thin dashed reference line
    ax.axhline(PASS_LEVEL, color=style.INK_SECONDARY, linewidth=1.2, linestyle=(0, (5, 4)), zorder=1)
    # its label on two short lines under the line, in the empty stretch of the letters panel (steps 8-15:
    # every curve there is either above 0.8 or below 0.1)
    if cls == "letters":
        ax.text(11.5, PASS_LEVEL - 0.03, "HDC2021\npass level\n(70%)", color=style.INK_SECONDARY,
                fontsize=FONT - 6, va="top", ha="center", linespacing=1.1)
    ax.grid(False)
    ax.set_xlabel("Defocus step", fontsize=FONT)
    ax.set_xlim(-0.5, 19.5)
    ax.set_xticks([0, 3, 6, 9, 12, 15, 19])
    ax.set_ylim(0, 1.03)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(labelsize=FONT)


# ----- the figure's texts, written freely ------------------------------------------------------------
# One sentence per line is fine: line breaks and repeated spaces count as single spaces when a text is
# wrapped to its width. LaTeX between $...$ is allowed (raw strings, so no escaping). Each sub-caption
# is "<label> <text>" under its panel; panels are numbered (i), (ii) because (a)-(e) name the methods.

LETTERS_LABEL = "(i) Letter accuracy:"
LETTERS_CAPTION = r"""
(e) is the best throughout, followed by the other two trained methods (c) and (d);
at step 19 only (e) stays above 70%.
"""

DIGITS_LABEL = "(ii) Digit accuracy:"
DIGITS_CAPTION = r"""
the methods that train the VLM, (c) and (e), generalize poorly;
(d), which trains only the Wiener filter, generalizes the best.
"""

CAPTION_LABEL = "Figure 1:"
CAPTION = r"""
Character accuracy of the five methods on defocused test photographs
(point: mean over 40 samples of one defocus step; bands: bootstrap 95% intervals).
the accuracy of each character class is the Levenshtein edits on characters of that class.
Letters and digits are scored separately because training set contains only letters,
thus (i) letters compare how well the methods read, and (ii) digits test how well they generalize.
"""

FIG2_LABEL = "Figure 2:"
FIG2_CAPTION = r"""
Character accuracy of each deconvolution method of (b).
Wiener filter is the best overall (mean 83.15%).
Wiener and DPIR still read 41.8% and 40.1% under the strongest defocus (steps 16-19),
while ADMM-TV and RAM fall below 4%.
So the learned methods (d) and (e) build on the Wiener filter.
"""

# Figure 2 names its curves in the plot instead of a legend, every name inside the plot area: position
# (defocus step, accuracy), alignment, and optionally two steps whose segment of the curve the name is
# tilted along. Wiener and DPIR overlap all the way, so their names flank their steep fall (steps 16-18),
# Wiener on the right of it and DPIR on the left; ADMM-TV runs along its own fall in the gap above RAM
DECONV_LABELS = {
    "b_wiener": (18.0, 0.58, "center", (16, 18)),
    "b_dpir": (15.9, 0.42, "center", (16, 18)),
    "b_admm_tv": (10.3, 0.53, "center", (10, 14)),
    "b_ram": (4.6, 0.48, "center", None),
}
LABEL_FONT = FONT - 6                # the in-plot names

# the takeaways, in the empty right half of the Evaluation frame's second row: one list of
# (text, bold) runs per takeaway, wrapped to the space; set in the Example frame's text font
TAKEAWAYS = [
    [("Hybrid (e) reads best:", True),
     ("it stays above 70% all the way (89.6% at step 19)", False)],
    [("Training the VLM ((c), (e)) hurts generalization:", True),
     ("training only the filter (d) does best at digits.", False)],
    [("Wiener is the best classical deblurrer,", True), ("so (d) and (e) build on it.", False)],
]

# a very short title under each plot, saying what it shows
PANEL_TITLES = {
    "letters": "Letter accuracy",
    "digits": "Digit accuracy",
    "deconv": "Deconvolution methods of (b)",
}

# Figure 3 has no caption: each row of the reading table ends in an arrow and a short note on what the
# method did with this photograph
FIG3_NOTES = {
    "baseline_a": "totally wrong",
    "b_wiener": "invents words",
    "c_real_text": "bad at digits",
    "d_text": "keeps most digits",
    "e1_ctext": "almost all correct",
}

# the photograph of Figure 3: the step-17 test photograph whose accuracy under (e) is closest to (e)'s mean
# at that step, among those with a digit (rule of src/plot/examples.py)
EXAMPLE_FILE = "focusStep_17_timesR_size_30_sample_0011.tif"
EXAMPLE_GROUP = "steps_15_to_19"
EXAMPLE_STEP = 17
EXAMPLE_CROP = (140, 100, 910, 490)  # text block in the 1024-wide image the VLM receives
EXAMPLE_MAX_CHARS = 36               # longest reading shown in full (ground truth: 36 with the " / ")
MONO_FONT = round(18 * SCALE)
# the Example frame's words use the draw.io figure's font, Helvetica (Arial on Windows); its numbers stay in
# Times and its transcriptions in Consolas; 28 pt Arial is the poster's body size, and the figure is printed at about 1:1
EX_FAMILY, EX_FONT = "Arial", 28
MONO_FAMILY = "Consolas"             # the transcriptions keep Consolas
MONO_ADVANCE = 1126 / 2048           # Consolas: every character is 0.55 em wide
WRONG = "#c0362c"


def text_width(fig, renderer, s, weight="normal", size=FONT, family=None):
    """Rendered width of a string in inches.

    Args:
        fig: the figure.
        renderer: its renderer.
        s: the string.
        weight: "normal" or "bold".
        size: font size in points.
        family: font family (None: the default serif).

    Returns:
        Width in inches.
    """
    t = fig.text(0, 0, s, fontsize=size, fontweight=weight, **({"family": family} if family else {}))
    w = t.get_window_extent(renderer).width / fig.dpi
    t.remove()
    return w


def write_block(fig, renderer, label, text, left, right, top, centre=False):
    """Write a label followed by text, wrapped and justified to the span [left, right] (inches).

    Lines are filled by measuring rendered widths. Every line but the last is justified: its words are
    spread so the line reaches both edges of the span. The last line is set at natural spacing, left
    aligned, or centred when centre is True. The label is the first word of the first line.

    Args:
        fig: the figure.
        renderer: its renderer.
        label: lead-in, e.g. "Figure 1:".
        text: the rest of the text.
        left, right: horizontal span in inches.
        top: top of the first line in inches from the figure's bottom.
        centre: centre the last line instead of aligning it left.

    Returns:
        The bottom of the last line, in inches.
    """
    span = right - left
    space = text_width(fig, renderer, "a b") - text_width(fig, renderer, "ab")     # one normal space
    # words, but a $...$ formula (with any trailing punctuation) stays one unit so it is never split
    words = [label] + re.findall(r"\$[^$]*\$\S*|\S+", text)
    widths = [text_width(fig, renderer, w) for w in words]
    # choose the line breaks for the whole paragraph at once (a simplified TeX line breaker): every line
    # but the last is justified, and the breaks minimise the summed squared stretch of the gaps away from a
    # normal space; gaps may shrink to 75% of a space but not below
    n = len(words)

    def badness(i, j):
        """Cost of setting words i..j-1 as one line; None if they do not fit."""
        cnt, total = j - i, sum(widths[i:j])
        if total + 0.75 * space * (cnt - 1) > span:
            return None
        if j == n:                                     # last line: natural spacing, no cost if it fits
            return 0.0 if total + space * (cnt - 1) <= span else ((total + space * (cnt - 1) - span) / space) ** 2
        if cnt == 1:                                   # a lone word stretched across the line
            return 50.0
        gap = (span - total) / (cnt - 1)
        return ((gap - space) / space) ** 2
    best = [0.0] + [float("inf")] * n                  # best[j]: least cost of setting words 0..j-1
    prev = [0] * (n + 1)
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            b = badness(i, j)
            if b is None:
                break
            if best[i] + b < best[j]:
                best[j], prev[j] = best[i] + b, i
    lines, j = [], n
    while j > 0:
        lines.insert(0, list(range(prev[j], j)))
        j = prev[j]
    step = FONT * 1.35 / 72                                            # line spacing in inches
    for k, line in enumerate(lines):
        y = (top - k * step) / HEIGHT
        natural = sum(widths[i] for i in line) + space * (len(line) - 1)
        last = k == len(lines) - 1
        if last or len(line) == 1:
            gap = space
            x = left + ((span - natural) / 2 if centre and last else 0)
        else:
            gap = (span - sum(widths[i] for i in line)) / (len(line) - 1)
            x = left
        for i in line:
            fig.text(x / WIDTH, y, words[i], fontsize=FONT, va="top", ha="left")
            x += widths[i] + gap
    return top - len(lines) * step


def add_captions(fig, axes, gap=0.15):
    """Paper-style captions under the panels.

    Under the two Figure 1 panels: one sub-caption centred under each, then the Figure 1 caption spanning
    both. Under the Figure 2 panel: its caption, left-aligned, starting on the same line as the
    sub-captions (it may run longer).

    Args:
        fig: the figure.
        axes: the three panel axes (letters, digits, deconvolution).
        gap: space between blocks of text, in inches.

    Returns:
        None.
    """
    renderer = fig.canvas.get_renderer()
    top = min(ax.get_tightbbox(renderer).y0 for ax in axes) / fig.dpi - gap
    bottom = top
    subs = ((LETTERS_LABEL, LETTERS_CAPTION), (DIGITS_LABEL, DIGITS_CAPTION))
    for ax, (label, text) in zip(axes[:2], subs):
        pos = ax.get_position()
        b = write_block(fig, renderer, label, text, pos.x0 * WIDTH, pos.x1 * WIDTH, top, centre=True)
        bottom = min(bottom, b)
    left = axes[0].get_tightbbox(renderer).x0 / fig.dpi
    b1 = write_block(fig, renderer, CAPTION_LABEL, CAPTION, left, axes[1].get_position().x1 * WIDTH,
                     bottom - 2 * gap)
    pos = axes[2].get_position()
    b2 = write_block(fig, renderer, FIG2_LABEL, FIG2_CAPTION, pos.x0 * WIDTH, pos.x1 * WIDTH, top)
    return min(b1, b2), left


def example_root(results_dir):
    """Folder that holds the example photographs (HDC2021 layout), or None if they are not present.

    It is DEFOCUS_ROOT when set, else the poster's copy (project/poster/defocus_root, next to the
    repository).

    Args:
        results_dir: the repository's assets/results/ folder (used to find the poster folder).

    Returns:
        pathlib.Path or None.
    """
    candidates = []
    if os.environ.get("DEFOCUS_ROOT"):
        candidates.append(pathlib.Path(os.environ["DEFOCUS_ROOT"]))
    candidates.append(pathlib.Path(results_dir).resolve().parents[2] / "poster" / "defocus_root")
    for root in candidates:
        if (root / "data" / "hdc2021" / "test" / EXAMPLE_GROUP / "CAM02_blurred" / EXAMPLE_FILE).exists():
            return root
    return None


def draw_reading(fig, x, y, text, mask, size=MONO_FONT):
    """Write a transcription in monospace, one character at a time, wrong characters in red.

    Line breaks of the transcription are shown as " / ".

    Args:
        fig: the figure.
        x, y: start of the text (left, vertical centre) in inches.
        text: the transcription.
        mask: one boolean per character of text (True = wrong), or None for the ground truth.
        size: font size in points.

    Returns:
        None.
    """
    adv = MONO_ADVANCE * size / 72                             # fixed advance per character
    shown = []
    for c, m in zip(text, mask or [False] * len(text)):
        if c == "\n":
            shown.extend([(" ", False), ("/", False), (" ", False)])
        else:
            shown.append((c, m))
    for k, (c, m) in enumerate(shown[:EXAMPLE_MAX_CHARS]):
        fig.text((x + k * adv) / WIDTH, y / HEIGHT, c, fontsize=size, family=MONO_FAMILY,
                 color=WRONG if m else style.INK, va="center", ha="left",
                 fontweight="bold" if mask is None else "normal")


def draw_examples_row(fig, results_dir, left, right, top):
    """Figure 3: one test photograph at step 17, the images the VLM sees, and what each method reads.

    Top: four images in a row, as the VLM receives them and cropped to the text block: the blurred
    photograph (the input), the output of the Wiener filter (b), the output of the Learned Wiener (d), and
    the sharp photograph of the same text. Below, on the left: the ground truth and the five methods'
    readings from their test runs (predictions.csv), wrong characters in red, with each reading's
    character accuracy. Below, on the right: the Figure 3 caption. The two filters are run here on the CPU
    with the configurations of their test runs (configs/b_wiener.yaml, configs/d_text.yaml).

    Args:
        fig: the figure.
        results_dir: folder with one result folder per method.
        left, right: horizontal span of the row in inches.
        top: top of the row in inches from the figure's bottom (may be negative).

    Returns:
        The bottom of the table, in inches.
    """
    from src.data.hdc import test_samples
    from src.data.image import load_tif, to_pil
    from src.plot.examples import read_predictions, wrong_mask
    from src.restore import build_restorer
    from src.utils.run import REPO, load_config
    root = example_root(results_dir)
    os.environ["DEFOCUS_ROOT"] = str(root)                          # the filters read their caches from here
    preds = {m: read_predictions(results_dir, m)[EXAMPLE_FILE] for m in POSTER}
    sample = next(s for s in test_samples(steps=[EXAMPLE_STEP]) if s.blurred.name == EXAMPLE_FILE)
    blurred = load_tif(sample.blurred, 99.5)
    filtered = []
    for cfg_name in ("b_wiener", "d_text"):
        restore = dict(load_config(REPO / "configs" / f"{cfg_name}.yaml")["restore"])
        if "device" in restore:
            restore["device"] = "cpu"
        filtered.append(build_restorer(restore)(blurred, sample))
    images = [(blurred, f"Blurred input\n(step {EXAMPLE_STEP})"), (filtered[0], "(b) Wiener\noutput"),
              (filtered[1], "(d) Learned\nWiener output"), (load_tif(sample.sharp, 99.5), "Ground\ntruth")]
    # the four images in one row, each with its label above it
    gap = 0.18
    img_w = (right - left - 3 * gap) / 4
    img_h = img_w * (EXAMPLE_CROP[3] - EXAMPLE_CROP[1]) / (EXAMPLE_CROP[2] - EXAMPLE_CROP[0])
    label_h = 2 * 1.12 * EX_FONT / 72 + 0.04  # two-line labels
    for k, (im, name) in enumerate(images):
        x = left + k * (img_w + gap)
        fig.text((x + img_w / 2) / WIDTH, top / HEIGHT, name, fontsize=EX_FONT, family=EX_FAMILY, va="top", ha="center",
                 linespacing=1.1)
        ax = fig.add_axes([x / WIDTH, (top - label_h - img_h) / HEIGHT, img_w / WIDTH, img_h / HEIGHT])
        ax.imshow(to_pil(im, 1024).crop(EXAMPLE_CROP), cmap="gray")
        ax.set_axis_off()
    table_top = top - label_h - img_h - 0.2
    # readings, compact: first row the ground truth (with the accuracy column's heading), then one row per
    # method: colour square, short name, accuracy, transcription
    renderer = fig.canvas.get_renderer()
    x_sq = left
    x_name = x_sq + 0.3 * SCALE
    # the accuracy column is right-aligned (heading and values share its right edge); the heading may reach
    # left over the name column, which is empty in the heading row
    x_acc = x_name + text_width(fig, renderer, "(e)", size=EX_FONT, family=EX_FAMILY) + 0.25 + text_width(fig, renderer, "0.00")
    x_text = x_acc + 0.35
    # right to left: the notes end at the row's right edge, the arrows sit before them, and the readings get
    # the rest (their monospace size is chosen so the longest one just fits)
    note_w = max(text_width(fig, renderer, n, size=EX_FONT, family=EX_FAMILY) for n in FIG3_NOTES.values())
    x_note = right - note_w
    x_arrow0, x_arrow1 = x_note - 0.12 - 0.55, x_note - 0.12
    mono = (x_arrow0 - 0.2 - x_text) / (EXAMPLE_MAX_CHARS * MONO_ADVANCE) * 72
    rows = [(None, preds["baseline_a"]["truth"], None, None)]
    for m in POSTER:
        r = preds[m]
        rows.append((m, r["prediction"], wrong_mask(r["prediction"], r["truth"]), float(r["accuracy"])))
    row_h = max(0.52, 1.3 * mono / 72)
    sq = 0.2 * SCALE                                                # side of the colour square, inches
    for k, (m, text, mask, acc) in enumerate(rows):
        yc = table_top - (k + 0.5) * row_h
        if m is None:
            fig.text(x_acc / WIDTH, yc / HEIGHT, "accuracy", fontsize=EX_FONT, family=EX_FAMILY, va="center", ha="right",
                     color=style.INK_SECONDARY)
        else:
            colour = POSTER[m][2]
            fig.patches.append(plt.Rectangle((x_sq / WIDTH, (yc - sq / 2) / HEIGHT), sq / WIDTH, sq / HEIGHT,
                                             transform=fig.transFigure, color=colour, figure=fig))
            fig.text(x_name / WIDTH, yc / HEIGHT, POSTER[m][1], fontsize=EX_FONT, family=EX_FAMILY, va="center", ha="left")
            fig.text(x_acc / WIDTH, yc / HEIGHT, f"{acc:.2f}", fontsize=FONT, va="center", ha="right",
                     color=style.INK_SECONDARY)
            # arrow out of the row, then the note
            fig.patches.append(FancyArrowPatch((x_arrow0 / WIDTH, yc / HEIGHT), (x_arrow1 / WIDTH, yc / HEIGHT),
                                               transform=fig.transFigure, arrowstyle="-|>", mutation_scale=22,
                                               color=style.INK_SECONDARY, linewidth=1.5, figure=fig))
            fig.text(x_note / WIDTH, yc / HEIGHT, FIG3_NOTES[m], fontsize=EX_FONT, family=EX_FAMILY, va="center",
                     ha="left")
        draw_reading(fig, x_text, yc, text, mask, size=mono)
    return table_top - len(rows) * row_h


def write_bullets(fig, renderer, items, left, right, top, size, family, gap=0.12):
    """Bulleted paragraphs of mixed bold/normal runs, wrapped word by word to [left, right] (inches).

    Args:
        fig: the figure.
        renderer: its renderer.
        items: one list of (text, bold) runs per bullet.
        left, right: horizontal span in inches (the bullet sits at left, the text a little right of it).
        top: top of the first line, inches from the canvas bottom.
        size: font size in points.
        family: font family.
        gap: extra space between bullets, inches.

    Returns:
        The bottom of the last line, in inches.
    """
    step = size * 1.15 / 72                          # line spacing
    indent = text_width(fig, renderer, "\u2022 ", size=size, family=family)
    space = (text_width(fig, renderer, "a b", size=size, family=family)
             - text_width(fig, renderer, "ab", size=size, family=family))
    y = top
    x0 = left + indent
    for runs in items:
        # break the bullet's words into lines that fit the span
        words = [(word, "bold" if bold else "normal") for text, bold in runs for word in text.split()]
        lines, line, used = [], [], 0.0
        for word, weight in words:
            w = text_width(fig, renderer, word, weight=weight, size=size, family=family)
            if line and used + space + w > right - x0:
                lines.append(line)
                line, used = [], 0.0
            used += (space if line else 0.0) + w
            line.append((word, weight, w))
        lines.append(line)
        # the bullet, then the lines, left-aligned
        fig.text(left / WIDTH, y / HEIGHT, "•", fontsize=size, family=family, va="top", ha="left")
        for k, line in enumerate(lines):
            gap_w = space                            # left-aligned, normal word spacing
            x = x0
            for word, weight, w in line:
                # a method label "(a)".."(e)" at the start of a word is drawn in that method's colour
                m = re.match(r"(\(?)(\(([a-e])\))(.*)$", word)
                if m and m.group(3) in METHOD_COLOURS:
                    # pieces: an optional outer "(" in black, the label in colour, the rest in black
                    xx = x
                    for piece, colour in ((m.group(1), None), (m.group(2), METHOD_COLOURS[m.group(3)]),
                                          (m.group(4), None)):
                        if not piece:
                            continue
                        fig.text(xx / WIDTH, y / HEIGHT, piece, fontsize=size, family=family,
                                 fontweight=weight, color=colour or style.INK, va="top", ha="left")
                        xx += text_width(fig, renderer, piece, weight=weight, size=size, family=family)
                else:
                    fig.text(x / WIDTH, y / HEIGHT, word, fontsize=size, family=family, fontweight=weight,
                             va="top", ha="left")
                x += w + gap_w
            y -= step
        y -= gap
    return y + gap


def add_legend(fig, axes, ncol, box_top):
    """A legend in a thin grey box above a row of panels: the box is exactly as wide as their plot areas,
    hangs from box_top and fits the entries with a small even margin.

    Args:
        fig: the figure.
        axes: the panels the legend belongs to (it takes the handles of the first).
        ncol: number of columns.
        box_top: top edge of the box, inches from the canvas bottom.

    Returns:
        The bottom edge of the box, in inches.
    """
    handles, labels = axes[0].get_legend_handles_labels()
    x0, x1 = axes[0].get_position().x0 * WIDTH, axes[-1].get_position().x1 * WIDTH
    pad = 0.12                                       # margin between the box and the entries, inches
    leg = fig.legend(handles, labels, loc="lower left", ncol=ncol, mode="expand",
                     bbox_to_anchor=((x0 + pad) / WIDTH, 0.5, (x1 - x0 - 2 * pad) / WIDTH, 0.01),
                     fontsize=LEGEND_FONT, handlelength=1.6, handletextpad=0.4, columnspacing=0.6,
                     labelspacing=0.2, frameon=False, borderpad=0, borderaxespad=0)
    # measure the entries, then hang them from the box top
    fig.canvas.draw()
    lh = leg.get_window_extent().height / fig.dpi
    y0 = box_top - pad - lh
    leg.set_bbox_to_anchor(((x0 + pad) / WIDTH, y0 / HEIGHT, (x1 - x0 - 2 * pad) / WIDTH, 0.01),
                           transform=fig.transFigure)
    fig.patches.append(plt.Rectangle((x0 / WIDTH, (y0 - pad) / HEIGHT), (x1 - x0) / WIDTH,
                                     (lh + 2 * pad) / HEIGHT, transform=fig.transFigure, facecolor="white",
                                     edgecolor="#b5b4ae", linewidth=0.8, zorder=0, figure=fig))
    return y0 - pad


def add_frame(fig, top, bottom, title, colours):
    """A full-width frame behind a part of the figure, with its title at the top left.

    Args:
        fig: the figure.
        top, bottom: vertical extent in inches from the canvas bottom.
        title: the frame's title.
        colours: (fill, border, title colour).

    Returns:
        None.
    """
    fill, line, ink = colours
    # in figure fractions (the tight crop at save time only shifts transFigure); mutation_aspect keeps the
    # rounded corners circular although x and y fractions have different lengths
    r = 0.12                                          # corner radius, inches
    fig.patches.append(FancyBboxPatch((0, bottom / HEIGHT), 1, (top - bottom) / HEIGHT,
                                      transform=fig.transFigure, mutation_aspect=WIDTH / HEIGHT,
                                      boxstyle=f"round,pad=0,rounding_size={r / WIDTH}", facecolor=fill,
                                      edgecolor=line, linewidth=1.5, zorder=-10, figure=fig))
    fig.text(FRAME_PAD / WIDTH, (top - 0.12) / HEIGHT, title, fontsize=FONT, fontweight="bold",
             color=ink, va="top", ha="left", family="Arial")


def draw_main(results_dir, out_dir, band=True, formats=("pdf", "png")):
    """Draw the main poster figure and save it.

    Args:
        results_dir: folder with one result folder per method (assets/results/).
        out_dir: folder for the figure, written as main.<fmt>.
        band: draw the bootstrap 95% interval of each method as a shaded band.
        formats: file formats to write.

    Returns:
        List of written paths.
    """
    style.apply()
    # paper-style serif text: Times (as in the CVPR template), with matching STIX maths
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                         "mathtext.fontset": "stix", "font.monospace": ["Courier New", "DejaVu Sans Mono"]})
    images = load_images(results_dir, list(POSTER))
    overall = load_overall(results_dir, list(DECONV))
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    # three plot areas of one size: Figure 1's two panels fill the first row, Figure 2 the left half of
    # the second row; its legend sits in the right half
    pw = (WIDTH - 2 * FRAME_PAD - LEFT - RIGHT - GAP_12) / 2
    x_left = FRAME_PAD + LEFT
    x_right = x_left + pw + GAP_12

    def panel(x, top):
        """A plot area of the common size whose top edge is at `top` (inches)."""
        ax = fig.add_axes([x / WIDTH, (top - PLOT_H) / HEIGHT, pw / WIDTH, PLOT_H / HEIGHT])
        ax.set_facecolor("white")
        return ax

    eval_top = HEIGHT - 0.1
    row1 = [panel(x_left, HEIGHT / 2), panel(x_right, HEIGHT / 2)]   # moved up once the legend is placed
    for ax, cls in zip(row1, ("letters", "digits")):
        draw_panel(ax, cls, images, band)
    legend_bottom = add_legend(fig, row1, ncol=3, box_top=eval_top - FRAME_TITLE_H)
    row1_top = legend_bottom - 0.08
    for ax in row1:
        ax.set_position([ax.get_position().x0, (row1_top - PLOT_H) / HEIGHT, pw / WIDTH, PLOT_H / HEIGHT])
    # second row: Figure 2's panel, its four methods named directly on the curves (no legend)
    row2_top = row1_top - PLOT_H - BOTTOM - PANEL_TITLE_H - 0.15
    ax2 = panel(x_left, row2_top)
    draw_panel(ax2, "all", overall, band, series=DECONV, emphasise="b_wiener")
    steps2, acc2 = {}, {}
    for key in DECONV:
        st, val, _, _ = accuracy_with_ci(overall[key], "all")
        steps2[key], acc2[key] = list(st), list(val)
    for key, (x, y, ha, follow) in DECONV_LABELS.items():
        angle = 0.0
        if follow is not None:
            # the curve's on-screen angle between the two steps, so the label runs parallel to it
            a, b = follow
            ya, yb = acc2[key][steps2[key].index(a)], acc2[key][steps2[key].index(b)]
            (pa, qa), (pb, qb) = ax2.transData.transform([(a, ya), (b, yb)])
            angle = np.degrees(np.arctan2(qb - qa, pb - pa))
        ax2.text(x, y, DECONV[key][0], color=DECONV[key][2], fontsize=LABEL_FONT, ha=ha, va="center",
                 rotation=angle, rotation_mode="anchor")
    for ax in (row1[0], ax2):
        ax.set_ylabel("Character accuracy", fontsize=FONT)
    row1[1].tick_params(labelleft=False)
    # the short titles, centred under each plot, below its x-axis label
    for ax, key in ((row1[0], "letters"), (row1[1], "digits"), (ax2, "deconv")):
        pos = ax.get_position()
        fig.text((pos.x0 + pos.x1) / 2, (pos.y0 * HEIGHT - BOTTOM) / HEIGHT, PANEL_TITLES[key],
                 fontsize=FONT, fontweight="bold", va="top", ha="center")
    # the takeaways in the right half of the second row, starting level with the top of Figure 2's plot
    bullets_bottom = write_bullets(fig, fig.canvas.get_renderer(), TAKEAWAYS, x_right,
                                   WIDTH - FRAME_PAD, row2_top - 0.2, EX_FONT - 2, EX_FAMILY)
    # the frame ends below whichever is lower: Figure 2's title or the last takeaway
    eval_bottom = min(row2_top - PLOT_H - BOTTOM - PANEL_TITLE_H, bullets_bottom) - 0.05
    add_frame(fig, eval_top, eval_bottom, "Evaluation", EVAL_STYLE)
    # Example frame: the step-17 photograph and what each method reads, if the photographs are available
    if example_root(results_dir) is not None:
        ex_top = eval_bottom - FRAME_GAP
        ex_bottom = draw_examples_row(fig, results_dir, FRAME_PAD, WIDTH - FRAME_PAD,
                                      ex_top - FRAME_TITLE_H) - FRAME_PAD
        add_frame(fig, ex_top, ex_bottom, "Example", EXAMPLE_STYLE)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        path = out_dir / f"main.{fmt}"
        fig.savefig(path)
        written.append(path)
    plt.close(fig)
    return written
