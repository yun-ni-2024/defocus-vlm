"""Figure: what the methods see and what they read, for one test photograph per blur step.

Each row is one test photograph: the blurred photograph (input of (a) and (c)), the output of the (b)
Wiener filter, the output of the (d) learned filter (input of (d) and E1), the sharp photograph, and
what each method read, with wrong characters in red. Images are shown as the VLM receives them (after
to_pil() at the configured size), cropped to the text block; transcriptions come from the methods'
test runs (assets/results/<config>/predictions.csv), so nothing is read again.

The photograph of each step is chosen by a fixed rule, not by eye: among the step's photographs whose
text contains a digit, the one whose accuracy under the reference method (E1) is closest to that
method's mean accuracy at the step (ties broken by file name).
"""
import csv
import pathlib

import matplotlib.pyplot as plt
from rapidfuzz.distance import Levenshtein

from src.data.hdc import test_samples
from src.data.image import load_tif, to_pil
from src.eval.metrics import normalise
from src.plot import style
from src.restore import build_restorer
from src.utils.run import REPO, load_config

STEPS = (8, 14, 17)
# methods whose transcription is listed, in this order
READERS = ["baseline_a", "b_wiener", "c_real_text", "d_text", "e1_ctext"]
# method used to choose a typical photograph
REFERENCE_METHOD = "e1_ctext"
# crop of the text block in the image the VLM receives (x0, y0, x1, y1), in pixels of the 1024-wide image
CROP = (140, 100, 910, 490)
# longest transcription shown in full; longer ones (invented text) are cut
MAX_CHARS = 40
WRONG = "#c0362c"


def read_predictions(results_dir, method):
    """Per-image predictions of one method's test run.

    Args:
        results_dir: folder with one result folder per method (assets/results/).
        method: result folder name.

    Returns:
        Dict {file name: row of predictions.csv}.
    """
    with open(pathlib.Path(results_dir) / method / "predictions.csv", encoding="utf-8", newline="") as f:
        rows = {row["file"]: row for row in csv.DictReader(f)}
    # the files are checked out with Windows line breaks on some machines: drop the carriage returns
    for row in rows.values():
        row["truth"] = row["truth"].replace(chr(13), "")
        row["prediction"] = row["prediction"].replace(chr(13), "")
    return rows


def choose_examples(results_dir, steps=STEPS, method=REFERENCE_METHOD):
    """Pick one typical test photograph per step (the rule in the module docstring).

    Args:
        results_dir: folder with one result folder per method.
        steps: blur steps to pick from.
        method: reference method whose accuracy defines "typical".

    Returns:
        List of file names, one per step.
    """
    rows = read_predictions(results_dir, method).values()
    chosen = []
    for step in steps:
        at_step = [r for r in rows if int(r["step"]) == step]
        mean = sum(float(r["accuracy"]) for r in at_step) / len(at_step)
        # only photographs with a digit, so the figure shows letters and digits
        with_digit = [r for r in at_step if any(c.isdigit() for c in r["truth"])]
        best = min(with_digit, key=lambda r: (abs(float(r["accuracy"]) - mean), r["file"]))
        chosen.append(best["file"])
    return chosen


def wrong_mask(pred, truth):
    """Which characters of a transcription are wrong.

    Args:
        pred: the model's transcription (with its line breaks and spaces).
        truth: the correct transcription.

    Returns:
        List of booleans, one per character of `pred`: True for a non-whitespace character that the
        edit-distance alignment (whitespace removed, as in the evaluation) substitutes or inserts.
    """
    t, p = normalise(truth), normalise(pred)
    bad = set()
    for op in Levenshtein.editops(t, p):
        if op.tag in ("replace", "insert"):
            bad.add(op.dest_pos)
    mask, k = [], 0
    for c in pred:
        if c.isspace():
            mask.append(False)
        else:
            mask.append(k in bad)
            k += 1
    return mask


def draw_reading(ax, x, y, label, text, mask, acc, color):
    """Write one method's transcription, character by character, wrong ones in red.

    Args:
        ax: axis used as a text panel (axes coordinates).
        x, y: position of the line in axes coordinates.
        label: method name.
        text: transcription; line breaks are shown as " / ".
        mask: wrong_mask() of the text (True = wrong), or None for the ground truth.
        acc: accuracy of this transcription, or None.
        color: colour of the method's marker, or None.

    Returns:
        None.
    """
    if color is not None:
        ax.plot(x, y, marker="s", markersize=5, color=color, transform=ax.transAxes, clip_on=False)
    ax.text(x + 0.03, y, label, transform=ax.transAxes, va="center", fontsize=8.5, color=style.INK)
    # the accuracy between the name and the transcription
    if acc is not None:
        ax.text(x + 0.2, y, f"{acc:.2f}", transform=ax.transAxes, va="center", ha="right", fontsize=8.5,
                color=style.INK_SECONDARY)
    # the transcription as one line, cut if it runs too long
    chars = [(c, False if mask is None else m) for c, m in zip(text, mask or [False] * len(text))]
    shown, n = [], 0
    for c, m in chars:
        if n >= MAX_CHARS:
            shown.append(("…", False))
            break
        if c == "\n":
            shown.extend([(" ", False), ("/", False), (" ", False)])
            n += 3
        else:
            shown.append((c, m))
            n += 1
    # monospace characters at fixed offsets, so colours can change per character
    for i, (c, m) in enumerate(shown):
        ax.annotate(c, xy=(x + 0.24, y), xycoords="axes fraction", xytext=(i * 5.3, 0), textcoords="offset points",
                    va="center", fontsize=8.5, family="monospace", color=WRONG if m else style.INK,
                    fontweight="bold" if mask is None else "normal")


def draw_examples(results_dir, out_path, files=None):
    """Draw the example figure and save it.

    Args:
        results_dir: folder with one result folder per method (assets/results/).
        out_path: file to write; the suffix (.pdf, .png) picks the format.
        files: test photographs to show (file names), default choose_examples().

    Returns:
        The output path.
    """
    style.apply()
    files = files or choose_examples(results_dir)
    preds = {m: read_predictions(results_dir, m) for m in READERS}
    # the photographs' samples (paths and texts), and the two filters as configured for the test runs
    by_file = {s.blurred.name: s for s in test_samples(steps=sorted({int(preds[READERS[0]][f]["step"]) for f in files}))}
    b_cfg = load_config(REPO / "configs" / "b_wiener.yaml")
    d_cfg = load_config(REPO / "configs" / "d_text.yaml")
    d_restore = dict(d_cfg["restore"], device="cpu")
    b_filter, d_filter = build_restorer(b_cfg["restore"]), build_restorer(d_restore)
    img = d_cfg["image"]

    fig = plt.figure(figsize=(15, 2.25 * len(files) + 0.6))
    grid = fig.add_gridspec(len(files), 5, width_ratios=[1, 1, 1, 1, 1.75], wspace=0.06, hspace=0.12)
    headers = ["blurred photograph\n(input of (a), (c))", "(b) Wiener filter", "(d) learned filter\n(input of (d), E1)",
               "sharp photograph\n(reference)", "what each method reads: accuracy, transcription (wrong characters in red)"]
    for row, name in enumerate(files):
        s = by_file[name]
        a = load_tif(s.blurred, img["white_percentile"])
        images = [a, b_filter(a, s), d_filter(a, s), load_tif(s.sharp, img["white_percentile"])]
        for col, im in enumerate(images):
            ax = fig.add_subplot(grid[row, col])
            # the image as the VLM receives it, cropped to the text block
            ax.imshow(to_pil(im, img["long_side"]).crop(CROP))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(headers[col], fontsize=9, color=style.INK)
            if col == 0:
                ax.set_ylabel(f"step {s.step}", fontsize=10, color=style.INK, fontweight="bold")
        # the text panel: ground truth, then each method
        ax = fig.add_subplot(grid[row, 4])
        ax.axis("off")
        if row == 0:
            ax.set_title(headers[4], fontsize=9, color=style.INK)
        truth = preds[READERS[0]][name]["truth"]
        ys = [0.9 - 0.16 * i for i in range(len(READERS) + 1)]
        draw_reading(ax, 0.0, ys[0], "correct", truth, None, None, None)
        for y, m in zip(ys[1:], READERS):
            r = preds[m][name]
            look = style.METHODS[m]
            draw_reading(ax, 0.0, y, look["short"], r["prediction"], wrong_mask(r["prediction"], truth),
                         float(r["accuracy"]), look["color"])
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
