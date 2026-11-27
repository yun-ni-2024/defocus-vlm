"""Which characters a transcription got right, split into digits and letters.

The evaluation's character accuracy (metrics.char_accuracy) is one number per image and cannot say
which characters were missed. Here the ground truth and the prediction are matched character by
character, so digits and letters can be compared (the training set has no digits, the test set does).

A character is matched if it lies in a matching block of difflib.SequenceMatcher between the ground
truth and the prediction, with whitespace removed from both (as in the evaluation). Per class:

    recall    = matched ground-truth characters / ground-truth characters
    precision = matched predicted characters / predicted characters
    F1        = 2 * recall * precision / (recall + precision)

Recall alone can be raised by writing many characters of a class: under heavy blur the frozen VLM
writes coordinate-like strings such as "(181,187),(807,484)", and some of those digits match the
ground truth by chance. Precision falls in that case, so F1 is the measure to compare. Predicted
characters that are not digits (letters and punctuation) count as letters. These measures differ
from the edit-distance accuracy, so the numbers are not directly comparable with it.
"""
import csv
import difflib

from src.eval.metrics import normalise

CLASSES = ("digits", "letters")


def match_masks(pred, truth):
    """Mark each ground-truth and each predicted character as matched or not.

    Args:
        pred: the model's transcription.
        truth: the correct transcription.

    Returns:
        (t, t_mask, p, p_mask): the ground truth and the prediction without whitespace, each with a
        list of booleans of the same length, True where the character lies in a matched block.
    """
    t, p = normalise(truth), normalise(pred)
    t_mask, p_mask = [False] * len(t), [False] * len(p)
    # autojunk=False: with the default, frequent characters of long strings are ignored when matching
    for block in difflib.SequenceMatcher(None, t, p, autojunk=False).get_matching_blocks():
        for k in range(block.size):
            t_mask[block.a + k] = True
            p_mask[block.b + k] = True
    return t, t_mask, p, p_mask


def read_mask(pred, truth):
    """Mark each ground-truth character as read or not.

    Args:
        pred: the model's transcription.
        truth: the correct transcription.

    Returns:
        (t, mask): the ground truth without whitespace and its matched flags (see match_masks()).
    """
    t, t_mask, _, _ = match_masks(pred, truth)
    return t, t_mask


def char_class(c):
    """Class of one character.

    Args:
        c: a single non-whitespace character.

    Returns:
        "digits" for 0-9, otherwise "letters" (the HDC texts contain only letters and digits;
        punctuation in a prediction is counted with the letters).
    """
    return "digits" if c.isdigit() else "letters"


def image_counts(pred, truth):
    """Counts of one image, per class.

    Args:
        pred: the model's transcription.
        truth: the correct transcription.

    Returns:
        Dict {class: [truth_matched, truth_total, pred_matched, pred_total]}.
    """
    t, t_mask, p, p_mask = match_masks(pred, truth)
    out = {cls: [0, 0, 0, 0] for cls in CLASSES}
    # ground-truth side: recall
    for c, ok in zip(t, t_mask):
        out[char_class(c)][0] += ok
        out[char_class(c)][1] += 1
    # prediction side: precision
    for c, ok in zip(p, p_mask):
        out[char_class(c)][2] += ok
        out[char_class(c)][3] += 1
    return out


def counts_per_image(predictions_csv):
    """Counts of each image of an evaluation run.

    Needed for confidence intervals, which resample images rather than characters (the characters
    of one image are not independent).

    Args:
        predictions_csv: path to the predictions.csv of an evaluation run (columns step, truth,
            prediction, ...).

    Returns:
        List with one dict per image: {"step": int, "digits": [4 counts], "letters": [4 counts]},
        counts as in image_counts().
    """
    with open(predictions_csv, encoding="utf-8", newline="") as f:
        return [{"step": int(row["step"]), **image_counts(row["prediction"], row["truth"])}
                for row in csv.DictReader(f)]


def counts_per_step(predictions_csv):
    """Counts per step and class.

    Args:
        predictions_csv: path to the predictions.csv of an evaluation run.

    Returns:
        Dict {(step, class): [truth_matched, truth_total, pred_matched, pred_total]}.
    """
    counts = {}
    for img in counts_per_image(predictions_csv):
        for cls in CLASSES:
            # add this image's four counters to those of its step
            n = counts.setdefault((img["step"], cls), [0, 0, 0, 0])
            for k in range(4):
                n[k] += img[cls][k]
    return counts


def group_counts(counts, groups):
    """Add up per-step counts over groups of steps.

    Args:
        counts: dict from counts_per_step().
        groups: list of (first_step, last_step) pairs, both included.

    Returns:
        Dict {((first, last), class): [truth_matched, truth_total, pred_matched, pred_total]}.
    """
    out = {}
    for lo, hi in groups:
        for cls in CLASSES:
            # sum each of the four counters over all steps inside the group
            out[((lo, hi), cls)] = [sum(counts.get((s, cls), [0, 0, 0, 0])[k] for s in range(lo, hi + 1))
                                    for k in range(4)]
    return out


def scores(n):
    """Recall, precision and F1 from the four counters.

    Args:
        n: [truth_matched, truth_total, pred_matched, pred_total].

    Returns:
        (recall, precision, f1); recall is None without ground-truth characters, precision is 0
        without predicted characters, f1 is 0 when recall and precision are both 0.
    """
    recall = n[0] / n[1] if n[1] else None
    precision = n[2] / n[3] if n[3] else 0.0
    if recall is None:
        return None, precision, None
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    return recall, precision, f1
