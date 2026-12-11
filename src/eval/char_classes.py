"""Letter and digit scores of transcriptions (the training set has no digits, the test set does).

Main measure: the character accuracy of metrics.char_accuracy split by class. The ground truth and
the prediction, whitespace removed, are aligned by one minimal edit sequence. A substitution or
deletion is charged to the class of the ground-truth character, an insertion to the class of the
inserted character (inserted punctuation is charged to neither). Per image and class:

    accuracy = max(0, 1 - errors of the class / ground-truth characters of the class)

Letter errors plus digit errors plus inserted punctuation equal the edit distance of the evaluation,
and a digit read as a letter counts only against digits. Images without digits have no digit accuracy.

Secondary measure: recall, precision and F1 per class, from difflib matching blocks:

    recall    = matched ground-truth characters / ground-truth characters
    precision = matched predicted characters / predicted characters
    F1        = 2 * recall * precision / (recall + precision)

Recall alone rewards writing many characters of a class: under heavy blur the frozen VLM writes
coordinate-like strings such as "(181,187),(807,484)" whose digits sometimes match by chance.
Here predicted characters that are not digits (letters and punctuation) count as letters.
"""
import csv
import difflib

from rapidfuzz.distance import Levenshtein

from src.eval.metrics import normalise

CLASSES = ("digits", "letters")


def match_masks(pred, truth):
    """Mark each ground-truth and each predicted character as matched or not (difflib blocks).

    Args:
        pred: the model's transcription.
        truth: the correct transcription.

    Returns:
        (t, t_mask, p, p_mask): the ground truth and the prediction without whitespace, each with a
        list of booleans of the same length, True where the character lies in a matched block.
    """
    t, p = normalise(truth), normalise(pred)
    t_mask, p_mask = [False] * len(t), [False] * len(p)
    # autojunk=False: otherwise frequent characters of long strings are ignored when matching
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
    """Return the class of one character.

    Args:
        c: a single non-whitespace character.

    Returns:
        "digits" for 0-9, otherwise "letters" (the HDC texts contain only letters and digits;
        punctuation in a prediction is counted with the letters).
    """
    return "digits" if c.isdigit() else "letters"


def image_counts(pred, truth):
    """Count matched and total characters of one image, per class.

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
    """Count matched and total characters of each image of an evaluation run.

    Confidence intervals resample images rather than characters, because the characters of one
    image are not independent.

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
    """Sum the per-image counts per step and class.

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
    """Return recall, precision and F1 from the four counters.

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


def class_accuracy(pred, truth):
    """Return the character accuracy of one image, split into digits and letters.

    Args:
        pred: the model's transcription.
        truth: the correct transcription.

    Returns:
        Dict {class: accuracy in [0, 1], or None when the ground truth has no character of the class}.
    """
    t, p = normalise(truth), normalise(pred)
    errors = {cls: 0 for cls in CLASSES}
    # one minimal alignment; each edit goes to the class of the character it concerns
    for op in Levenshtein.editops(t, p):
        c = p[op.dest_pos] if op.tag == "insert" else t[op.src_pos]
        # inserted punctuation is neither a letter nor a digit (the ground truth has none)
        if c.isalnum():
            errors[char_class(c)] += 1
    total = {cls: sum(char_class(c) == cls for c in t) for cls in CLASSES}
    return {cls: max(0.0, 1.0 - errors[cls] / total[cls]) if total[cls] else None for cls in CLASSES}


def accuracy_per_image(predictions_csv):
    """Return the letter and digit accuracy of each image of an evaluation run.

    Args:
        predictions_csv: path to the predictions.csv of an evaluation run.

    Returns:
        List with one dict per image: {"step": int, "digits": float or None, "letters": float or None}.
    """
    with open(predictions_csv, encoding="utf-8", newline="") as f:
        return [{"step": int(row["step"]), **class_accuracy(row["prediction"], row["truth"])}
                for row in csv.DictReader(f)]


def accuracy_per_step(images):
    """Average the per-image accuracy per step and class.

    Args:
        images: list from accuracy_per_image().

    Returns:
        Dict {(step, class): (mean accuracy, number of images with that class)}.
    """
    values = {}
    for img in images:
        for cls in CLASSES:
            # images without characters of this class do not count for it
            if img[cls] is not None:
                values.setdefault((img["step"], cls), []).append(img[cls])
    return {key: (sum(v) / len(v), len(v)) for key, v in values.items()}
