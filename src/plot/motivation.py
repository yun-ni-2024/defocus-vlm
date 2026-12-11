"""Motivation images: one defocused test photograph and its sharp counterpart, as two separate files.

The poster's Motivation section shows the sharp photograph, the same text at defocus step 7 (what the
VLM receives), and what the frozen VLM (a) reads from it; the reading is written on the poster itself.
This module only writes the two photographs, cropped to the text block, at full camera resolution.
The photographs come from the HDC2021 test set (DEFOCUS_ROOT, or the poster's copy in
project/poster/defocus_root).
"""
import os
import pathlib

from src.data.image import load_tif, to_pil

EXAMPLE_FILE = "focusStep_7_timesR_size_30_sample_0001.tif"
EXAMPLE_CROP = (140, 100, 910, 490)  # text block, in the 1024-wide image the VLM receives


def example_root(results_dir):
    """Folder that holds the example photographs (HDC2021 layout), or None if they are not present.

    Args:
        results_dir: the repository's assets/results/ folder (used to find the poster folder).

    Returns:
        pathlib.Path or None.
    """
    # DEFOCUS_ROOT first, then the poster's copy next to the repository
    candidates = []
    if os.environ.get("DEFOCUS_ROOT"):
        candidates.append(pathlib.Path(os.environ["DEFOCUS_ROOT"]))
    candidates.append(pathlib.Path(results_dir).resolve().parents[2] / "poster" / "defocus_root")
    for root in candidates:
        if list((root / "data" / "hdc2021" / "test").glob(f"*/CAM02_blurred/{EXAMPLE_FILE}")):
            return root
    return None


def draw_motivation(results_dir, out_dir):
    """Write the sharp and the blurred photograph of the example as motivation_sharp.png and
    motivation_blurred.png.

    Args:
        results_dir: folder with one result folder per method (assets/results/), used to find the data.
        out_dir: output folder.

    Returns:
        List of written paths.
    """
    # locate the blurred photograph and its sharp counterpart
    root = example_root(results_dir)
    blurred = next((root / "data" / "hdc2021" / "test").glob(f"*/CAM02_blurred/{EXAMPLE_FILE}"))
    sharp = blurred.parent.parent / "CAM01_focused" / EXAMPLE_FILE
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, path in (("sharp", sharp), ("blurred", blurred)):
        # same contrast stretch as the VLM input; crop at full resolution (the crop box is given in
        # 1024-wide coordinates, so scale it to the photograph's size)
        im = to_pil(load_tif(path, 99.5), None)
        s = max(im.size) / 1024
        box = tuple(round(v * s) for v in EXAMPLE_CROP)
        out = out_dir / f"motivation_{name}.png"
        im.crop(box).save(out)
        written.append(out)
    return written
