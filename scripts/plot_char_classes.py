"""Draw the letters/digits figure (src/plot/char_classes.py) from the committed results.

Runs on a laptop, no GPU or model needed.

Usage:
  python scripts/plot_char_classes.py                       # writes assets/figures/char_classes.pdf and .png
  python scripts/plot_char_classes.py --out assets/figures/x.png   # one file, format from the suffix
  python scripts/plot_char_classes.py --metric f1                  # F1 instead of accuracy (file name gets _f1)
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.plot.char_classes import draw  # noqa: E402


def main():
    """Parse the arguments and draw the figure in each requested format."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "assets" / "results"), help="folder of the result folders")
    ap.add_argument("--out", default=None, help="output file (default: assets/figures/char_classes.pdf and .png)")
    ap.add_argument("--metric", default="accuracy", choices=["accuracy", "f1", "recall", "precision"],
                    help="score to plot")
    args = ap.parse_args()
    # default file names; any metric other than accuracy is added to the name
    stem = "char_classes" if args.metric == "accuracy" else f"char_classes_{args.metric}"
    outs = [args.out] if args.out else [ROOT / "assets" / "figures" / f"{stem}.{ext}" for ext in ("pdf", "png")]
    for out in outs:
        print(draw(args.results, out, args.metric))


if __name__ == "__main__":
    main()
