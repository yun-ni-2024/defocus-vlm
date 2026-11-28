"""Draw the letters-against-digits paths (src/plot/scatter.py) from the committed results.

Runs on a laptop, no GPU or model needed.

Usage:
  python scripts/plot_scatter.py      # writes assets/figures/scatter_letters_digits.{pdf,png}
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.plot.scatter import draw_scatter  # noqa: E402


def main():
    """Parse the arguments and draw the figure in both formats."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "assets" / "results"), help="folder of the result folders")
    ap.add_argument("--out", default=str(ROOT / "assets" / "figures"), help="output folder")
    args = ap.parse_args()
    for ext in ("pdf", "png"):
        print(draw_scatter(args.results, pathlib.Path(args.out) / f"scatter_letters_digits.{ext}"))


if __name__ == "__main__":
    main()
