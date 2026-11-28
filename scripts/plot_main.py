"""Draw the two main figures (src/plot/main.py) from the committed results.

Runs on a laptop, no GPU or model needed.

Usage:
  python scripts/plot_main.py              # writes assets/figures/main_letters.{pdf,png} and main_digits.{pdf,png}
  python scripts/plot_main.py --no-band    # without the confidence bands
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.plot.main import draw_main  # noqa: E402


def main():
    """Parse the arguments and draw the figures."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "assets" / "results"), help="folder of the result folders")
    ap.add_argument("--out", default=str(ROOT / "assets" / "figures"), help="output folder")
    ap.add_argument("--no-band", action="store_true", help="leave out the 95%% confidence bands")
    args = ap.parse_args()
    for path in draw_main(args.results, args.out, band=not args.no_band):
        print(path)


if __name__ == "__main__":
    main()
