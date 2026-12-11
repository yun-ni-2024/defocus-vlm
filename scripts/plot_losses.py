"""Draw the training-loss figure (src/plot/losses.py) from the committed training records.

Runs on a laptop, no GPU or model needed.

Usage:
  python scripts/plot_losses.py      # writes assets/figures/losses.{pdf,png}
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.plot.losses import draw_losses  # noqa: E402


def main():
    """Parse the arguments and draw the figure in both formats."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "assets" / "figures"), help="output folder")
    args = ap.parse_args()
    for ext in ("pdf", "png"):
        print(draw_losses(pathlib.Path(args.out) / f"losses.{ext}"))


if __name__ == "__main__":
    main()
