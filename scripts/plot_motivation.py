"""Write the poster's two motivation images (src/plot/motivation.py) from the committed results.

Runs on a laptop, no GPU or model needed; the example photographs must be under DEFOCUS_ROOT or in
project/poster/defocus_root.

Usage:
  python scripts/plot_motivation.py        # writes assets/figures/motivation_sharp.png and motivation_blurred.png
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.plot.motivation import draw_motivation  # noqa: E402


def main():
    """Parse the arguments and write the images."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "assets" / "results"), help="folder of the result folders")
    ap.add_argument("--out", default=str(ROOT / "assets" / "figures"), help="output folder")
    args = ap.parse_args()
    for path in draw_motivation(args.results, args.out):
        print(path)


if __name__ == "__main__":
    main()
