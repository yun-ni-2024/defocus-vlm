"""Draw what the learned Wiener filter of method (d) learned (src/plot/filter.py).

Runs on a laptop, no GPU or model needed.

Usage:
  python scripts/plot_filter.py      # writes assets/figures/filter_d.{pdf,png}
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.plot.filter import draw_filter  # noqa: E402


def main():
    """Parse the arguments and draw the figure in both formats."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default=str(ROOT / "assets" / "d_text" / "params.json"), help="learned filter")
    ap.add_argument("--radius-table", default=str(ROOT / "assets" / "radius_table.json"), help="radius per step")
    ap.add_argument("--out", default=str(ROOT / "assets" / "figures"), help="output folder")
    args = ap.parse_args()
    for ext in ("pdf", "png"):
        print(draw_filter(args.params, args.radius_table, pathlib.Path(args.out) / f"filter_d.{ext}"))


if __name__ == "__main__":
    main()
