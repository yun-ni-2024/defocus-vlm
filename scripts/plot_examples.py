"""Draw the example figure (src/plot/examples.py): what the methods see and read on test photographs.

Needs the chosen test photographs under DEFOCUS_ROOT/data/hdc2021/test/ (and the test radius cache of
configs/d_text.yaml); the filters run on the CPU, no GPU or model needed.

Usage:
  python scripts/plot_examples.py      # writes assets/figures/examples.{pdf,png}
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.plot.examples import choose_examples, draw_examples  # noqa: E402


def main():
    """Parse the arguments, report the chosen photographs and draw the figure in both formats."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "assets" / "results"), help="folder of the result folders")
    ap.add_argument("--out", default=str(ROOT / "assets" / "figures"), help="output folder")
    args = ap.parse_args()
    files = choose_examples(args.results)
    print("photographs:", ", ".join(files))
    for ext in ("pdf", "png"):
        print(draw_examples(args.results, pathlib.Path(args.out) / f"examples.{ext}", files))


if __name__ == "__main__":
    main()
