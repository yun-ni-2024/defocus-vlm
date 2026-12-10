"""Heat map of the learned K table of (c) Learned Wiener (one value per radius bin and u knot).

Writes figs/learned_k.pdf next to this script, one column wide with 10 pt text like the other
figures. Each cell is one learned entry K(u, r) of the 8 x 16 table, coloured by log10(K / K0)
relative to the constant K0 = 3e-3 the filter started from: blue cells regularize less than K0 (the
filter restores more of that frequency), red cells more. The filter interpolates between the cells.
Data: assets/d_text/params.json (code name d_text; the report calls this method (c)).

Run: python figs/learned_k.py   (from the report folder; needs numpy and matplotlib)
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

PARAMS = Path(__file__).resolve().parents[2] / "assets" / "d_text" / "params.json"
K0 = 3e-3            # constant K of the ordinary Wiener filter the table started from
LOG_RANGE = 1.0      # colour scale of log10(K / K0); values beyond it take the end colour
# blue (less regularization) - light grey (as K0) - red (more), the reds and blues of the other figures
CMAP = LinearSegmentedColormap.from_list("k_ratio", ["#1c5cab", "#f0efec", "#c0362c"])


def edges(centres):
    """Cell edges around a sorted list of cell centres (half a step beyond each end).

    Args:
        centres: 1-D array of increasing centres.

    Returns:
        1-D array of len(centres) + 1 edges.
    """
    mid = (centres[:-1] + centres[1:]) / 2
    return np.concatenate([[centres[0] - (mid[0] - centres[0])], mid, [centres[-1] + (centres[-1] - mid[-1])]])


def main():
    """Draw the table as coloured cells and save the PDF."""
    # LaTeX with mathptmx: the same Times text and maths as the report body, at its 10 pt size
    plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{mathptmx}",
                         "font.family": "serif", "font.size": 10})
    p = json.load(open(PARAMS))
    ratio = np.log10(np.exp(np.array(p["log_k"])) / K0)       # (8 radius bins, 16 u knots)
    u = np.array(p["u_knots"])
    rows = np.arange(len(p["radius_bins"]))                     # one row per radius bin, equal height

    fig, ax = plt.subplots(figsize=(3.28, 1.35))
    # one coloured cell per table entry, thin white lines between the cells
    mesh = ax.pcolormesh(edges(u), edges(rows.astype(float)), ratio, cmap=CMAP, vmin=-LOG_RANGE,
                         vmax=LOG_RANGE, edgecolors="white", linewidth=0.4)
    ax.set_xlim(edges(u)[0], edges(u)[-1])
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_yticks(rows)
    # label every other row so the 10 pt labels do not crowd the flat figure
    ax.set_yticklabels([f"{r:.0f}" if i % 2 == 0 else "" for i, r in enumerate(p["radius_bins"])])
    ax.set_xlabel(r"$u = r|f|$")
    ax.set_ylabel(r"$r$ (pixels)")
    ax.tick_params(labelsize=10, length=2)
    for side in ax.spines.values():
        side.set_visible(False)
    # colour bar in units of K, centred on the starting value K0
    cb = fig.colorbar(mesh, ax=ax, extend="both", pad=0.02, fraction=0.05, aspect=15)
    cb.set_ticks([-1, 0, 1])
    cb.set_ticklabels([r"$3\times10^{-4}$", r"$3\times10^{-3}$", r"$3\times10^{-2}$"])
    cb.ax.tick_params(labelsize=10, length=2)
    cb.set_label(r"$K$", labelpad=2)
    cb.outline.set_visible(False)
    fig.tight_layout(pad=0.15)
    out = Path(__file__).with_name("learned_k.pdf")
    fig.savefig(out)
    print("wrote", out, "log10(K/K0) range", ratio.min().round(2), ratio.max().round(2))


if __name__ == "__main__":
    main()
