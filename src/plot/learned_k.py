"""Settings of the heat map of the learned K table of (c) Learned Wiener, panel (i) of Figure 8.

Used by fig08_learned_filter.py. Each cell is one entry K(u, r) of the 8 x 16 table (radius bins x u
knots), coloured by log10(K / K0), where K0 = 3e-3 is the constant the filter started from. Blue cells
regularize less than K0 (more of that frequency restored), red cells more.
Data: assets/d_text/params.json (config d_text, method (c)).
"""
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

PARAMS = Path(__file__).resolve().parents[2] / "assets" / "d_text" / "params.json"
K0 = 3e-3            # constant K of the ordinary Wiener filter the table started from
LOG_RANGE = 1.0      # colour scale of log10(K / K0); values beyond it take the end colour
# blue (less regularization), light grey (K0), red (more)
CMAP = LinearSegmentedColormap.from_list("k_ratio", ["#1c5cab", "#f0efec", "#c0362c"])


def edges(centres):
    """Return cell edges around sorted cell centres, half a step beyond each end.

    Args:
        centres: 1-D array of increasing centres.

    Returns:
        1-D array of len(centres) + 1 edges.
    """
    mid = (centres[:-1] + centres[1:]) / 2
    return np.concatenate([[centres[0] - (mid[0] - centres[0])], mid, [centres[-1] + (centres[-1] - mid[-1])]])
