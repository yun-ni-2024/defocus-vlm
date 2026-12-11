"""Settings of the heat map of the learned K table of (c) Learned Wiener, panel (i) of Figure 8.

Used by fig08_learned_filter.py. Each cell is one learned entry K(u, r) of the 8 x 16 table, coloured by log10(K / K0)
relative to the constant K0 = 3e-3 the filter started from: blue cells regularize less than K0 (the
filter restores more of that frequency), red cells more. The filter interpolates between the cells.
Data: assets/d_text/params.json (code name d_text; the report calls this method (c)).
"""
from pathlib import Path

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
