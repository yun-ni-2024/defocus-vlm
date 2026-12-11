"""Figure 8 of the report: what (c) Learned Wiener learned, its K table (i) and the fraction of each frequency kept (ii).

Panel (i) is the heat map of the K table with a vertical colour bar (settings in learned_k.py). Panel
(ii), to its right, shows the fraction-kept curves for defocus steps 8 and 17 (computed by transfer.py)
with the legend on top. This script only lays them out. Data: assets/d_text/params.json and
assets/radius_table.json. Writes assets/figures/fig08_learned_filter.{pdf,png,svg}, one column wide
(3.28 in), text set by LaTeX in Times (mathptmx) at 10 pt to match the report body.

Run: python src/plot/fig08_learned_filter.py (from the repository root; needs numpy, matplotlib and LaTeX with mathptmx)
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import learned_k as lk   # noqa: E402  heat map settings (table file, colour map, cell edges)
import transfer as tr    # noqa: E402  fraction-kept computation (disc OTF, learned K along u)
from save import save    # noqa: E402  writes assets/figures/<name>.{pdf,png,svg}

WIDTH, HEIGHT = 3.28, 1.83   # column width and figure height, in inches
STEPS = ("8", "17")            # defocus steps drawn in (ii): light and heavy blur


def heat_map(fig, ax, cax, params):
    """Draw panel (i): the learned K table as square coloured cells, radius across and u upwards.

    Args:
        fig: the figure.
        ax: axes for the table.
        cax: axes for the colour bar, a thin strip to the right of the table.
        params: dict from assets/d_text/params.json.
    """
    ratio = np.log10(np.exp(np.array(params["log_k"])) / lk.K0)    # (8 radius bins, 16 u knots)
    u = np.array(params["u_knots"])
    cols = np.arange(len(params["radius_bins"]), dtype=float)
    # transposed so radius is on x and u on y; thin white lines between cells
    mesh = ax.pcolormesh(lk.edges(cols), lk.edges(u), ratio.T, cmap=lk.CMAP, vmin=-lk.LOG_RANGE,
                         vmax=lk.LOG_RANGE, edgecolors="white", linewidth=0.3)
    ax.set_ylim(lk.edges(u)[0], lk.edges(u)[-1])
    ax.set_yticks([0, 2, 4])
    # three radii labelled, so the 10 pt labels fit under the narrow table
    picks = (0, 3, 7)
    ax.set_xticks([cols[i] for i in picks])
    ax.set_xticklabels([f"{params['radius_bins'][i]:.0f}" for i in picks])
    ax.set_xlabel(r"$r$ (pixels)")
    ax.set_ylabel(r"$u = r|f|$")
    ax.tick_params(labelsize=10, length=2)
    for side in ax.spines.values():
        side.set_visible(False)
    # vertical colour bar, nearly as tall as the table
    cb = fig.colorbar(mesh, cax=cax, orientation="vertical", extend="both")
    # ticks at log10(K / K0) = -1, 0, 1, labelled as K in units of 10^-3
    cb.set_ticks([-1, 0, 1])
    cb.set_ticklabels(["0.3", "3", "30"])
    cax.tick_params(labelsize=10, length=2)
    cb.set_label(r"$K$ ($\times10^{-3}$)", fontsize=10, labelpad=2)
    cb.outline.set_visible(False)


def curves(axes, params, radius):
    """Draw panel (ii): fraction of each frequency kept with constant and learned K, one row per step.

    Args:
        axes: one axes per step in STEPS, top to bottom.
        params: dict from assets/d_text/params.json.
        radius: dict step -> calibrated radius in pixels (assets/radius_table.json).

    Returns:
        (handles, labels) of the three line types, for a shared legend.
    """
    u = np.linspace(0.0, tr.U_PLOT, 4001)
    h2 = tr.disc_otf2(u)
    for ax, step in zip(axes, STEPS):
        k, r = tr.learned_k(params, radius[step], u)
        ax.plot(u, np.sqrt(h2), color=tr.GREY, lw=0.7, label="blur only")
        ax.plot(u, h2 / (h2 + tr.K0), color=tr.INK, lw=0.9, ls=(0, (3, 1.5)), label="constant $K$")
        ax.plot(u, h2 / (h2 + k), color=tr.GOLD, lw=1.3, label="learned $K$")
        # corrected radius of the step in the empty upper right of the row
        ax.annotate(f"$r = {r:.0f}$", (tr.U_PLOT, 1.0), ha="right", va="center", fontsize=10, color=tr.INK,
                    annotation_clip=False)
        ax.set_ylim(0.0, 1.05)
        ax.set_yticks([0, 1])
        ax.set_xlim(0.0, tr.U_PLOT)
        ax.set_xticks([0, 2, 4])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=10, length=2)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel(r"$u = r|f|$")
    axes[-1].set_ylabel("Fraction kept")
    return axes[0].get_legend_handles_labels()


def main():
    """Lay out both panels side by side in one column and save the figure."""
    # Times via mathptmx at 10 pt, as in the report body
    plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{mathptmx}",
                         "font.family": "serif", "font.size": 10})
    params = json.load(open(lk.PARAMS))
    radius = json.load(open(tr.ROOT / "assets" / "radius_table.json"))["radius"]
    fig = plt.figure(figsize=(WIDTH, HEIGHT))

    def box(x, y, w, h):
        """Add axes at a position given in inches from the lower left corner of the figure.

        Args:
            x, y: lower left corner, in inches.
            w, h: width and height, in inches.

        Returns:
            The new axes.
        """
        return fig.add_axes([x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT])

    # (i): 8 x 16 square cells, as tall as (ii) together with its legend; colour bar to its right
    hx, hy, cell = 0.42, 0.6, 0.072
    ph = 16 * cell
    heat_ax = box(hx, hy, 8 * cell, ph)
    heat_map(fig, heat_ax, box(hx + 8 * cell + 0.07, hy + 0.06, 0.06, ph - 0.12), params)
    # (ii): legend band on top, two rows of curves below it, same bottom as (i)
    cx, cw, gap, legend_h = 2.0, 1.25, 0.08, 0.36
    row_h = (ph - legend_h - gap) / 2
    rows = [box(cx, hy + (1 - i) * (row_h + gap), cw, row_h) for i in range(2)]
    for ax in rows[1:]:
        ax.sharex(rows[0])
    handles, labels = curves(rows, params, radius)
    # one y label for both rows, centred on the span from the bottom row to the top row
    rows[-1].yaxis.set_label_coords(-0.12, (2 * row_h + gap) / (2 * row_h))
    # legend of (ii): top edge level with the top of (i), right edge level with the curves
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=((cx + cw) / WIDTH, (hy + ph) / HEIGHT),
               ncol=2, fontsize=10, frameon=False, handlelength=1.1, columnspacing=0.4,
               handletextpad=0.3, labelspacing=0.1, borderpad=0.0, borderaxespad=0.0)
    # panel labels under the two columns, centred on each column's plot area
    for ax, tag in ((heat_ax, "(i)"), (rows[-1], "(ii)")):
        b = ax.get_position()
        fig.text((b.x0 + b.x1) / 2, 0.005, tag, ha="center", va="bottom", fontsize=10)
    save(fig, "fig08_learned_filter")


if __name__ == "__main__":
    main()
