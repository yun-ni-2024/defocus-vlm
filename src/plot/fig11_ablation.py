"""Ablations side by side: (i) the training loss of (c), (ii) the order of combining the two slots.

Figure 11 of the report. Writes assets/figures/fig11_ablation.{pdf,png,svg}, one column wide with 10 pt text set by LaTeX in Times
(mathptmx), as in the other figures.
  (i)  validation accuracy of (c) Learned Wiener trained with the pixel MSE, the feature MSE and the
       text loss; the data come from loss_ablation.py (load).
  (ii) letter accuracy against the defocus step of three ways of combining the filter of (c) with an
       encoder adapter, all with the text loss: chained (both parts as trained separately, e_cd_text),
       new filter (the adapter of (d) fixed, a filter trained for it, e2_ctext) and new adapter (the
       filter fixed, an adapter trained on its output, i.e. (e) Hybrid, e1_ctext); accuracy per step
       comes from fig07_09_class_steps.py (per_step).

Run: python src/plot/fig11_ablation.py (from the repository root; needs numpy, matplotlib, rapidfuzz and LaTeX with mathptmx)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig07_09_class_steps import per_step  # noqa: E402  class accuracy per step with bootstrap interval
from save import save  # noqa: E402  writes assets/figures/<name>.{pdf,png,svg}
from loss_ablation import RUNS as LOSS_RUNS, load as load_loss  # noqa: E402  runs and curves of (i)

WIDTH = 3.28      # CVPR column width, in inches
PANEL_H = 0.62    # height of both plot areas, in inches; the figure height follows from it
LEGEND_I = 0.40   # vertical centre of the legend of (i), as a fraction of its axes
LEGEND_II = 0.0   # bottom of the legend of (ii), as a fraction of its axes
# combination run -> (legend label, colour, marker)
COMBOS = {
    "e_cd_text": ("chained", "#4a4a4a", "o"),
    "e2_ctext": ("new filter", "#3a6ea5", "s"),
    "e1_ctext": ("new adapter", "#b2302f", "D"),
}


def loss_panel(ax):
    """Panel (i): validation accuracy while training with each of the three losses.

    Args:
        ax: axes to draw into.
    """
    for run, (label, color, marker) in LOSS_RUNS.items():
        vit, acc, _, _ = load_loss(run)
        ax.plot(vit, acc, color=color, lw=1.1, marker=marker, ms=2.4, mew=0, label=label)
    ax.set_xlim(0, 2000)
    ax.set_xticks([0, 1000, 2000])
    ax.set_ylim(0.4, 0.92)
    ax.set_yticks([0.4, 0.6, 0.8])
    ax.set_xlabel("Iteration", labelpad=1)
    ax.set_ylabel("Accuracy")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=10, length=2)


def combination_panel(ax):
    """Panel (ii): letter accuracy per defocus step of the three combination orders.

    Args:
        ax: axes to draw into.
    """
    for run, (label, color, marker) in COMBOS.items():
        step, mean, lo, hi = per_step(run, "letters")
        ax.fill_between(step, lo, hi, color=color, alpha=0.12, lw=0)
        ax.plot(step, mean, color=color, lw=1.1, marker=marker, ms=2.2, mew=0, label=label)
    ax.set_xlim(-0.3, 19.3)
    ax.set_xticks([0, 6, 12, 19])
    ax.set_ylim(0.0, 1.03)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_xlabel("Defocus step", labelpad=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=10, length=2)


def main():
    """Lay out the two panels side by side in one column and save the PDF."""
    # LaTeX with mathptmx: the same Times text and maths as the report body, at its 10 pt size
    plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{mathptmx}",
                         "font.family": "serif", "font.size": 10})
    y0 = 0.55
    HEIGHT = y0 + PANEL_H + 0.06
    fig = plt.figure(figsize=(WIDTH, HEIGHT))

    def box(x, y, w, h):
        """Axes at a position given in inches from the lower left corner of the figure."""
        return fig.add_axes([x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT])

    # both panels share bottom and height
    h = PANEL_H
    left, right = box(0.47, y0, 1.27, h), box(2.17, y0, 1.06, h)
    loss_panel(left)
    combination_panel(right)
    # legend of (i) in the empty band between the pixel curve and the other two
    left.legend(loc="center right", bbox_to_anchor=(1.0, LEGEND_I), fontsize=10, frameon=False,
                handlelength=0.7, handletextpad=0.25, labelspacing=0.05, borderaxespad=0.0, borderpad=0.0)
    # legend of (ii) in its empty lower left, where every curve is still near 1
    right.legend(loc="lower left", bbox_to_anchor=(0.04, LEGEND_II), fontsize=10, frameon=False,
                 handlelength=0.9, handletextpad=0.25, labelspacing=0.05, borderaxespad=0.0, borderpad=0.0)
    # panel labels under the x labels, centred on each panel
    for ax, tag in ((left, "(i)"), (right, "(ii)")):
        b = ax.get_position()
        fig.text((b.x0 + b.x1) / 2, 0.005, tag, ha="center", va="bottom", fontsize=10)
    save(fig, "fig11_ablation")


if __name__ == "__main__":
    main()
