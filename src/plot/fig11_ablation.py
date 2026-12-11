"""Figure 11 of the report: two ablations side by side, (i) the training loss of (c), (ii) how the two slots are combined.

(i) Validation accuracy of (c) Learned Wiener trained with pixel MSE, feature MSE or the text loss
(curves from loss_ablation.py). (ii) Letter accuracy per defocus step of three ways to combine the
filter of (c) with an encoder adapter, all with the text loss: chained (both parts as trained
separately, e_cd_text), new filter (adapter of (d) fixed, filter trained for it, e2_ctext) and new
adapter (filter fixed, adapter trained on its output, i.e. (e) Hybrid, e1_ctext); scores from per_step
in fig07_09_class_steps.py. Writes assets/figures/fig11_ablation.{pdf,png,svg}, one column wide
(3.28 in), text set by LaTeX in Times (mathptmx) at 10 pt to match the report body.

Run: python src/plot/fig11_ablation.py (from the repository root; needs numpy, matplotlib, rapidfuzz and LaTeX with mathptmx)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig07_09_class_steps import per_step  # noqa: E402  class accuracy per step with bootstrap interval
from save import save  # noqa: E402  writes assets/figures/<name>.{pdf,png,svg}
from loss_ablation import RUNS as LOSS_RUNS, load as load_loss  # noqa: E402  runs and curves of (i)

WIDTH = 3.28      # column width, in inches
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
    """Draw panel (i): validation accuracy while training with each of the three losses.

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
    """Draw panel (ii): letter accuracy per defocus step of the three combinations, with bootstrap bands.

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
    """Lay out the two panels side by side in one column and save the figure."""
    # Times via mathptmx at 10 pt, as in the report body
    plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{mathptmx}",
                         "font.family": "serif", "font.size": 10})
    y0 = 0.55
    HEIGHT = y0 + PANEL_H + 0.06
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
