"""Order of combining the two slots: letter (i) and digit (ii) accuracy against the defocus step.

Writes figs/combination.pdf next to this script, one column wide with 10 pt text set by LaTeX in
Times (mathptmx), as in the other figures. Three ways of combining the trained filter of (c) and an
encoder adapter, all with the text loss, are drawn with (c) and (d) alone for reference:
  chained      both parts as trained separately, nothing retrained       (e_cd_text)
  new filter   (d)'s adapter fixed, a new filter trained for it            (e2_ctext)
  new adapter  (c)'s filter fixed, a new adapter trained on its output = (e) Hybrid (e1_ctext)
Accuracy per step and its bootstrap interval come from figs/class_steps.py (per_step).

Run: python figs/combination.py   (from the report folder; needs numpy, matplotlib and rapidfuzz)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from class_steps import per_step  # noqa: E402  class accuracy per step with bootstrap interval

# run -> (legend label, colour, line width, line style, marker); (c) and (d) as thin references
SERIES = {
    "d_text": (r"(c) alone", "#c08a12", 0.8, (0, (1.5, 1.5)), None),
    "c_real_text": (r"(d) alone", "#2e8b67", 0.8, (0, (1.5, 1.5)), None),
    "e_cd_text": ("chained", "#4a4a4a", 1.2, "-", "o"),
    "e2_ctext": ("new filter", "#3a6ea5", 1.2, "-", "s"),
    "e1_ctext": (r"new adapter, (e)", "#b2302f", 1.2, "-", "D"),
}


def main():
    """Draw letters and digits side by side and save the PDF."""
    # LaTeX with mathptmx: the same Times text and maths as the report body, at its 10 pt size
    plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{mathptmx}",
                         "font.family": "serif", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(3.28, 1.75), sharey=True)
    for ax, cls, tag in zip(axes, ("letters", "digits"), ("(i) letters", "(ii) digits")):
        for run, (label, color, lw, ls, marker) in SERIES.items():
            step, mean, lo, hi = per_step(run, cls)
            # bands only for the three combinations, so the references stay light
            if marker is not None:
                ax.fill_between(step, lo, hi, color=color, alpha=0.12, lw=0)
            ax.plot(step, mean, color=color, lw=lw, ls=ls, marker=marker, ms=2.2, mew=0, label=label)
        ax.set_xlim(-0.3, 19.3)
        ax.set_xticks([0, 6, 12, 19])
        ax.set_ylim(0.0, 1.03)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_xlabel(tag)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=10, length=2)
    axes[0].set_ylabel("Accuracy")
    # legend above both panels
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=10,
               frameon=False, handlelength=1.4, columnspacing=0.8, handletextpad=0.3,
               labelspacing=0.1, borderaxespad=0.05)
    fig.supxlabel("Defocus step", fontsize=10, y=0.0)
    fig.tight_layout(pad=0.15, rect=(0, 0.04, 1, 0.74), w_pad=0.6)
    out = Path(__file__).with_name("combination.pdf")
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
