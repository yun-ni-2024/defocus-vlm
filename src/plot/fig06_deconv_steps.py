"""Letter accuracy of the four fixed deconvolution methods of (b) against the defocus step.

Figure 6 of the report. Writes assets/figures/fig06_deconv_steps.{pdf,png,svg}, one column wide with 10 pt text so that it
matches the report body. Each line is the mean over the 40 test photographs of a step, and the
band is its 95% bootstrap interval; the frozen VLM is drawn for reference. Letter accuracy and
its interval come from fig07_09_class_steps.py (per_step), so they match Figures 7 and 9.
Data: assets/results/<run>/predictions.csv.

Run: python src/plot/fig06_deconv_steps.py (from the repository root; needs numpy, matplotlib, rapidfuzz and LaTeX with mathptmx)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig07_09_class_steps import per_step  # noqa: E402  letter accuracy per step with bootstrap interval
from save import save  # noqa: E402  writes assets/figures/<name>.{pdf,png,svg}
# run name -> (label, colour, line style, marker), colours as on the poster
SERIES = {
    "baseline_a": (r"(a)~\textsc{Frozen}", "#4a4a4a", (0, (1.5, 1.5)), "o"),
    "b_ram": ("RAM", "#a0785a", (0, (2.5, 1.5)), "^"),
    "b_admm_tv": ("ADMM-TV", "#5f8a9c", (0, (5, 2, 1.5, 2)), "D"),
    "b_dpir": ("DPIR", "#7a5ea8", (0, (5, 2)), "s"),
    "b_wiener": ("Wiener", "#3a6ea5", "-", "v"),
}


def main():
    """Draw one line with its bootstrap band per method and save the PDF."""
    # LaTeX with mathptmx: the same Times text and maths as the report body, at its 10 pt size
    plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{mathptmx}",
                         "font.family": "serif", "font.size": 10})
    fig, ax = plt.subplots(figsize=(3.28, 1.65))
    for run, (label, color, ls, marker) in SERIES.items():
        step, mean, lo, hi = per_step(run, "letters")
        # bootstrap interval as a light band, then the mean as a line with small markers
        ax.fill_between(step, lo, hi, color=color, alpha=0.15, lw=0)
        lw = 1.6 if run == "b_wiener" else 1.1
        ax.plot(step, mean, color=color, ls=ls, lw=lw, marker=marker, ms=2.8, mew=0, label=label)
    # legend in a band above the plot, set on the figure so the plot keeps the full width
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(n) for n in ("Wiener", "DPIR", "ADMM-TV", "RAM", r"(a)~\textsc{Frozen}")]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center",
               ncol=3, fontsize=10, frameon=False, handlelength=1.6, columnspacing=1.0,
               labelspacing=0.1, handletextpad=0.4, borderaxespad=0.05)
    ax.set_xlim(-0.3, 19.3)
    # reference level only: 70% is the pass mark of HDC2021 (scored there with a different reader)
    ax.axhline(0.7, color="#9a9994", lw=0.7, ls=(0, (4, 3)), zorder=0)
    ax.annotate("HDC pass", (0.2, 0.68), ha="left", va="top", fontsize=10, color="#7a7974")
    ax.set_ylim(0.0, 1.03)
    ax.set_xticks([0, 3, 6, 9, 12, 15, 19])
    ax.set_yticks([0.0, 0.5, 0.7, 1.0])
    ax.set_xlabel("Defocus step")
    ax.set_ylabel("Letter accuracy")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=10)
    fig.tight_layout(pad=0.15, rect=(0, 0, 1, 0.8))
    save(fig, "fig06_deconv_steps")


if __name__ == "__main__":
    main()
