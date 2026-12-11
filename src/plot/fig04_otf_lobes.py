"""Figure 4 of the report: squared OTF of the disc PSF against f and against u = r|f|.

Top: |OTF|^2 against |f| for three radii; the lobes and zeros move with r. Bottom: the same against
u = r|f|, one curve for every radius. The dashed line is K = 3e-4, the smallest Wiener constant
screened for (b); the curve is red where it falls below that line inside the K table. The red shading
with 16 knot ticks is the table's extent u in [0, 4], the grey shading the range where K is constant.
Also prints u_c, the zero beyond which no side lobe reaches 3e-4. Writes
assets/figures/fig04_otf_lobes.{pdf,png,svg}, one column wide (3.28 in), text set by LaTeX in Times
(mathptmx) at 10 pt to match the report body.

Run: python src/plot/fig04_otf_lobes.py (from the repository root; needs numpy, matplotlib and LaTeX with mathptmx)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from save import save  # noqa: E402  writes assets/figures/<name>.{pdf,png,svg}

K_LO, K_HI = 3e-4, 1e-2   # Wiener constants screened for (b); 1e-3 was best
U_MAX = 4.0               # last knot of the K table over u; K is held constant beyond it
N_KNOTS = 16              # knots of the K table over u
U_PLOT = 6.0              # right end of the bottom panel, past the table
F_PLOT = 0.10             # right end of the top panel, in cycles per pixel
RADII = (10, 30, 90)      # radii (pixels) drawn in the top panel
STYLES = ("-", (0, (4, 2)), (0, (1, 1.5)))   # one line style per radius
Y_MIN = 1e-5              # bottom of the log axes; the zeros themselves are clipped here
INK = "#1f1e1b"           # text and curve colour
GREY = "#6b6a66"          # secondary text colour
RED = "#c0362c"           # highlight colour


def bessel_j1(x):
    """Return the Bessel function J1 of the first kind, order 1, by its integral representation.

    Args:
        x: array of real arguments.

    Returns:
        Array of J1(x), same shape as x.
    """
    # J1(x) = (1/pi) * integral_0^pi cos(t - x sin t) dt, evaluated with the trapezoid rule
    t = np.linspace(0.0, np.pi, 2001)
    vals = np.cos(t[None, :] - np.asarray(x)[..., None] * np.sin(t[None, :]))
    return np.trapezoid(vals, t, axis=-1) / np.pi


def disc_otf(u):
    """Return the OTF of a unit-sum disc PSF as a function of u = r|f|.

    Args:
        u: array of non-negative u values.

    Returns:
        Array of 2 J1(2 pi u) / (2 pi u), with the limit 1 at u = 0.
    """
    x = 2.0 * np.pi * np.asarray(u, dtype=float)
    out = np.ones_like(x)
    nz = x > 1e-9
    out[nz] = 2.0 * bessel_j1(x[nz]) / x[nz]
    return out


def style_axis(ax, xlabel):
    """Apply the log y axis, labels and light frame shared by both panels.

    Args:
        ax: the matplotlib axes.
        xlabel: label of the x axis.
    """
    ax.set_yscale("log")
    ax.set_ylim(Y_MIN, 1.0)
    ax.set_yticks([1e-4, 1e-2, 1.0])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$|\mathrm{OTF}|^2$")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=10)


def top_panel(ax):
    """Draw panel 1: |OTF|^2 against |f| for the radii in RADII.

    Args:
        ax: the matplotlib axes.
    """
    f = np.linspace(0.0, F_PLOT, 12001)
    for r, ls in zip(RADII, STYLES):
        p = np.clip(disc_otf(r * f) ** 2, Y_MIN, None)
        ax.plot(f, p, color=INK, lw=1.0, ls=ls, label=f"$r={r}$")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, fontsize=10, frameon=False,
              handlelength=1.8, columnspacing=1.0, borderaxespad=0.0)
    ax.set_xlim(0.0, F_PLOT)
    style_axis(ax, r"$|f|$ (cycles per pixel)")


def bottom_panel(ax):
    """Draw panel 2: |OTF|^2 against u with the smallest screened K and the extent of the K table.

    Args:
        ax: the matplotlib axes.

    Returns:
        u_c, the zero beyond which no side lobe reaches K_LO.
    """
    u = np.linspace(0.0, U_PLOT, 12001)
    h = disc_otf(u)
    p = np.clip(h ** 2, Y_MIN, None)

    # u_c: the zero after the last side lobe whose peak still reaches K_LO
    zeros = u[np.where(np.sign(h[:-1]) * np.sign(h[1:]) < 0)[0]]
    peaks = [i for i in range(1, len(u) - 1) if p[i] > p[i - 1] and p[i] > p[i + 1]]
    last = max(u[i] for i in peaks if p[i] >= K_LO)
    u_c = zeros[zeros > last][0]

    # the smallest K screened for (b); near the zeros the OTF falls below it
    ax.axhline(K_LO, color=INK, lw=0.8, ls=(0, (4, 2)))
    ax.annotate(r"$K = 3\times10^{-4}$", (U_PLOT, K_LO), xytext=(-2, 3), textcoords="offset points",
                ha="right", va="bottom", fontsize=10, color=INK)
    # extent of the K table: knots on [0, U_MAX], K held constant beyond
    ax.axvspan(0.0, U_MAX, color=RED, alpha=0.07, lw=0)
    ax.annotate("$K$ table", (0.5 * U_MAX, 0.12), ha="center", va="center", fontsize=10, color=RED)
    knots = np.linspace(0.0, U_MAX, N_KNOTS)
    ax.plot(knots, np.full_like(knots, 1.4 * Y_MIN), "|", ms=5, mew=0.9, color=GREY)
    ax.axvspan(U_MAX, U_PLOT, color=GREY, alpha=0.15, lw=0)
    # the curve, identical for every radius; parts below K_LO inside the table in red
    ax.plot(u, p, color=INK, lw=1.1)
    ax.plot(u, np.where((p < K_LO) & (u <= U_MAX), p, np.nan), color=RED, lw=1.6)
    ax.annotate("$K$ constant", (0.5 * (U_MAX + U_PLOT), 0.12), ha="center", va="center", fontsize=10, color=GREY)
    ax.set_xlim(0.0, U_PLOT)
    style_axis(ax, r"$u = r|f|$")
    return u_c


def main():
    """Draw both panels, save the figure and print u_c."""
    # Times via mathptmx at 10 pt, as in the report body
    plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{mathptmx}",
                         "font.family": "serif", "font.size": 10})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(3.28, 2.75))
    top_panel(top)
    u_c = bottom_panel(bottom)
    fig.tight_layout(pad=0.15, h_pad=0.4)
    save(fig, "fig04_otf_lobes")
    print("u_c =", round(float(u_c), 3))


if __name__ == "__main__":
    main()
