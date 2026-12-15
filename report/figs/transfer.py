"""Fraction of each frequency that survives blur and filtering, ordinary versus learned Wiener.

Writes figs/transfer.pdf next to this script, one column wide with 10 pt text like the other
figures. For three defocus steps it plots, against u = r|f|,

    fraction kept(u) = |H(u)|^2 / (|H(u)|^2 + K),

the share of the sharp image's frequency left after the disc blur H and the Wiener filter: with the
constant K0 = 3e-3 the learned filter started from, and with the learned K of (c) Learned Wiener,
read from its table as the filter does (linear in log r across radius bins, linear in u across knots,
constant beyond the last knot, after the learned radius correction). The thin grey line is |H|,
the share left by the blur alone (the fraction kept is an amplitude ratio, the filter gain times H). Radii are the calibrated radii of the steps (assets/radius_table.json).
Data: assets/d_text/params.json (code name d_text).

Run: python figs/transfer.py   (from the report folder; needs numpy and matplotlib)
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
K0 = 3e-3                 # constant K of the ordinary Wiener filter
STEPS = ("8", "14", "17")  # defocus steps drawn, light to heavy
U_PLOT = 4.0              # right end of the u axis (last knot of the table)
INK, GREY, GOLD = "#1f1e1b", "#9a9994", "#c08a12"


def bessel_j1(x):
    """Bessel function of the first kind, order 1, by its integral representation.

    Args:
        x: array of real arguments.

    Returns:
        Array of J1(x), same shape as x.
    """
    # J1(x) = (1/pi) * integral_0^pi cos(t - x sin t) dt, evaluated with the trapezoid rule
    t = np.linspace(0.0, np.pi, 2001)
    vals = np.cos(t[None, :] - np.asarray(x)[..., None] * np.sin(t[None, :]))
    return np.trapezoid(vals, t, axis=-1) / np.pi


def disc_otf2(u):
    """Squared OTF of a unit-sum disc as a function of u = r|f|.

    Args:
        u: array of non-negative u values.

    Returns:
        Array of |2 J1(2 pi u) / (2 pi u)|^2, with the limit 1 at u = 0.
    """
    x = 2.0 * np.pi * np.asarray(u, dtype=float)
    h = np.ones_like(x)
    nz = x > 1e-9
    h[nz] = 2.0 * bessel_j1(x[nz]) / x[nz]
    return h ** 2


def learned_k(params, r_hat, u):
    """Learned K along u for one estimated radius, interpolated as the filter does.

    Args:
        params: dict from assets/d_text/params.json.
        r_hat: estimated radius in pixels.
        u: array of u values at which K is wanted.

    Returns:
        (K, r): array of K over u, and the corrected radius r = s(r_hat) * r_hat.
    """
    bins = np.log(np.array(params["radius_bins"]))
    log_k, log_s = np.array(params["log_k"]), np.array(params["log_scale"])

    def weights(r):
        """Linear interpolation weights over the radius bins, in log r, clamped to the outer bins."""
        # upper neighbour of r among the bins, then the share of each of the two neighbours
        lr = np.clip(np.log(r), bins[0], bins[-1])
        hi = int(np.clip(np.searchsorted(bins, lr), 1, len(bins) - 1))
        a = (lr - bins[hi - 1]) / (bins[hi] - bins[hi - 1])
        w = np.zeros(len(bins))
        w[hi - 1], w[hi] = 1 - a, a
        return w

    # radius correction first, then the K curve of the corrected radius
    r = r_hat * np.exp(weights(r_hat) @ log_s)
    curve = weights(r) @ log_k
    knots = np.array(params["u_knots"])
    return np.exp(np.interp(np.clip(u, 0, knots[-1]), knots, curve)), r


def main():
    """Draw one flat panel per step and save the PDF."""
    # LaTeX with mathptmx: the same Times text and maths as the report body, at its 10 pt size
    plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{mathptmx}",
                         "font.family": "serif", "font.size": 10})
    params = json.load(open(ROOT / "assets" / "d_text" / "params.json"))
    radius = json.load(open(ROOT / "assets" / "radius_table.json"))["radius"]
    u = np.linspace(0.0, U_PLOT, 4001)
    h2 = disc_otf2(u)
    fig, axes = plt.subplots(len(STEPS), 1, figsize=(3.28, 2.05), sharex=True)
    for ax, step in zip(axes, STEPS):
        k, r = learned_k(params, radius[step], u)
        # blur alone, ordinary Wiener, learned Wiener
        ax.plot(u, np.sqrt(h2), color=GREY, lw=0.8, label=r"blur only, $|\mathcal{F}\{k_r\}|$")
        ax.plot(u, h2 / (h2 + K0), color=INK, lw=1.0, ls=(0, (4, 2)), label=r"Wiener, $K = 3\times10^{-3}$")
        ax.plot(u, h2 / (h2 + k), color=GOLD, lw=1.5, label="learned $K$")
        ax.annotate(f"step {step}, $r = {r:.0f}$", (U_PLOT, 0.95), ha="right", va="top", fontsize=10, color=INK)
        ax.set_ylim(0.0, 1.05)
        ax.set_yticks([0, 1])
        ax.set_xlim(0.0, U_PLOT)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=10, length=2)
    axes[-1].set_xlabel(r"$u = r|f|$")
    axes[1].set_ylabel("Fraction kept")
    # one legend for all panels, in a band above them
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=10,
               frameon=False, handlelength=1.6, columnspacing=0.8, labelspacing=0.1,
               handletextpad=0.4, borderaxespad=0.05)
    fig.tight_layout(pad=0.15, h_pad=0.3, rect=(0, 0, 1, 0.80))
    out = Path(__file__).with_name("transfer.pdf")
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
