"""Figure: what the learned Wiener filter of method (d) learned.

Left: the learned regularisation K(u, r) relative to the constant K0 of the ordinary Wiener filter it
started from, over the normalised frequency u = r |f| and the radius r (src/frontend/wiener.py).
Blue: smaller K than K0 (the filter sharpens more), red: larger K (it holds back), grey: unchanged.

Right: for three blur steps, how much of each frequency of the sharp image survives blur followed
by the filter,

    T(u) = G H = |H|^2 / (|H|^2 + K),

for the ordinary Wiener filter (K = K0) and for the learned one. |H| is the disc PSF's transfer
function, computed with the same disc_psf() as the filter itself, at the radius the learned filter
uses (the estimated radius after its learned correction).
"""
import json
import math
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from src.frontend.wiener import LearnedWiener, bin_weights, disc_psf, interp_knots
from src.plot import style

# diverging colours: blue (smaller K, sharper), grey midpoint (as K0), red (larger K)
DIVERGING = LinearSegmentedColormap.from_list("k_ratio", ["#1c5cab", "#f0efec", "#c0362c"])
# colour scale of log10(K / K0): symmetric, values beyond it are drawn at the end colour
LOG_RANGE = 1.5
# blur steps drawn on the right (their calibrated radii come from assets/radius_table.json)
STEPS = (8, 14, 17)


def k_ratio_map(model, k0, us, rs):
    """K / K0 of a learned filter on a grid of normalised frequencies and radii.

    Args:
        model: LearnedWiener.
        k0: the constant K of the ordinary Wiener filter it started from.
        us: 1-D array of u = r |f| values.
        rs: 1-D array of radii in pixels (the radius that indexes the K table).

    Returns:
        Array (len(rs), len(us)) of K / K0, interpolated as the filter does (linear in u across the
        knots and in log r across the radius bins).
    """
    r = torch.tensor(rs, dtype=torch.float32)
    u = torch.tensor(us, dtype=torch.float32)
    with torch.no_grad():
        # one log K curve over the knots per radius, then evaluated at every u
        curves = bin_weights(r, model.radius_bins) @ model.log_k
        log_k = interp_knots(u[None].expand(len(rs), -1), model.u_knots, curves)
    return np.exp(log_k.numpy()) / k0


def transfer(model, k0, r_hat, size=2048):
    """Fraction of each frequency that survives blur and filtering, ordinary and learned filter.

    Args:
        model: LearnedWiener.
        k0: the constant K of the ordinary Wiener filter.
        r_hat: estimated radius in pixels.
        size: side of the square grid the disc PSF is built on (larger than twice the radius).

    Returns:
        (u, h, t_plain, t_learned): 1-D arrays along the horizontal frequency axis, u = r |f| from 0
        to 4: the transfer function H of the disc (real, as the disc is symmetric), and T = H^2 /
        (H^2 + K) for K = K0 at radius r_hat and for the learned K at the corrected radius.
    """
    def disc_h(r):
        """Transfer function of a disc of radius r along the horizontal frequency axis."""
        psf = disc_psf(torch.tensor([float(r)]), (size, size))[0]
        return torch.fft.fft2(psf).real[0].numpy()

    f = np.arange(size) / size
    with torch.no_grad():
        r = float(model.corrected_radius(torch.tensor([float(r_hat)]))[0])
        curve = bin_weights(torch.tensor([r]), model.radius_bins) @ model.log_k
    # frequencies up to u = 4 (the last knot), on the grid of this radius
    keep = f * r <= 4.0
    u = f[keep] * r
    with torch.no_grad():
        k_learned = torch.exp(interp_knots(torch.tensor(u, dtype=torch.float32)[None], model.u_knots, curve))[0]
    h = disc_h(r)[keep]
    h_plain = disc_h(r_hat)[keep]
    t_plain = h_plain ** 2 / (h_plain ** 2 + k0)
    t_learned = h ** 2 / (h ** 2 + k_learned.numpy())
    return u, h, t_plain, t_learned


def draw_filter(params_path, radius_table_path, out_path, k0=3e-3):
    """Draw the K map and the transfer curves of a learned filter and save the figure.

    Args:
        params_path: parameter file of the learned filter (e.g. assets/d_text/params.json).
        radius_table_path: calibrated radius per blur step (assets/radius_table.json).
        out_path: file to write; the suffix (.pdf, .png) picks the format.
        k0: the constant K the filter started from (init_k of its training config).

    Returns:
        The output path.
    """
    style.apply()
    model = LearnedWiener.load(params_path)
    radii = {int(s): r for s, r in json.load(open(radius_table_path))["radius"].items()}

    fig = plt.figure(figsize=(11, 4.8))
    grid = fig.add_gridspec(len(STEPS), 2, width_ratios=[1.35, 1], wspace=0.45, hspace=0.35)

    # left: K / K0 over (u, r)
    ax = fig.add_subplot(grid[:, 0])
    us = np.linspace(0, 4, 241)
    rs = np.exp(np.linspace(math.log(5), math.log(210), 181))
    ratio = np.log10(k_ratio_map(model, k0, us, rs))
    mesh = ax.pcolormesh(us, rs, ratio, cmap=DIVERGING, vmin=-LOG_RANGE, vmax=LOG_RANGE, shading="auto")
    ax.set_yscale("log")
    ax.set_xlabel("Normalised frequency u = r |f|")
    ax.set_ylabel("Blur radius r (pixels)")
    ax.set_title("Learned K / K0 (method (d))", loc="left", color=style.INK)
    ax.grid(False)
    # blur steps on the right edge, at their calibrated radii
    right = ax.secondary_yaxis("right")
    marked = [s for s in (2, 5, 8, 11, 14, 17, 19) if radii[s] >= rs[0]]
    right.set_yticks([radii[s] for s in marked], labels=[f"step {s}" for s in marked])
    right.tick_params(labelsize=8, colors=style.INK_SECONDARY)
    right.minorticks_off()
    bar = fig.colorbar(mesh, ax=ax, pad=0.16, extend="both", ticks=[-1, 0, 1])
    bar.ax.set_yticklabels(["0.1 x", "1 x (K0)", "10 x"])
    bar.set_label("K / K0 (blue: sharpens more)", fontsize=8.5)

    # right: transfer curves for a few blur steps
    for i, step in enumerate(STEPS):
        a = fig.add_subplot(grid[i, 1])
        u, h, t_plain, t_learned = transfer(model, k0, radii[step])
        a.plot(u, np.abs(h), color=style.GRID, linewidth=1.2, label="|H|, disc blur")
        a.plot(u, t_plain, color=style.INK_SECONDARY, linestyle="--", linewidth=1.4, label="ordinary Wiener (K0)")
        a.plot(u, t_learned, color=style.METHODS["d_text"]["color"], linewidth=1.8, label="learned (d)")
        a.set_ylim(0, 1.05)
        a.set_xlim(0, 4)
        a.text(0.98, 0.9, f"step {step}, r = {radii[step]:.0f} px", transform=a.transAxes, ha="right",
               va="top", fontsize=8.5, color=style.INK)
        if i < len(STEPS) - 1:
            a.set_xticklabels([])
        if i == 0:
            a.set_title("Fraction of each frequency recovered, T(u)", loc="left", color=style.INK, fontsize=10)
            a.legend(loc="upper center", bbox_to_anchor=(0.5, -3.3), ncol=3, fontsize=8)
    a.set_xlabel("u = r |f|")
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
