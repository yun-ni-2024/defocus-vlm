"""Fraction of each frequency that survives blur and Wiener filtering, panel (ii) of Figure 8.

Used by fig08_learned_filter.py, which plots against u = r|f|

    fraction kept(u) = |H(u)|^2 / (|H(u)|^2 + K),

the filter gain times the disc OTF H, for the constant K0 = 3e-3 and for the learned K of
(c) Learned Wiener. The learned K is read from its table as the filter does: radius correction first,
then linear in log r across radius bins and linear in u across knots, constant beyond the last knot.
|H| alone is the share left by the blur. Radii are the calibrated radii of the steps
(assets/radius_table.json). Data: assets/d_text/params.json (config d_text, method (c)).
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
K0 = 3e-3                 # constant K of the ordinary Wiener filter
STEPS = ("8", "14", "17")  # light to heavy defocus steps (fig08_learned_filter.py uses its own STEPS)
U_PLOT = 4.0              # right end of the u axis (last knot of the table)
INK, GREY, GOLD = "#1f1e1b", "#9a9994", "#c08a12"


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


def disc_otf2(u):
    """Return the squared OTF of a unit-sum disc PSF as a function of u = r|f|.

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
    """Return the learned K along u for one estimated radius, interpolated as the filter does.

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
        """Return linear interpolation weights over the radius bins in log r, clamped to the outer bins.

        Args:
            r: radius in pixels.

        Returns:
            Array of one weight per radius bin, at most two non-zero.
        """
        lr = np.clip(np.log(r), bins[0], bins[-1])
        hi = int(np.clip(np.searchsorted(bins, lr), 1, len(bins) - 1))
        a = (lr - bins[hi - 1]) / (bins[hi] - bins[hi - 1])
        w = np.zeros(len(bins))
        w[hi - 1], w[hi] = 1 - a, a
        return w

    # radius correction first, then the log K curve of the corrected radius
    r = r_hat * np.exp(weights(r_hat) @ log_s)
    curve = weights(r) @ log_k
    knots = np.array(params["u_knots"])
    return np.exp(np.interp(np.clip(u, 0, knots[-1]), knots, curve)), r
