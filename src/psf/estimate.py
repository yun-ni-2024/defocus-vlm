"""Blind disc radius estimate of one photograph: the spectrum estimate, refined by edge fits."""
from functools import lru_cache

import numpy as np

EDGE_MIN_COUNT = 6
EDGE_MAX_RADIUS = 18.0
SCAN_HALF_WIDTH = 24


@lru_cache(maxsize=1)
def _edge_templates():
    """Return zero-mean profiles of an ideal step blurred by uniform discs.

    Returns:
        (positions, radii, templates, norms): positions -24..24 px, radii 0.5..18 px in steps of
        0.25, one template row per radius, and the squared norm of each row.
    """
    positions = np.arange(-SCAN_HALF_WIDTH, SCAN_HALF_WIDTH + 1)
    radii = np.arange(0.5, EDGE_MAX_RADIUS + 0.01, 0.25)
    u = np.clip(positions[None, :] / radii[:, None], -1, 1)
    templates = (np.arcsin(u) + u * np.sqrt(1 - u**2)) / np.pi
    templates -= templates.mean(axis=1, keepdims=True)
    return positions, radii, templates, np.sum(templates**2, axis=1)


def edge_radius(a):
    """Estimate a light blur radius from isolated step edges, or return None when they disagree.

    Strong, clean edges (contrast at least 0.12, flat on both sides) are fitted with the step
    templates. Up to 12 of the best fits at least 40 px apart are kept; the median radius is
    returned if there are at least 6 and their median absolute deviation is small.

    Args:
        a: photograph as a 2-D float array, paper about 1.

    Returns:
        Radius in pixels, or None.
    """
    positions, radii, templates, norm = _edge_templates()
    candidates = []
    # Scan rows of the image and of its transpose; rising edges are flipped so all fall.
    for transposed, photo in enumerate((a, a.T)):
        height, width = photo.shape
        margin = max(SCAN_HALF_WIDTH + 5, width // 20)
        for y in range(height // 6, height - height // 6, 4):
            profile = photo[y - 2:y + 3].mean(axis=0)
            gradient = profile[8:] - profile[:-8]
            interior = gradient[margin:-margin]
            indices = np.argpartition(np.abs(interior), -8)[-8:]
            for i in indices:
                centre = int(i) + margin + 4
                observed = profile[centre + positions]
                if gradient[centre - 4] > 0:
                    observed = observed[::-1]
                left, right = observed[:5], observed[-5:]
                contrast = float(left.mean() - right.mean())
                if contrast < 0.12 or max(np.ptp(left), np.ptp(right)) > 0.08:
                    continue
                darkness = observed.mean() - observed
                amplitude = (templates @ darkness) / norm
                error = np.mean((amplitude[:, None] * templates - darkness)**2, axis=1) / contrast**2
                best = int(error.argmin())
                if error[best] < 0.008 and 0 < best < len(radii) - 1:
                    x0, y0 = (y, centre) if transposed else (centre, y)
                    candidates.append((float(error[best]), x0, y0, float(radii[best])))

    selected = []
    for _, x, y, radius in sorted(candidates):
        if all((x - old_x)**2 + (y - old_y)**2 > 40**2 for old_x, old_y, _ in selected):
            selected.append((x, y, radius))
        if len(selected) == 12:
            break
    if len(selected) < EDGE_MIN_COUNT:
        return None
    estimates = np.array([r for _, _, r in selected])
    centre = float(np.median(estimates))
    if np.median(np.abs(estimates - centre)) > max(2.0, 0.25 * centre):
        return None
    return centre


def estimate_radius(a):
    """Estimate the disc radius of one photograph.

    The edge estimate replaces the power-spectrum estimate when the latter is at most 12 px and
    the edge estimate exists and is at least 3.5 px.

    Args:
        a: photograph as a 2-D float array, paper about 1 (load_tif()).

    Returns:
        Radius in pixels (float).
    """
    from src.psf_backup import estimate_radius as estimate_spectrum

    spectral = float(estimate_spectrum(a))
    # Edge fits are capped at 18 px, so use them only under light blur; keep the spectral
    # estimate near focus.
    if spectral <= 12.0:
        local = edge_radius(a)
        if local is not None and local >= 3.5:
            return local
    return spectral
