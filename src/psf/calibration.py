"""Fit a uniform-disc blur to the defocused camera's (CAM02) line and dot calibration targets."""
import numpy as np
from PIL import Image


def read_tiff(path):
    """Read a TIFF image as raw float64 pixel values.

    Args:
        path: TIFF file.

    Returns:
        2-D float64 array.
    """
    with Image.open(path) as image:
        return np.asarray(image, dtype=np.float64)


def disc_profile(distance, radius):
    """Return the cross-section of a disc-blurred thin line, integrated over each pixel.

    The profile is the disc PSF integrated along the line (a half circle of area 1). Radius 0
    gives a one-pixel box.

    Args:
        distance: pixel positions relative to the line centre (any shape).
        radius: disc radius in pixels.

    Returns:
        Array of the same shape as distance.
    """
    if radius == 0:
        return (np.abs(distance) < 0.5).astype(float)
    left = np.clip((distance - 0.5) / radius, -1, 1)
    right = np.clip((distance + 0.5) / radius, -1, 1)
    return (
        np.arcsin(right) + right * np.sqrt(1 - right**2)
        - np.arcsin(left) - left * np.sqrt(1 - left**2)
    ) / np.pi


def line_section(photo, axis):
    """Average a line target along the line, leaving out 380 px at each end.

    Args:
        photo: 2-D target image.
        axis: 1 if the line runs along axis 1 (horizontal line), 0 if it runs along axis 0.

    Returns:
        (section, guess): the 1-D cross-section and the expected line index (image centre plus a
        fixed offset of 30 px for axis 1, 15 px for axis 0).
    """
    oriented = photo if axis == 1 else photo.T
    height, width = oriented.shape
    return oriented[:, 380:width - 380].mean(axis=1), height // 2 + (30 if axis == 1 else 15)


def sharp_line_kernel(photo, axis):
    """Measure the line's absorption profile in the in-focus (CAM01) target.

    The darkest point within 80 px of the expected position is taken as the centre; the paper level
    is a straight line between the ends of a 33 px window around it.

    Args:
        photo: in-focus target image.
        axis: as in line_section().

    Returns:
        (kernel, centre): the profile on 33 px (paper minus photo, clipped at 0, sum 1) and the
        index of the darkest point.

    Raises:
        ValueError: if no dark line is found.
    """
    section, guess = line_section(photo, axis)
    centre = guess - 80 + int(section[guess - 80:guess + 81].argmin())
    line = section[centre - 16:centre + 17]
    paper = np.linspace(np.median(line[:4]), np.median(line[-4:]), len(line))
    kernel = np.maximum(paper - line, 0)
    if not kernel.sum():
        raise ValueError("No dark line found in the CAM01 calibration target")
    return kernel / kernel.sum(), centre


def fit_line(photo, axis, sharp=None, fixed_radius=None):
    """Fit the disc radius and line centre on a defocused line target, or score a fixed radius.

    In a window of +-380 px the cross-section is modelled as a degree-4 Legendre background minus a
    non-negative multiple of the disc profile. Radius and centre are found by a coarse grid search
    (radius 0-280 px, centre +-100 px, step 2), then a fine one (steps 0.25 and 0.5).

    Args:
        photo: defocused target image.
        axis: as in line_section().
        sharp: optional (kernel, centre) from sharp_line_kernel(); the disc profile is then
            convolved with the kernel and the window is centred on the in-focus line position.
        fixed_radius: if given, only this radius is tried and only the centre is searched.

    Returns:
        Dict with radius (px), centre (index in the cross-section), explained_fraction (share of
        the background-removed energy the model explains) and residual_rms.
    """
    section, guess = line_section(photo, axis)
    kernel = None
    if sharp is not None:
        kernel, guess = sharp
    half_window = 380
    position = np.arange(-half_window, half_window + 1)
    profile = section[guess - half_window:guess + half_window + 1]
    background = np.polynomial.legendre.legvander(position / half_window, 4)
    basis, _ = np.linalg.qr(background)
    residual = profile - basis @ (basis.T @ profile)
    energy = float(residual @ residual)

    def search(radii, centres):
        """Return the (error, radius, centre offset) with the smallest residual on a grid.

        Args:
            radii: candidate radii in pixels.
            centres: array of candidate centre offsets from the window centre, in pixels.

        Returns:
            Tuple (residual sum of squares, radius, centre offset).
        """
        distances = position[None, :] - centres[:, None]
        best = (float("inf"), 0.0, 0.0)
        for radius in radii:
            profiles = disc_profile(distances, radius)
            if kernel is not None:
                profiles = np.array([np.convolve(row, kernel, mode="same") for row in profiles])
            projected = profiles - (profiles @ basis) @ basis.T
            inner = np.maximum(0.0, -(projected @ residual))
            norm = np.einsum("ij,ij->i", projected, projected)
            errors = energy - inner**2 / np.maximum(norm, 1e-30)
            index = int(errors.argmin())
            candidate = (float(errors[index]), float(radius), float(centres[index]))
            best = min(best, candidate)
        return best

    if fixed_radius is None:
        _, radius, centre = search(np.arange(0, 281, 2), np.arange(-100, 101, 2))
        fine = np.arange(max(0.5, radius - 3), min(280, radius + 3) + 0.1, 0.25)
        radii = np.r_[0.0, fine] if radius <= 3 else fine
    else:
        radii = [fixed_radius]
        _, _, centre = search(radii, np.arange(-100, 101, 2))
    error, radius, centre = search(radii, np.arange(centre - 3, centre + 3.1, 0.5))
    return {
        "radius": radius,
        "centre": guess + centre,
        "explained_fraction": max(0.0, 1 - error / energy) if energy else 0.0,
        "residual_rms": float(np.sqrt(max(0.0, error) / len(profile))),
    }


def check_dot(photo, x, y, radius):
    """Score 0.7, 1.0 and 1.3 times a radius on a black-dot calibration image.

    Each disc (with a 2 px soft edge) is fitted over a quadratic background on a window subsampled
    by 2, trying centre shifts of up to 12 px.

    Args:
        photo: dot target image.
        x: approximate dot centre column in pixels.
        y: approximate dot centre row in pixels.
        radius: radius to test, in pixels.

    Returns:
        Dict with radii (the three radii tried) and explained_fraction (for each, the best share of
        the background-removed energy explained).

    Raises:
        ValueError: if the window extends outside the image.
    """
    x, y = round(x), round(y)
    half = max(24, round(1.5 * radius + 12))
    grid = np.arange(-half, half + 1, 2)
    xx, yy = np.meshgrid(grid, grid)
    patch = photo[y - half:y + half + 1:2, x - half:x + half + 1:2]
    if patch.shape != xx.shape:
        raise ValueError("Dot calibration window outside image")
    u, v = xx.ravel() / half, yy.ravel() / half
    design = np.column_stack((np.ones_like(u), u, v, u**2, u*v, v**2))
    basis, _ = np.linalg.qr(design)
    signal = patch.ravel() - basis @ (basis.T @ patch.ravel())
    energy = signal @ signal
    radii = np.maximum(0.5, radius * np.array([0.7, 1.0, 1.3]))
    best = np.zeros(3)
    for dx in (-12, -6, 0, 6, 12):
        for dy in (-12, -6, 0, 6, 12):
            distance = np.hypot(xx - dx, yy - dy).ravel()
            discs = np.clip((radii[:, None] - distance + 1) / 2, 0, 1)
            residual = discs - (discs @ basis) @ basis.T
            inner = np.maximum(0, -(residual @ signal))
            norm = np.sum(residual**2, axis=1)
            best = np.maximum(best, inner**2 / np.maximum(norm * energy, 1e-30))
    return {"radii": radii.tolist(), "explained_fraction": best.tolist()}
