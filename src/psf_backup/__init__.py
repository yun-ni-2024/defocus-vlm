"""Blind disc radius from a photograph's power spectrum, and per-step calibration from line targets.

calibrate.py fits the disc radius of each defocus step to the HDC2021 line targets. estimate.py
estimates the radius of one photograph blindly; methods (c) and (e) use it directly and method (b)
through src.psf:

    from src.psf_backup import estimate_radius
    r = estimate_radius(a)
"""
from src.psf_backup.estimate import estimate_radius  # noqa: F401
