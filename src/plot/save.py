"""Save a report figure to assets/figures/ as PDF, PNG and SVG."""
from pathlib import Path

FIGURES = Path(__file__).resolve().parents[2] / "assets" / "figures"
PNG_DPI = 300


def save(fig, name):
    """Write one figure in the three formats, all with the same size and layout.

    Args:
        fig: matplotlib figure to save.
        name: file name without extension, e.g. "fig06_deconv_steps".

    Returns:
        Path of the PDF, the version the report includes.
    """
    FIGURES.mkdir(parents=True, exist_ok=True)
    # PDF for the report, PNG at PNG_DPI, SVG
    for ext in ("pdf", "png", "svg"):
        out = FIGURES / f"{name}.{ext}"
        fig.savefig(out, dpi=PNG_DPI if ext == "png" else "figure")
        print("wrote", out)
    return FIGURES / f"{name}.pdf"
