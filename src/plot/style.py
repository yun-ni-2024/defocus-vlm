"""Shared look of all figures: which result folders are shown, their names, colours and markers.

Every figure takes the methods from METHODS, so a method has the same colour and marker
everywhere. The colours are the first four slots of a categorical palette checked for colour-blind
separation; two of them are light on white, so every figure also labels the lines directly.
"""
import matplotlib as mpl

# result folder under assets/results/ -> how the method is drawn, in the order of the legend
METHODS = {
    "baseline_a": {"label": "(a) frozen VLM", "color": "#2a78d6", "marker": "o"},
    "c_real": {"label": "(c) LoRA, feature loss", "color": "#eb6834", "marker": "s"},
    "c_real_text": {"label": "(c) LoRA, text loss", "color": "#1baf7a", "marker": "^"},
    "d_text": {"label": "(d) learned Wiener, text loss", "color": "#eda100", "marker": "D"},
}

# the in-focus photographs of the same texts, read by the frozen VLM: a ceiling, drawn in grey
REFERENCE = {"baseline_sharp": {"label": "sharp photo", "color": "#8a8985", "linestyle": "--"}}

# text and axis colours (never the series colours)
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"


def apply():
    """Set matplotlib defaults for all figures: thin lines, light grid, no top and right spines."""
    mpl.rcParams.update({
        "font.size": 10,
        "axes.edgecolor": INK_SECONDARY,
        "axes.labelcolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "lines.linewidth": 2,
        "lines.markersize": 5,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,  # keep text as text in PDFs (editable in the poster tool)
    })
