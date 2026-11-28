"""Shared look of all figures: how each method is drawn, which methods a figure shows, matplotlib defaults.

Every method has one look (colour, marker, line style) used in every figure. Colours encode the
family of a method: grey for the frozen VLM, one colour each for (b), (c) and (d), and one colour for
the combinations of (c) and (d), told apart by line style. The four colours were checked for
colour-blind separation; two of them are light on white, so figures also label the lines directly.
"""
import matplotlib as mpl

# result folder under assets/results/ -> how the method is drawn
METHODS = {
    "baseline_a": {"label": "(a) frozen VLM", "short": "(a)", "color": "#52514e", "marker": "o", "linestyle": "-"},
    "b_wiener": {"label": "(b) Wiener, estimated radius", "short": "(b)", "color": "#2a78d6", "marker": "v",
                 "linestyle": "-"},
    "c_real": {"label": "(c) LoRA, feature loss", "short": "(c) feature", "color": "#1baf7a", "marker": "s",
               "linestyle": "--"},
    "c_real_text": {"label": "(c) LoRA, text loss", "short": "(c)", "color": "#1baf7a", "marker": "s", "linestyle": "-"},
    "d_text": {"label": "(d) learned Wiener, text loss", "short": "(d)", "color": "#eda100", "marker": "D",
               "linestyle": "-"},
    "e_cd_text": {"label": "E0: (c) + (d), no retraining", "short": "E0", "color": "#e34948", "marker": "X",
                  "linestyle": ":"},
    "e2_ctext": {"label": "E2: filter trained for (c)", "short": "E2", "color": "#e34948", "marker": "^",
                 "linestyle": "--"},
    "e1_ctext": {"label": "E1: adapter trained on (d)", "short": "E1", "color": "#e34948", "marker": "*",
                 "linestyle": "-"},
    # variants not in the main figures: same family colour; "hollow" marks the feature-loss and other
    # secondary versions in figures that show every method
    "b_admm_tv": {"label": "(b) ADMM-TV, estimated radius", "short": "(b) ADMM-TV", "color": "#2a78d6",
                  "marker": "P", "linestyle": "--", "hollow": True},
    "e_cd_feature": {"label": "E0 with the feature-loss adapter", "short": "E0 feature", "color": "#e34948",
                     "marker": "X", "linestyle": ":", "hollow": True},
    "e2_cfeature": {"label": "E2 with the feature-loss adapter", "short": "E2 feature", "color": "#e34948",
                    "marker": "^", "linestyle": "--", "hollow": True},
    "e1_cfeature": {"label": "E1 with feature distillation", "short": "E1 feature", "color": "#e34948",
                    "marker": "*", "linestyle": "-", "hollow": True},
}
METHODS["c_real"]["hollow"] = True

# every method with results, for overview figures
ALL = ["baseline_a", "b_wiener", "b_admm_tv", "c_real", "c_real_text", "d_text", "e_cd_feature", "e_cd_text",
       "e2_cfeature", "e2_ctext", "e1_cfeature", "e1_ctext"]

# the in-focus photographs of the same texts, read by the frozen VLM: a ceiling, drawn in light grey
REFERENCE = {"baseline_sharp": {"label": "sharp photo", "short": "sharp", "color": "#a8a7a2", "linestyle": "--"}}

# the methods of the main figures, in legend order
MAIN = ["baseline_a", "b_wiener", "c_real_text", "d_text", "e_cd_text", "e2_ctext", "e1_ctext"]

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
