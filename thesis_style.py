"""Shared matplotlib style for every thesis figure: fonts, condition colours,
colormaps, and the save / significance-star helpers used across notebooks."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# --- Fonts: readable at text width in Word (A4, one figure per column) -----

TICK_FONTSIZE = 11
LABEL_FONTSIZE = 12
TITLE_FONTSIZE = 12

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "xtick.labelsize": TICK_FONTSIZE,
    "ytick.labelsize": TICK_FONTSIZE,
    "axes.labelsize": LABEL_FONTSIZE,
    "axes.titlesize": TITLE_FONTSIZE,
    "figure.titlesize": TITLE_FONTSIZE,
    "legend.fontsize": TICK_FONTSIZE,
})

# --- Condition colours -------------------------------------------------------

COND_COLOR = {
    "trichromat": "#3a3a3a",
    "red-green": "#d62728",
    "yellow-blue": "#e0a800",
    "monochromat": "#a6a6a6",
}
# Second training instances (ViT-B/16, notebook 05): same colour as their
# condition; draw them dotted at alpha 0.6 to tell the two runs apart.
COND_COLOR["yellow-blue-instance02"] = COND_COLOR["yellow-blue"]
COND_COLOR["monochromat-instance02"] = COND_COLOR["monochromat"]

# --- Colormaps ---------------------------------------------------------------

# Similarity matrices (CKA, RSA): red = low similarity, green = high (good).
SIMILARITY_CMAP = plt.get_cmap("RdYlGn")
SIM_VMIN = 0
SIM_VMAX = 1

# Attention / attribution maps: black = low attention, white = high attention.
ATTENTION_CMAP = LinearSegmentedColormap.from_list(
    "thesis_attention", ["#000000", "#ffffff"]
)

# --- Saving -------------------------------------------------------------------

FIGURES_DIR = Path(__file__).resolve().parent / "figures" / "thesis"


def save_figure(fig, name, dpi=300):
    """Save fig as both PNG (dpi) and PDF under figures/thesis/<name>.{png,pdf}."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIGURES_DIR / f"{name}.png"
    pdf_path = FIGURES_DIR / f"{name}.pdf"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    return png_path, pdf_path

# --- Significance stars -------------------------------------------------------


def stars_for_p(p):
    """'*' p<0.05, '**' p<0.01, '***' p<0.001, '' otherwise."""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def add_significance_stars(ax, x_positions, bar_heights, p_values, n_tests=None,
                            fontsize=TICK_FONTSIZE, color="black", offset=None):
    """Draw significance stars above bars.

    p_values are Bonferroni-corrected against n_tests (p * n_tests, clipped to 1)
    when n_tests is given; otherwise they are taken as already corrected
    (e.g. a notebook's own 'p_bonferroni' column).
    """
    if offset is None:
        y_lo, y_hi = ax.get_ylim()
        offset = 0.02 * (y_hi - y_lo)
    for x, h, p in zip(x_positions, bar_heights, p_values):
        p_corr = min(p * n_tests, 1.0) if n_tests else p
        label = stars_for_p(p_corr)
        if label:
            ax.text(x, h + offset, label, ha="center", va="bottom",
                     fontsize=fontsize, color=color)
