"""Style and layout helpers for figures.py (plotnine + patchworklib)."""

import io

import matplotlib as mpl

mpl.use("Agg")  # before patchworklib, which would open a window

import numpy as np  # noqa: E402
import patchworklib as pw  # noqa: E402
import patchworklib.patchworklib as pwl  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.offsetbox import AnchoredOffsetbox  # noqa: E402
from PIL import Image  # noqa: E402
from plotnine import (  # noqa: E402
    element_blank, element_line, element_rect, element_text, guides, theme, theme_classic,
)

pw.overwrite_plotnine()
pw.param["margin"] = 0.10  # inches between panels

# Metric-compatible fonts, so the layout does not depend on which one is installed.
installed = {font.name for font in font_manager.fontManager.ttflist}
FONT = next((f for f in ["Liberation Sans", "Arial", "Helvetica"] if f in installed), "DejaVu Sans")
mpl.rcParams.update({
    "font.family": FONT, "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic",
    "mathtext.bf": f"{FONT}:bold", "mathtext.default": "regular", "axes.unicode_minus": True,
})

DPI = 300
FULL_WIDTH, HALF_WIDTH = 7.0, 3.4  # inches, double and single column
BASE, TITLE, TAG = 9, 9.5, 10  # points: tick labels and legends, axis titles, panel labels
REF = "#8C8C8C"  # reference lines


def paper_theme(legend="none", **kwargs):
    parts = [theme_classic(base_size=BASE, base_family=FONT) + theme(
        text=element_text(color="black", family=FONT, size=BASE),
        axis_text=element_text(color="black", size=BASE),
        axis_title=element_text(color="black", size=TITLE),
        axis_line=element_line(color="black", size=0.6),
        axis_ticks=element_line(color="black", size=0.6),
        axis_ticks_length=3,
        strip_background=element_blank(),
        strip_text=element_text(color="black", size=TITLE),
        legend_text=element_text(color="black", size=BASE),
        legend_title=element_blank(),
        legend_key=element_blank(),
        legend_background=element_blank(),
        legend_position="right" if legend == "none" else legend,
        panel_background=element_rect(fill="white"),
        plot_background=element_rect(fill="white", color="white"),
        **kwargs,
    )]
    if legend == "none":  # patchworklib ignores legend_position="none"
        parts.append(guides(**dict.fromkeys(["color", "fill", "linetype", "shape", "size", "alpha"], "none")))
    return parts


def prepare(brick, legend=None):
    """Tighten the axis titles and, for legend=(location, x, y), move the legend inside the panel."""
    brick.case.xaxis.labelpad = 3
    brick.case.yaxis.labelpad = 4
    if legend:
        loc, x, y = legend
        box = brick._ggplot_legend_box
        brick._ggplot_legend.remove()
        anchored = AnchoredOffsetbox(loc=loc, child=box, pad=0, frameon=False, bbox_to_anchor=(x, y),
                                     bbox_transform=brick.transAxes, borderpad=0)
        anchored.set_zorder(90.1)
        brick.add_artist(anchored)
        brick._ggplot_legend = None  # keeps patchworklib from moving it back outside
    return brick


def align_tags(rows, dy=0.02):
    """Add panel labels, given as rows of (brick, label), aligned by column and row."""
    fig = pwl._basefigure
    corners = [[brick.get_outer_corner() for brick, _ in row] for row in rows]  # x0, x1, y0, y1
    for r, row in enumerate(rows):
        for c, (_, label) in enumerate(row):
            x = min(line[c][0] for line in corners if c < len(line))
            y = max(corner[3] for corner in corners[r])
            fig.text(x, y + dy, label, transform=fig.transFigure, fontsize=TAG, fontweight="bold", color="black",
                     family=FONT, ha="left", va="bottom")


def save_at_width(build, path, width):
    """Save build(scale) at the given width in inches.

    Fonts have a fixed size, so the width grows linearly with the panel scale; two trial renders give the scale.
    """
    def render(scale, target):
        pw.clear()
        for text in list(pwl._basefigure.texts):
            text.remove()
        build(scale).savefig(target, dpi=DPI, pad_inches=0.04, format="png")
        return Image.open(target).width / DPI

    w0, w1 = render(1.0, io.BytesIO()), render(1.3, io.BytesIO())
    render(1.0 + 0.3 * (width - w0) / (w1 - w0), path)


def minus_fmt(breaks):
    """Tick labels with a typographic minus sign and a common number of decimals."""
    finite = [b for b in breaks if b is not None and np.isfinite(b)]
    decimals = max((len(f"{b:.3f}".rstrip("0").split(".")[1]) for b in finite), default=0)
    return ["" if b is None or not np.isfinite(b) else f"{b + 0.0:.{decimals}f}".replace("-", "−") for b in breaks]
