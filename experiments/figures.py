"""Draw the figures of the paper from experiments/tables into experiments/figures (300 dpi PNG)."""

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from figstyle import (  # noqa: E402  (first, because it selects the matplotlib backend)
    BASE, FULL_WIDTH, HALF_WIDTH, REF, align_tags, minus_fmt, paper_theme, prepare, save_at_width,
)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import patchworklib as pw  # noqa: E402
from mizani.breaks import extended_breaks  # noqa: E402
from plotnine import (  # noqa: E402
    aes, annotate, coord_cartesian, facet_wrap, geom_hline, geom_line, geom_point, geom_ribbon, geom_segment,
    geom_step, geom_vline, ggplot, labs, scale_color_manual, scale_fill_manual, scale_linetype_manual,
    scale_shape_manual, scale_x_continuous, scale_x_reverse, scale_y_continuous,
)

TABLES = Path(__file__).parent / "tables"
FIGURES = Path(__file__).parent / "figures"

COLORS = {"X-ray": "#C63F3E", "EM": "#808BC5", "Joint": "#000000"}
SHAPES = {"X-ray": "s", "EM": "o", "Joint": "D"}
LABELS = {"X-ray": "X-ray", "EM": "cryo-EM", "Joint": "joint"}
SCORE_LABELS = {
    "Q1": "Q1",
    "PQ1": r"PQ1$_\mathrm{X}$ / PQ1$_\mathrm{EM}$",
    "PQ1global": r"PQ1$_\mathrm{global}$",
    "PQ1joint": r"PQ1$_\mathrm{joint}$",
}
METRIC_LABELS = {
    "Clashscore": "Clashscore",
    "Ramachandran outliers [%]": "Ramachandran outliers (%)",
    "Rotamer outliers [%]": "Rotamer outliers (%)",
}
UNIT_AXIS = {"limits": (0, 1), "breaks": [0, 0.25, 0.5, 0.75, 1], "labels": ["0", "0.25", "0.5", "0.75", "1"]}


def method_labels(breaks):
    return [LABELS[b] for b in breaks]


color_scale = scale_color_manual(values=COLORS, labels=method_labels)
fill_scale = scale_fill_manual(values=COLORS, labels=method_labels)
shape_scale = scale_shape_manual(values=SHAPES, labels=method_labels)
resolution_axis = scale_x_reverse(limits=(0.88, 4.62), breaks=[1, 2, 3, 4])  # high resolution on the right


def load(name, column="Method"):
    df = pd.read_csv(TABLES / f"{name}.csv")
    if column in df:
        df[column] = pd.Categorical(df[column], [m for m in COLORS if m in set(df[column])])
    return df


def with_band(df, se="se"):
    return df.assign(lo=df["mean"] - 1.96 * df[se], hi=df["mean"] + 1.96 * df[se])


def hline(y):
    return geom_hline(yintercept=y, linetype="dashed", color=REF, size=0.5)


def vline(x):
    return geom_vline(xintercept=x, linetype="dashed", color=REF, size=0.5)


def compose(rows, tags=True):
    """Arrange bricks (a list of rows) and label the panels (a), (b), ..."""
    fig = None
    for row in rows:
        line = row[0]
        for brick in row[1:]:
            line = line | brick
        fig = line if fig is None else fig / line
    letters = iter("abcdef")
    if tags:
        align_tags([[(brick, f"({next(letters)})") for brick in row] for row in rows])
    return fig


def fig1_geometry_by_resolution(s):
    data = with_band(load("fig1_geometry_by_resolution").query("n >= 30"))
    limits = {"Clashscore": (0, 27), "Ramachandran outliers [%]": (0, 3), "Rotamer outliers [%]": (0, 8)}
    breaks = {"Clashscore": [0, 10, 20], "Ramachandran outliers [%]": [0, 1, 2, 3],
              "Rotamer outliers [%]": [0, 2, 4, 6, 8]}
    bricks = []
    for i, metric in enumerate(METRIC_LABELS):
        panel = (ggplot(data[data["Metric"] == metric], aes("resolution", "mean", color="Method", fill="Method"))
                 + geom_ribbon(aes(ymin="lo", ymax="hi"), alpha=0.25, color="none")
                 + geom_line(size=0.8) + geom_point(aes(shape="Method"), size=1.6)
                 + color_scale + fill_scale + shape_scale + resolution_axis
                 + scale_y_continuous(breaks=breaks[metric]) + coord_cartesian(ylim=limits[metric])
                 + labs(x="Resolution (Å)", y=METRIC_LABELS[metric])
                 + paper_theme(legend="none" if i else "right"))
        bricks.append(prepare(pw.load_ggplot(panel, figsize=(1.55 * s, 1.7)), None if i else ("upper right", 1.0, 1.0)))
    return compose([bricks])


def fig2_geometry_pca(s):
    loadings = load("tableS1_geometry_pca", "Group")
    loadings = loadings[loadings["Quantity"].str.startswith("Loading")]
    row = loadings["Quantity"].str.removeprefix("Loading: ").map(dict(zip(METRIC_LABELS, [3, 2, 1])))
    loadings = loadings.assign(y=row + loadings["Group"].astype(str).map({"X-ray": 0.22, "EM": 0, "Joint": -0.22}))
    pa = (ggplot(loadings, aes("estimate", "y", color="Group"))
          + vline(1 / np.sqrt(3))
          + geom_segment(aes(x="lo", xend="hi", yend="y"), size=0.7) + geom_point(aes(shape="Group"), size=2.2)
          + color_scale + shape_scale
          + scale_x_continuous(limits=(0.5, 0.65), breaks=[0.50, 0.55, 0.60, 0.65])
          + scale_y_continuous(breaks=[3, 2, 1], limits=(0.65, 3.35),
                               labels=["Clashscore", "Ramachandran\noutliers", "Rotamer\noutliers"])
          + labs(x="PC1 loading", y="")
          + paper_theme(legend="right", legend_key_height=9, legend_key_width=9))
    pb = (ggplot(load("fig2_pca_by_resolution"), aes("resolution", "PC1 variance explained", color="Method"))
          + geom_line(size=0.8) + geom_point(aes(shape="Method"), size=1.6)
          + color_scale + shape_scale + resolution_axis
          + scale_y_continuous(limits=(0, 1), breaks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
          + labs(x="Resolution (Å)", y="Variance explained by PC1")
          + paper_theme())
    return compose([[prepare(pw.load_ggplot(pa, figsize=(2.3 * s, 2.0)), ("lower right", 0.98, 0.02)),
                     prepare(pw.load_ggplot(pb, figsize=(2.6 * s, 2.0)))]])


def fig3_score_distributions(s):
    data = load("fig3_score_distributions")
    last = data.sort_values("lo").groupby(["Score", "Method"], observed=True).tail(1).assign(lo=1.0)
    ymax = np.ceil(data["density"].max() * 10) / 10 + 0.1
    data = pd.concat([data, last])  # closes the last step
    bricks = []
    for i, score in enumerate(["Q1", "PQ1global", "PQ1joint"]):
        panel = ggplot(data[data["Score"] == score], aes("lo", "density", color="Method"))
        if i:  # Q1 is a mean of percentile ranks, so a uniform distribution is not its reference
            panel += hline(1)
        panel = (panel + geom_step(direction="hv", size=0.8) + color_scale
                 + scale_x_continuous(**UNIT_AXIS) + scale_y_continuous(limits=(0, ymax))
                 + labs(x=SCORE_LABELS[score], y="" if i else "Density (within method)")
                 + paper_theme(legend="none" if i else "right"))
        bricks.append(prepare(pw.load_ggplot(panel, figsize=(1.62 * s, 1.55)), None if i else ("upper left", 0.03, 1.0)))
    return compose([bricks])


def fig4_scores_by_year(s):
    data = with_band(load("fig4_scores_by_year").query("count >= 20 and 1990 <= Year <= 2025"), "sem")
    bricks = []
    for i, (score, label) in enumerate({"PQ1": r"PQ1$_\mathrm{X}$ or PQ1$_\mathrm{EM}$",
                                        "PQ1joint": SCORE_LABELS["PQ1joint"]}.items()):
        d = data[data["Score"] == score]
        panel = (ggplot(d, aes("Year", "mean", color="Method", fill="Method"))
                 + hline(0.5)
                 + geom_ribbon(aes(ymin="lo", ymax="hi"), alpha=0.25, color="none")
                 + geom_line(size=0.8) + geom_point(aes(shape="Method"), data=d[d["Year"] % 5 == 0], size=1.8)
                 + color_scale + fill_scale + shape_scale
                 + scale_x_continuous(limits=(1989.5, 2025.5), breaks=list(range(1990, 2026, 5)))
                 + scale_y_continuous(limits=(0, 0.7), breaks=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
                 + labs(x="Deposition year", y=f"Mean {label}")
                 + paper_theme(legend="none" if i else "right"))
        bricks.append(prepare(pw.load_ggplot(panel, figsize=(2.6 * s, 1.8)), None if i else ("upper left", 0.03, 1.0)))
    return compose([bricks])


def fig5_geometry_before_after(s):
    data = with_band(load("fig5_geometry_before_after").query("n >= 30"))
    data["group"] = data["Method"].astype(str) + data["Stage"]
    limits = {"Clashscore": (0, 24), "Ramachandran outliers [%]": (0, 4.5), "Rotamer outliers [%]": (0, 9.5)}
    breaks = {"Clashscore": [0, 10, 20], "Ramachandran outliers [%]": [0, 1, 2, 3, 4],
              "Rotamer outliers [%]": [0, 2, 4, 6, 8]}
    bricks = []
    for i, metric in enumerate(METRIC_LABELS):
        panel = (ggplot(data[data["Metric"] == metric], aes("resolution", "mean", color="Method", fill="Method",
                                                            linetype="Stage", group="group"))
                 + geom_ribbon(aes(ymin="lo", ymax="hi"), alpha=0.25, color="none")
                 + geom_line(size=0.8) + geom_point(aes(shape="Method"), size=1.6)
                 + color_scale + fill_scale + shape_scale + resolution_axis
                 + scale_linetype_manual(values={"deposited": "solid", "re-refined": "dashed"})
                 + scale_y_continuous(breaks=breaks[metric]) + coord_cartesian(ylim=limits[metric])
                 + labs(x="Resolution (Å)", y=METRIC_LABELS[metric])
                 + paper_theme())
        if i == 1:  # legend drawn by hand, because patchworklib keeps only one legend box per panel
            for y, color, shape, line, label in [
                (4.28, COLORS["X-ray"], "s", "solid", "X-ray"), (3.78, COLORS["EM"], "o", "solid", "cryo-EM"),
                (3.28, "#444444", None, "solid", "deposited"), (2.78, "#444444", None, "dashed", "re-refined"),
            ]:
                panel += annotate("segment", x=2.6, xend=2.1, y=y, yend=y, linetype=line, size=0.8, color=color)
                if shape:
                    panel += annotate("point", x=2.35, y=y, shape=shape, size=1.6, color=color, fill=color)
                panel += annotate("text", x=2.02, y=y, label=label, ha="left", va="center", size=BASE, color="black")
        bricks.append(prepare(pw.load_ggplot(panel, figsize=(2.15 * s, 2.1))))
    return compose([bricks])


def fig6_matched_pairs(s):
    data = load("fig6_tableS5_pair_differences")
    sets = {"All matched pairs": "All pairs", "Resolution-matched": "Resolution-matched",
            "Resolution- and era-matched": "Resolution and era"}
    data["y"] = data["Pair set"].map(dict(zip(sets, [3, 2, 1])))

    def forest(measures, x_scale, **facets):
        d = data[data["Measure"].isin(measures)]
        d = d.assign(facet=pd.Categorical(d["Measure"].map(measures), list(measures.values())))
        return pw.load_ggplot(
            ggplot(d, aes("mean", "y"))
            + vline(0)
            + geom_segment(aes(x="lo", xend="hi", yend="y"), size=0.7, color="black")
            + geom_point(size=2.4, color="black", fill="black", shape="D")
            + facet_wrap("~facet", nrow=1, **facets)
            + x_scale + scale_y_continuous(breaks=[3, 2, 1], labels=list(sets.values()), limits=(0.6, 3.4))
            + labs(x="Mean difference, cryo-EM − X-ray", y="")
            + paper_theme(panel_spacing_x=0.12), figsize=(4.9 * s, 1.15))

    def inner_breaks(limits):
        """No break at the left edge, where its label would meet the last one of the previous panel."""
        return [b for b in extended_breaks()(limits) if b >= limits[0] + 0.04 * (limits[1] - limits[0])]

    scores = {"PQ1": SCORE_LABELS["PQ1"], "PQ1joint": SCORE_LABELS["PQ1joint"],
              "Geometry contribution": r"Geometry, $\Delta\mathit{g}$/2",
              "Fit contribution": r"Fit, $\Delta\mathit{r}_\mathrm{fit}$/2"}
    return compose([
        [forest(scores, scale_x_continuous(limits=(-0.02, 0.36), breaks=[0, 0.1, 0.2, 0.3]))],
        [forest(METRIC_LABELS, scale_x_continuous(breaks=inner_breaks, labels=minus_fmt), scales="free_x")],
    ])


def figS1_rerefinement_by_decile(s):
    data = load("figS1_rerefinement_by_decile")
    data["x"] = (data["decile"] + 0.5) / 10
    bricks = []
    for key, outcome, score in [
        ("a", r"R$_\mathrm{free}$ improvement (pp)", r"PQ1$_\mathrm{X}$"),
        ("b", "RSCC improvement", r"PQ1$_\mathrm{X}$"),
        ("c", r"CC$_\mathrm{mask}$ improvement", r"PQ1$_\mathrm{EM}$"),
        ("d", "Clashscore change", r"PQ1$_\mathrm{joint}$"),
    ]:
        panel = (ggplot(data[data["panel"] == key], aes("x", "q50", color="Method", fill="Method"))
                 + hline(0)
                 + geom_ribbon(aes(ymin="q25", ymax="q75"), alpha=0.2, color="none")
                 + geom_line(size=0.8) + geom_point(aes(shape="Method"), size=1.6)
                 + color_scale + fill_scale + shape_scale
                 + scale_x_continuous(**UNIT_AXIS) + scale_y_continuous(labels=minus_fmt)
                 + labs(x=f"{score} (decile)", y=outcome)
                 + paper_theme(legend="right" if key == "d" else "none"))
        bricks.append(prepare(pw.load_ggplot(panel, figsize=(2.6 * s, 1.5)),
                              ("lower right", 0.98, 0.03) if key == "d" else None))
    return compose([bricks[:2], bricks[2:]])


def figS2_rscc_vs_rfree(s):
    data = load("figS2_rscc_vs_rfree")
    x, y = "Fit improvement", "RSCC improvement"
    panel = (ggplot(data, aes(x, y))
             + hline(0) + vline(0)
             + geom_point(size=1.0, alpha=0.45, color=COLORS["X-ray"], fill=COLORS["X-ray"], shape="s", stroke=0)
             + coord_cartesian(xlim=tuple(data[x].quantile([0.005, 0.995])), ylim=tuple(data[y].quantile([0.005, 0.995])))
             + scale_x_continuous(labels=minus_fmt) + scale_y_continuous(labels=minus_fmt)
             + labs(x=r"R$_\mathrm{free}$ improvement (pp)", y=y)
             + paper_theme())
    return compose([[prepare(pw.load_ggplot(panel, figsize=(2.6 * s, 2.1)))]], tags=False)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    FIGURES.mkdir(exist_ok=True)
    for figure in [fig1_geometry_by_resolution, fig2_geometry_pca, fig3_score_distributions, fig4_scores_by_year,
                   fig5_geometry_before_after, fig6_matched_pairs, figS1_rerefinement_by_decile, figS2_rscc_vs_rfree]:
        width = HALF_WIDTH if figure is figS2_rscc_vs_rfree else FULL_WIDTH
        save_at_width(figure, FIGURES / f"{figure.__name__}.png", width)
        print(figure.__name__)
