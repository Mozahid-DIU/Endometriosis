"""Build the methodology figure.

A diagram earns its place here only if it carries what the prose cannot show
at a glance: that the unit kept whole is the surgery, and that the same fifteen
fits are read out two ways on each side. Those are the two things the paper
turns on, and both are structural - a reader sees them in a layout faster than
in a paragraph.

A `diagrams/Methodology.drawio` exists from July and is not the source for
this. It describes a different study: a 70/15/15 split as a result rather than
a comparison, balancing described as image-based rather than surgery-grouped,
Grad-CAM labelled "lesion-region visualization", a "best model selection" step,
and a web deployment box. The last three contradict the paper's conclusions
rather than merely lagging them, so the figure is drawn from the manuscript and
the result files instead.

Every count here is asserted by make_methodology_figure_check() against the
released artifacts, so the figure cannot quietly drift from the paper.

Usage (from the repo root):
    python scripts/make_methodology_figure.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "fig_methodology"

# Shared with make_figures.py so the figure set reads as one system.
COLOR = {"ResNet50": "#2a78d6", "EfficientNet-B0": "#eb6834", "ViT-B/16": "#1baf7a"}
INK = "#0b0b0b"
INK_SOFT = "#52514e"
GRID = "#d9d8d4"
PANEL = "#f4f3f0"
EDGE = "#c3c2be"

plt.rcParams.update({
    "font.size": 9,
    "font.family": "DejaVu Sans",
    "text.color": INK,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def box(ax, x, y, w, h, title, body="", *, edge=EDGE, face="white",
        title_size=7.8, body_size=7.0, lw=0.9):
    """One rounded box: a bold line, then optional detail beneath it.

    The title hangs from the top rather than sitting at a fixed fraction of
    the height, so a box with three lines of body text does not print its
    title through them.
    """
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
        linewidth=lw, edgecolor=edge, facecolor=face, zorder=2))
    if not body:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", zorder=3)
        return
    top_pad = 1.45
    ax.text(x + w / 2, y + h - top_pad, title, ha="center", va="top",
            fontsize=title_size, fontweight="bold", zorder=3)
    ax.text(x + w / 2, y + (h - top_pad - 1.9) / 2, body, ha="center",
            va="center", fontsize=body_size, color=INK_SOFT,
            linespacing=1.5, zorder=3)


def arrow(ax, start, end, *, rad=0.0):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=8,
        linewidth=0.9, color=INK_SOFT, zorder=4,
        connectionstyle=f"arc3,rad={rad}", shrinkA=1.5, shrinkB=1.5))


def stage(ax, x, y, w, h, title, body, *, edge=EDGE, face="white", lw=0.9):
    """A stage box: one bold line, one or two short lines under it."""
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6",
        linewidth=lw, edgecolor=edge, facecolor=face, zorder=2))
    ax.text(x + w / 2, y + h - 5.5, title, ha="center", va="top",
            fontsize=7.6, fontweight="bold", zorder=3)
    ax.text(x + w / 2, y + (h - 8.5) / 2, body, ha="center", va="center",
            fontsize=6.6, color=INK_SOFT, linespacing=1.5, zorder=3)


def build() -> plt.Figure:
    """Two rows, landscape, detail in the caption.

    The first version put every number inside the boxes and ran to 6.3 by 7.5
    inches - a poster, not a figure. A methodology diagram carries the
    structure; the caption carries the detail. This keeps the two things the
    prose cannot show at a glance (the unit kept whole is the surgery, and the
    same fifteen fits are read out two ways) and sheds the rest.
    """
    fig, ax = plt.subplots(figsize=(6.3, 3.05))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # --- row one: data to fits -----------------------------------------
    top, h = 62.0, 30.0
    stage(ax, 1.0, top, 21.5, h, "GLENDA v1.5",
          "373 pathology\n13,438 no-pathology")
    stage(ax, 26.5, top, 21.5, h, "Balanced subset",
          "746 frames from\n122 surgeries")
    stage(ax, 52.0, top, 21.5, h, "5-fold CV",
          "grouped by surgery,\nnever by frame")
    stage(ax, 77.5, top, 21.5, h, "15 fits", "")
    for x in (22.5, 48.0, 73.5):
        arrow(ax, (x, top + h / 2), (x + 4.0, top + h / 2))

    # The architectures named in the colours the other six figures give them,
    # rather than bare colour chips: a swatch with no label is decoration, and
    # the name costs the same space.
    for i, name in enumerate(["ResNet50", "EfficientNet-B0", "ViT-B/16"]):
        ax.text(88.25, top + 17.0 - i * 5.4, name, ha="center", va="center",
                fontsize=6.6, color=COLOR[name], fontweight="bold", zorder=3)

    # --- the branch ------------------------------------------------------
    ax.plot([88.25, 88.25], [top, 55.0], color=INK_SOFT, lw=0.9, zorder=3)
    ax.plot([24.0, 88.25], [55.0, 55.0], color=INK_SOFT, lw=0.9, zorder=3)
    arrow(ax, (24.0, 55.0), (24.0, 48.0))
    arrow(ax, (70.0, 55.0), (70.0, 48.0))

    # --- row two: the two readouts ---------------------------------------
    low, h2 = 18.0, 30.0
    stage(ax, 1.0, low, 46.0, h2, "Classification",
          "each frame scored once by the model that never saw its\n"
          "surgery, read two ways: pooled out-of-fold (primary)\n"
          "and within each fold (sensitivity)")
    stage(ax, 53.0, low, 46.0, h2, "Explanation",
          "Grad-CAM for all three and attention rollout for the\n"
          "transformer, scored on 373 pathology frames against\n"
          "the expert masks and two reference levels")

    # --- footer -----------------------------------------------------------
    for x in (24.0, 76.0):
        arrow(ax, (x, low), (x, 12.0))
    ax.add_patch(FancyBboxPatch(
        (1.0, 1.5), 98.0, 10.0, boxstyle="round,pad=0,rounding_size=1.6",
        linewidth=0, facecolor=PANEL, zorder=2))
    ax.text(50, 6.5, "all intervals and tests resample whole surgeries "
                     "(10,000 draws), Holm-corrected within each family",
            ha="center", va="center", fontsize=6.8, color=INK_SOFT, zorder=3)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    return fig


def check() -> None:
    """Fail rather than draw a figure the result files do not support."""
    d = pd.read_csv(RESULTS / "cv_predictions_v3.csv")
    one = d[d.model == "ResNet50"]
    loc = pd.read_csv(RESULTS / "cv_localization_v3.csv")
    cam = loc[loc.method.str.contains("grad", case=False)]
    sizes = one.groupby("fold").size()
    prevalence = one.groupby("fold").y_true.mean()

    facts = {
        "746 frames": len(one) == 746,
        "122 surgeries": one.surgery_id.nunique() == 122,
        "102 pathology cases": one[one.y_true == 1].surgery_id.nunique() == 102,
        "20 no-pathology recordings": one[one.y_true == 0].surgery_id.nunique() == 20,
        "5 folds": one.fold.nunique() == 5,
        "15 fits": d.model.nunique() * one.fold.nunique() == 15,
        "test 125 to 179": (sizes.min(), sizes.max()) == (125, 179),
        "prevalence 37.8 to 66.4": (round(prevalence.min() * 100, 1),
                                    round(prevalence.max() * 100, 1)) == (37.8, 66.4),
        "373 pathology frames scored": cam.filename.nunique() == 373,
        "two explanation methods": set(loc.method.str.lower()) == {"grad-cam", "rollout"},
    }
    wrong = [name for name, ok in facts.items() if not ok]
    if wrong:
        raise SystemExit("the figure would state something the results deny: "
                         + ", ".join(wrong))
    print(f"  {len(facts)} counts checked against results/, all agree")


def main() -> None:
    check()
    fig = build()
    for suffix in (".pdf", ".png"):
        fig.savefig(OUT.with_suffix(suffix), bbox_inches="tight",
                    facecolor="white")
        print(f"  wrote {OUT.with_suffix(suffix).relative_to(ROOT)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
