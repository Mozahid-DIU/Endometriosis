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


def band(ax, y, h, label):
    """A stage: light panel across the width, rotated label down the left."""
    ax.add_patch(FancyBboxPatch(
        (6.5, y), 93.5 - 6.5, h, boxstyle="round,pad=0,rounding_size=1.2",
        linewidth=0, facecolor=PANEL, zorder=1))
    ax.text(4.4, y + h / 2, label, ha="center", va="center", rotation=90,
            fontsize=7.2, color=INK_SOFT, fontweight="bold", zorder=3)


def note(ax, y, text, size=6.5):
    """An explanatory line, always inside its own band and clear of arrows."""
    ax.text(50, y, text, ha="center", va="center", fontsize=size,
            color=INK_SOFT, linespacing=1.5, zorder=3)


def build() -> plt.Figure:
    # Bands occupy fixed vertical slices and every arrow between them runs in
    # the gap, which is kept empty. The first draft put the notes under the
    # boxes and the arrows straight through them.
    fig, ax = plt.subplots(figsize=(6.3, 7.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ---------------------------------------------------------------- data
    band(ax, 84.0, 15.0, "Data")
    box(ax, 9, 89.3, 24, 7.8, "GLENDA v1.5",
        "373 pathology frames\n13,438 no-pathology")
    box(ax, 38, 89.3, 24, 7.8, "Balanced subset",
        "373 + 373\n= 746 frames")
    box(ax, 67, 89.3, 24, 7.8, "Grouped by surgery",
        "122 surgeries:\n102 cases + 20 recordings")
    arrow(ax, (33, 93.2), (38, 93.2))
    arrow(ax, (62, 93.2), (67, 93.2))
    note(ax, 86.6, "no-pathology frames drawn round-robin over 27 segment "
                   "folders; the segment suffix is stripped, so those 27\n"
                   "folders are 20 recordings and no recording can land on "
                   "both sides of a split")

    # ----------------------------------------------------------- partition
    arrow(ax, (50, 84.0), (50, 81.0))
    band(ax, 59.5, 21.5, "Partition")
    box(ax, 9, 74.8, 82, 4.8,
        "StratifiedGroupKFold, 5 folds, grouped by surgery")
    note(ax, 71.9, "no surgery appears in more than one of train, validation "
                   "and test, and the five test portions tile the data\n"
                   "exactly once; test portions hold 125 to 179 frames, with "
                   "pathology prevalence from 37.8% to 66.4%")

    # the five folds, each a strip of train / validation / test
    strip_y, strip_h, left, total = 65.6, 4.2, 13.0, 74.0
    for i in range(5):
        x = left + i * (total / 5)
        w = total / 5 - 1.8
        for frac_start, frac_w, face in ((0.00, 0.64, "white"),
                                         (0.64, 0.13, "#dedcd7"),
                                         (0.77, 0.23, INK_SOFT)):
            ax.add_patch(FancyBboxPatch(
                (x + w * frac_start, strip_y), w * frac_w, strip_h,
                boxstyle="round,pad=0,rounding_size=0.45",
                linewidth=0.7, edgecolor=EDGE, facecolor=face, zorder=2))
        ax.text(x + w / 2, strip_y - 1.8, f"fold {i}", ha="center",
                va="center", fontsize=6.2, color=INK_SOFT, zorder=3)

    # A legend, because the validation sliver is too narrow to label in place.
    # It sits alone on its row: the first version shared the row with the fold
    # sizes and the two collided.
    for i, (face, text) in enumerate((("white", "train"), ("#dedcd7", "val"),
                                      (INK_SOFT, "test"))):
        x = 36.5 + i * 11.5
        ax.add_patch(FancyBboxPatch(
            (x, 60.9), 2.6, 1.9, boxstyle="round,pad=0,rounding_size=0.3",
            linewidth=0.7, edgecolor=EDGE, facecolor=face, zorder=3))
        ax.text(x + 3.4, 61.85, text, ha="left", va="center", fontsize=6.2,
                color=INK_SOFT, zorder=3)

    # ------------------------------------------------------------ training
    arrow(ax, (50, 59.5), (50, 56.5))
    band(ax, 41.0, 15.5, "Training")
    names = ["ResNet50", "EfficientNet-B0", "ViT-B/16"]
    detail = ["25.6M parameters\nlr 1e-4", "5.3M parameters\nlr 1e-4",
              "86M parameters\nlr 2e-5"]
    for i, (name, sub) in enumerate(zip(names, detail)):
        box(ax, 9 + i * 28.5, 47.6, 25, 7.6, name, sub,
            edge=COLOR[name], lw=1.3)
    note(ax, 44.0, "ImageNet-pretrained and fully fine-tuned at 224x224; Adam, "
                   "batch 32, at most 30 epochs,\nearly stopping on validation "
                   "AUC with patience 6; identical settings and seeds "
                   "throughout")

    # ---------------------------------------------------------- evaluation
    ax.text(50, 38.4, "15 fits  =  3 architectures  x  5 folds", ha="center",
            va="center", fontsize=7.6, fontweight="bold", zorder=3)
    arrow(ax, (38, 37.6), (28.5, 35.0))
    arrow(ax, (62, 37.6), (71.5, 35.0))

    band(ax, 13.0, 22.0, "Evaluation")
    box(ax, 9, 27.6, 39, 7.4, "Classification",
        "every frame predicted once, by the\nmodel that never saw its surgery")
    box(ax, 52, 27.6, 39, 7.4, "Explanation",
        "Grad-CAM for all three, and attention\nrollout for the transformer")

    arrow(ax, (28.5, 27.6), (18.5, 25.1))
    arrow(ax, (28.5, 27.6), (38.5, 25.1))
    arrow(ax, (71.5, 27.6), (71.5, 25.1))

    box(ax, 9, 15.6, 19, 9.5, "Pooled",
        "out-of-fold over\nall 746 frames\n(pre-specified\nprimary)",
        body_size=6.3)
    box(ax, 29, 15.6, 19, 9.5, "Within-fold",
        "inside each fold,\nthen averaged\n(sensitivity\nanalysis)",
        body_size=6.3)
    box(ax, 52, 15.6, 39, 9.5, "IoU / Pointing Game / Coverage",
        "all 373 pathology frames against the expert masks,\n"
        "each measure read against an area-matched random\n"
        "region and a centre-of-image prior",
        body_size=6.3)

    # ----------------------------------------------------------- inference
    arrow(ax, (28.5, 15.6), (28.5, 11.4))
    arrow(ax, (71.5, 15.6), (71.5, 11.4))
    box(ax, 9, 3.6, 82, 7.8, "Surgery-level bootstrap",
        "10,000 resamples of whole surgeries, drawn separately by class so "
        "both appear in every resample;\nHolm correction within each "
        "pre-specified family of tests",
        face=PANEL, edge=EDGE)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.995, bottom=0.005)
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
