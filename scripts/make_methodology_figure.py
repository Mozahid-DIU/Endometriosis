"""Build the methodology figure: real frames, then the protocol.

Three bands, after the convention this literature already uses (Leibetseder
et al., our ref_a3, lay their overview out the same way): what the data look
like, what training does to them, and how the protocol runs. Showing the
frames is the point - a reader who has never opened GLENDA learns more from
six thumbnails than from the sentence that describes them, and the lesion
outlines show at a glance how small the target is, which is the fact the
whole chance-baseline argument rests on.

Everything shown is what the pipeline actually does. The outlines are the
masks binarised exactly as load_mask() does it in the notebook, and the
augmentation panel applies the notebook's own transforms, so the figure
cannot show one thing while the code does another.

A diagrams/Methodology.drawio exists from July and is not the source: it
describes a 70/15/15 split as the result, image-based balancing, Grad-CAM as
"lesion-region visualization", a "best model selection" step and a web
deployment box - the last three contradict the paper's conclusions.

Every count is asserted against results/ before anything is drawn.

Usage (from the repo root):
    python scripts/make_methodology_figure.py
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from skimage import measure
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
OUT = RESULTS / "fig_methodology"

COLOR = {"ResNet50": "#2a78d6", "EfficientNet-B0": "#eb6834", "ViT-B/16": "#1baf7a"}
INK = "#0b0b0b"
INK_SOFT = "#52514e"
EDGE = "#c3c2be"
PANEL = "#f4f3f0"
LESION = "#ffd400"          # the lesion's own colour: not a model colour,
                            # and the same in every figure that outlines one
SEED = 42
THUMB = 300                 # thumbnails are placed small; this caps the file

plt.rcParams.update({
    "font.size": 9,
    "font.family": "DejaVu Sans",
    "text.color": INK,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ----------------------------------------------------------------- helpers
def manifest() -> pd.DataFrame:
    frame = pd.read_csv(DATA / "manifest.csv")
    frame["path"] = [DATA / s / c / f for s, c, f in
                     zip(frame["split"], frame["class"], frame["filename"])]
    frame["mask"] = [DATA / "masks" / s / c / (Path(f).stem + ".png")
                     for s, c, f in zip(frame["split"], frame["class"],
                                        frame["filename"])]
    return frame


def load_mask(path: Path) -> np.ndarray:
    """Exactly as the notebook does it, so figure and analysis agree."""
    return (np.array(Image.open(path).convert("L").resize((224, 224))) > 0)


def thumb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize((THUMB, THUMB)))


def pick_pathology(frame: pd.DataFrame, n: int) -> list[pd.Series]:
    """Frames whose lesion is near the median size, each from a different case.

    The largest masks make localization look easy and the smallest are
    invisible at thumbnail size; neither is representative of a median IoU of
    0.156.
    """
    rows = frame[(frame.label == 1) & frame.has_mask].copy()
    rows["area"] = [load_mask(m).mean() for m in rows["mask"]]
    rows = rows[(rows.area > 0.04) & (rows.area < 0.18)]
    rows = rows.sort_values("area").drop_duplicates("group_id")
    middle = len(rows) // 2
    return [rows.iloc[middle - 1 + i] for i in range(n)]


def pick_normal(frame: pd.DataFrame, n: int) -> list[pd.Series]:
    """One frame each from n different no-pathology recordings."""
    rows = frame[frame.label == 0].copy()
    rows["recording"] = rows.group_id.str.replace(r"_s_[-\d]+$", "", regex=True)
    rows = rows.sort_values("filename").drop_duplicates("recording")
    step = max(1, len(rows) // n)
    return [rows.iloc[i * step] for i in range(n)]


def place(fig, image, x, y, w, h, *, outline=None, label=None):
    """Drop a thumbnail at figure coordinates, optionally outlined."""
    sub = fig.add_axes([x, y, w, h])
    sub.imshow(image, interpolation="none")
    sub.set_xticks([]); sub.set_yticks([])
    for side in sub.spines.values():
        side.set_edgecolor(EDGE)
        side.set_linewidth(0.6)
    if outline is not None:
        scale_y = image.shape[0] / outline.shape[0]
        scale_x = image.shape[1] / outline.shape[1]
        for contour in measure.find_contours(outline.astype(float), 0.5):
            sub.plot(contour[:, 1] * scale_x, contour[:, 0] * scale_y,
                     color=LESION, linewidth=1.0)
    if label:
        sub.set_title(label, fontsize=6.8, color=INK_SOFT, pad=2.2)
    return sub


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=7, linewidth=0.85,
        color=INK_SOFT, zorder=4, shrinkA=1.5, shrinkB=1.5))


def stage(ax, x, y, w, h, title, body):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4",
        linewidth=0.9, edgecolor=EDGE, facecolor="white", zorder=2))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top",
            fontsize=7.2, fontweight="bold", zorder=3)
    ax.text(x + w / 2, y + (h - 4.4) / 2, body, ha="center", va="center",
            fontsize=6.8, color=INK_SOFT, linespacing=1.45, zorder=3)


def section(fig, y, h, title):
    """A titled band, drawn in figure coordinates behind the thumbnails."""
    ax = fig.add_axes([0.004, y, 0.992, h], zorder=0)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor(PANEL)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.text(0.008, 0.955, title, transform=ax.transAxes, ha="left", va="top",
            fontsize=6.6, fontweight="bold", color=INK_SOFT)
    return ax


# -------------------------------------------------------------------- build
def build() -> plt.Figure:
    frame = manifest()
    pathology = pick_pathology(frame, 3)
    normal = pick_normal(frame, 3)

    fig = plt.figure(figsize=(5.5, 4.4))

    # ------------------------------------------------- band 1: the dataset
    section(fig, 0.615, 0.375, "Dataset")
    width, height, top = 0.137, 0.185, 0.655
    for i, row in enumerate(pathology):
        place(fig, thumb(row["path"]), 0.045 + i * 0.148, top, width, height,
              outline=load_mask(row["mask"]))
    for i, row in enumerate(normal):
        place(fig, thumb(row["path"]), 0.555 + i * 0.148, top, width, height)
    fig.text(0.183, 0.875, "Endometriosis", ha="center", fontsize=7.2,
             fontweight="bold")
    fig.text(0.183, 0.852, "373 frames, 102 cases, expert mask outlined",
             ha="center", fontsize=6.9, color=INK_SOFT)
    fig.text(0.693, 0.875, "No pathology", ha="center", fontsize=7.2,
             fontweight="bold")
    fig.text(0.693, 0.852, "373 of 13,438, over 20 recordings",
             ha="center", fontsize=6.9, color=INK_SOFT)
    fig.text(0.5, 0.633, "balanced 1:1 from a source distribution of roughly "
                         "1:36; the unit kept whole is the surgery, not the frame",
             ha="center", fontsize=6.9, color=INK_SOFT)

    # -------------------------------------------- band 2: the augmentation
    section(fig, 0.375, 0.225, "Training augmentation")
    torch.manual_seed(SEED)
    source = Image.open(pathology[0]["path"]).convert("RGB").resize((THUMB, THUMB))
    steps = [
        ("original", lambda im: im),
        ("horizontal flip", transforms.RandomHorizontalFlip(p=1.0)),
        ("rotation 15 deg", transforms.RandomRotation((15, 15))),
        ("brightness 0.2", transforms.ColorJitter(brightness=(1.2, 1.2))),
        ("contrast 0.2", transforms.ColorJitter(contrast=(0.8, 0.8))),
    ]
    for i, (name, op) in enumerate(steps):
        place(fig, np.asarray(op(source)), 0.075 + i * 0.172, 0.405,
              0.125, 0.145, label=name)
    fig.text(0.5, 0.388, "applied to training frames only; validation and test "
                         "frames are resized and normalised, nothing more",
             ha="center", fontsize=6.9, color=INK_SOFT)

    # ------------------------------------------------ band 3: the protocol
    ax = fig.add_axes([0.004, 0.012, 0.992, 0.35], zorder=1)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.add_patch(FancyBboxPatch(
        (0.4, 1.0), 99.2, 98.0, boxstyle="round,pad=0,rounding_size=1.4",
        linewidth=0, facecolor=PANEL, zorder=0))
    ax.text(1.2, 95.0, "Protocol", ha="left", va="top", fontsize=6.6,
            fontweight="bold", color=INK_SOFT)

    stage(ax, 2.0, 60.0, 28.0, 27.0, "5-fold cross-validation",
          "grouped by surgery;\n125-179 test frames per fold")
    stage(ax, 36.0, 60.0, 28.0, 27.0, "15 fits", "")
    for i, name in enumerate(["ResNet50", "EfficientNet-B0", "ViT-B/16"]):
        ax.text(50.0, 76.0 - i * 5.0, name, ha="center", va="center",
                fontsize=6.9, color=COLOR[name], fontweight="bold", zorder=3)
    stage(ax, 70.0, 60.0, 28.0, 27.0, "Out-of-fold scoring",
          "every frame predicted once\nby a model blind to its surgery")
    arrow(ax, (30.0, 73.5), (36.0, 73.5))
    arrow(ax, (64.0, 73.5), (70.0, 73.5))

    ax.plot([84.0, 84.0], [60.0, 52.0], color=INK_SOFT, lw=0.85, zorder=3)
    ax.plot([25.0, 84.0], [52.0, 52.0], color=INK_SOFT, lw=0.85, zorder=3)
    arrow(ax, (25.0, 52.0), (25.0, 44.0))
    arrow(ax, (75.0, 52.0), (75.0, 44.0))

    stage(ax, 2.0, 17.0, 46.0, 27.0, "Classification",
          "pooled out-of-fold (pre-specified primary)\n"
          "and within each fold (sensitivity analysis)")
    stage(ax, 52.0, 17.0, 46.0, 27.0, "Explanation",
          "Grad-CAM for all three, rollout for the transformer,\n"
          "against the masks and two reference levels")
    arrow(ax, (25.0, 17.0), (25.0, 11.5))
    arrow(ax, (75.0, 17.0), (75.0, 11.5))
    ax.text(50.0, 6.5, "all intervals and tests resample whole surgeries "
                       "(10,000 draws), Holm-corrected within each family",
            ha="center", va="center", fontsize=6.9, color=INK_SOFT, zorder=3)
    return fig


def check() -> None:
    """Fail rather than draw a figure the result files do not support."""
    d = pd.read_csv(RESULTS / "cv_predictions_v3.csv")
    one = d[d.model == "ResNet50"]
    loc = pd.read_csv(RESULTS / "cv_localization_v3.csv")
    cam = loc[loc.method.str.contains("grad", case=False)]
    sizes = one.groupby("fold").size()

    facts = {
        "746 frames": len(one) == 746,
        "122 surgeries": one.surgery_id.nunique() == 122,
        "102 pathology cases": one[one.y_true == 1].surgery_id.nunique() == 102,
        "20 no-pathology recordings": one[one.y_true == 0].surgery_id.nunique() == 20,
        "373 of each class": (one.y_true == 1).sum() == (one.y_true == 0).sum() == 373,
        "5 folds": one.fold.nunique() == 5,
        "15 fits": d.model.nunique() * one.fold.nunique() == 15,
        "test 125 to 179": (sizes.min(), sizes.max()) == (125, 179),
        "373 pathology frames scored": cam.filename.nunique() == 373,
        "two explanation methods": set(loc.method.str.lower()) == {"grad-cam", "rollout"},
    }
    wrong = [name for name, ok in facts.items() if not ok]
    if wrong:
        raise SystemExit("the figure would state something the results deny: "
                         + ", ".join(wrong))
    print(f"  {len(facts)} counts checked against results/, all agree")


def recompress(pdf: Path) -> None:
    """Re-encode the embedded photographs as JPEG, keeping the text vector.

    Matplotlib writes raster content into a PDF as PNG. For line art that is
    right; for eleven laparoscopy frames it is the wrong codec, and the file
    came to 1.6 MB - twice the whole LaTeX project, on a free Overleaf plan
    that has already timed out once on figure weight. Ghostscript re-encodes
    the images as JPEG at 300 dpi, which the journal requires as a minimum,
    and leaves the text as text: 1.6 MB becomes about 140 KB.

    Skipped with a warning where Ghostscript is absent, since the uncompressed
    figure is correct, only large.
    """
    candidates = [
        Path.home() / "AppData/Local/Programs/MiKTeX/miktex/bin/x64/mgs.exe",
        Path("/usr/bin/gs"), Path("/usr/local/bin/gs"),
    ]
    binary = next((str(c) for c in candidates if c.exists()), None)
    if binary is None:
        binary = shutil.which("gs") or shutil.which("mgs") or shutil.which("gswin64c")
    if binary is None:
        print("  WARNING: no Ghostscript found, leaving the photographs as PNG;"
              " the figure is correct but several times larger than it needs")
        return

    temporary = pdf.with_suffix(".gs.pdf")
    result = subprocess.run(
        [binary, "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pdfwrite",
         "-dCompatibilityLevel=1.5", "-dAutoFilterColorImages=false",
         "-sColorImageFilter=DCTEncode", "-dDownsampleColorImages=true",
         "-dColorImageResolution=300", "-dJPEGQ=90",
         f"-sOutputFile={temporary}", str(pdf)],
        capture_output=True, text=True)
    if result.returncode != 0 or not temporary.exists():
        print(f"  WARNING: Ghostscript failed, keeping the PNG-coded figure"
              f"\n    {result.stderr.strip()[:200]}")
        temporary.unlink(missing_ok=True)
        return
    temporary.replace(pdf)


def main() -> None:
    check()
    fig = build()
    for suffix in (".pdf", ".png"):
        fig.savefig(OUT.with_suffix(suffix), facecolor="white")
    plt.close(fig)
    recompress(OUT.with_suffix(".pdf"))
    for suffix in (".pdf", ".png"):
        size = OUT.with_suffix(suffix).stat().st_size / 1e3
        print(f"  wrote {OUT.with_suffix(suffix).relative_to(ROOT)}  {size:.0f} KB")


if __name__ == "__main__":
    main()
