"""Qualitative figure: what each model actually looks at.

Five columns per example - the frame with the expert lesion mask, then
Grad-CAM for the two CNNs, then ViT-B/16 under Grad-CAM and under attention
rollout. The numbers say ViT-B/16 does not localise; this figure lets a reader
see it, and shows that its native explanation method does not change the
picture.

Every map here comes from the fold model that never saw that frame's surgery -
the same fifteen models that produced every number in the paper. An earlier
version of this figure used the preliminary single-split models, because the
fold weights had not been kept, and its caption had to say so: the figure
showed one experiment while the tables reported another. The weights exist
now, so the caveat does not.

Three examples are chosen by EfficientNet-B0's fold-model IoU - best, median
and worst - so the figure is not a cherry-picked success.

Requires the fold weights, which are too large for the repository:
    C:\\Project\\Andometriosis-weights\\{model}_fold{k}.pt
They are also kept as the output of the Kaggle kernel that trained them.

Usage (from the repo root):
    python scripts/make_overlay_figure.py
Output:
    results/fig_overlays.png and .jpg
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gradcam_per_image import load_mask, preprocess, target_layers
from predict_test_set import (POS, build_efficientnet_b0, build_resnet50,
                              build_vit_b16)
from vit_attention_rollout import capture_attention, rollout

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data"
WEIGHTS = Path(r"C:\Project\Andometriosis-weights")
OUT = RESULTS / "fig_overlays.png"
INK, INK_SOFT = "#0b0b0b", "#52514e"
LESION = "#ffd400"

BUILDERS = {"ResNet50": build_resnet50,
            "EfficientNet-B0": build_efficientnet_b0,
            "ViT-B/16": build_vit_b16}


def fold_model(name: str, fold: int) -> torch.nn.Module:
    """The model from one fold, as a file name with the slash flattened."""
    path = WEIGHTS / f"{name.replace('/', '-')}_fold{fold}.pt"
    if not path.exists():
        sys.exit(f"missing {path}\nThe fold weights are not in the repository; "
                 f"see this script's docstring.")
    model = BUILDERS[name]()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


def pick_examples() -> list[tuple[str, int, float]]:
    """Best, median and worst frame by EfficientNet-B0's fold-model IoU."""
    loc = pd.read_csv(RESULTS / "cv_localization_v3.csv")
    cam = loc[(loc.model == "EfficientNet-B0")
              & loc.method.str.contains("grad", case=False)]
    cam = cam.sort_values("IoU").reset_index(drop=True)
    picks = [cam.iloc[-1], cam.iloc[len(cam) // 2], cam.iloc[0]]
    return [(r.filename, int(r.fold), float(r.IoU)) for r in picks]


def frame_paths(filename: str) -> tuple[Path, Path]:
    """Resolve a frame and its mask through the manifest's split column."""
    manifest = pd.read_csv(DATA / "manifest.csv")
    row = manifest[manifest.filename == filename]
    if row.empty:
        sys.exit(f"{filename} is not in the manifest")
    split = row.iloc[0]["split"]
    return (DATA / split / "endometriosis" / filename,
            DATA / "masks" / split / "endometriosis" / f"{Path(filename).stem}.png")


def main() -> None:
    examples = pick_examples()
    print("examples, by EfficientNet-B0 fold-model IoU:")
    for filename, fold, iou in examples:
        print(f"   fold {fold}  IoU {iou:.3f}  {filename[:52]}")

    columns = ["Frame + expert mask", "ResNet50", "EfficientNet-B0",
               "ViT-B/16\nGrad-CAM", "ViT-B/16\nattention rollout"]
    fig, axes = plt.subplots(len(examples), len(columns),
                             figsize=(9.2, 2.0 * len(examples)))

    for row, (filename, fold, _) in enumerate(examples):
        image_path, mask_path = frame_paths(filename)
        x, rgb = preprocess(image_path)
        mask = load_mask(mask_path)

        ax = axes[row, 0]
        ax.imshow(rgb)
        ax.contour(mask, levels=[0.5], colors=LESION, linewidths=1.6)
        ax.imshow(np.ma.masked_where(mask == 0, mask), alpha=0.22, cmap="autumn")

        for col, name in enumerate(("ResNet50", "EfficientNet-B0", "ViT-B/16"),
                                   start=1):
            model = fold_model(name, fold)
            layers, reshape = target_layers(name, model)
            with GradCAM(model=model, target_layers=layers,
                         reshape_transform=reshape) as cam:
                grayscale = cam(input_tensor=x,
                                targets=[ClassifierOutputTarget(POS)])[0]
            axes[row, col].imshow(show_cam_on_image(rgb, grayscale,
                                                    use_rgb=True))
            axes[row, col].contour(mask, levels=[0.5], colors="white",
                                   linewidths=1.2)
            del model

        vit = fold_model("ViT-B/16", fold)
        with capture_attention(vit) as attentions:
            vit(x)
        heat = rollout(attentions)
        axes[row, 4].imshow(show_cam_on_image(rgb, heat, use_rgb=True))
        axes[row, 4].contour(mask, levels=[0.5], colors="white", linewidths=1.2)
        del vit

        label = ("best case", "median case", "worst case")[row]
        axes[row, 0].set_ylabel(f"{label}\nEfficientNet IoU {examples[row][2]:.2f}",
                                fontsize=7, color=INK_SOFT)

    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
    for col, title in enumerate(columns):
        axes[0, col].set_title(title, fontsize=8, color=INK)

    fig.text(0.5, 0.012, "Lesion outlined in yellow on the frame, white on the "
                         "maps. Every map is from the fold model that never saw "
                         "the frame's surgery.",
             ha="center", fontsize=7, color=INK_SOFT)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")

    jpeg = OUT.with_suffix(".jpg")
    Image.open(OUT).convert("RGB").save(jpeg, quality=92, subsampling=0, dpi=(300, 300))
    print(f"wrote {jpeg.relative_to(ROOT)} "
          f"({jpeg.stat().st_size // 1024} KB, from {OUT.stat().st_size // 1024} KB)")
    plt.close(fig)


if __name__ == "__main__":
    main()
