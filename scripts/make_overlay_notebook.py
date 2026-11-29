"""Build the overlay figure on Kaggle, where the numbers were computed.

Regenerating it locally gave maps that contradict the paper: for the frame the
table scores at IoU 0.686, a local run scored 0.000 and claimed a fifth of the
area. The weights are right - the Kaggle re-run reproduced every published
localization figure to four decimals - so the difference is the environment.
Locally: grad-cam 1.5.0 with torch 2.5.1. On Kaggle: a freshly built grad-cam
with torch 2.11. A figure drawn under one and a table computed under the other
are two experiments again, which is the fault this figure was being redrawn to
remove.

So the figure is drawn where the table was. This transforms the Kaggle
cross-validation notebook rather than rewriting it: every helper that touches
a CAM - preprocess, target_layers, vit_reshape, capture_attention, rollout,
load_mask - stays byte-identical, and only the run loop is replaced.

No GPU: inference on three frames is seconds on a CPU, and a CPU kernel does
not compete for the GPU quota.

Usage (from the repo root):
    python scripts/make_overlay_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "notebooks" / "CrossValidation_5fold_kaggle.ipynb"
TARGET = REPO / "notebooks" / "OverlayFigure_kaggle.ipynb"

FIGURE_CELL = '''# Draw the qualitative figure from the fold models, in the environment that
# produced the paper's localization numbers.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pytorch_grad_cam.utils.image import show_cam_on_image

LESION = "#ffd400"
INK, INK_SOFT = "#0b0b0b", "#52514e"

# Found rather than written down, as the dataset is: an attached kernel output
# lands wherever Kaggle decides to mount it.
weights = sorted(Path("/kaggle/input").rglob("ResNet50_fold0.pt"))
if not weights:
    tree = sorted(str(p.relative_to("/kaggle/input"))
                  for p in Path("/kaggle/input").rglob("*") if p.is_dir())
    raise SystemExit("no fold weights under /kaggle/input. Directories: "
                     + ", ".join(tree[:25]))
WEIGHTS = weights[0].parent
print("weights:", WEIGHTS)

# Best, median and worst frame by EfficientNet-B0's fold-model IoU, read from
# the released per-frame scores so the figure and the table agree on which
# frames those are.
loc = pd.read_csv(next(Path("/kaggle/input").rglob("cv_localization_v3.csv")))
cam_rows = loc[(loc.model == "EfficientNet-B0") & (loc.method == "grad-cam")]
cam_rows = cam_rows.sort_values("IoU").reset_index(drop=True)
picks = [cam_rows.iloc[-1], cam_rows.iloc[len(cam_rows) // 2], cam_rows.iloc[0]]
examples = [(r.filename, int(r.fold), float(r.IoU)) for r in picks]
for f, k, v in examples:
    print(f"  fold {k}  IoU {v:.3f}  {f[:50]}")

by_name = {n: p for n, p in zip(manifest["filename"], manifest["path"])}


def fold_model(name, fold):
    builder = MODELS[name][0]
    model = builder()
    state = torch.load(WEIGHTS / f"{name.replace('/', '-')}_fold{fold}.pt",
                       map_location=device)
    model.load_state_dict(state)
    return model.to(device).eval()


columns = ["Frame + expert mask", "ResNet50", "EfficientNet-B0",
           "ViT-B/16\\nGrad-CAM", "ViT-B/16\\nattention rollout"]
fig, axes = plt.subplots(len(examples), len(columns),
                         figsize=(9.2, 2.0 * len(examples)))

for row, (fname, fold, iou_value) in enumerate(examples):
    x, rgb = preprocess(by_name[fname])
    x = x.to(device)
    mask = load_mask(mask_path(fname))

    ax = axes[row, 0]
    ax.imshow(rgb)
    ax.contour(mask, levels=[0.5], colors=LESION, linewidths=1.6)
    ax.imshow(np.ma.masked_where(mask == 0, mask), alpha=0.22, cmap="autumn")

    for col, name in enumerate(("ResNet50", "EfficientNet-B0", "ViT-B/16"), 1):
        model = fold_model(name, fold)
        layers, reshape = target_layers(name, model)
        engine = GradCAM(model=model, target_layers=layers,
                         reshape_transform=reshape)
        heat = engine(input_tensor=x, targets=[ClassifierOutputTarget(POS)])[0]
        axes[row, col].imshow(show_cam_on_image(rgb, heat, use_rgb=True))
        axes[row, col].contour(mask, levels=[0.5], colors="white", linewidths=1.2)
        if name == "EfficientNet-B0":
            print(f"    row {row} {name}: IoU {iou(heat, mask):.3f} "
                  f"(table says {iou_value:.3f})")
        del model, engine

    vit = fold_model("ViT-B/16", fold)
    with capture_attention(vit) as store:
        store.clear()
        with torch.no_grad():
            vit(x)
        heat_r = rollout(store)
    axes[row, 4].imshow(show_cam_on_image(rgb, heat_r, use_rgb=True))
    axes[row, 4].contour(mask, levels=[0.5], colors="white", linewidths=1.2)
    del vit

    label = ("best case", "median case", "worst case")[row]
    axes[row, 0].set_ylabel(f"{label}\\nEfficientNet IoU {iou_value:.2f}",
                            fontsize=7, color=INK_SOFT)

for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
for col, title in enumerate(columns):
    axes[0, col].set_title(title, fontsize=8, color=INK)

fig.text(0.5, 0.012, "Lesion outlined in yellow on the frame, white on the "
                     "maps. Every map comes from the fold model that never saw "
                     "the frame's surgery.",
         ha="center", fontsize=7, color=INK_SOFT)
fig.tight_layout(rect=(0, 0.03, 1, 1))
out = OUT_DIR / "fig_overlays.png"
fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")

from PIL import Image as PILImage
jpeg = OUT_DIR / "fig_overlays.jpg"
PILImage.open(out).convert("RGB").save(jpeg, quality=92, subsampling=0,
                                       dpi=(300, 300))
print(f"wrote {jpeg} ({jpeg.stat().st_size // 1024} KB)")
'''


def main() -> None:
    notebook = json.loads(SOURCE.read_text(encoding="utf-8"))
    cells = notebook["cells"]

    replaced = 0
    kept = []
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and "for name, (builder, lr) in MODELS" in source:
            cell["source"] = FIGURE_CELL.splitlines(keepends=True)
            replaced += 1
        elif cell["cell_type"] == "code" and (
                "summary.to_csv" in source or "rglob" in source
                and "MB  " in source):
            continue        # the aggregate and the output listing
        cell["outputs"] = []
        cell["execution_count"] = None
        kept.append(cell)

    if replaced != 1:
        raise SystemExit(f"the run loop was replaced {replaced} times, expected 1")
    notebook["cells"] = kept
    TARGET.write_text(json.dumps(notebook, indent=1, ensure_ascii=False),
                      encoding="utf-8")
    print(f"wrote {TARGET.relative_to(REPO)}  ({len(kept)} cells)")


if __name__ == "__main__":
    main()
