"""Turn the Colab cross-validation notebook into the Kaggle one.

The point of the Kaggle run is to keep the fold weights, which the Colab
notebook trains and then throws away: it holds best_state in memory and never
calls torch.save, so every later question about those models - a different
threshold, a different Grad-CAM target layer, an occlusion test - needs the
whole 15-fit run again.

This transforms rather than rewrites. Training behaviour has to stay identical
or the saved weights will not be the weights behind the published numbers, so
every edit here is an exact string replacement that raises if its anchor has
moved. Nothing touches the seeds, the splits, the model builders or the loop.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "notebooks" / "CrossValidation_5fold.ipynb"
TARGET = REPO / "notebooks" / "CrossValidation_5fold_kaggle.ipynb"

DATASET = "glenda-balanced-746"

# Cell 1 mounts Drive and copies a zip in; Kaggle has already mounted the
# dataset read-only and extracted it for us.
SETUP = '''# Kaggle replaces Colab's Drive mount: the dataset is attached read-only at
# /kaggle/input, and /kaggle/working is the only writable place that survives
# the session as the notebook's output.
from pathlib import Path

OUT_DIR = Path("/kaggle/working")
WEIGHTS_DIR = OUT_DIR / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

# Found rather than written down. /kaggle/input/{dataset} was the obvious guess
# and it was wrong - this environment nests attached datasets one level deeper -
# and a hardcoded path costs a push, a queue and a run to disprove. manifest.csv
# sits at the root of the one dataset we attach, so locating it locates the data
# whatever Kaggle does with the mount.
found = sorted(Path("/kaggle/input").rglob("manifest.csv"))
if not found:
    tree = sorted(str(p.relative_to("/kaggle/input"))
                  for p in Path("/kaggle/input").rglob("*") if p.is_dir())
    raise SystemExit(
        "No manifest.csv anywhere under /kaggle/input. Directories there: "
        + (", ".join(tree[:25]) or "(none)")
        + ". Either the dataset is not attached, or it had not finished "
        "processing when this notebook was pushed."
    )
if len(found) > 1:
    raise SystemExit(f"More than one manifest.csv under /kaggle/input: {{found}}")
DATA = found[0].parent

print("data:   ", DATA)
print("output: ", OUT_DIR)
'''.format(dataset=DATASET)

# Recorded because the paper claims reproducibility only within the tested
# environment. If the fold AUCs come back different from the published ones,
# this cell's output is the first place to look.
ENVIRONMENT = '''import torch, torchvision, sklearn, numpy, platform

print("python      ", platform.python_version())
print("torch       ", torch.__version__)
print("torchvision ", torchvision.__version__)
print("sklearn     ", sklearn.__version__)
print("numpy       ", numpy.__version__)
print("cuda        ", torch.version.cuda)
print("cudnn       ", torch.backends.cudnn.version())
print("gpu         ", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
'''

CLOSING = '''# Everything is already in /kaggle/working, which Kaggle keeps as this
# notebook's output: the four CSVs and weights/ with the 15 fold models.
import os
from pathlib import Path

for p in sorted(Path("/kaggle/working").rglob("*")):
    if p.is_file():
        print(f"{p.stat().st_size / 1e6:9.1f} MB  {p.relative_to('/kaggle/working')}")
'''

# (anchor, replacement, description) - applied to whichever cell holds the
# anchor, and every one of them must fire.
PATCHES: list[tuple[str, str, str]] = [
    (
        'DATA = Path("data")\n',
        "",  # the Kaggle setup cell already bound DATA
        "drop the relative data path, cell 1 sets the Kaggle one",
    ),
    (
        "        prob, true = predict(model, test_loader)\n",
        "        # The whole reason for this run. Saved before scoring so that a\n"
        "        # failure in localization cannot cost us the weights.\n"
        "        #\n"
        "        # The name is flattened because \"ViT-B/16\" carries a slash, which\n"
        "        # torch.save reads as a directory it will not create. Only the third\n"
        "        # of the three models is affected, so the run got through ten fits\n"
        "        # and eighteen minutes before saying so.\n"
        "        torch.save(model.state_dict(),\n"
        "                   WEIGHTS_DIR / f\"{name.replace('/', '-')}_fold{fold}.pt\")\n"
        "\n"
        "        prob, true = predict(model, test_loader)\n",
        "save each fold model",
    ),
]


def strip_colab(source: str) -> str:
    """Remove the Drive-mount block that cell 4 runs before choosing OUT_DIR."""
    start = source.find('MOUNT_ROOT = Path("/content/drive/MyDrive")')
    if start == -1:
        return source
    end = source.find("PRED_CSV = OUT_DIR", start)
    if end == -1:
        raise SystemExit("cell 4: found the Drive block but not where it ends")
    return source[:start] + "# OUT_DIR is set in the first cell.\n\n" + source[end:]


def main() -> None:
    nb = json.loads(SOURCE.read_text(encoding="utf-8"))
    cells = nb["cells"]

    def code(source: str) -> dict:
        return {"cell_type": "code", "metadata": {}, "execution_count": None,
                "outputs": [], "source": source.splitlines(keepends=True)}

    # Cell 1 becomes the Kaggle setup; cell 2 unzipped the archive Kaggle has
    # already expanded, so it goes.
    cells[1] = code(SETUP)
    del cells[2]

    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        cell["outputs"] = []
        cell["execution_count"] = None
        source = "".join(cell["source"])
        if "MOUNT_ROOT" in source:
            source = strip_colab(source)
        if "google.colab" in source and "files.download" in source:
            source = CLOSING
        cell["source"] = source.splitlines(keepends=True)

    applied = {description: 0 for _, _, description in PATCHES}
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        for anchor, replacement, description in PATCHES:
            if anchor in source:
                source = source.replace(anchor, replacement, 1)
                applied[description] += 1
        cell["source"] = source.splitlines(keepends=True)

    missed = [description for description, n in applied.items() if n != 1]
    if missed:
        raise SystemExit("anchors that did not apply exactly once: " + ", ".join(missed))

    cells.insert(2, code(ENVIRONMENT))

    leftover = [i for i, c in enumerate(cells)
                if c["cell_type"] == "code" and "google.colab" in "".join(c["source"])]
    if leftover:
        raise SystemExit(f"cells {leftover} still import google.colab")

    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                    "language": "python"}
    TARGET.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"wrote {TARGET.relative_to(REPO)}")
    print(f"  {len(cells)} cells")
    for description, n in applied.items():
        print(f"  applied: {description}")


if __name__ == "__main__":
    main()
