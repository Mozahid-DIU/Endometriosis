"""Turn the Kaggle notebook into a three-seed replication of the same 15 fits.

Every interval in the paper is a bootstrap over surgeries with the trained
model treated as fixed, so run-to-run training variance appears nowhere. On 746
frames with full fine-tuning that variance is plausibly the size of the
differences being compared - and a paper arguing that analyst choices move the
answer further than the architectures do cannot leave out the arbitrary choice
most likely to do exactly that.

This runs the same 15 fits under three training seeds and records which seed
produced each row. It changes nothing else: the folds, the splits, the models,
the learning rates and the schedule are the file it transforms. Seed 42 is
included rather than reused from the earlier run, so all three arms come from
one environment and the comparison is not confounded by the platform.

No weights are saved. The fold weights from seed 42 are already kept, and
three seeds of them would be 6.6 GB for no further use.

Usage (from the repo root):
    python scripts/make_seed_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "notebooks" / "CrossValidation_5fold_kaggle.ipynb"
TARGET = REPO / "notebooks" / "SeedReplication_kaggle.ipynb"

SEEDS = (42, 1337, 2024)

# (anchor, replacement, description); each must fire exactly once.
PATCHES: list[tuple[str, str, str]] = [
    (
        "PRED_CSV = OUT_DIR / \"cv_predictions_v3.csv\"\n"
        "FOLD_CSV = OUT_DIR / \"cv_fold_metrics_v3.csv\"\n"
        "LOC_CSV = OUT_DIR / \"cv_localization_v3.csv\"\n",
        "PRED_CSV = OUT_DIR / \"seed_predictions.csv\"\n"
        "FOLD_CSV = OUT_DIR / \"seed_fold_metrics.csv\"\n"
        "LOC_CSV = OUT_DIR / \"seed_localization.csv\"\n",
        "write to seed-specific files",
    ),
    (
        "already = done_runs()",
        f"SEEDS = {SEEDS}\nalready = done_runs()",
        "declare the seeds",
    ),
    (
        "for name, (builder, lr) in MODELS.items():\n"
        "    for fold, split in enumerate(FOLDS):\n"
        "        if (name, fold) in already:\n"
        "            print(f\"[{name} fold {fold}] skipped (already done)\")\n"
        "            continue\n"
        "        t0 = time.time()\n"
        "        # fresh seed per run so folds are reproducible independently of order\n"
        "        torch.manual_seed(SEED + fold); torch.cuda.manual_seed_all(SEED + fold)\n"
        "        np.random.seed(SEED + fold); random.seed(SEED + fold)\n",

        "for seed in SEEDS:\n"
        "  for name, (builder, lr) in MODELS.items():\n"
        "    for fold, split in enumerate(FOLDS):\n"
        "        if (name, fold, seed) in already:\n"
        "            print(f\"[seed {seed} {name} fold {fold}] skipped (already done)\")\n"
        "            continue\n"
        "        t0 = time.time()\n"
        "        # the seed varies; the offset by fold keeps folds independent of order\n"
        "        torch.manual_seed(seed + fold); torch.cuda.manual_seed_all(seed + fold)\n"
        "        np.random.seed(seed + fold); random.seed(seed + fold)\n",
        "loop over seeds",
    ),
    (
        "        # The whole reason for this run. Saved before scoring so that a\n"
        "        # failure in localization cannot cost us the weights.\n"
        "        #\n"
        "        # The name is flattened because \"ViT-B/16\" carries a slash, which\n"
        "        # torch.save reads as a directory it will not create. Only the third\n"
        "        # of the three models is affected, so the run got through ten fits\n"
        "        # and eighteen minutes before saying so.\n"
        "        torch.save(model.state_dict(),\n"
        "                   WEIGHTS_DIR / f\"{name.replace('/', '-')}_fold{fold}.pt\")\n"
        "\n",
        "        # No weights here: seed 42's are already kept, and three seeds of\n"
        "        # them would be 6.6 GB for a question about metrics.\n",
        "drop the weight saving and the comment that explained it",
    ),
    (
        "        append_rows(PRED_CSV,\n"
        "                    [[name, fold, manifest[\"filename\"].to_numpy()[i],",
        "        append_rows(PRED_CSV,\n"
        "                    [[seed, name, fold, manifest[\"filename\"].to_numpy()[i],",
        "seed column on the predictions",
    ),
    (
        "                    [\"model\", \"fold\", \"filename\", \"surgery_id\", \"segment_id\",\n"
        "                     \"y_true\", \"prob\", \"pred\"])",
        "                    [\"seed\", \"model\", \"fold\", \"filename\", \"surgery_id\",\n"
        "                     \"segment_id\", \"y_true\", \"prob\", \"pred\"])",
        "seed header on the predictions",
    ),
    (
        "        append_rows(FOLD_CSV,\n"
        "                    [[name, fold, len(split[\"train\"]), len(split[\"test\"]), round(val_auc, 4)]",
        "        append_rows(FOLD_CSV,\n"
        "                    [[seed, name, fold, len(split[\"train\"]), len(split[\"test\"]), round(val_auc, 4)]",
        "seed column on the fold metrics",
    ),
    (
        "                    [\"model\", \"fold\", \"n_train\", \"n_test\", \"val_AUC\",\n"
        "                     \"Accuracy\", \"Precision\", \"Recall\", \"F1\", \"AUC\"])",
        "                    [\"seed\", \"model\", \"fold\", \"n_train\", \"n_test\", \"val_AUC\",\n"
        "                     \"Accuracy\", \"Precision\", \"Recall\", \"F1\", \"AUC\"])",
        "seed header on the fold metrics",
    ),
    (
        "    return set(zip(seen[\"model\"], seen[\"fold\"]))",
        "    if \"seed\" not in seen.columns:\n"
        "        return set()\n"
        "    return set(zip(seen[\"model\"], seen[\"fold\"], seen[\"seed\"]))",
        "resume keyed on the seed as well",
    ),
    (
        "        print(f\"    done in {time.time() - t0:.0f}s | test AUC {metrics['AUC']:.3f} \"",
        "        print(f\"    [seed {seed}] done in {time.time() - t0:.0f}s | \"\n"
        "              f\"test AUC {metrics['AUC']:.3f} \"",
        "name the seed in the progress line",
    ),
]

# Localization is scored inside the loop and would triple the run for a
# question this experiment does not ask.
SKIP_LOCALIZATION = (
    "        loc_rows = localize(model, name, fold, idx)\n",
    "        loc_rows = []  # classification variance is what this run measures\n",
    "skip the saliency scoring",
)


def main() -> None:
    notebook = json.loads(SOURCE.read_text(encoding="utf-8"))
    applied = {d: 0 for _, _, d in PATCHES}
    applied[SKIP_LOCALIZATION[2]] = 0

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        for anchor, replacement, description in PATCHES + [SKIP_LOCALIZATION]:
            if anchor in source:
                source = source.replace(anchor, replacement, 1)
                applied[description] += 1
        cell["source"] = source.splitlines(keepends=True)
        cell["outputs"] = []
        cell["execution_count"] = None

    missed = [d for d, n in applied.items() if n != 1]
    if missed:
        raise SystemExit("anchors that did not apply exactly once: "
                         + ", ".join(missed))

    TARGET.write_text(json.dumps(notebook, indent=1, ensure_ascii=False),
                      encoding="utf-8")
    print(f"wrote {TARGET.relative_to(REPO)}")
    print(f"  seeds {SEEDS}, {len(SEEDS) * 15} fits")
    for description in applied:
        print(f"  applied: {description}")


if __name__ == "__main__":
    main()
