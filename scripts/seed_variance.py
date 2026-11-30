"""How far does the training seed move the answer, against the architectures?

Every interval in the paper is a bootstrap over surgeries with the trained
model treated as fixed, so run-to-run training variance appears in none of
them. The paper argues that analyst choices move the result further than the
architectures do; the seed is the arbitrary choice it had not varied.

Three seeds, the same fifteen fits each, same folds, same schedule. This
reports the spread the seed produces and sets it beside the pairwise
differences the paper reports, which is the comparison that decides whether
the classification results survive their own training noise.

Usage (from the repo root):
    python scripts/seed_variance.py <directory holding seed_*.csv>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "seed_variance.csv"

MODELS = ["ResNet50", "EfficientNet-B0", "ViT-B/16"]
PAIRS = [("ResNet50", "EfficientNet-B0"),
         ("ResNet50", "ViT-B/16"),
         ("EfficientNet-B0", "ViT-B/16")]


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    source = Path(sys.argv[1])
    pred = pd.read_csv(source / "seed_predictions.csv")
    folds = pd.read_csv(source / "seed_fold_metrics.csv")

    seeds = sorted(pred.seed.unique())
    print(f"{len(folds)} fits: {len(seeds)} seeds {seeds} x "
          f"{folds.model.nunique()} models x {folds.fold.nunique()} folds\n")

    # --- pooled out-of-fold AUC, the paper's primary endpoint, per seed ---
    pooled = {}
    for seed in seeds:
        for model in MODELS:
            g = pred[(pred.seed == seed) & (pred.model == model)]
            pooled[(seed, model)] = roc_auc_score(g.y_true, g.prob)

    published = pd.read_csv(RESULTS / "cv_predictions_v3.csv")
    print("pooled out-of-fold AUC")
    print(f"  {'model':17} " + "  ".join(f"seed {s}" for s in seeds)
          + "    spread   published")
    rows = []
    for model in MODELS:
        values = [pooled[(s, model)] for s in seeds]
        g = published[published.model == model]
        paper = roc_auc_score(g.y_true, g.prob)
        spread = max(values) - min(values)
        rows.append({"kind": "pooled_auc", "model": model, "a": "", "b": "",
                     "mean": round(float(np.mean(values)), 4),
                     "sd": round(float(np.std(values, ddof=1)), 4),
                     "spread": round(spread, 4),
                     "published": round(paper, 4)})
        print(f"  {model:17} " + "  ".join(f"{v:.4f}" for v in values)
              + f"    {spread:.4f}   {paper:.4f}")

    # --- the pairwise differences, recomputed under each seed ---
    print("\npairwise difference in pooled AUC, per seed")
    print(f"  {'comparison':34} " + "  ".join(f"seed {s}" for s in seeds)
          + "    spread  sign holds")
    for a, b in PAIRS:
        diffs = [pooled[(s, a)] - pooled[(s, b)] for s in seeds]
        spread = max(diffs) - min(diffs)
        same_sign = len({d > 0 for d in diffs}) == 1
        rows.append({"kind": "pairwise_auc", "model": "", "a": a, "b": b,
                     "mean": round(float(np.mean(diffs)), 4),
                     "sd": round(float(np.std(diffs, ddof=1)), 4),
                     "spread": round(spread, 4),
                     "published": "" if not same_sign else "sign stable"})
        print(f"  {a + ' - ' + b:34} "
              + "  ".join(f"{d:+.4f}" for d in diffs)
              + f"   {spread:.4f}   {'yes' if same_sign else 'NO'}")

    # --- per-fit spread, which is what a single fold's AUC rests on ---
    print("\nper-fit AUC spread across seeds (max - min of the three)")
    per_fit = (folds.groupby(["model", "fold"]).AUC
               .agg(lambda s: s.max() - s.min()))
    for model in MODELS:
        values = per_fit[model]
        print(f"  {model:17} median {values.median():.4f}   "
              f"worst {values.max():.4f} (fold {values.idxmax()})")
        rows.append({"kind": "per_fit_spread", "model": model, "a": "", "b": "",
                     "mean": round(float(values.median()), 4),
                     "sd": "", "spread": round(float(values.max()), 4),
                     "published": ""})

    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
