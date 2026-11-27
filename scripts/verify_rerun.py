"""Compare a re-run of the cross-validation against the published artifacts.

The paper's numbers were produced once, on Colab, and the fold weights behind
them were never saved. The Kaggle re-run exists to keep those weights, which is
only worth anything if the re-run lands where the first run landed - otherwise
the weights belong to a different experiment than the one reported.

So this is the gate the weights have to pass before any later analysis uses
them. What it asks is deliberately narrow: does any quantity the paper reports
move, and does any frame change class? Identical floating-point output is not
the question. The two runs differ in Python, torch, CUDA and numpy major
versions, and the paper explicitly declines to claim bitwise reproducibility,
so per-frame drift is expected; the first version of this script failed the
weights for 8e-4 of it, which measured the hardware rather than the result.

Drift is still printed, because a number that grows between runs is worth
seeing even when it changes no conclusion.

Usage:
    python scripts/verify_rerun.py <directory holding the re-run's CSVs>
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parent.parent
PUBLISHED = REPO / "results"

# Everything in the paper is given to three or four decimals, so a difference
# below half of the fourth place cannot reach the page.
REPORTED_PRECISION = 5e-5

METRICS = ["Accuracy", "Precision", "Recall", "F1", "AUC", "val_AUC"]
MEASURES = ["IoU", "pointing", "coverage"]


def method_label(frame: pd.DataFrame) -> pd.Series:
    """Rollout is reported as its own row, so it needs its own label."""
    rollout = frame["method"].astype(str).str.contains("roll", case=False)
    return frame["model"] + rollout.map({True: " (rollout)", False: ""})


def load(name: str, rerun_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(PUBLISHED / name), pd.read_csv(rerun_dir / name)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    rerun_dir = Path(sys.argv[1])
    failures: list[str] = []

    def check(label: str, gap: float) -> None:
        verdict = "identical" if gap == 0 else (
            "agrees at reported precision" if gap < REPORTED_PRECISION else "MOVED")
        print(f"    {label:34} {gap:.8f}   {verdict}")
        if gap >= REPORTED_PRECISION:
            failures.append(label)

    # 1. The fold table, exactly as Table 1 reports it.
    print("### Reported fold metrics")
    pub, new = load("cv_fold_metrics_v3.csv", rerun_dir)
    merged = pub.merge(new, on=["model", "fold"], suffixes=("_pub", "_new"))
    if len(merged) != len(pub):
        failures.append(f"fold metrics joined {len(merged)} of {len(pub)} rows")
    for column in METRICS:
        check(column, (merged[f"{column}_pub"] - merged[f"{column}_new"]).abs().max())

    # 2. The localization means of Table 5, recomputed from the per-frame
    #    scores rather than compared row by row: the mean is what is reported,
    #    and small per-frame differences may or may not survive averaging.
    print("\n### Reported localization means")
    pub, new = load("cv_localization_v3.csv", rerun_dir)
    pub_mean = pub.groupby(method_label(pub))[MEASURES].mean()
    new_mean = new.groupby(method_label(new))[MEASURES].mean()
    if set(pub_mean.index) != set(new_mean.index):
        failures.append("localization methods differ between runs")
    else:
        for column in MEASURES:
            check(column, (pub_mean[column] - new_mean[column]).abs().max())

    # 3. The pooled out-of-fold AUC, the paper's pre-specified primary result.
    print("\n### Pooled out-of-fold AUC (primary endpoint)")
    pub, new = load("cv_predictions_v3.csv", rerun_dir)
    for model in sorted(pub["model"].unique()):
        a = pub[pub.model == model]
        b = new[new.model == model]
        check(model, abs(roc_auc_score(a.y_true, a.prob)
                         - roc_auc_score(b.y_true, b.prob)))

    # 4. The partition, which a scikit-learn upgrade is known to move, and
    #    which would invalidate every comparison above if it had.
    print("\n### Fold assignment and decisions")
    one = sorted(pub["model"].unique())[0]
    pub_folds = pub[pub.model == one].set_index("filename")["fold"].sort_index()
    new_folds = new[new.model == one].set_index("filename")["fold"].sort_index()
    if set(pub_folds.index) != set(new_folds.index):
        failures.append("the two runs scored different frames")
        print("    FRAMES DIFFER")
    else:
        moved = int((pub_folds != new_folds).sum())
        print(f"    {'frames in a different fold':34} {moved} of {len(pub_folds)}")
        if moved:
            failures.append(f"{moved} frames changed fold")

    joined = pub.merge(new, on=["model", "fold", "filename"], suffixes=("_pub", "_new"))
    flipped = int((joined["pred_pub"] != joined["pred_new"]).sum())
    print(f"    {'frames classified differently':34} {flipped} of {len(joined)}")
    if flipped:
        failures.append(f"{flipped} frames changed class")

    # 5. Reported for information. No threshold: see the module docstring.
    print("\n### Per-frame drift (expected, reported for information)")
    print(f"    {'predicted probability':34} "
          f"{(joined['prob_pub'] - joined['prob_new']).abs().max():.8f}")
    loc_pub, loc_new = load("cv_localization_v3.csv", rerun_dir)
    loc = loc_pub.merge(loc_new, on=["model", "method", "fold", "filename"],
                        suffixes=("_pub", "_new"))
    for column in MEASURES:
        print(f"    {column:34} "
              f"{(loc[f'{column}_pub'] - loc[f'{column}_new']).abs().max():.8f}")

    print()
    if failures:
        print("DOES NOT REPRODUCE - do not build on these weights")
        for item in failures:
            print(f"  - {item}")
        sys.exit(1)
    print("REPRODUCED: every reported quantity agrees at the precision it is "
          "reported to,\n            the partition is identical, and no frame "
          "changes class.")


if __name__ == "__main__":
    main()
