"""Correct the six classification tests as one family.

The paper used to split them: three pooled comparisons in one family, three
within-fold comparisons in another, on the argument that these are the same
three hypotheses tested two ways rather than six hypotheses. That argument is
sound only if one analysis is reported as the finding and the other as a check
on it. The abstract reported both verdicts as findings - "supporting ResNet50
over EfficientNet-B0" and "supported ViT-B/16 over EfficientNet-B0 instead" -
and two claims drawn from six tests is a family of six.

It matters. Under the split the pooled headline sits at Holm p = 0.030; under
joint correction it is 0.0500, which does not clear 0.05. A paper arguing that
analyst choices move the answer more than the architectures do cannot also let
an analyst choice decide its own headline.

Reads the raw p-values the two analyses already produced; it does not re-run
either bootstrap.

Usage (from the repo root):
    python scripts/joint_holm.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "classification_joint_holm.csv"


def holm(raw: list[float]) -> list[float]:
    """Step-down Holm, with the monotonicity the procedure requires."""
    order = sorted(range(len(raw)), key=lambda i: raw[i])
    adjusted = [0.0] * len(raw)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(raw) - rank) * raw[index])
        adjusted[index] = min(running, 1.0)
    return adjusted


def pooled_tests() -> list[tuple[str, str, str, float, float]]:
    """The three pooled AUC comparisons, with their raw p and difference."""
    frame = pd.read_csv(RESULTS / "cluster_bootstrap_classification.csv")
    rows = []
    for _, r in frame[frame.kind == "pairwise"].iterrows():
        match = re.search(r"dAUC raw=([0-9.eE-]+)", str(r.accuracy_difference))
        if match is None:
            raise SystemExit(f"no dAUC raw p for {r.model_A} vs {r.model_B}")
        rows.append(("pooled", r.model_A, r.model_B,
                     float(r.value), float(match.group(1))))
    return rows


def within_tests() -> list[tuple[str, str, str, float, float]]:
    frame = pd.read_csv(RESULTS / "within_fold_auc.csv")
    rows = []
    for _, r in frame[frame.kind == "within_fold_diff"].iterrows():
        rows.append(("within-fold", r.model_a, r.model_b,
                     float(r.value), float(r.p_raw)))
    return rows


def main() -> None:
    tests = pooled_tests() + within_tests()
    if len(tests) != 6:
        raise SystemExit(f"expected six tests, found {len(tests)}")

    adjusted = holm([t[4] for t in tests])
    frame = pd.DataFrame(
        [{"analysis": a, "model_a": b, "model_b": c, "delta_auc": round(d, 4),
          "p_raw": round(p, 4), "p_holm_joint": round(h, 4),
          "survives_0.05": bool(h < 0.05)}
         for (a, b, c, d, p), h in zip(tests, adjusted)]
    ).sort_values("p_holm_joint").reset_index(drop=True)
    frame.to_csv(OUT, index=False)

    print(f"six classification AUC tests, Holm as one family -> "
          f"{OUT.relative_to(ROOT)}\n")
    print(frame.to_string(index=False))
    survivors = frame[frame["survives_0.05"]]
    print(f"\n{len(survivors)} of 6 clear 0.05 after joint correction:")
    for _, r in survivors.iterrows():
        print(f"  {r.model_a} vs {r.model_b} ({r.analysis}), "
              f"p = {r.p_holm_joint}")
    if survivors.empty:
        print("  none")


if __name__ == "__main__":
    main()
