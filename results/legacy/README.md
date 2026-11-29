
## cv_analysis_pairwise_frame_level.csv

Moved out of `results/` because it contradicts the manuscript. It is the
frame-level analysis that `cluster_bootstrap.py` superseded: it resamples
frames rather than surgeries, applies no Holm correction, and floors no
p-value, so it ships `auc_p = 0.000` and `auc_significant = yes` for
EfficientNet-B0 against ViT-B/16 — which Table 2 reports as not significant
(Holm 0.058). A reviewer opening the released package should not find a file
that disagrees with the paper without being told why.
