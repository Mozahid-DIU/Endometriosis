## Abstract

Saliency maps are routinely shown beside deep learning predictions on
laparoscopic images of endometriosis, but whether they fall on the lesion is
rarely measured. We compared ResNet50, EfficientNet-B0 and ViT-B/16 on a
balanced 746-frame subset of GLENDA, under 5-fold cross-validation grouped by
surgery, with confidence intervals from resampling surgeries rather than frames.
Grad-CAM maps, and attention rollout for the transformer, were scored against
the expert lesion masks on all 373 pathology frames, using fold models that
never saw those surgeries. Classification barely separated the architectures.
Pooled out-of-fold AUC was 0.900 for ResNet50, 0.896 for ViT-B/16 and 0.851 for
EfficientNet-B0, supporting ResNet50 over EfficientNet-B0 (+0.048, Holm
*p* = 0.030). Comparing the models inside each fold left that difference
unsupported and supported ViT-B/16 over EfficientNet-B0 instead (+0.041,
*p* = 0.0066). The aggregation rule decides which difference the data support.
Explanation quality separated the CNNs from the transformer clearly, and in the
opposite direction. Against an area-matched random region and a centre-of-image
prior, EfficientNet-B0 alone exceeded both (IoU 0.156, *p* = 0.0048 against the
prior); ResNet50 was indistinguishable from the prior (0.128 against 0.135,
*p* = 0.80); ViT-B/16's Grad-CAM was indistinguishable from chance on all three
measures, and attention rollout fell below the random floor. That separation
held at every width we gave the prior, though the two CNNs change places on
Coverage. The two rankings disagree, and the localization one is firmer.
Grouping frames by recording segment rather than by recording introduces leakage
that changes which architecture appears best.

**Keywords:** endometriosis; laparoscopy; explainable AI; Grad-CAM; attention
rollout; vision transformer; grouped cross-validation
