## Abstract

Saliency maps are routinely shown beside deep learning predictions on
laparoscopic endometriosis images; whether they fall on the lesion is rarely
measured. We compared ResNet50, EfficientNet-B0 and ViT-B/16 on a balanced
746-frame subset of the Gynecologic Laparoscopy Endometriosis Dataset (GLENDA),
under 5-fold cross-validation grouped by surgery, with confidence intervals from
resampling surgeries rather than frames. Grad-CAM, and attention rollout for the
transformer, were scored against the expert masks on all 373 pathology frames by
fold models blind to those surgeries. Classification barely separated the
architectures. Pooled out-of-fold AUC was 0.900 for ResNet50, 0.896 for ViT-B/16
and 0.851 for EfficientNet-B0; comparing them inside each fold reversed which
difference the data favour. Corrected across all six comparisons, one survives:
ViT-B/16 over EfficientNet-B0 within folds (+0.041, Holm *p* = 0.013). The
largest, ResNet50 over EfficientNet-B0 when pooled, reaches *p* = 0.0500 and
does not. Explanation quality separated the CNNs from the transformer clearly,
in the opposite direction. Against an area-matched random region and a
centre-of-image prior, EfficientNet-B0 alone exceeded both on intersection over
union (IoU 0.156, *p* = 0.0048 against the prior); ResNet50 was indistinguishable
from it (0.128 against 0.135); ViT-B/16's Grad-CAM was indistinguishable from
chance on IoU, Pointing Game and Coverage, and attention rollout fell below the
random floor. Every verdict against the prior held across the widths we gave it;
the two CNNs change places on Coverage. The two rankings disagree, and the
localization one is firmer. Grouping by segment rather than recording introduces
leakage that changes which architecture appears best.

**Keywords:** endometriosis; laparoscopy; explainable AI; Grad-CAM; attention
rollout; vision transformer; grouped cross-validation
