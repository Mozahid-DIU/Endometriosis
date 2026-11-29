## Discussion

### Two properties that do not travel together

The central result is a dissociation. ViT-B/16 is never placed significantly below another
architecture on AUC, and on the within-fold analysis it is the one model
established as better than another — yet its Grad-CAM maps are indistinguishable
from chance on all three localization measures, and the transformer-native
alternative does worse. EfficientNet-B0 sits at the
bottom on AUC under both aggregations, yet it is the only model whose maps exceed
a centred-Gaussian baseline on IoU. Ranking by discrimination and ranking by
explanation quality do not agree.

The two rankings also differ in how firmly they are held. Which classification
difference the data support changed when we changed how folds were aggregated,
and changed again under a different grouping rule. The separation of both CNNs
from ViT-B/16 held on all three measures and across the six pairwise tests of
IoU, and the verdicts against the centre prior held at every width we gave it.
What the measures do not settle is the order of the two CNNs: IoU and Pointing
Game place EfficientNet-B0 first, Coverage places ResNet50 first, and we tested
the two CNNs against each other only on IoU. This study
is therefore more certain about which family explains well than about which
model classifies well — the reverse of how such comparisons are usually
reported.

This matters because the two are routinely treated as one. A paper that reports a
strong AUC and prints a few heat maps invites the reading that the model has
learned the lesion. Our measurements show that the inference does not hold here: a
model with no detectable disadvantage in discrimination produced maps with no
detectable spatial signal.

One hypothesis fits both halves of the dissociation and the error analysis, and we
state it as a hypothesis because our experiments do not test it. The errors cluster
in particular no-pathology recordings rather than scattering across the dataset,
which indicates that recording-level appearance carries information the models can
use. A high-capacity model with global receptive fields, such as ViT-B/16, is well
placed to exploit that context, and a decision made from context distributed across
the frame has no compact region to highlight. EfficientNet-B0, with a sixteenth of
the parameters and a convolutional inductive bias, has less room to do so and may
be pushed toward local lesion texture — which would cost a little discrimination
while producing maps that fall on the lesion. Testing this would require
manipulating the available context, for instance by occluding the lesion region and
measuring the performance each architecture retains.

### What the localization numbers do and do not establish

IoU, Pointing Game and Coverage measure spatial agreement between a saliency map
and an expert mask. They do not measure faithfulness. A map that overlaps the
lesion does not prove the model used lesion evidence, and a map that does not
overlap it does not prove the model ignored the lesion: the map may simply be a poor
summary of the computation. The honest claim is narrower than "EfficientNet-B0
reasons about lesions": its maps agree with expert annotations more than the
alternatives do, ViT-B/16's Grad-CAM agrees no more than chance, and its
rollout maps agree less than a random region of the same size.

The chance references are what make these numbers interpretable, and we would argue
for them as standard practice. The centred Gaussian is the more demanding of the
two and the more revealing: ResNet50's maps, which look reasonable to the eye and
are significantly above random, are statistically indistinguishable from a fixed
blob in the middle of the frame. Reported alone, its IoU of 0.128 would have
suggested a model that localizes.

Attention rollout deserves a note. It was included to pre-empt the objection that
Grad-CAM is unfair to a transformer, and the result is stronger than expected: the
transformer-native method performs *worse* than Grad-CAM on ViT-B/16, and falls
below the area-matched random floor. Vanilla rollout is class-agnostic — it
aggregates attention flow without reference to the predicted class — so a diffuse
result is consistent with its known behaviour. We therefore do not claim that
ViT-B/16 cannot be explained, only that neither of the two standard options
produces lesion-aligned maps here. Gradient-weighted transformer attribution
remains to be tried.

### How fragile the comparison is

Three evaluation protocols on the same data and the same architectures produced
two different orderings, and the one that differs is the one with the grouping
mistake. A single case-wise split and the pooled cross-validation grouped by
recording both rank ResNet50 first and EfficientNet-B0 last. That first place
belongs to the pooled summary rather than to the data, since comparing inside
folds does not support it (Section 4.3). A cross-validation that treats each
no-pathology segment folder as a unit puts EfficientNet-B0 first instead. The
effect of that one choice is larger than any difference we can establish
between architectures.

Two practical conclusions follow. First, a single train/test split did not
support a stable ranking here, so a study of comparable size that reports one
should be read as provisional. Second, the grouping unit must be stated and
justified rather than assumed. Our own segment-level grouping looked rigorous —
group-aware cross-validation, with assertions — yet it let four recordings place
frames on both sides of a split, and moved EfficientNet-B0's pooled AUC by 0.06.
Datasets that ship frames in per-segment folders invite exactly this error.

We would also argue for surgery-level uncertainty as the default in frame-level
studies. Resampling frames rather than surgeries narrowed our intervals by a factor
of 1.9 to 2.6, which is the difference between reporting two of the three pairwise
AUC differences as significant and reporting one. The inference a
reader cares about is to new patients, and that is the level at which the data are
independent.

### Error structure and what it implies

The largest failure mode is a systematic false positive on healthy tissue in
particular recordings, though missed lesions account for a quarter to two fifths
of each model's errors and cluster by case in the same way. Since folds are
grouped by surgery, those
frames were never trained on, so the clustering reflects something that differs
between recordings. We did not measure what: illumination, tissue appearance,
instrument presence and camera hardware are all plausible and all confounded in
this dataset.

For a screening or second-opinion application this pattern is more actionable than
an aggregate error rate. It suggests that performance should be reported per
recording rather than pooled, and that the cases to collect next are normal
recordings that differ in acquisition, not simply more frames.

### Clinical reading

These results do not support clinical use, and we make no such claim. Three
limits are decisive, and Section 6 gives each in full: the evaluation set is
balanced 1:1 against a source distribution of roughly 1:36, so the precision
above is a property of the design rather than a predictive value; we assessed
neither calibration nor decision utility, so the predicted probabilities are not
risk estimates; and a still frame labelled endometriosis or not is not the
clinical task, in which a surgeon integrates motion, manipulation and tactile
feedback across a procedure.

What the results do support is narrower. Under cross-validation grouped by
surgery, endometriosis frames can be told from no-pathology frames well above
chance on a few hundred annotated frames. Recall is the stronger half of the
profile, but most of what remains is false positives concentrated in particular
healthy recordings (Section 4.6) — the half a screening use would feel most, and
the half these twenty no-pathology recordings constrain least. Missed lesions are
the smaller share of the errors but not a negligible one.

The explanation findings carry a specific warning for deployment. If a system
displays a heat map alongside its prediction, that map is part of the clinical
interface, and a map at chance level may not be a neutral addition: it can offer
the appearance of a reason where our measurements find none. A ViT-B/16 deployed
with Grad-CAM would have done exactly that on this dataset. Whether clinicians'
confidence is actually affected is an empirical question we did not study. Where
explanations are shown to clinicians, their spatial agreement with expert
annotation should be measured and reported, not assumed — and measured against
chance, since otherwise plausible-looking numbers can mean nothing.
