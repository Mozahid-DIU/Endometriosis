# Cover letter

Written for: the Editor-in-Chief of *Biomedical Signal Processing and Control*.
Fill in the date and, if the journal names one, the editor. Paste as the cover
letter text at submission, or upload as a `.docx`.

---

Dear Editor,

We submit for your consideration our manuscript, "Comparative Analysis of CNN
and Vision Transformer Architectures for Explainable Endometriosis
Classification in Laparoscopic Images", as an original research article.

Deep learning is increasingly applied to laparoscopic images of endometriosis,
and saliency maps are routinely displayed beside the predictions. Two things
are rarely checked: whether the evaluation keeps frames from one surgery out of
both sides of a split, and whether the saliency maps fall on the lesion any
more often than an uninformed map would. We measured both, on the public GLENDA
dataset, and report what we found rather than the cleaner version of it.

Three results seem to us worth the journal's attention.

First, the grouping unit decides the answer. GLENDA distributes no-pathology
frames in per-segment folders, so treating a folder as a group looks like
correct grouped cross-validation while letting one recording contribute to both
training and test data. Doing so moved one architecture's pooled AUC by 0.06
and changed which architecture appeared best. We state the grouping unit,
verify the partition programmatically, and release the manifest.

Second, saliency overlap figures cannot be read without a reference level.
Lesions occupy 7.2% of a frame here, so a map carrying no spatial information
already scores above zero. Against an area-matched random region and a
centre-of-image prior, only EfficientNet-B0 exceeded both; ResNet50's IoU of
0.128 — a figure that would look like localization if reported alone — is
statistically indistinguishable from a fixed blob in the middle of the frame.

Third, classification quality and explanation quality order the three
architectures differently, and the orderings differ in how firmly they are
held. Which classification difference the data support changed when we changed
how folds were aggregated; the separation of both CNNs from ViT-B/16 held
across all three localization measures and every width we gave the prior. We
report the disagreement, and we kept the pre-specified analysis as primary
rather than promoting the one that gives the cleaner result.

The manuscript runs longer than the 5,000 words the guide suggests for a full
paper. The length is method rather than discussion: the grouping comparison,
the two aggregation rules, the chance references and their width sweep, and
the leave-one-recording-out check each need their own space, and each is
load-bearing for the conclusion. We have cut the repetition we could find and
would rather discuss which analysis to move to supplementary material than
shorten by dropping one.

The work fits the journal's scope in biomedical image analysis and in the
evaluation of machine learning methods for clinical data. It makes no clinical
claim, and the manuscript says so explicitly.

Three figures reproduce frames from GLENDA, which is released under CC BY-NC.
We have written to the dataset's maintainers at ITEC, Klagenfurt University,
for written permission to reproduce them in a commercially published article,
and will forward it before production. One of the reviewers we suggest is
among those maintainers, so he will be aware of the manuscript through that
correspondence; we mention it so that you can weigh the suggestion knowing it.

The manuscript is original, has not been published elsewhere, and is not under
consideration by another journal. All authors have approved the submission and
agree to its content. We have no competing interests to declare. Our use of
generative AI tools in preparing the manuscript is declared separately, as the
guide requires. Data and code are publicly released.

Thank you for considering our work.

Yours sincerely,

Khorshed Alam Mozahid
Department of Software Engineering, Daffodil International University
Dhaka, Bangladesh
mozahid2305341228@diu.edu.bd

on behalf of
Abdullah Al Amin, Department of Computer and Information Science,
University of Arkansas at Little Rock, Arkansas, USA
