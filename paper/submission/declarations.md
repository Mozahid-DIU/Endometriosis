# Declarations

These go into the submission system, not into the manuscript. Each heading
below is one field or one upload. Everything is settled except the reviewer
emails, which have to be looked up rather than guessed.

---

## Declaration of competing interest

The authors declare that they have no known competing financial interests or
personal relationships that could have appeared to influence the work reported
in this paper.

> **How to submit it.** The journal does not take this as free text. Use
> Elsevier's declarations tool to generate the statement, and upload the
> `.docx` it produces at the Attach Files step without converting it to any
> other format.

---

## Funding

No grant supported this work, so the journal's exact sentence applies:

> This research did not receive any specific grant from funding agencies in the
> public, commercial, or not-for-profit sectors.

---

## Declaration of generative AI in the writing process

The journal requires this to be declared at submission, and holds the authors
accountable for everything the tool produced.

> During the preparation of this work the authors used Claude (Anthropic) to
> write and review the analysis and figure code, to implement the statistical
> procedures described in Section 3.5, and to draft and revise the manuscript
> text. All analyses were specified by the authors, every reported number was
> recomputed from the released artifacts by scripts the authors reviewed, and
> every reference was checked against Crossref. The authors reviewed and edited
> all output and take full responsibility for the content of the publication.

The claim about references is one we can support: `scripts/verify_references.py`
checks every entry in `references.bib` against Crossref, and the reported
numbers are re-derived from `results/` by `scripts/check_paper_numbers.py` on
every build. Do not soften the declaration to make it shorter — an
under-declaration is the kind of thing that is treated as misconduct, and the
accurate version costs nothing here.

---

## CRediT author statement

Paste this at the submission step, or upload it as a separate file.

**Khorshed Alam Mozahid:** Conceptualization, Methodology, Software, Formal
analysis, Investigation, Data curation, Visualization, Writing – original
draft, Writing – review & editing.

**Abdullah Al Amin:** Conceptualization, Methodology, Validation, Supervision,
Writing – review & editing.

> Show this to Abdullah Al Amin before submitting. The journal takes a
> submission as confirmation that every author has approved the manuscript and
> its content, and a co-author has a claim on how their own contribution is
> recorded. Any change to the author list or its order after this point needs
> the editor's approval and written agreement from everyone named.

---

## Data availability

The dataset is public and the code is released; the statement should say so
rather than leaving the field blank:

> GLENDA v1.5 is publicly available from its maintainers. The dataset
> construction script, the split manifest, the per-image predictions and
> saliency scores, and every analysis and figure script are released at
> https://github.com/Mozahid-DIU/Endometriosis.

---

## Suggested reviewers

Three candidates, each an author of work this paper cites and builds on, each
in a country neither author works in, and none a collaborator of ours.

**The email addresses are missing on purpose.** They could not be read from
any source reachable from here: MDPI and ScienceDirect refuse automated
requests outright, the Klagenfurt site answers with a bot challenge, and the
metadata APIs that do answer — Crossref and Europe PMC — carry affiliations
but never email addresses. Writing a plausible-looking address instead is the
one thing that must not happen: it either bounces or reaches a stranger, and
the editor sees which. Each entry below says exactly where the address is
printed. Two minutes in a browser finishes this.

**1. Dr Mahmoud Elbattah** — College of Arts, Technology and Environment,
University of the West of England, Bristol, UK.
Author of the only prior GLENDA study combining classification with
explainability ([ref_a1]), which this paper compares itself to throughout.
Affiliation confirmed from Crossref against the 2025 paper, so it is current.
_Email: open the paper at https://doi.org/10.3390/biomedinformatics5040063 —
MDPI prints the corresponding author's address under the author list._

**2. Dr Andrey Bondarenko** — Institute of Applied Computer Systems, Riga
Technical University, LV-1048 Riga, Latvia.
Co-author of the laparoscopic detector comparison that addresses
surgery-level leakage directly ([ref_a6]), the one prior study to take the
grouping problem seriously. Affiliation confirmed from Europe PMC.
_Email: open https://doi.org/10.3390/diagnostics15101254 — same place on the
page._

**3. Prof. Klaus Schoeffmann** — Institute of Information Technology (ITEC),
University of Klagenfurt, Austria.
Co-created GLENDA and published the lesion detection and localization work on
it ([ref_a4], [ref_a3]). Closest possible match to the dataset and the task.
Affiliation **not** independently confirmed — both his papers are Springer,
which neither API indexes, so check it as well as the address.
_Email: his ITEC staff profile at itec.aau.at, or the first page of
https://doi.org/10.1007/s11042-021-11730-1._

**Before submitting these, do two more things.**

Confirm each affiliation is current, particularly Schoeffmann's. People move,
and an out-of-date institution reads as carelessness.

Know what you are asking for. Two of these three are people whose work this
paper criticises: we argue that the prior GLENDA explainability study reports
no reference level and does not state its grouping unit, and that the way
GLENDA is distributed invites the leakage we document. Suggesting them is
legitimate and they are the best-qualified readers, but expect a demanding
review. If that is not wanted, the editor will find reviewers without
suggestions; the field is small, and these are the people in it.
