# Declarations

These go into the submission system, not into the manuscript. Each heading
below is one field or one upload. Two of them are marked TO CONFIRM, because
only the authors can supply the answer.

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

**TO CONFIRM.** If no grant supported the work, the journal gives the exact
sentence to use:

> This research did not receive any specific grant from funding agencies in the
> public, commercial, or not-for-profit sectors.

If any funding did support it — a university grant, a scholarship tied to the
project, compute credits — it must be named instead, in the form
`Funding: This work was supported by [body] [grant number].`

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

**TO CONFIRM — the second author's roles.** The roles below are what the work
shows for the first author. Abdullah Al Amin's cannot be written from the
repository, and inventing them would be making up a record of who did what.
Pick from the fourteen CRediT roles: Conceptualization, Data curation, Formal
analysis, Funding acquisition, Investigation, Methodology, Project
administration, Resources, Software, Supervision, Validation, Visualization,
Writing – original draft, Writing – review & editing.

**Khorshed Alam Mozahid:** Conceptualization, Methodology, Software,
Formal analysis, Investigation, Data curation, Visualization, Writing –
original draft, Writing – review & editing.

**Abdullah Al Amin:** _[roles to be supplied]_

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

**TO CONFIRM.** The journal asks for several, with institutional email
addresses, and sets conditions: not colleagues, no co-authorship or
collaboration in the last three years, and based in countries other than the
authors'. Candidates would sensibly come from the groups behind the GLENDA
dataset and the prior laparoscopy work this paper builds on, but the authors
must choose them — the editor checks for undeclared ties, and a suggestion that
turns out to be a collaborator reflects on the submission.
