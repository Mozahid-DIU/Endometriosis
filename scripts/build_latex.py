"""Generate an Elsevier (elsarticle) LaTeX manuscript from paper/sections/*.md.

The prose is still being revised, so the conversion is a script rather than a
one-off hand translation: run it again after any edit and the .tex follows. The
markdown stays the editing surface; LaTeX is only the output format.

What it handles: headings, emphasis, inline code, [ref_key] citations, pipe
tables (with booktabs rules), the figure set with captions and labels, "Fig. N"
and "Section N.N" cross-references turned into \\ref, and LaTeX-special characters.

Usage (from the repo root):
    python scripts/build_latex.py
Output:
    paper/latex/main.tex  plus copies of the figures it includes
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SECTIONS = ROOT / "paper" / "sections"
RESULTS = ROOT / "results"
OUT_DIR = ROOT / "paper" / "latex"

TITLE = ("Comparative Analysis of CNN and Vision Transformer Architectures for "
         "Explainable Endometriosis Classification in Laparoscopic Images")

# Fill these in before submitting; they are deliberately obvious placeholders.
# Two authors at two institutions, so each name carries the label of its own
# affiliation; elsarticle pairs them by that label, not by position.
AUTHOR = "\n".join([
    r"\author[diu]{Khorshed Alam Mozahid\corref{cor1}}",
    # Two addresses on purpose: the institutional one will stop working after
    # graduation, and a published corresponding address has to outlive that.
    r"\ead{mozahid2305341228@diu.edu.bd, mozahidalam501@gmail.com}",
    r"\author[ualr]{Abdullah Al Amin}",
    r"\ead{asdfgalamin@gmail.com}",
])
AFFILIATION = "\n".join([
    # Postal addresses, which the guide asks for by name. Read from each
    # university's own location page: Daffodil Smart City is the campus DIU
    # publishes, and 2801 S. University Ave. is UALR's.
    r"\affiliation[diu]{organization={Department of Software Engineering, "
    r"Daffodil International University}, addressline={Daffodil Smart City, "
    r"Birulia, Savar}, city={Dhaka}, postcode={1216}, country={Bangladesh}}",
    r"\affiliation[ualr]{organization={Department of Computer and Information "
    r"Science, University of Arkansas at Little Rock}, "
    r"addressline={2801 S. University Avenue}, city={Little Rock}, "
    r"postcode={AR 72204}, country={USA}}",
])
CORRESPONDING = (r"\cortext[cor1]{Corresponding author: "
                 r"mozahid2305341228@diu.edu.bd}")

# Figures in the order the manuscript cites them. Fig. N in the text maps to the
# Nth entry here, so this list and the text must stay in step.
FIGURES = [
    ("fig_methodology.pdf", "fig:methodology",
     "Study design. All 373 GLENDA pathology frames, each with its expert "
     "mask outlined, are paired with 373 no-pathology frames drawn "
     "round-robin over 27 segment folders; stripping the segment suffix "
     "makes those 27 folders 20 recordings, and the 746 frames come from 122 "
     "surgeries in all. Training augmentation is applied to training frames "
     "only, as shown; validation and test frames are resized and normalised "
     "and nothing more. Partitioning is \\texttt{StratifiedGroupKFold} with "
     "five folds grouped by surgery, with a group-wise inner split for early "
     "stopping, so every frame is predicted once by a model that never saw "
     "its surgery. The same 15 fits are read out twice on the classification "
     "side, pooled and within fold, because pooling assumes a comparability "
     "between fold models that we do not verify."),
    ("fig_dataset_folds.pdf", "fig:folds",
     "Fold composition. Each bar is one cross-validation fold, split into "
     "endometriosis and no-pathology frames, with the pathology share and the "
     "number of surgeries above it. Because whole surgeries are kept together, "
     "prevalence varies from 37.8\\% to 66.4\\%, which is why ROC-AUC rather than "
     "accuracy is compared across folds."),
    ("fig_confusion_pooled.pdf", "fig:confusion",
     "Pooled out-of-fold confusion matrices over all 746 frames, each predicted by "
     "the model that never saw its surgery. Cell shading is the row-normalised "
     "share; counts are given inside each cell."),
    ("fig_cv_auc.pdf", "fig:cvauc",
     "Classification performance per architecture. Small dots are the five "
     "fold-level AUCs, the open diamond is the earlier single-split estimate, and "
     "the filled marker with its bar is the pooled out-of-fold AUC with a 95\\% "
     "surgery-level bootstrap interval."),
    ("fig_roc_pooled.pdf", "fig:roc",
     "Pooled out-of-fold ROC curves. Each curve aggregates the predictions of the "
     "five fold models, so every frame contributes once, scored by a model blind "
     "to its surgery. Intervals in the legend resample surgeries."),
    ("fig_localization.pdf", "fig:localization",
     "Agreement between each saliency map and the expert lesion mask, over all 373 "
     "out-of-fold pathology frames. The vertical tick on each bar is that method's "
     "own area-matched random floor; the dashed line is a centred Gaussian "
     "baseline and the dotted line the chance level for the Pointing Game."),
    ("fig_overlays.jpg", "fig:overlays",
     "Qualitative comparison on the best, median and worst frames of "
     "EfficientNet-B0's IoU distribution over all 373 pathology frames "
     "(0.69, 0.10 and 0.00). Columns: the frame with the expert mask, "
     "Grad-CAM for each architecture, and attention rollout for ViT-B/16. "
     "Every map is produced by the fold model that never saw that frame's "
     "surgery, so these are the same models and the same computation behind "
     "Tables 5 to 7. The three rows show what the distribution contains "
     "rather than what it can do at its best: both CNNs sit on the lesion in "
     "the first, land beside it in the second, and attend to the instrument "
     "and surrounding tissue in the third, while ViT-B/16 is diffuse in all "
     "three under either explanation method."),
    ("fig_error_clusters.pdf", "fig:errors",
     "Per-surgery error rate for the twelve hardest surgeries among those "
     "contributing at least five frames. Errors concentrate in particular "
     "recordings rather than spreading across the dataset."),
]

# "Fig. N" as the markdown writes it, mapped to a label. Kept explicit rather
# than read off the position in FIGURES, so that moving an entry in that list
# cannot silently repoint every cross-reference.
FIGURE_NUMBER = {"1": "fig:methodology", "2": "fig:folds",
                 "3": "fig:confusion", "4": "fig:cvauc", "5": "fig:roc",
                 "6": "fig:localization", "7": "fig:overlays",
                 "8": "fig:errors"}

SECTION_LABELS = {
    "02_introduction": "sec:intro",
    "03_related_work": "sec:related",
    "04_methodology": "sec:method",
    "05_results": "sec:results",
    "06_discussion": "sec:discussion",
    "07_limitations": "sec:limitations",
    "08_conclusion": "sec:conclusion",
}

# "Section 4.4" and the like, written before the subsections had labels. Both
# dicts follow the order of the subsections in 05_results.md; adding one there
# shifts every number after it, so these are the two places to update.
# A literal "~" in the markdown is escaped to 	extasciitilde{} before these
# patterns run, which silently stopped "Section~4.6" being a cross-reference and
# printed the tilde instead. Matching both spellings costs nothing and removes a
# defect that neither the build nor the checkers would have reported.
SECTION_PREFIX = r"Section(?:~|\\textasciitilde\{\})?"

SUBSECTION_REFS = {
    "3.1": "sec:dataset", "3.2": "sec:grouping", "3.3": "sec:models",
    "3.4": "sec:evaluation", "3.5": "sec:statistics", "3.6": "sec:explainability",
    "3.7": "sec:reproducibility",
    "4.1": "sec:classification", "4.2": "sec:differ", "4.3": "sec:aggregation",
    "4.4": "sec:protocol", "4.5": "sec:explanation", "4.6": "sec:errors",
}
SUBSECTION_LABELS = {
    "Dataset": "sec:dataset",
    "Grouping and partitioning": "sec:grouping",
    "Models and training": "sec:models",
    "Evaluation": "sec:evaluation",
    "Statistical analysis": "sec:statistics",
    "Explainability": "sec:explainability",
    "Reproducibility": "sec:reproducibility",
    "Classification performance": "sec:classification",
    "Do the architectures differ?": "sec:differ",
    "Does the aggregation rule decide the answer?": "sec:aggregation",
    "Sensitivity to the protocol": "sec:protocol",
    "Explanation quality": "sec:explanation",
    "Where the errors concentrate": "sec:errors",
}

# "Section 3" in the text, in the order the sections appear
# Three declarations the journal wants inside the manuscript rather than in
# the submission form: the generative-AI statement "in a new section before the
# reference list", the CRediT statement under Article structure, and a data
# availability statement. They are unnumbered, which is why they are assembled
# here rather than written as another section file.
BACK_MATTER = "\n".join([
    "",
    r"\section*{Declaration of generative AI and AI-assisted technologies in "
    r"the manuscript preparation process}",
    "During the preparation of this work the authors used Claude (Anthropic) "
    "to write and review the analysis and figure code, to implement the "
    "statistical procedures described in Section~\\ref{sec:statistics}, and to "
    "draft and revise the manuscript text. All analyses were specified by the "
    "authors. Every number reported here is recomputed from the released "
    "prediction and saliency files by a script that fails the build on "
    "disagreement, and every reference was checked against Crossref. The "
    "authors reviewed and edited all output and take full responsibility for "
    "the content of the publication.",
    "",
    r"\section*{CRediT authorship contribution statement}",
    r"\textbf{Khorshed Alam Mozahid:} Conceptualization, Methodology, "
    "Software, Formal analysis, Investigation, Data curation, Visualization, "
    "Writing -- original draft, Writing -- review and editing. "
    r"\textbf{Abdullah Al Amin:} Conceptualization, Methodology, Validation, "
    "Supervision, Writing -- review and editing.",
    "",
    r"\section*{Declaration of competing interest}",
    "The authors declare that they have no known competing financial "
    "interests or personal relationships that could have appeared to "
    "influence the work reported in this paper.",
    "",
    r"\section*{Data availability}",
    "GLENDA v1.5 is distributed by its maintainers at ITEC, University of "
    "Klagenfurt, on request. The dataset-construction script, the split "
    "manifest with its fold-assignment hash, the per-image out-of-fold "
    "predictions, the per-image saliency scores, and every analysis and figure "
    "script are archived at \\url{https://doi.org/10.5281/zenodo.24660995} and "
    "developed at \\url{github.com/Mozahid-DIU/Endometriosis}, under the MIT "
    "licence. We do not redistribute GLENDA itself.",
    "",
    r"\section*{Funding}",
    "This research did not receive any specific grant from funding agencies "
    "in the public, commercial, or not-for-profit sectors.",
    "",
])

SECTION_ORDER = ["sec:intro", "sec:related", "sec:method", "sec:results",
                 "sec:discussion", "sec:limitations", "sec:conclusion"]

# Filled by scan_tables() before conversion: the number the markdown gave a table
# ("1", "4a") mapped to its LaTeX label. LaTeX renumbers 4a/4b as 4 and 5, which is
# the point of referencing them rather than writing the number by hand.
TABLE_LABELS: dict[str, str] = {}

TABLE_CAPTION = re.compile(r"^\*\*Table\s+(\d+[ab]?)\.\*\*\s*(.*)$", re.DOTALL)


def scan_tables(md: str) -> None:
    for number in re.findall(r"^\*\*Table\s+(\d+[ab]?)\.\*\*", md, re.M):
        TABLE_LABELS[number] = "tab:" + number


SUPERSCRIPT = {"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
               "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9", "⁻": "-"}

# pdfLaTeX stops on a character it has no definition for, so every non-ASCII
# character the prose can contain needs an entry here. Revision tools are the
# usual source of new ones: they replace straight quotes with curly ones and
# hyphens with dashes, so those are covered even though the draft has none.
UNICODE = {
    "–": "--", "—": "---", "−": r"$-$", "‑": "-", "…": r"\ldots{}",
    "×": r"$\times$", "±": r"$\pm$", "≤": r"$\leq$", "≥": r"$\geq$",
    "≈": r"$\approx$", "≠": r"$\neq$", "·": r"$\cdot$",
    "σ": r"$\sigma$", "μ": r"$\mu$", "α": r"$\alpha$", "β": r"$\beta$",
    "Δ": r"$\Delta$", "°": r"$^{\circ}$",
    "‘": "`", "’": "'", "“": "``", "”": "''",
    " ": " ", " ": r"\,", "​": "",
    "™": r"\texttrademark{}", "©": r"\textcopyright{}", "€": r"\texteuro{}",
}


def escape(text: str) -> str:
    """LaTeX-special characters, leaving our own markup alone."""
    text = text.replace("\\", r"\textbackslash{}")
    for ch in ("&", "%", "$", "#", "_", "{", "}"):
        text = text.replace(ch, "\\" + ch)
    text = text.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")
    # scientific notation before the character table, so 10^-5 stays one expression
    text = re.sub(r"10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
                  lambda m: "$10^{" + "".join(SUPERSCRIPT[c] for c in m.group(1)) + "}$",
                  text)
    for ch, replacement in UNICODE.items():
        text = text.replace(ch, replacement)
    return text


CITATION_RUN = re.compile(r"\[(ref_[a-z0-9_]+)\](?:,?\s*\[(ref_[a-z0-9_]+)\])*")


def inline(text: str) -> str:
    """Markdown emphasis, code and citations.

    Citations are pulled out before escaping: escape() turns `ref_a1` into
    `ref\\_a1`, which no longer looks like a citation key.
    """
    stash: list[str] = []

    def park(match: re.Match) -> str:
        keys = re.findall(r"ref_[a-z0-9_]+", match.group(0))
        stash.append(r"\cite{" + ",".join(keys) + "}")
        return f"\x00CITE{len(stash) - 1}\x00"

    text = CITATION_RUN.sub(park, text)

    def park_url(match: re.Match) -> str:
        """A code span holding a URL is set with url, not texttt.

        texttt will not break a line, so the repository URL ran 37pt into the
        margin; url breaks at the slashes. Parked before escape() for the same
        reason citations are: url sets its argument verbatim, so an escaped
        underscore would print its backslash.
        """
        stash.append(r"\url{" + match.group(1) + "}")
        return f"\x00CITE{len(stash) - 1}\x00"

    text = re.sub(r"`((?:https?://|www\.|[\w.-]+\.[a-z]{2,}/)[^`]*)`", park_url, text)
    text = escape(text)
    text = re.sub(r"`([^`]+)`", lambda m: r"\texttt{" + m.group(1) + "}", text)
    # Non-greedy rather than [^*]+, because bold runs contain emphasis: a cell
    # reading **+0.022 [...], *p* = 0.0048** matched neither pattern cleanly and
    # left stray asterisks in the table. The emphasis pass below then handles the
    # inner *p* inside the \textbf{} this produced.
    text = re.sub(r"\*\*(.+?)\*\*", lambda m: r"\textbf{" + m.group(1) + "}", text)
    text = re.sub(r"\*([^*]+)\*", lambda m: r"\emph{" + m.group(1) + "}", text)
    text = re.sub(r"\x00CITE(\d+)\x00", lambda m: stash[int(m.group(1))], text)
    text = re.sub(r"Fig\.(?:~|\\textasciitilde\{\})?\s*(\d)",
                  lambda m: (r"Fig.~\ref{" + FIGURE_NUMBER[m.group(1)] + "}"
                             if m.group(1) in FIGURE_NUMBER else m.group(0)), text)
    def subsection(match: re.Match) -> str:
        """An unknown number is left alone and reported.

        Falling back to a default label was worse than doing nothing: a
        reference to Section 3.4 silently became a reference to Section 4, and
        the PDF read correctly enough that nobody would question it.
        """
        number = match.group(1)
        if number not in SUBSECTION_REFS:
            print(f"  WARNING: 'Section {number}' matches no subsection; left as text")
            return match.group(0)
        return r"Section~\ref{" + SUBSECTION_REFS[number] + "}"

    text = re.sub(SECTION_PREFIX + r"\s*(\d\.\d)", subsection, text)
    text = re.sub(SECTION_PREFIX + r"\s*(\d)(?![\d.])",
                  lambda m: (r"Section~\ref{" + SECTION_ORDER[int(m.group(1)) - 1] + "}"
                             if 1 <= int(m.group(1)) <= len(SECTION_ORDER) else m.group(0)),
                  text)
    # "Tables 2 and 4" first: the singular pattern below would not match the
    # plural, and the reference would have stayed a bare number in the PDF.
    def plural(match: re.Match) -> str:
        a, b = match.group(1), match.group(2)
        if a not in TABLE_LABELS or b not in TABLE_LABELS:
            return match.group(0)
        return (r"Tables~\ref{" + TABLE_LABELS[a] + r"} and~\ref{"
                + TABLE_LABELS[b] + "}")

    text = re.sub(r"Tables~?\s*(\d+[ab]?)\s+and\s+(\d+[ab]?)", plural, text)
    text = re.sub(r"Table~?\s*(\d+[ab]?)",
                  lambda m: (r"Table~\ref{" + TABLE_LABELS[m.group(1)] + "}"
                             if m.group(1) in TABLE_LABELS else m.group(0)), text)
    return text


def table(lines: list[str], number: str | None = None,
          caption: str | None = None) -> str:
    """A markdown pipe table becomes a booktabs tabular.

    The caption travels separately because in the markdown it is the paragraph
    above the table, which LaTeX wants inside the float instead.
    """
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lines]
    rows = [r for r in rows if not all(set(c) <= set("-: ") for c in r)]
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    spec = "l" + "c" * (width - 1)

    out = [r"\begin{table}[t]", r"\centering"]
    if caption:
        out.append(r"\caption{" + inline(caption) + "}")
    if number:
        out.append(r"\label{" + TABLE_LABELS[number] + "}")
    # Several of these tables are wider than the text block, and a tabular that
    # overruns is silently clipped by the PDF viewer - whole columns disappeared
    # from Tables 1, 2, 3 and 5. The \ifdim guard shrinks only what is too wide,
    # so narrow tables are not blown up to fill the line.
    out += [r"\small", r"\setlength{\tabcolsep}{4pt}",
            r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%",
            r"\begin{tabular}{" + spec + "}", r"\toprule"]
    out.append(" & ".join(inline(c) for c in rows[0]) + r" \\")
    out.append(r"\midrule")
    for row in rows[1:]:
        # a row whose only content is in the first cell is a sub-heading
        if row[0] and not any(row[1:]):
            out.append(r"\addlinespace")
            out.append(r"\multicolumn{" + str(width) + "}{l}{" + inline(row[0]) + r"} \\")
        else:
            out.append(" & ".join(inline(c) for c in row) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(out)


def submission_name(index: int, filename: str) -> str:
    """What a figure is called in the manuscript: Figure_1, Figure_2, ...

    results/ keeps names that say what each figure is, because that is where
    they are made and read. The copies that travel with the paper are
    numbered, which is what the journal asks for and what the editor and
    typesetter refer to - and it stops a reader holding fig_localization.pdf
    having to work out that it is Figure 6.
    """
    return f"Figure_{index + 1}{Path(filename).suffix}"


def figure(index: int, entry: tuple[str, str, str]) -> str:
    filename, label, caption = entry
    return "\n".join([
        r"\begin{figure}[htbp]", r"\centering",
        r"\includegraphics[width=\linewidth]{figures/"
        + submission_name(index, filename) + "}",
        r"\caption{" + caption + "}", r"\label{" + label + "}",
        r"\end{figure}", ""])


def place_figures(body: str) -> tuple[str, int]:
    """Put each figure just after the paragraph that first refers to it.

    All seven used to be emitted together at the end of the Results section.
    That is more floats than LaTeX will hold, so it deferred four of them to the
    end of the document and they came out after the bibliography. Figures keep
    the order of FIGURES, so the numbers LaTeX assigns still match the ones the
    markdown writes, and none is placed before its first mention.
    """
    # The numbers LaTeX assigns come from this order; the numbers the prose
    # writes come from FIGURE_NUMBER. Nothing keeps the two in step on their
    # own, and a figure inserted at the front silently shifts every reference.
    for i, entry in enumerate(FIGURES):
        expected = FIGURE_NUMBER.get(str(i + 1))
        if expected != entry[1]:
            raise SystemExit(
                f"FIGURES has {entry[1]} in position {i + 1}, but FIGURE_NUMBER "
                f"maps 'Fig. {i + 1}' to {expected}: every later reference "
                "would point at the wrong figure")

    lines = body.split("\n")
    insertions: list[tuple[int, str]] = []
    previous = -1
    for index, entry in enumerate(FIGURES):
        marker = "\\ref{" + entry[1] + "}"
        cited = next((i for i, line in enumerate(lines) if marker in line), None)
        if cited is None:
            print(f"  WARNING: {entry[1]} is never referred to in the text")
            cited = len(lines) - 1
        previous = max(cited, previous + 1)
        insertions.append((previous, figure(index, entry)))
    for index, block in reversed(insertions):
        lines.insert(index + 1, block)
    return "\n".join(lines), len(insertions)


LIST_MARKER = re.compile(r"^(\d+\.|[-*])\s+")


def convert(md: str) -> str:
    out: list[str] = []
    buffer: list[str] = []
    table_lines: list[str] = []
    item: list[str] = []
    pending_caption: list[tuple[str, str]] = []
    item_env = ""

    def flush_item() -> None:
        """A list item can run over several indented lines, and the bold often spans
        the break, so the lines are joined before any inline conversion."""
        nonlocal item_env
        if item:
            out.append("\\begin{" + item_env + "}\\item " + inline(" ".join(item)) +
                       "\\end{" + item_env + "}")
            item.clear()
            item_env = ""

    def flush_paragraph() -> None:
        if not buffer:
            return
        text = " ".join(buffer)
        buffer.clear()
        caption = TABLE_CAPTION.match(text)
        if caption:                                # belongs inside the float below
            pending_caption.append((caption.group(1), caption.group(2)))
            return
        out.append(inline(text))
        out.append("")

    def flush_table() -> None:
        if not table_lines:
            return
        number, caption = pending_caption.pop(0) if pending_caption else (None, None)
        out.append(table(table_lines, number, caption))
        table_lines.clear()

    for line in md.splitlines():
        stripped = line.strip()
        indented = line[:1].isspace()

        if stripped.startswith("|"):
            flush_item()
            flush_paragraph()
            table_lines.append(line)
            continue
        flush_table()

        if item_env and stripped and indented and not LIST_MARKER.match(stripped):
            item.append(stripped)                  # continuation of the current item
            continue

        if not stripped:
            flush_item()
            flush_paragraph()
        elif stripped.startswith("### "):
            flush_item()
            flush_paragraph()
            heading = stripped[4:]
            out.append(r"\subsection{" + inline(heading) + "}")
            if heading in SUBSECTION_LABELS:
                out.append(r"\label{" + SUBSECTION_LABELS[heading] + "}")
            out.append("")
        elif stripped.startswith("## "):
            flush_item()
            flush_paragraph()                      # the section title is set by caller
        elif LIST_MARKER.match(stripped):
            flush_item()
            flush_paragraph()
            item_env = "enumerate" if stripped[0].isdigit() else "itemize"
            item.append(LIST_MARKER.sub("", stripped))
        elif stripped.startswith(">"):
            continue                               # the draft banner
        else:
            buffer.append(stripped)

    flush_item()
    flush_paragraph()
    flush_table()
    for number, caption in pending_caption:        # a caption with no table under it
        print(f"  WARNING: caption for Table {number} has no table under it")
        out.append(r"\textbf{Table " + number + ".} " + inline(caption))
        out.append("")
    return "\n".join(out)


def merge_lists(text: str) -> str:
    """Consecutive one-item lists become a single list."""
    for env in ("itemize", "enumerate"):
        text = text.replace("\\end{" + env + "}\n\\begin{" + env + "}", "")
    return text


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "figures").mkdir(exist_ok=True)

    # Table numbers must be known before any section is converted, because the
    # Results prose references Table 2 several paragraphs before the table itself.
    for path in sorted(SECTIONS.glob("*.md")):
        scan_tables(path.read_text(encoding="utf-8"))

    abstract_md = (SECTIONS / "01_abstract.md").read_text(encoding="utf-8")
    body = re.sub(r"^##.*$", "", abstract_md, flags=re.M)
    keywords = ""
    if "**Keywords:**" in body:
        body, _, keywords = body.partition("**Keywords:**")
    abstract = convert(body).strip()
    keywords_tex = " \\sep ".join(k.strip() for k in keywords.replace("\n", " ").split(";") if k.strip())

    parts = [
        r"\documentclass[preprint,12pt]{elsarticle}",
        # T1 is not cosmetic: without it the comma-below accents in Bļizņuks set
        # as separate commas, and the bibliography carries several such names.
        r"\usepackage[T1]{fontenc}",
        # Without a scalable T1 Computer Modern, fontenc sends MiKTeX to
        # generate 600 dpi PK bitmaps instead: 124 Type3 fonts in the PDF and
        # body text that prints visibly fuzzy. lmodern supplies the outlines.
        r"\usepackage{lmodern}",
        r"\usepackage{graphicx}", r"\usepackage{booktabs}", r"\usepackage{amsmath}",
        r"\usepackage[hidelinks]{hyperref}",
        # Six paragraphs ran a few points into the margin because a line had no
        # legal break. This lets TeX stretch the interword space further before
        # it gives up and overflows, which is less visible than the overflow.
        r"\emergencystretch=3em",
        # LaTeX's defaults refuse a page that is mostly float, and a figure it
        # refuses is pushed to the end of the document - which is how four of
        # them ended up after the bibliography. These let it place a float where
        # the text asks for one.
        r"\setcounter{topnumber}{3}", r"\setcounter{bottomnumber}{2}",
        r"\setcounter{totalnumber}{5}",
        r"\renewcommand{\topfraction}{0.9}", r"\renewcommand{\bottomfraction}{0.9}",
        r"\renewcommand{\textfraction}{0.05}", r"\renewcommand{\floatpagefraction}{0.7}",
        r"\journal{Biomedical Signal Processing and Control}",
        "", r"\begin{document}", r"\begin{frontmatter}",
        r"\title{" + escape(TITLE) + "}",
        AUTHOR, AFFILIATION, CORRESPONDING, "",
        r"\begin{abstract}", abstract, r"\end{abstract}", "",
        r"\begin{keyword}", keywords_tex, r"\end{keyword}",
        r"\end{frontmatter}", "",
    ]

    body: list[str] = []
    for path in sorted(SECTIONS.glob("*.md")):
        if path.stem == "01_abstract":
            continue
        md = path.read_text(encoding="utf-8")
        heading = re.search(r"^##\s+(.+)$", md, re.M)
        body.append(r"\section{" + inline(heading.group(1)) + "}" if heading else "")
        if path.stem in SECTION_LABELS:
            body.append(r"\label{" + SECTION_LABELS[path.stem] + "}")
        body.append("")
        body.append(merge_lists(convert(md)))

    placed, figures_placed = place_figures("\n".join(body))
    parts.append(placed)

    parts += [BACK_MATTER, r"\bibliographystyle{elsarticle-num}",
              r"\bibliography{references}", r"\end{document}", ""]

    (OUT_DIR / "main.tex").write_text("\n".join(parts), encoding="utf-8")
    shutil.copy(ROOT / "paper" / "references.bib", OUT_DIR / "references.bib")
    wanted = {submission_name(i, filename)
              for i, (filename, _, _) in enumerate(FIGURES)}
    for i, (filename, _, _) in enumerate(FIGURES):
        src = RESULTS / filename
        if src.exists():
            shutil.copy(src, OUT_DIR / "figures" / submission_name(i, filename))
        else:
            print(f"  WARNING: {filename} is missing from results/")
    # Anything else here is from an earlier build - a figure that was renamed or
    # changed format. LaTeX ignores it, but it still travels in the upload.
    for stale in sorted(p for p in (OUT_DIR / "figures").iterdir()
                        if p.is_file() and p.name not in wanted):
        stale.unlink()
        print(f"  removed stale figure {stale.name}")

    tex = (OUT_DIR / "main.tex").read_text(encoding="utf-8")
    print(f"wrote {(OUT_DIR / 'main.tex').relative_to(ROOT)}")
    print(f"  {len(tex.splitlines())} lines, {figures_placed} figures, "
          f"{tex.count(chr(92) + 'cite{')} citation commands, "
          f"{tex.count(chr(92) + 'begin{tabular}')} tables")
    print(f"  figures copied to {(OUT_DIR / 'figures').relative_to(ROOT)}")

    # A character with no LaTeX definition stops the compile with an error that
    # names a line number and nothing else, so it is worth catching here instead.
    stray = sorted({ch for ch in tex if ord(ch) > 127})
    if stray:
        print("\n  WARNING: characters pdfLaTeX will not understand, "
              "add them to UNICODE in this script:")
        for ch in stray:
            line = next(n for n, l in enumerate(tex.splitlines(), 1) if ch in l)
            print(f"    U+{ord(ch):04X}  first on line {line}")
    # Printed unconditionally until the block was filled in, which made it
    # something to scroll past rather than read. A reminder that fires when
    # there is nothing to remind about trains you to ignore the next one.
    placeholders = [word for word in ("FIRST LAST", "DEPARTMENT", "INSTITUTION",
                                      "CITY", "COUNTRY", "EMAIL") if word in tex]
    if placeholders:
        print("\n  Author block still has placeholders: "
              + ", ".join(placeholders))


if __name__ == "__main__":
    main()
