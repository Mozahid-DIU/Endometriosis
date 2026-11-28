"""Write the Highlights file the journal requires, and refuse to write a bad one.

Biomedical Signal Processing and Control asks for 3 to 5 bullet points, each at
most 85 characters including spaces, submitted as a separate editable file with
"highlights" in its name. The limit is the kind of thing that is easy to breach
by one character while editing and awkward to discover at the submission form,
so the count is enforced here rather than trusted.

Writes both .docx (what the submission system wants) and .md (so the text is
diffable in the repository alongside the paper).
"""

from __future__ import annotations

import sys
from pathlib import Path

from docx import Document

REPO = Path(__file__).resolve().parent.parent
OUT_DOCX = REPO / "paper" / "highlights.docx"
OUT_MD = REPO / "paper" / "highlights.md"

MAX_CHARACTERS = 85
MIN_BULLETS, MAX_BULLETS = 3, 5

# Ordered as the paper argues: the central finding first, then the evidence
# that makes it, then the protocol result that limits what any of it means.
HIGHLIGHTS = [
    "Discrimination and explanation quality rank the three architectures differently",
    "EfficientNet-B0 alone beats a centre-of-image prior; ViT-B/16 Grad-CAM is at chance",
    "Attention rollout scores below an area-matched random region of the same size",
    "Pooled and within-fold AUC disagree on which architecture difference holds",
    "Grouping GLENDA frames by segment, not recording, leaks enough to reorder models",
]


def main() -> None:
    problems = []
    if not MIN_BULLETS <= len(HIGHLIGHTS) <= MAX_BULLETS:
        problems.append(f"{len(HIGHLIGHTS)} bullets, the journal allows "
                        f"{MIN_BULLETS} to {MAX_BULLETS}")
    for i, line in enumerate(HIGHLIGHTS, 1):
        if len(line) > MAX_CHARACTERS:
            problems.append(f"bullet {i} is {len(line)} characters, "
                            f"{len(line) - MAX_CHARACTERS} over")
    if problems:
        for problem in problems:
            print(f"  {problem}")
        sys.exit("highlights not written")

    document = Document()
    document.add_paragraph("Highlights")
    for line in HIGHLIGHTS:
        document.add_paragraph(line, style="List Bullet")
    document.save(OUT_DOCX)

    OUT_MD.write_text("# Highlights\n\n"
                      + "".join(f"- {line}\n" for line in HIGHLIGHTS),
                      encoding="utf-8")

    print(f"wrote {OUT_DOCX.relative_to(REPO)} and {OUT_MD.relative_to(REPO)}")
    for i, line in enumerate(HIGHLIGHTS, 1):
        print(f"  {i}. [{len(line):2d}/{MAX_CHARACTERS}] {line}")


if __name__ == "__main__":
    main()
