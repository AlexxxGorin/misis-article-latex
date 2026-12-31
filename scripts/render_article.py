#!/usr/bin/env python3
"""Render the reviewed Markdown manuscript into the MISiS LaTeX template."""

from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "article.md"
TARGET = ROOT / "article.tex"

REF_KEYS = [
    "pfeiffer2020mad",
    "csaki2023efficiently",
    "adelani2023sib",
    "wendler2024llamas",
    "aghajanyan2020intrinsic",
    "hu2021lora",
    "hameed2024rosa",
    "alabi2024hidden",
    "africa2025meta",
    "podolskiy2025gamayun",
    "izmaylov2023rubert",
    "beresnev2023chatbots",
    "gorinllamaqwen",
    "qwen3base",
    "qwen2025",
    "sib200dataset",
    "wikimedia2023tt",
    "gorintatarlora",
]


def escape_tex(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return re.sub(r"[\\&%#_{}]", lambda m: replacements[m.group()], value)


def inline(value: str) -> str:
    protected: list[str] = []

    def hold(latex: str) -> str:
        protected.append(latex)
        return f"\u00a7{len(protected) - 1}\u00a7"

    value = re.sub(r"\$[^$]+\$", lambda m: hold(m.group()), value)
    value = re.sub(
        r"\[(\d+), табл\. (\d+)\]",
        lambda m: hold(rf"\cite[табл.~{m.group(2)}]{{{REF_KEYS[int(m.group(1)) - 1]}}}"),
        value,
    )
    value = re.sub(
        r"\[(\d+)–(\d+)\]",
        lambda m: hold(
            r"\cite{" + ",".join(REF_KEYS[n - 1] for n in range(int(m.group(1)), int(m.group(2)) + 1)) + "}"
        ),
        value,
    )
    value = re.sub(
        r"\[(\d+)\]",
        lambda m: hold(r"\cite{" + REF_KEYS[int(m.group(1)) - 1] + "}"),
        value,
    )
    value = re.sub(r"\*([^*]+)\*", lambda m: hold(r"\emph{" + escape_tex(m.group(1)) + "}"), value)
    value = escape_tex(value)
    return re.sub(r"\u00a7(\d+)\u00a7", lambda m: protected[int(m.group(1))], value)


def reference(entry: str) -> str:
    """Keep identifiers printable and make URLs, DOI and EDN clickable."""
    if link := re.search(r"https?://\S+", entry):
        return (escape_tex(entry[:link.start()]) + r"\url{" + link.group() + "}"
                + escape_tex(entry[link.end():]))
    if doi := re.search(r"DOI (10\.\S+)\.$", entry):
        key = doi.group(1)
        return (escape_tex(entry[:doi.start()]) + r"DOI \href{https://doi.org/"
                + key + r"}{\nolinkurl{" + key + "}}.")
    if edn := re.search(r"EDN ([A-Z]{6})\.$", entry):
        key = edn.group(1)
        return (escape_tex(entry[:edn.start()]) + r"EDN~\href{https://elibrary.ru/"
                + key.lower() + "}{" + key + "}.")
    return escape_tex(entry)


def render(source: str) -> str:
    text, bibliography = source.split("## Литература\n", maxsplit=1)
    lines = text.splitlines()
    title = lines[0].removeprefix("# ").strip()
    author, affiliation, email = [part.strip() for part in lines[2].split("·")]
    supervisor = lines[4].strip()
    abstract = text.split("## Аннотация\n", maxsplit=1)[1].split("**Ключевые слова:**", maxsplit=1)[0].strip()
    keywords = text.split("**Ключевые слова:**", maxsplit=1)[1].split("\n", maxsplit=1)[0].strip().rstrip(".")
    body = text.split("## 1. Введение\n", maxsplit=1)[1]

    output = [
        "% Generated from article.md by scripts/render_article.py. Edit article.md.",
        r"\documentclass{misisarticle}",
        r"\usepackage{needspace,placeins,cite}",
        r"\usepackage[nospread]{flushend}",
        # Use a literal range dash even when the font has no TeX ligatures.
        r"\renewcommand{\citedash}{\hbox{–}}",
        r"\IfFontExistsTF{Times New Roman}{}{",
        r"  \setmainfont{Liberation Serif}",
        r"  \let\cyrillicfont\relax",
        r"  \let\cyrillicfontsf\relax",
        r"  \let\cyrillicfonttt\relax",
        r"  \newfontfamily\cyrillicfont{Liberation Serif}",
        r"  \newfontfamily\cyrillicfontsf{Liberation Sans}",
        r"  \newfontfamily\cyrillicfonttt{Liberation Mono}",
        r"}",
        r"\grnti{28.23.37, 16.31.21}",
        r"\asjc{1702, 1706}",
        r"\oecd{1.2}",
        r"\title{" + escape_tex(title).replace(" на ", " на~") + "}",
        r"\misisauthor{" + escape_tex(author).replace(" ", "~") + "}{" + escape_tex(affiliation) + "}{Москва, Россия}{" + escape_tex(email) + "}",
        r"\abstract{" + inline(abstract) + "}",
        r"\keywords{" + inline(keywords.replace(";", ",")) + "}",
        r"\begin{document}",
        r"\maketitle", r"\raggedbottom",
        r"\noindent\emph{" + escape_tex(supervisor) + r"}\par",
        r"\section{Введение}",
    ]

    table_caption = None
    for paragraph in body.strip().split("\n\n"):
        paragraph = paragraph.strip()
        if paragraph.startswith("## "):
            heading = re.sub(r"^## \d+\. ", "", paragraph)
            output.extend(["", r"\section{" + escape_tex(heading) + "}"])
        elif paragraph.startswith("### "):
            heading = re.sub(r"^### \d+\.\d+\. ", "", paragraph)
            output.extend(["", r"\subsection{" + escape_tex(heading) + "}"])
        elif paragraph == "<!-- float-barrier -->":
            output.extend(["", r"\FloatBarrier"])
        elif caption := re.fullmatch(r"<!-- table: (.+) -->", paragraph):
            table_caption = caption[1]
        elif paragraph.startswith("|"):
            rows = [[cell.strip() for cell in line.strip().strip("|").split("|")]
                    for line in paragraph.splitlines()]
            header, separator, *body_rows = rows
            if table_caption is None or len(header) != len(separator) or any(
                len(row) != len(header) for row in body_rows
            ):
                raise ValueError("Invalid article table")
            env = "table" if header[0] == "Вариант" and len(header) == 4 else "table*"
            output.extend(["", r"\begin{" + env + "}[!ht]", r"  \centering",
                           r"  \caption{" + inline(table_caption) + "}",
                           r"  \begin{tabular}{l" + "c" * (len(header)-1) + "}", r"    \toprule",
                           "    " + " & ".join(map(inline, header)) + r" \\", r"    \midrule"])
            output.extend("    " + " & ".join(map(inline, row)) + r" \\" for row in body_rows)
            output.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{" + env + "}"])
            table_caption = None
        elif paragraph.startswith("$$\n") and paragraph.endswith("\n$$"):
            output.extend(["", r"\begin{equation}", paragraph[3:-3], r"\end{equation}"])
        elif figure := re.fullmatch(r"!\[([^\]\n]+)\]\((figures/[\w-]+\.png)\)", paragraph):
            caption, path = figure.groups()
            output.extend([
                "",
                r"\begin{figure*}[!t]",
                r"  \centering",
                r"  \includegraphics[width=\textwidth]{" + path + "}",
                r"  \caption{" + inline(caption) + "}",
                r"\end{figure*}",
            ])
        else:
            output.extend(["", inline(paragraph.replace("\n", " "))])

    refs = re.findall(r"^(\d+)\. (.+)$", bibliography, re.MULTILINE)
    if len(refs) != len(REF_KEYS):
        raise ValueError(f"Expected {len(REF_KEYS)} references, found {len(refs)}")
    output.extend(["", r"\Needspace{7\baselineskip}", r"\renewcommand{\refname}{ЛИТЕРАТУРА}", r"\begin{thebibliography}{99}", r"\raggedright", r"\interlinepenalty=10000"])
    for expected, (index, entry) in enumerate(refs, start=1):
        if int(index) != expected:
            raise ValueError(f"Reference numbering jumps at {index}")
        output.append(r"\bibitem{" + REF_KEYS[expected - 1] + "} " + reference(entry))
    output.extend([r"\end{thebibliography}", r"\end{document}", ""])
    return "\n".join(output)


if __name__ == "__main__":
    TARGET.write_text(render(SOURCE.read_text(encoding="utf-8")), encoding="utf-8")
    print(TARGET)
