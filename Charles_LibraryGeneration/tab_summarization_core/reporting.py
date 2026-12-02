from __future__ import annotations

import json
import os
import re
import subprocess
import time
from typing import Callable

from .retry_utils import call_with_retry


def fix_latex_formatting(text: str) -> str:
    unicode_replacements = {
        "≥": r"$\geq$",
        "≤": r"$\leq$",
        "±": r"$\pm$",
        "×": r"$\times$",
        "÷": r"$\div$",
        "∞": r"$\infty$",
        "α": r"$\alpha$",
        "β": r"$\beta$",
        "γ": r"$\gamma$",
        "δ": r"$\delta$",
        "μ": r"$\mu$",
        "π": r"$\pi$",
        "°": r"$^\circ$",
        "→": r"$\rightarrow$",
        "←": r"$\leftarrow$",
        "↑": r"$\uparrow$",
        "↓": r"$\downarrow$",
        "\u2018": "'",
        "\u2019": "'",
        "\u201C": '"',
        "\u201D": '"',
        "\u2013": "--",
        "\u2014": "---",
        "\u2026": r"\ldots",
        "℃": r"$^\circ$C",
        "℉": r"$^\circ$F",
    }
    for unicode_char, latex_replacement in unicode_replacements.items():
        text = text.replace(unicode_char, latex_replacement)

    text = re.sub(r"[\u2000-\u206F]", " ", text)
    text = re.sub(r"[\u2070-\u209F]", "", text)
    text = re.sub(r"[\u20A0-\u20CF]", "", text)
    text = re.sub(r"[\u2100-\u214F]", "", text)
    text = re.sub(r"[^\x00-\x7F]", "", text)

    text = re.sub(r"(?<!\\)_", r"\\_", text)
    text = re.sub(r"(?<!\\)&", r"\\&", text)
    text = re.sub(r"(?<!\\)%", r"\\%", text)
    text = re.sub(r"(?<!\\)#", r"\\#", text)
    text = re.sub(r"(?<!\\)\$", r"\\$", text)

    lines = text.split("\n")
    fixed_lines = []
    for line in lines:
        if len(line) > 80:
            words = line.split(" ")
            current_line = ""
            for word in words:
                if len(current_line + word) > 80:
                    if current_line:
                        fixed_lines.append(current_line.strip())
                    current_line = word + " "
                else:
                    current_line += word + " "
            if current_line.strip():
                fixed_lines.append(current_line.strip())
        else:
            fixed_lines.append(line)
    text = "\n".join(fixed_lines)

    stack = []
    corrected = []
    for part in re.split(r"(\\textit\{|\})", text):
        if part == r"\textit{":
            stack.append("{")
            corrected.append(part)
        elif part == "}":
            if stack:
                stack.pop()
            corrected.append(part)
        else:
            corrected.append(part)
    while stack:
        corrected.append("}")
        stack.pop()

    fixed = "".join(corrected)
    fixed = re.sub(r"\$[^$]*$", "", fixed)
    fixed = re.sub(r"\$([^$]+?)\$", r"\\textit{\1}", fixed)
    return fixed


def generate_latex_report(
    *,
    llm,
    gene_name: str,
    stitched_json: dict,
    target_words_per_section: int,
    enable_citations: bool,
    style_rule: str,
    conciseness_rule: str,
    summary_rule: str,
    summary_templates: dict,
    create_citation_prompt_suffix_fn: Callable[[bool], str],
    parse_citations_from_text_fn: Callable[[str, bool], tuple[str, list[str]]],
) -> str:
    stitched_str = json.dumps(stitched_json, indent=2)

    latex_rule = (
        "\n6. Every LaTeX macro (such as \\textit{}) must be properly closed. "
        "Do not leave any unclosed braces. Avoid long blocks of italic text; close italics after short phrases. "
        "NEVER use math mode ($...$) - use \\textit{...} for emphasis instead. "
        "Do not use special characters like &, %, #, or $ in the text. "
        "Avoid text overrunning the page margin. "
        "Do not use any mathematical equations or formulas."
    )

    latex_template = """\\documentclass{article}
\\usepackage[margin=1in]{geometry}
\\usepackage{hyperref}
\\usepackage{fancyhdr}
\\pagestyle{fancy}
\\fancyhead[R]{Generated on: %%TIMESTAMP%%}
\\title{A Comprehensive Review of the Gene \\textit{GENE_NAME_PLACEHOLDER}}
\\date{}

\\begin{document}
\\maketitle

\\begin{abstract}
[Insert ~200 word abstract based only on source JSON]
\\end{abstract}

\\section{Introduction}

\\section{Mutations}
  \\subsection{Mutation Landscape}

\\section{Ligandability}
  \\subsection{Structural Ligandability}
  \\subsection{Pharmacological Agents}
  \\subsection{Druggability Scores}

\\section{Signalling}
  \\subsection{Pathways}
  \\subsection{Interactome}

\\section{Disease Types}
  \\subsection{Cancer Types Association}

\\section{Experimental Tools}
  \\subsection{Chemical Probes}
  \\subsection{Cellular Biomarkers}
  \\subsection{Expression Systems}
  \\subsection{Biochemical End Points}
  \\subsection{Cell Line Annotations}

\\section{Features}
  \\subsection{Subcellular Locations}
  \\subsection{Protein Family Lineage}

\\section{Chemistry}
  \\subsection{Small Molecules Characterization}
  \\subsection{Publications}
  \\subsection{Chemical Space Exploration}

\\section{Overall Insight and Conclusion}

\\end{document}"""

    latex_template = latex_template.replace("GENE_NAME_PLACEHOLDER", gene_name)
    citation_suffix = create_citation_prompt_suffix_fn(enable_citations)
    latex_template = latex_template.replace("%%TIMESTAMP%%", time.strftime("%Y-%m-%d %H:%M:%S"))

    prompt = (
        style_rule
        + "\n"
        + conciseness_rule
        + "\n"
        + "Act as a domain-expert summariser but ONLY include information that are provided in the source data.\n"
        + summary_rule
        + "\n"
        + "### SOURCE DATA:\n"
        + f"{stitched_str}\n\n"
        + "### DOCUMENT SKELETON — follow *exactly*, no extra fields:\n\n"
        + latex_template
        + "\n\n"
        + "### Special instruction:\n"
        + "Replace the placeholder text '(≈200 words, JSON-only)' inside the abstract environment "
        + "with a ~200 word factual abstract summarizing the entire JSON."
        + "### Formatting rules (MUST obey):\n"
        + "1. **Do NOT** add numeric prefixes (\"1.\", \"2.\" …) – LaTeX auto-numbers.\n"
        + "2. Do NOT include author names, emails, affiliations, or dates.\n"
        + "3. Do NOT wrap the LaTeX in markdown fences.\n"
        + "4. Fill each section with narrative prose; no \\usepackage{lipsum}.\n"
        + "5. Provide quantitative context (counts, ranges, standout values) and only a "
        + "small number of important examples. No need to list every single drug, mutation, "
        + "amino acid, pathway, or cell line;\n"
        + "6. ABSOLUTELY do not add any outside information. Stricktly adhere to the provided data."
        + "7. When citations are enabled, place supporting references immediately at the end of each sentence they support. "
        + "Do not collect all references at the end of a full paragraph or section.\n"
        + latex_rule
        + "\n\n"
        + f"Target ≈{target_words_per_section} words per section."
        + citation_suffix
    )

    tex = call_with_retry(llm.invoke, prompt).content.strip()

    for page, pdata in summary_templates["Page Name"].items():
        for tab, tdata in pdata.get("tabs", {}).items():
            url_template = tdata.get("url")
            if not url_template:
                continue
            link = url_template.format(primary_acc=stitched_json.get("primary_acc", ""))
            normalized_tab = tab.replace("–", "-").upper()
            pattern = re.compile(r"\\subsection\{([^}]*)\}", re.IGNORECASE)

            def repl(match):
                title = match.group(1)
                normalized_title = title.replace("–", "-").upper().strip()
                if normalized_title == normalized_tab:
                    safe_title = title.replace("&", "\\&").replace("%", "\\%")
                    return f"\\subsection{{\\href{{{link}}}{{{safe_title}}}}}"
                return match.group(0)

            tex, n = pattern.subn(repl, tex)
            if n == 0:
                print(f"[WARN] No match for subsection (normalized): {tab}")

    if enable_citations:
        tex, pdf_citations_used = parse_citations_from_text_fn(tex, enable_citations)
        print(f"PDF Citations used: {pdf_citations_used}")

    tex = re.sub(r"^```(?:latex)?\s*\n", "", tex)
    tex = re.sub(r"\n```$", "", tex)
    tex = re.sub(r"\\usepackage\{lipsum.*?\}", "", tex)
    tex = fix_latex_formatting(tex)

    if r"\usepackage[margin=" not in tex:
        tex = tex.replace(r"\documentclass{article}", r"\documentclass{article}\n\usepackage[margin=1in]{geometry}")
    if r"\begin{document}" not in tex:
        tex = tex.replace(r"\usepackage[margin=1in]{geometry}", r"\usepackage[margin=1in]{geometry}\n\begin{document}")
    if r"\end{document}" not in tex:
        tex = tex.rstrip() + "\n\\end{document}"

    return tex.strip()


def compile_pdf(tex_path: str, output_dir: str) -> bool:
    tex_dir = os.path.dirname(tex_path)
    os.makedirs(tex_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    success = True
    for _ in (1, 2):
        result = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-output-directory", output_dir, tex_path],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode != 0:
            success = False
            break

    base = os.path.splitext(os.path.basename(tex_path))[0]
    pdf_path = os.path.join(output_dir, base + ".pdf")

    if success and os.path.exists(pdf_path):
        print(f"PDF successfully created: {pdf_path}")
        return True

    print(f"PDF creation failed for {tex_path}")
    return False
