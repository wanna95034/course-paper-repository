"""Export Markdown thesis (paper/paper.md) into the official SCAU course paper template (.docx / .pdf).

Preserves the exact South China Agricultural University cover page, emblem, and styling from
`paper/template_scau.docx`, fills cover metadata, renders structured headings (levels 1-4),
three-line academic tables with repeating headers, inline bold/italic/code/escaped-asterisk spans,
Unicode math typography (zero leaked LaTeX/Markdown syntax), 300-DPI figures, references,
and optionally exports a companion PDF via LibreOffice / Word COM / WPS COM.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
BUNDLED_TEMPLATE = PROJECT_ROOT / "paper" / "template_scau.docx"
FALLBACK_TEMPLATE = WORKSPACE_ROOT / "2 期末课程论文模版.docx"
DEFAULT_TEMPLATE = BUNDLED_TEMPLATE if BUNDLED_TEMPLATE.exists() else FALLBACK_TEMPLATE

# Sentinel tokens used to protect escaped characters during inline Markdown parsing
_STAR_SENTINEL = "\uE000"
_BACKTICK_SENTINEL = "\uE001"
_UNDERSCORE_SENTINEL = "\uE002"


def set_run_font(
    run,
    font_zh: str = "宋体",
    font_en: str = "Times New Roman",
    size_pt: float = 10.5,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor | None = None,
) -> None:
    run.font.name = font_en
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:eastAsia"), font_zh)
    rFonts.set(qn("w:ascii"), font_en)
    rFonts.set(qn("w:hAnsi"), font_en)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def set_three_line_table(table) -> None:
    """Apply clean academic three-line table borders, repeating header row, and cantSplit rows."""
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side, val, sz in [
        ("top", "single", "12"),
        ("bottom", "single", "12"),
        ("left", "none", "0"),
        ("right", "none", "0"),
        ("insideH", "none", "0"),
        ("insideV", "none", "0"),
    ]:
        b = OxmlElement(f"w:{side}")
        b.set(qn("w:val"), val)
        if sz != "0":
            b.set(qn("w:sz"), sz)
            b.set(qn("w:space"), "0")
            b.set(qn("w:color"), "1F2937")
        borders.append(b)
    tblPr.append(borders)

    # Prevent rows from splitting awkwardly across pages & repeat header row on multi-page tables
    for row_idx, row in enumerate(table.rows):
        trPr = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        trPr.append(cant_split)
        if row_idx == 0:
            tbl_header = OxmlElement("w:tblHeader")
            trPr.append(tbl_header)
            for cell in row.cells:
                tcPr = cell._tc.get_or_add_tcPr()
                tcBorders = OxmlElement("w:tcBorders")
                b = OxmlElement("w:bottom")
                b.set(qn("w:val"), "single")
                b.set(qn("w:sz"), "6")
                b.set(qn("w:space"), "0")
                b.set(qn("w:color"), "1F2937")
                tcBorders.append(b)
                tcPr.append(tcBorders)


def _replace_frac(expr: str) -> str:
    """Recursively convert \\frac{A}{B} into clean Unicode (A)/(B) or A/B."""
    while r"\frac{" in expr:
        idx = expr.find(r"\frac{")
        # Parse first balanced {...}
        i = idx + len(r"\frac")
        groups: list[str] = []
        ok = True
        for _ in range(2):
            if i >= len(expr) or expr[i] != "{":
                ok = False
                break
            depth = 0
            start = i + 1
            while i < len(expr):
                if expr[i] == "{":
                    depth += 1
                elif expr[i] == "}":
                    depth -= 1
                    if depth == 0:
                        groups.append(expr[start:i])
                        i += 1
                        break
                i += 1
            else:
                ok = False
                break
        if not ok or len(groups) != 2:
            break
        num, den = groups[0].strip(), groups[1].strip()
        num_s = f"({num})" if any(op in num for op in (" + ", " - ")) and not (num.startswith("(") and num.endswith(")")) else num
        den_s = f"({den})" if any(op in den for op in (" + ", " - ")) and not (den.startswith("(") and den.endswith(")")) else den
        expr = expr[:idx] + f"{num_s}/{den_s}" + expr[i:]
    return expr


def _convert_latex_math(expr: str) -> str:
    """Convert a LaTeX math expression (inside $...$ or $$...$$) to clean Unicode typography."""
    s = expr.strip()

    # Handle \frac{...}{...} before stripping braces
    s = _replace_frac(s)

    # Named accented symbols & vector styles
    accent_map = [
        (r"\\tilde\{\\mathbf\{([A-Za-z])\}\}", lambda m: m.group(1) + "\u0303"),
        (r"\\hat\{\\mathbf\{([A-Za-z])\}\}", lambda m: m.group(1) + "\u0302"),
        (r"\\bar\{\\mathbf\{([A-Za-z])\}\}", lambda m: m.group(1) + "\u0304"),
        (r"\\tilde\{([A-Za-z])\}", lambda m: m.group(1) + "\u0303"),
        (r"\\hat\{([A-Za-z])\}", lambda m: m.group(1) + "\u0302"),
        (r"\\bar\{([A-Za-z])\}", lambda m: m.group(1) + "\u0304"),
        (r"\\vec\{([A-Za-z])\}", lambda m: m.group(1) + "\u20d7"),
    ]
    for pat, rep in accent_map:
        s = re.sub(pat, rep, s)

    # Unwrap styling commands: \boldsymbol, \mathbf, \mathcal, \mathbb, \mathrm, \text, \operatorname
    for cmd in ("boldsymbol", "mathbf", "mathrm", "mathit", "mathsf", "mathcal", "text", "textrm", "textbf", "operatorname"):
        prev = None
        while prev != s:
            prev = s
            s = re.sub(rf"\\{cmd}\{{([^{{}}]*)\}}", r"\1", s)

    # \mathbb symbols
    bb_map = {"R": "ℝ", "N": "ℕ", "Z": "ℤ", "E": "𝔼", "P": "ℙ", "I": "𝕀", "Q": "ℚ"}
    s = re.sub(r"\\mathbb\{([A-Z])\}", lambda m: bb_map.get(m.group(1), m.group(1)), s)

    # Escaped braces & norms
    s = s.replace(r"\{", "{").replace(r"\}", "}")
    s = s.replace(r"\|", "‖")
    s = s.replace(r"\mid", "|")

    # Sizing delimiters & spacing
    for tok in (r"\left", r"\right", r"\Bigg", r"\bigg", r"\Big", r"\big"):
        s = s.replace(tok, "")
    s = s.replace(r"\qquad", "    ").replace(r"\quad", "   ")
    s = s.replace(r"\,", " ").replace(r"\;", " ").replace(r"\!", "")

    # Greek letters, operators, relations, arrows (longest command names first)
    symbols = [
        (r"\\varepsilon", "ε"),
        (r"\\epsilon", "ε"),
        (r"\\varphi", "φ"),
        (r"\\phi", "φ"),
        (r"\\theta", "θ"),
        (r"\\Theta", "Θ"),
        (r"\\gamma", "γ"),
        (r"\\Gamma", "Γ"),
        (r"\\beta", "β"),
        (r"\\alpha", "α"),
        (r"\\lambda", "λ"),
        (r"\\Lambda", "Λ"),
        (r"\\Delta", "Δ"),
        (r"\\delta", "δ"),
        (r"\\sigma", "σ"),
        (r"\\Sigma", "Σ"),
        (r"\\mu", "μ"),
        (r"\\tau", "τ"),
        (r"\\pi", "π"),
        (r"\\Pi", "Π"),
        (r"\\rho", "ρ"),
        (r"\\eta", "η"),
        (r"\\kappa", "κ"),
        (r"\\omega", "ω"),
        (r"\\Omega", "Ω"),
        (r"\\xi", "ξ"),
        (r"\\psi", "ψ"),
        (r"\\chi", "χ"),
        (r"\\zeta", "ζ"),
        (r"\\nu", "ν"),
        (r"\\sum", "Σ"),
        (r"\\prod", "Π"),
        (r"\\infty", "∞"),
        (r"\\approx", "≈"),
        (r"\\equiv", "≡"),
        (r"\\sim", "~"),
        (r"\\pm", "±"),
        (r"\\mp", "∓"),
        (r"\\times", "×"),
        (r"\\div", "÷"),
        (r"\\odot", "⊙"),
        (r"\\oplus", "⊕"),
        (r"\\otimes", "⊗"),
        (r"\\cdot", "·"),
        (r"\\circ", "∘"),
        (r"\\top", "ᵀ"),
        (r"\\perp", "⊥"),
        (r"\\notin", "∉"),
        (r"\\in", "∈"),
        (r"\\subseteq", "⊆"),
        (r"\\subset", "⊂"),
        (r"\\supseteq", "⊇"),
        (r"\\cup", "∪"),
        (r"\\cap", "∩"),
        (r"\\emptyset", "∅"),
        (r"\\forall", "∀"),
        (r"\\exists", "∃"),
        (r"\\neq", "≠"),
        (r"\\ne\b", "≠"),
        (r"\\geq", "≥"),
        (r"\\ge\b", "≥"),
        (r"\\leq", "≤"),
        (r"\\le\b", "≤"),
        (r"\\ll", "≪"),
        (r"\\gg", "≫"),
        (r"\\leftrightarrow", "↔"),
        (r"\\rightarrow", "→"),
        (r"\\leftarrow", "←"),
        (r"\\Rightarrow", "⇒"),
        (r"\\Leftarrow", "⇐"),
        (r"\\to\b", "→"),
        (r"\\cdots", "⋯"),
        (r"\\ldots", "…"),
        (r"\\dots", "…"),
        (r"\\argmax", "argmax"),
        (r"\\argmin", "argmin"),
        (r"\\tanh", "tanh"),
        (r"\\min", "min"),
        (r"\\max", "max"),
        (r"\\exp", "exp"),
        (r"\\log", "log"),
        (r"\\ln", "ln"),
        (r"\\sin", "sin"),
        (r"\\cos", "cos"),
        (r"\\binom\{([^{}]+)\}\{([^{}]+)\}", r"C(\1,\2)"),
    ]
    for pat, rep in symbols:
        s = re.sub(pat, rep, s)

    # Simplify subscripts / superscripts with braces
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"_\{([^{}]+)\}", r"_\1", s)
        s = re.sub(r"\^\{([^{}]+)\}", r"^\1", s)

    # Pretty unicode superscripts for common exponents
    s = s.replace("^*", "*").replace("^2", "²").replace("^3", "³").replace("^ᵀ", "ᵀ")
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


def clean_latex_and_escapes(text: str, *, protect_markdown: bool = True) -> str:
    """Convert LaTeX math spans and Markdown escapes to clean Unicode typography.

    When `protect_markdown=True`, escaped `\\*` is converted to a sentinel so subsequent
    `**bold**` and `*italic*` tokenization never collides with literal asterisks like `Hybrid-A\\*`.
    """
    s = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    # Protect escaped markdown punctuation before any regex splitting
    if protect_markdown:
        s = s.replace(r"\*", _STAR_SENTINEL)
        s = s.replace(r"\`", _BACKTICK_SENTINEL)
        s = s.replace(r"\_", _UNDERSCORE_SENTINEL)
        # Protect literal asterisks inside inline code spans (e.g. `/api/*`) so bold/italic regex never collides
        s = re.sub(r"`([^`]+)`", lambda m: "`" + m.group(1).replace("*", _STAR_SENTINEL) + "`", s)
    else:
        s = s.replace(r"\*", "*").replace(r"\`", "`").replace(r"\_", "_")

    # Normalize bold-wrapped inline code: **`code`** -> **code**
    s = re.sub(r"\*\*`([^`]+)`\*\*", r"**\1**", s)

    # Convert display math $$...$$ first, then inline math $...$
    s = re.sub(r"\$\$(.+?)\$\$", lambda m: _convert_latex_math(m.group(1)), s)
    s = re.sub(r"\$([^$\n]+?)\$", lambda m: _convert_latex_math(m.group(1)), s)

    # Also convert any stray bare LaTeX commands outside $...$ (defensive cleanup)
    if "\\" in s:
        s = _convert_latex_math(s) if re.search(r"\\[a-zA-Z]+", s) else s

    return s


def _restore_sentinels(text: str) -> str:
    return (
        text.replace(_STAR_SENTINEL, "*")
        .replace(_BACKTICK_SENTINEL, "`")
        .replace(_UNDERSCORE_SENTINEL, "_")
    )


def add_inline_formatted(
    paragraph,
    text: str,
    size_pt: float = 10.5,
    font_zh: str = "宋体",
    default_bold: bool = False,
) -> None:
    """Render inline ***bold-italic***, **bold**, *italic*, and `code` spans cleanly."""
    cleaned = clean_latex_and_escapes(text, protect_markdown=True)
    # Tokenize code spans, bold-italic, bold, and italic (non-greedy, never crossing unmatched markers)
    pattern = re.compile(
        r"(`[^`]+`|\*\*\*[^*]+?\*\*\*|\*\*[^*]+?\*\*|(?<!\*)\*(?!\*)[^*\n]+?(?<!\*)\*(?!\*))"
    )
    pos = 0
    for m in pattern.finditer(cleaned):
        if m.start() > pos:
            plain = _restore_sentinels(cleaned[pos : m.start()])
            r = paragraph.add_run(plain)
            set_run_font(r, font_zh=font_zh, size_pt=size_pt, bold=default_bold)
        tok = m.group(0)
        if tok.startswith("`") and tok.endswith("`"):
            r = paragraph.add_run(_restore_sentinels(tok[1:-1]))
            set_run_font(
                r,
                font_zh="微软雅黑",
                font_en="Consolas",
                size_pt=max(8.0, size_pt - 0.5),
                bold=default_bold,
                color=RGBColor(0x1E, 0x3A, 0x8A),
            )
        elif tok.startswith("***") and tok.endswith("***"):
            r = paragraph.add_run(_restore_sentinels(tok[3:-3]))
            set_run_font(r, font_zh=font_zh, size_pt=size_pt, bold=True, italic=True)
        elif tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            # Handle code spans nested inside bold if any remain
            if "`" in inner:
                for sub in re.split(r"(`[^`]+`)", inner):
                    if not sub:
                        continue
                    if sub.startswith("`") and sub.endswith("`"):
                        r = paragraph.add_run(_restore_sentinels(sub[1:-1]))
                        set_run_font(
                            r,
                            font_zh="微软雅黑",
                            font_en="Consolas",
                            size_pt=max(8.0, size_pt - 0.5),
                            bold=True,
                            color=RGBColor(0x1E, 0x3A, 0x8A),
                        )
                    else:
                        r = paragraph.add_run(_restore_sentinels(sub))
                        set_run_font(r, font_zh=font_zh, size_pt=size_pt, bold=True)
            else:
                r = paragraph.add_run(_restore_sentinels(inner))
                set_run_font(r, font_zh=font_zh, size_pt=size_pt, bold=True)
        elif tok.startswith("*") and tok.endswith("*"):
            r = paragraph.add_run(_restore_sentinels(tok[1:-1]))
            set_run_font(r, font_zh=font_zh, size_pt=size_pt, bold=default_bold, italic=True)
        pos = m.end()

    if pos < len(cleaned):
        r = paragraph.add_run(_restore_sentinels(cleaned[pos:]))
        set_run_font(r, font_zh=font_zh, size_pt=size_pt, bold=default_bold)


def update_cover_page(
    doc: Document,
    *,
    title: str,
    major: str,
    student_name: str,
    student_id: str,
    github_url: str,
    journal: str,
    submit_date: str,
) -> None:
    """Update official SCAU cover page paragraphs (0..15) so cover fits cleanly on Page 1."""
    if len(doc.paragraphs) > 3:
        p3 = doc.paragraphs[3]
        p3.text = ""
        r = p3.add_run(title)
        set_run_font(r, font_zh="黑体", size_pt=18, bold=True, color=RGBColor(0x00, 0x00, 0xFF))
        p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p3.paragraph_format.space_after = Pt(12)

    def set_field(idx: int, label: str, val: str, val_size: float = 13.0) -> None:
        if idx < len(doc.paragraphs):
            p = doc.paragraphs[idx]
            p.text = ""
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(6)
            r_lbl = p.add_run(label)
            set_run_font(r_lbl, font_zh="黑体", size_pt=13.5, bold=True)
            r_val = p.add_run(f"  {val}")
            set_run_font(r_val, font_zh="宋体", size_pt=val_size, bold=False)

    set_field(9, "专    业：", major)
    set_field(10, "姓    名：", student_name)
    set_field(11, "学    号：", student_id)
    set_field(13, "Github网址：", github_url, val_size=11.0)
    set_field(14, "拟投期刊：", journal)
    set_field(15, "提交日期：", submit_date)

    # Remove blank spacer paragraphs 4, 6, 7 so the entire cover fits cleanly on Page 1
    for drop_idx in (7, 6, 4):
        if drop_idx < len(doc.paragraphs):
            p_drop = doc.paragraphs[drop_idx]
            p_drop._element.getparent().remove(p_drop._element)

    # Remove all placeholder body paragraphs after cover (now shifted by 3 -> index 13 onwards)
    for p in list(doc.paragraphs[13:]):
        p._element.getparent().remove(p._element)

    doc.add_page_break()


def render_markdown_body(doc: Document, md_text: str, base_dir: Path) -> None:
    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()

        if not line.strip() or line.strip() == "---":
            i += 1
            continue

        # Display equation block $$...$$ (single line or multi-line)
        if line.strip().startswith("$$"):
            if line.strip().endswith("$$") and len(line.strip()) > 4:
                eq_raw = line.strip()
                i += 1
            else:
                eq_lines = [line.strip()]
                i += 1
                while i < len(lines):
                    eq_lines.append(lines[i].strip())
                    if lines[i].strip().endswith("$$"):
                        i += 1
                        break
                    i += 1
                eq_raw = " ".join(eq_lines)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run(clean_latex_and_escapes(eq_raw, protect_markdown=False))
            set_run_font(r, font_zh="宋体", font_en="Cambria Math", size_pt=10.5, bold=False, color=RGBColor(0x0F, 0x17, 0x2A))
            continue

        # Code block
        if line.strip().startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.left_indent = Inches(0.2)
            r = p.add_run("\n".join(code_lines))
            set_run_font(r, font_zh="宋体", font_en="Consolas", size_pt=8.5, color=RGBColor(0x1E, 0x29, 0x3B))
            continue

        # Image: ![caption](path)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", line.strip())
        if m_img:
            caption, rel_path = m_img.group(1), m_img.group(2)
            img_path = (base_dir / rel_path).resolve()
            if img_path.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(6)
                p_img.paragraph_format.space_after = Pt(2)
                p_img.paragraph_format.keep_with_next = True
                p_img.add_run().add_picture(str(img_path), width=Inches(5.8))
                if caption:
                    p_cap = doc.add_paragraph()
                    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_cap.paragraph_format.space_after = Pt(8)
                    add_inline_formatted(p_cap, caption, size_pt=9.5, font_zh="黑体")
            i += 1
            continue

        # Markdown Table
        if line.strip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:\-|]+\|\s*$", lines[i + 1]):
            headers = [c.strip() for c in line.strip().strip("|").split("|")]
            rows = []
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
            set_three_line_table(tbl)
            for c_idx, h in enumerate(headers):
                cell = tbl.rows[0].cells[c_idx]
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(2)
                add_inline_formatted(p, re.sub(r"^\*\*(.+)\*\*$", r"\1", h), size_pt=8.8, font_zh="黑体", default_bold=True)
            for r_idx, row in enumerate(rows, start=1):
                for c_idx, val in enumerate(row[: len(headers)]):
                    cell = tbl.rows[r_idx].cells[c_idx]
                    p = cell.paragraphs[0]
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
                    p.paragraph_format.space_before = Pt(1.5)
                    p.paragraph_format.space_after = Pt(1.5)
                    add_inline_formatted(p, val, size_pt=8.8)
            p_sp = doc.add_paragraph()
            p_sp.paragraph_format.space_after = Pt(4)
            continue

        # Headings (levels 1-4; check #### before ### before ## before #)
        if line.startswith("#### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            add_inline_formatted(p, line[5:].strip(), size_pt=10.5, font_zh="黑体", default_bold=True)
            i += 1
            continue
        if line.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            add_inline_formatted(p, line[4:].strip(), size_pt=11.5, font_zh="黑体", default_bold=True)
            i += 1
            continue
        if line.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            add_inline_formatted(p, line[3:].strip(), size_pt=13, font_zh="黑体", default_bold=True)
            i += 1
            continue
        if line.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            add_inline_formatted(p, line[2:].strip(), size_pt=16, font_zh="黑体", default_bold=True)
            i += 1
            continue

        # Centered author / affiliation line marked with <center>...</center>
        m_ctr = re.match(r"^<center>(.*)</center>$", line.strip())
        if m_ctr:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(6)
            add_inline_formatted(p, m_ctr.group(1), size_pt=10.5, font_zh="仿宋")
            i += 1
            continue

        # Bullet / numbered list (including References)
        if re.match(r"^(\- |\* |\d+\. |\[\d+\] )", line.strip()):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.35
            add_inline_formatted(p, line.strip(), size_pt=10.0 if re.match(r"^(\d+\. |\[\d+\] )", line.strip()) else 10.5)
            i += 1
            continue

        # Normal paragraph
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Inches(0.28)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.4
        add_inline_formatted(p, line.strip(), size_pt=10.5)
        i += 1


def audit_rendered_docx(doc: Document) -> list[str]:
    """Verify zero raw Markdown/LaTeX glitches leaked into the rendered DOCX."""
    issues: list[str] = []
    suspicious = [
        (r"####", "raw level-4 heading"),
        (r"\*\*", "unparsed bold marker **"),
        (r"\$", "raw LaTeX dollar sign $"),
        (r"\\(?:phi|min|max|tanh|frac|mathcal|mathbb|boldsymbol|text|approx|pm|times|sum|left|right|lambda|tau|Delta)", "raw LaTeX command"),
        (r"`", "raw backtick `"),
        (r"<br\s*/?>", "raw HTML <br> tag"),
    ]
    all_texts: list[tuple[str, str]] = []
    for idx, p in enumerate(doc.paragraphs):
        if p.text.strip():
            all_texts.append((f"para[{idx}]", p.text))
    for t_idx, tbl in enumerate(doc.tables):
        for r_idx, row in enumerate(tbl.rows):
            for c_idx, cell in enumerate(row.cells):
                if cell.text.strip():
                    all_texts.append((f"table[{t_idx}][{r_idx},{c_idx}]", cell.text))

    for loc, txt in all_texts:
        for pat, desc in suspicious:
            if re.search(pat, txt):
                issues.append(f"{loc}: {desc} -> {txt[:80]}")
        # Check stray single * used as unparsed markdown italic (allow A*, P*, path globs /*, and code multiplication ' * ')
        cleaned_ok_stars = re.sub(r"[A-Za-z/]\*|\s\*\s", "", txt)
        if "*" in cleaned_ok_stars:
            issues.append(f"{loc}: stray asterisk * -> {txt[:80]}")
    return issues


def export_to_pdf(docx_path: Path, pdf_path: Path) -> bool:
    """Best-effort PDF conversion using LibreOffice soffice, Microsoft Word COM, or WPS COM."""
    docx_abs = str(docx_path.resolve())
    pdf_abs = str(pdf_path.resolve())

    # 1. Try LibreOffice soffice
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        try:
            proc = subprocess.run(
                [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(pdf_path.parent.resolve()), docx_abs],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            generated = pdf_path.parent / (docx_path.stem + ".pdf")
            if proc.returncode == 0 and generated.exists():
                if generated.resolve() != pdf_path.resolve():
                    shutil.move(str(generated), pdf_abs)
                return True
        except Exception:
            pass

    # 2. Try Microsoft Word COM / WPS COM on Windows
    for prog_id in ("Word.Application", "KWPS.Application"):
        ps_script = (
            "$ErrorActionPreference='Stop';"
            f"$app = New-Object -ComObject {prog_id};"
            "$app.Visible = $false;"
            f"$doc = $app.Documents.Open('{docx_abs}', $false, $true);"
            f"$doc.ExportAsFixedFormat('{pdf_abs}', 17);"
            "$doc.Close($false);"
            "$app.Quit();"
        )
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if proc.returncode == 0 and pdf_path.exists() and pdf_path.stat().st_size > 1024:
                return True
        except Exception:
            continue

    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Export paper.md to official SCAU .docx (and optional .pdf)")
    parser.add_argument("--input", default=str(PROJECT_ROOT / "paper" / "paper.md"))
    parser.add_argument("--template", default=str(DEFAULT_TEMPLATE))
    parser.add_argument("--output", default=str(PROJECT_ROOT / "paper" / "学号_姓名_面向知识图谱多跳推理的混合路径搜索、小样本特征校准与对比式幻觉抑制研究.docx"))
    parser.add_argument("--title", default="面向知识图谱多跳推理的混合路径搜索、小样本特征校准与对比式幻觉抑制研究")
    parser.add_argument("--major", default="（请填写专业）")
    parser.add_argument("--name", default="（请填写姓名）")
    parser.add_argument("--student-id", default="（请填写学号）")
    parser.add_argument("--github", default="https://github.com/wanna95034/course-paper-repository")
    parser.add_argument("--journal", default="无")
    parser.add_argument("--date", default="2026 年 12 月 25 日")
    parser.add_argument("--pdf", action="store_true", help="Also attempt PDF export alongside .docx")
    args = parser.parse_args()

    md_path = Path(args.input)
    md_text = md_path.read_text(encoding="utf-8")

    doc = Document(args.template)
    update_cover_page(
        doc,
        title=args.title,
        major=args.major,
        student_name=args.name,
        student_id=args.student_id,
        github_url=args.github,
        journal=args.journal,
        submit_date=args.date,
    )
    render_markdown_body(doc, md_text, base_dir=md_path.parent)

    issues = audit_rendered_docx(doc)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"[Export] Saved formatted thesis docx to: {out_path}")
    if issues:
        print(f"[Audit WARNING] Found {len(issues)} potential formatting leaks:")
        for item in issues[:10]:
            print("  -", item)
    else:
        print("[Audit OK] Zero raw Markdown/LaTeX glitches detected in rendered DOCX.")

    if args.pdf:
        pdf_path = out_path.with_suffix(".pdf")
        if export_to_pdf(out_path, pdf_path):
            print(f"[Export] Saved companion PDF to: {pdf_path}")
        else:
            print("[Export INFO] Companion PDF conversion unavailable in current shell (LibreOffice/Word COM blocked or absent). Run outside sandbox or export from Word/WPS.")


if __name__ == "__main__":
    main()
