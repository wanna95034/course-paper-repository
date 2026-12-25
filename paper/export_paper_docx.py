"""Export Markdown thesis (paper/paper.md) into the official SCAU course paper template (.docx).

Preserves the exact South China Agricultural University cover page, emblem, and styling from
`2 期末课程论文模版.docx`, fills cover metadata, and renders structured headings, three-line
academic tables, 300-DPI figures, and references cleanly.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
DEFAULT_TEMPLATE = WORKSPACE_ROOT / "2 期末课程论文模版.docx"


def set_run_font(run, font_zh: str = "宋体", font_en: str = "Times New Roman", size_pt: float = 10.5, bold: bool = False, color: RGBColor | None = None) -> None:
    run.font.name = font_en
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_zh)
    run.font.size = Pt(size_pt)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def set_three_line_table(table) -> None:
    """Apply clean academic three-line table borders."""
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

    # Thin bottom border under header row
    if len(table.rows) > 0:
        for cell in table.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr()
            tcBorders = OxmlElement("w:tcBorders")
            b = OxmlElement("w:bottom")
            b.set(qn("w:val"), "single")
            b.set(qn("w:sz"), "6")
            b.set(qn("w:space"), "0")
            b.set(qn("w:color"), "1F2937")
            tcBorders.append(b)
            tcPr.append(tcBorders)


def clean_latex_and_escapes(text: str) -> str:
    """Convert inline LaTeX / Markdown escapes to clean Unicode typography for Word."""
    s = text.replace(r"\*", "*")
    s = re.sub(r"\*\*`([^`]+)`\*\*", r"**\1**", s)
    replacements = [
        (r"\\boldsymbol\{\\theta\}", "θ"),
        (r"\\boldsymbol\{\\phi\}", "φ"),
        (r"\\boldsymbol\{\\gamma\}", "γ"),
        (r"\\boldsymbol\{\\beta\}", "β"),
        (r"\\boldsymbol\{\\mu\}", "μ"),
        (r"\\boldsymbol\{\\sigma\}", "σ"),
        (r"\\tilde\{\\mathbf\{z\}\}", "z̃"),
        (r"\\hat\{\\mathbf\{z\}\}", "ẑ"),
        (r"\\mathbf\{z\}", "z"),
        (r"\\mathcal\{G\}", "G"),
        (r"\\mathcal\{V\}", "V"),
        (r"\\mathcal\{R\}", "R"),
        (r"\\mathcal\{E\}", "E"),
        (r"\\mathcal\{D\}", "D"),
        (r"\\mathcal\{L\}", "L"),
        (r"\\operatorname\{sign\}", "sign"),
        (r"\\text\{([^}]+)\}", r"\1"),
        (r"\\bar\{E\}", "Ē"),
        (r"\\bar\{S\}", "S̄"),
        (r"\\bar\{R\}", "R̄"),
        (r"\\lambda", "λ"),
        (r"\\Delta", "Δ"),
        (r"\\delta", "δ"),
        (r"\\tau", "τ"),
        (r"\\beta", "β"),
        (r"\\varepsilon", "ε"),
        (r"\\pi", "π"),
        (r"\\top", "ᵀ"),
        (r"\\odot", "⊙"),
        (r"\\cdot", "·"),
        (r"\\in", "∈"),
        (r"\\ge", "≥"),
        (r"\\le", "≤"),
        (r"\\dots", "…"),
        (r"\\sum_\{c=1\}\^\{N\}", "Σ(c=1..N)"),
        (r"\\frac\{1\}\{N\}", "1/N"),
        (r"\\frac\{\\ln\(1 \+ Ē\(θ\)\)\}\{\\ln\(1 \+ B\)\}", "ln(1 + Ē(θ)) / ln(1 + B)"),
        (r"\\big\(", "("),
        (r"\\big\)", ")"),
        (r"\\Big\(", "("),
        (r"\\Big\)", ")"),
        (r"\\\|", "‖"),
        (r"\\quad", "   "),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s)
    # Remove remaining $ delimiters and curly braces in subscripts
    s = s.replace("$$", "").replace("$", "")
    s = re.sub(r"_\{([^}]+)\}", r"_\1", s)
    s = re.sub(r"\^\{([^}]+)\}", r"^\1", s)
    return s


def add_inline_formatted(paragraph, text: str, size_pt: float = 10.5, font_zh: str = "宋体") -> None:
    """Render inline **bold** and `code` spans cleanly."""
    text = clean_latex_and_escapes(text)
    tokens = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = paragraph.add_run(tok[2:-2])
            set_run_font(r, font_zh=font_zh, size_pt=size_pt, bold=True)
        elif tok.startswith("`") and tok.endswith("`"):
            r = paragraph.add_run(tok[1:-1])
            set_run_font(r, font_zh="微软雅黑", font_en="Consolas", size_pt=size_pt - 0.5, color=RGBColor(0x1E, 0x3A, 0x8A))
        else:
            r = paragraph.add_run(tok)
            set_run_font(r, font_zh=font_zh, size_pt=size_pt)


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

        # Display equation block $$...$$
        if line.strip().startswith("$$") and line.strip().endswith("$$"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run(clean_latex_and_escapes(line.strip()))
            set_run_font(r, font_zh="宋体", font_en="Cambria Math", size_pt=10.5, bold=False, color=RGBColor(0x0F, 0x17, 0x2A))
            i += 1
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
                p_img.add_run().add_picture(str(img_path), width=Inches(5.8))
                if caption:
                    p_cap = doc.add_paragraph()
                    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_cap.paragraph_format.space_after = Pt(8)
                    r = p_cap.add_run(caption)
                    set_run_font(r, font_zh="黑体", size_pt=9.5, bold=False, color=RGBColor(0x33, 0x41, 0x55))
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
                r = p.add_run(re.sub(r"\*\*", "", h))
                set_run_font(r, font_zh="黑体", size_pt=9.0, bold=True)
            for r_idx, row in enumerate(rows, start=1):
                for c_idx, val in enumerate(row[: len(headers)]):
                    cell = tbl.rows[r_idx].cells[c_idx]
                    p = cell.paragraphs[0]
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
                    add_inline_formatted(p, val, size_pt=9.0)
            p_sp = doc.add_paragraph()
            p_sp.paragraph_format.space_after = Pt(4)
            continue

        # Headings
        if line.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run(line[2:].strip())
            set_run_font(r, font_zh="黑体", size_pt=16, bold=True)
            i += 1
            continue
        if line.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run(line[3:].strip())
            set_run_font(r, font_zh="黑体", size_pt=13, bold=True)
            i += 1
            continue
        if line.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(4)
            r = p.add_run(line[4:].strip())
            set_run_font(r, font_zh="黑体", size_pt=11.5, bold=True)
            i += 1
            continue

        # Centered author line marked with <center>...</center>
        m_ctr = re.match(r"^<center>(.*)</center>$", line.strip())
        if m_ctr:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(8)
            add_inline_formatted(p, m_ctr.group(1), size_pt=10.5, font_zh="仿宋")
            i += 1
            continue

        # Bullet / numbered list
        if re.match(r"^(\- |\* |\d+\. )", line.strip()):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.35
            add_inline_formatted(p, line.strip(), size_pt=10.5)
            i += 1
            continue

        # Normal paragraph
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Inches(0.28)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.4
        add_inline_formatted(p, line.strip(), size_pt=10.5)
        i += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Export paper.md to official SCAU .docx format")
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

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"[Export] Saved formatted thesis docx to: {out_path}")


if __name__ == "__main__":
    main()
