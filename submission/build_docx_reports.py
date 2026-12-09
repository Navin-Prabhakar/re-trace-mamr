"""Create editable Word versions of the current project reports from Markdown."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission"


def set_cell_shading(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def prevent_row_split(row):
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def set_run_font(run, size=None, bold=None, italic=None, color=None, name="Times New Roman"):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def add_inline(paragraph, text: str, size=None, base_italic=False):
    pattern = re.compile(r"(\*\*.*?\*\*|`.*?`|\*[^*]+\*)")
    pos = 0
    for match in pattern.finditer(text):
        if match.start() > pos:
            run = paragraph.add_run(text[pos:match.start()])
            set_run_font(run, size=size, italic=base_italic)
        token = match.group(0)
        if token.startswith("**"):
            run = paragraph.add_run(token[2:-2])
            set_run_font(run, size=size, bold=True, italic=base_italic)
        elif token.startswith("`"):
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, size=size, name="Courier New")
        else:
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, size=size, italic=True)
        pos = match.end()
    if pos < len(text):
        run = paragraph.add_run(text[pos:])
        set_run_font(run, size=size, italic=base_italic)


def set_styles(doc: Document, compact: bool):
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(9.5 if compact else 11.5)
    normal.paragraph_format.line_spacing = 1.04 if compact else 1.1
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(4 if compact else 6)
    for name, size in (("Title", 17 if compact else 19), ("Heading 1", 13 if compact else 15), ("Heading 2", 10.5 if compact else 12.5), ("Heading 3", 9.8 if compact else 11)):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.space_before = Pt(8 if compact else 12)
        style.paragraph_format.space_after = Pt(4 if compact else 6)
    title = doc.styles["Title"]
    title.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(10)
    for border in title.element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    for style_name in ("List Bullet", "List Number"):
        style = doc.styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        style.font.size = Pt(9.4 if compact else 11.5)
        style.paragraph_format.space_after = Pt(2 if compact else 4)


def add_page_number(section, label):
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.LEFT
    footer.paragraph_format.space_before = Pt(0)
    footer.paragraph_format.space_after = Pt(0)
    footer.paragraph_format.tab_stops.add_tab_stop(Inches(6.5), WD_TAB_ALIGNMENT.RIGHT)
    run = footer.add_run(label)
    set_run_font(run, size=8, color="666666")
    footer.add_run("\t")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)


def split_table_row(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def add_markdown_table(doc, lines, compact):
    rows = []
    for line in lines:
        row = split_table_row(line)
        if all(re.fullmatch(r"[-: ]+", cell or "-") for cell in row):
            continue
        rows.append(row)
    if not rows:
        return
    cols = max(len(row) for row in rows)
    usable = 7.0 if not compact else 7.4
    if cols == 2:
        weights = [1.45, 5.55]
    elif cols == 3:
        weights = [2.25, 2.35, 2.4]
    elif cols == 4:
        weights = [1.55, 1.25, 1.25, 2.95]
    elif cols == 5:
        weights = [1.5, 1.15, 1.15, 1.15, 2.05]
    else:
        weights = [usable / cols] * cols
    scale = usable / sum(weights)
    table = doc.add_table(rows=len(rows), cols=cols)
    table.autofit = False
    table.style = "Table Grid"
    for c, weight in enumerate(weights):
        for row in table.rows:
            row.cells[c].width = Inches(weight * scale)
    for r, row_data in enumerate(rows):
        row = table.rows[r]
        prevent_row_split(row)
        for c in range(cols):
            cell = row.cells[c]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
            cell.text = ""
            para = cell.paragraphs[0]
            para.paragraph_format.space_after = Pt(1)
            para.paragraph_format.space_before = Pt(1)
            para.paragraph_format.line_spacing = 1.0
            value = row_data[c] if c < len(row_data) else ""
            add_inline(para, value, size=7.5 if not compact else 7.1, base_italic=False)
            if r == 0:
                set_cell_shading(cell, "1F4E78")
                for run in para.runs:
                    run.font.color.rgb = RGBColor(255, 255, 255)
                    run.bold = True
            elif r % 2 == 0:
                set_cell_shading(cell, "F2F5F9")
    repeat_table_header(table.rows[0])
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(1)
    spacer.paragraph_format.space_before = Pt(0)


def build_docx(md_path: Path, out_path: Path, compact=False):
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    margin = 0.65 if compact else 1.0
    section.top_margin = Inches(margin)
    section.bottom_margin = Inches(margin)
    section.left_margin = Inches(margin)
    section.right_margin = Inches(margin)
    set_styles(doc, compact)
    add_page_number(section, "ReTrace-MAMR Project Report")
    doc.core_properties.title = md_path.stem.replace("_", " ")
    doc.core_properties.subject = "ReTrace-MAMR project report and experimental status"
    doc.core_properties.author = "ReTrace-MAMR Project"

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    in_code = False
    code_lines = []
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()
        if line.startswith("```"):
            if not in_code:
                in_code = True
                code_lines = []
            else:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.18)
                p.paragraph_format.right_indent = Inches(0.1)
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(6)
                p.paragraph_format.keep_together = True
                for index, code_line in enumerate(code_lines):
                    if index:
                        p.add_run().add_break()
                    run = p.add_run(code_line)
                    set_run_font(run, size=8.4 if not compact else 7.8, name="Courier New")
                in_code = False
            i += 1
            continue
        if in_code:
            code_lines.append(raw)
            i += 1
            continue
        if not line:
            i += 1
            continue
        if line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            add_markdown_table(doc, block, compact)
            continue
        image_match = re.fullmatch(r"!\[([^]]*)\]\(([^)]+)\)", line)
        if image_match:
            image_path = (md_path.parent / image_match.group(2)).resolve()
            if image_path.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = True
                p.paragraph_format.space_before = Pt(3)
                p.paragraph_format.space_after = Pt(2)
                p.add_run().add_picture(str(image_path), width=Inches(5.9 if not compact else 5.6))
            i += 1
            continue
        if line.startswith("# "):
            p = doc.add_paragraph(style="Title")
            add_inline(p, line[2:], size=17 if compact else 19)
            i += 1
            continue
        if line.startswith("## "):
            p = doc.add_paragraph(style="Heading 1")
            add_inline(p, line[3:], size=13 if compact else 15)
            i += 1
            continue
        if line.startswith("### "):
            p = doc.add_paragraph(style="Heading 2")
            add_inline(p, line[4:], size=10.5 if compact else 12.5)
            i += 1
            continue
        if line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_inline(p, line[2:], size=9.4 if compact else 11.5)
            i += 1
            continue
        if re.match(r"\d+\.\s", line):
            p = doc.add_paragraph(style="List Number")
            add_inline(p, re.sub(r"^\d+\.\s+", "", line), size=9.4 if compact else 11.5)
            i += 1
            continue
        # Consecutive wrapped Markdown lines form one editable Word paragraph.
        paragraph_lines = [line]
        hard_break_after = raw.endswith("  ")
        i += 1
        while i < len(lines) and not hard_break_after:
            nxt = lines[i].strip()
            if (not nxt or nxt.startswith(("#", "|", "- ", "![", "```")) or re.match(r"\d+\.\s", nxt)):
                break
            paragraph_lines.append(nxt)
            hard_break_after = lines[i].endswith("  ")
            i += 1
            if hard_break_after:
                break
        text = " ".join(paragraph_lines)
        p = doc.add_paragraph()
        if text.startswith("*") and text.endswith("*") and not text.startswith("**"):
            p.style = doc.styles["Caption"]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_together = True
            add_inline(p, text[1:-1], size=8.8 if compact else 9.5, base_italic=True)
        elif text.startswith("**") and "**" in text[2:]:
            p.paragraph_format.keep_with_next = True
            if text.startswith("**Table 1."):
                p.paragraph_format.page_break_before = True
            add_inline(p, text, size=8.8 if compact else 10)
        else:
            add_inline(p, text, size=9.5 if compact else 11.5)
    doc.save(out_path)


def main():
    reports = [
        ("DETAILED_PROJECT_REPORT.md", "DETAILED_PROJECT_REPORT.docx", False),
        ("COMPLETE_PROJECT_REPORT.md", "COMPLETE_PROJECT_REPORT.docx", False),
        ("PROJECT_PROGRESS_REPORT.md", "PROJECT_PROGRESS_REPORT.docx", False),
        ("TWO_PAGE_WRITEUP.md", "TWO_PAGE_WRITEUP.docx", True),
    ]
    for source, target, compact in reports:
        build_docx(SUB / source, SUB / target, compact=compact)
        print(f"Created {target}")


if __name__ == "__main__":
    main()
