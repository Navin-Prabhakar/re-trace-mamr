"""Render the project Markdown reports to PDF and refresh the controller plot.

Run with the bundled Codex Python runtime, which includes ReportLab and Pillow.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage, KeepTogether, LongTable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, TableStyle

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission"


def draw_training_plot() -> None:
    history = json.loads((ROOT / "checkpoints/controller/training_history.json").read_text())
    width, height = 1300, 640
    im = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 20)
        small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 16)
    except OSError:
        font, small = ImageFont.load_default(), ImageFont.load_default()
    left, right, top, bottom = 88, 40, 65, 82
    x0, x1, y0, y1 = left, width-right, top, height-bottom
    d.text((left, 20), "Controller training history (saved metrics)", fill="#18243a", font=font)
    for i in range(6):
        y = y1 - i*(y1-y0)/5
        d.line((x0, y, x1, y), fill="#e4e9f0", width=2)
        d.text((24, y-10), f"{i/5:.1f}", fill="#526174", font=small)
    d.line((x0,y0,x0,y1), fill="#526174", width=2)
    d.line((x0,y1,x1,y1), fill="#526174", width=2)
    n = len(history)
    for epoch in (1, 10, 20, 30, n):
        x=x0+(epoch-1)*(x1-x0)/(n-1)
        d.text((x-12,y1+14),str(epoch),fill="#526174",font=small)
    def series(key, color, dashed=False):
        pts=[]
        for i,row in enumerate(history):
            v=max(0,min(1,float(row[key])))
            pts.append((x0+i*(x1-x0)/(n-1), y1-v*(y1-y0)))
        d.line(pts,fill=color,width=4)
        for x,y in pts:
            d.ellipse((x-3,y-3,x+3,y+3),fill=color)
    series("train_accuracy", "#2563eb")
    series("val_accuracy", "#16a34a")
    series("val_macro_f1", "#9333ea")
    for j,(name,color) in enumerate((("Train accuracy","#2563eb"),("Validation accuracy","#16a34a"),("Validation macro-F1","#9333ea"))):
        x=left+j*280
        d.line((x,height-34,x+32,height-34),fill=color,width=5)
        d.text((x+42,height-46),name,fill="#334155",font=small)
    d.line((x0+(26-1)*(x1-x0)/(n-1),y0,x0+(26-1)*(x1-x0)/(n-1),y1),fill="#e11d48",width=2)
    d.text((x0+(26-1)*(x1-x0)/(n-1)+8,y0+8),"selected epoch 26",fill="#be123c",font=small)
    im.save(SUB / "figures/08_controller_training.png")


def styles_for(compact: bool):
    base=getSampleStyleSheet()
    scale=0.88 if compact else 1.0
    return {
        "title": ParagraphStyle("titlex",parent=base["Title"],fontName="Helvetica-Bold",fontSize=20*scale,leading=23*scale,textColor=colors.HexColor("#17233a"),alignment=TA_CENTER,spaceAfter=8),
        "h1": ParagraphStyle("h1x",parent=base["Heading1"],fontSize=15*scale,leading=18*scale,textColor=colors.HexColor("#233d64"),spaceBefore=9*scale,spaceAfter=5*scale,keepWithNext=True),
        "h2": ParagraphStyle("h2x",parent=base["Heading2"],fontSize=11.5*scale,leading=14*scale,textColor=colors.HexColor("#31517d"),spaceBefore=7*scale,spaceAfter=4*scale,keepWithNext=True),
        "body": ParagraphStyle("bodyx",parent=base["BodyText"],fontSize=9.2*scale,leading=12*scale,textColor=colors.HexColor("#202a38"),spaceAfter=5*scale),
        "bullet": ParagraphStyle("bulletx",parent=base["BodyText"],fontSize=9.0*scale,leading=11.4*scale,leftIndent=13,firstLineIndent=-9,spaceAfter=3*scale),
        "cell": ParagraphStyle("cellx",parent=base["BodyText"],fontSize=7.4*scale,leading=9*scale),
        "code": ParagraphStyle("codex",parent=base["Code"],fontSize=7.6*scale,leading=9.4*scale,backColor=colors.HexColor("#f2f5f9"),borderPadding=6,spaceAfter=6*scale),
        "small": ParagraphStyle("smallx",parent=base["BodyText"],fontSize=8*scale,leading=10*scale,textColor=colors.HexColor("#475569"),spaceAfter=4*scale),
    }


def inline_markup(text: str) -> str:
    text=text.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")
    text=re.sub(r"`([^`]+)`",r"<font name='Courier'>\1</font>",text)
    text=re.sub(r"\*\*([^*]+)\*\*",r"<b>\1</b>",text)
    text=re.sub(r"\*([^*]+)\*",r"<i>\1</i>",text)
    return text


def render_markdown(md_path: Path, out_path: Path, compact: bool=False, exact_two: bool=False) -> None:
    md=md_path.read_text(encoding="utf-8").splitlines()
    st=styles_for(compact)
    story=[]
    i=0
    while i<len(md):
        line=md[i].strip()
        if not line:
            i+=1; continue
        if line.startswith("```"):
            code=[]; i+=1
            while i<len(md) and not md[i].startswith("```"):
                code.append(md[i]); i+=1
            story.append(Paragraph(inline_markup("<br/>".join(code)),st["code"]))
            i+=1; continue
        if line.startswith("|"):
            rows=[]
            while i<len(md) and md[i].strip().startswith("|"):
                row=[x.strip() for x in md[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"[-: ]+",c or "-") for c in row): rows.append(row)
                i+=1
            maxcols=max(map(len,rows))
            data=[[Paragraph(inline_markup(c),st["cell"]) for c in row+['']*(maxcols-len(row))] for row in rows]
            widths=[(7.45*inch)/maxcols]*maxcols
            table=LongTable(data,colWidths=widths,repeatRows=1,hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e8eef7")),
                ("TEXTCOLOR",(0,0),(-1,0),colors.HexColor("#17233a")),
                ("GRID",(0,0),(-1,-1),0.35,colors.HexColor("#c9d3e0")),
                ("VALIGN",(0,0),(-1,-1),"TOP"),
                ("LEFTPADDING",(0,0),(-1,-1),4),("RIGHTPADDING",(0,0),(-1,-1),4),
                ("TOPPADDING",(0,0),(-1,-1),3),("BOTTOMPADDING",(0,0),(-1,-1),3),
            ]))
            story.extend([table,Spacer(1,5)]); continue
        image_match=re.match(r"!\[([^]]*)\]\(([^)]+)\)",line)
        if image_match:
            path=(md_path.parent/image_match.group(2)).resolve()
            if path.exists():
                im=RLImage(str(path),width=6.5*inch,height=3.3*inch,kind="bound")
                im.hAlign="CENTER"; story.extend([im,Spacer(1,5)])
            i+=1; continue
        if line.startswith("# "):
            title=line[2:]
            story.append(Paragraph(inline_markup(title),st["title"] if len(story)<2 else st["h1"]))
            i+=1; continue
        if line.startswith("## "):
            story.append(Paragraph(inline_markup(line[3:]),st["h1"])); i+=1; continue
        if line.startswith("### "):
            story.append(Paragraph(inline_markup(line[4:]),st["h2"])); i+=1; continue
        if line.startswith("- "):
            story.append(Paragraph("• "+inline_markup(line[2:]),st["bullet"]));i+=1;continue
        if re.match(r"\d+\. ",line):
            story.append(Paragraph(inline_markup(line),st["bullet"]));i+=1;continue
        if line.startswith("**") and line.endswith("**"):
            story.append(Paragraph(inline_markup(line),st["small"]));i+=1;continue
        para=[line]; i+=1
        while i<len(md) and md[i].strip() and not md[i].lstrip().startswith(("#","|","- ","![") ) and not re.match(r"\d+\. ",md[i].strip()) and not md[i].startswith("```"):
            para.append(md[i].strip()); i+=1
        story.append(Paragraph(inline_markup(" ".join(para)),st["body"]))
    margins=0.45*inch if compact else 0.62*inch
    doc=SimpleDocTemplate(str(out_path),pagesize=letter,rightMargin=margins,leftMargin=margins,topMargin=margins,bottomMargin=margins+0.12*inch,title=md_path.stem,author="ReTrace-MAMR Project")
    def footer(canvas,doc):
        canvas.saveState(); canvas.setFont("Helvetica",7.5); canvas.setFillColor(colors.HexColor("#718096"))
        canvas.drawString(margins,0.24*inch,"ReTrace-MAMR · project evidence snapshot · 9 Dec 2026")
        canvas.drawRightString(letter[0]-margins,0.24*inch,f"Page {doc.page}")
        canvas.restoreState()
    doc.build(story,onFirstPage=footer,onLaterPages=footer)


def main():
    draw_training_plot()
    shutil.copyfile(SUB/"DETAILED_PROJECT_REPORT.md",SUB/"COMPLETE_PROJECT_REPORT.md")
    render_markdown(SUB/"DETAILED_PROJECT_REPORT.md",SUB/"DETAILED_PROJECT_REPORT.pdf")
    shutil.copyfile(SUB/"DETAILED_PROJECT_REPORT.pdf",SUB/"COMPLETE_PROJECT_REPORT.pdf")
    render_markdown(SUB/"PROJECT_PROGRESS_REPORT.md",SUB/"PROJECT_PROGRESS_REPORT.pdf",compact=True)
    render_markdown(SUB/"TWO_PAGE_WRITEUP.md",SUB/"TWO_PAGE_WRITEUP.pdf",compact=True)


if __name__=="__main__":
    main()
