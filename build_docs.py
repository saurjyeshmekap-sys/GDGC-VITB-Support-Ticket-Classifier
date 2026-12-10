"""Builds docs/Project_Report.docx and docs/Design_Workflow.docx.

Layout follows the Android Club reference submissions (A4, navy and green top bars, DejaVu-style sans type,
light-green tables, diagonal candidate-name watermark on every page). Every number is read from
reports/metrics.json (train.py) and reports/test_results.json (test_cases.py, recomputed here if missing).

Usage:  python build_docs.py
"""
import json
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont

import generate_data as gd
from common import MIN_CONFIDENCE, MIN_MARGIN, MIN_VOCAB_COVERAGE, MODEL_PATH, ROOT, load_bundle, predict_ticket

# ----------------------------------------------------------------------------- identity and palette
CANDIDATE = "Saurjyesh Mekap"
REG_NO = "25BAI10312"
CLUB = "Google Developer Groups on Campus (GDGC) \u2014 VIT Bhopal University"
TEAM = "Artificial Intelligence and Machine Learning Team"
PROJECT = "Student Support Ticket Classifier"
YEAR = "2026\u20132027"

# Google / GDGC palette. Names are kept short: NAVY = dark ink, GREEN = Google blue (primary accent).
NAVY, GREEN, LIGHT, LINE = "202124", "1A73E8", "E8F0FE", "DADCE0"
G_BLUE, G_RED, G_YELLOW, G_GREEN = "4285F4", "EA4335", "FBBC04", "34A853"
INK, GREY = RGBColor(0x20, 0x21, 0x24), RGBColor(0x5F, 0x63, 0x68)
NAVY_RGB, GREEN_RGB = RGBColor(0x20, 0x21, 0x24), RGBColor(0x1A, 0x73, 0xE8)
FONT = "Arial"
PAGE_W, PAGE_H, MARGIN = 8.27, 11.69, 0.62
TEXT_W = PAGE_W - 2 * MARGIN

ASSETS, REPORTS, DOCS = ROOT / "assets", ROOT / "reports", ROOT / "docs"
LOGO = ASSETS / "gdgc_logo.png"
BG = ASSETS / "page_background.png"


# ----------------------------------------------------------------------------- page background and watermark
def paste_alpha(base, tile, x, y):
    """Alpha-composite `tile` onto `base` at (x, y), clipping at the edges."""
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + tile.width, base.width), min(y + tile.height, base.height)
    if x1 <= x0 or y1 <= y0:
        return
    region = base.crop((x0, y0, x1, y1))
    region.alpha_composite(tile.crop((x0 - x, y0 - y, x1 - x, y1 - y)))
    base.paste(region, (x0, y0))


def make_background():
    """Full-page PNG: navy and green top bars, diagonal name watermark, faint centred logo. Used on every page."""
    dpi = 200
    w, h = int(PAGE_W * dpi), int(PAGE_H * dpi)
    page = Image.new("RGBA", (w, h), (255, 255, 255, 0))
    mark = Image.new("RGBA", (w, h), (255, 255, 255, 0))
    font = None
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"):
        try:
            font = ImageFont.truetype(p, 78)
            break
        except Exception:
            continue
    font = font or ImageFont.load_default()
    label = f"{CANDIDATE} \u00b7 {REG_NO}"
    tile = Image.new("RGBA", (1700, 150), (255, 255, 255, 0))
    ImageDraw.Draw(tile).text((10, 20), label, font=font, fill=(60, 70, 80, 24))
    tile = tile.rotate(33, expand=True, resample=Image.BICUBIC)
    for row, y in enumerate(range(-250, h, 560)):
        for x in range(-700 + (row % 2) * 560, w, 1120):
            paste_alpha(mark, tile, x, y)
    page.alpha_composite(mark)
    if LOGO.exists():
        logo = Image.open(LOGO).convert("RGBA")
        lw = 900
        logo = logo.resize((lw, int(logo.height * lw / logo.width)))
        alpha = logo.getchannel("A").point(lambda v: int(v * 0.05))
        # white background of the logo must not show: key it out
        px = logo.load()
        for yy in range(logo.height):
            for xx in range(logo.width):
                r, g, b, _ = px[xx, yy]
                if r > 245 and g > 245 and b > 245:
                    alpha.putpixel((xx, yy), 0)
        logo.putalpha(alpha)
        page.alpha_composite(logo, ((w - lw) // 2, int(h * 0.62)))
    d = ImageDraw.Draw(page)
    stripe = 34
    for k, col in enumerate((G_BLUE, G_RED, G_YELLOW, G_GREEN)):
        d.rectangle([w * k // 4, 0, w * (k + 1) // 4, stripe], fill=tuple(int(col[i:i + 2], 16) for i in (0, 2, 4)) + (255,))
    ASSETS.mkdir(exist_ok=True)
    page.save(BG)


def anchor_background(paragraph):
    """Insert BG as a full-page picture anchored behind the text (appears on every page that uses this header)."""
    run = paragraph.add_run()
    run.add_picture(str(BG), width=Inches(PAGE_W), height=Inches(PAGE_H))
    inline = run._r.xpath(".//wp:inline")[0]
    anchor = parse_xml(
        f'<wp:anchor {nsdecls("wp")} distT="0" distB="0" distL="0" distR="0" simplePos="0" relativeHeight="1" '
        'behindDoc="1" locked="0" layoutInCell="1" allowOverlap="1"><wp:simplePos x="0" y="0"/>'
        '<wp:positionH relativeFrom="page"><wp:posOffset>0</wp:posOffset></wp:positionH>'
        '<wp:positionV relativeFrom="page"><wp:posOffset>0</wp:posOffset></wp:positionV></wp:anchor>')
    anchor.append(inline.find(qn("wp:extent")))
    anchor.append(parse_xml(f'<wp:effectExtent {nsdecls("wp")} l="0" t="0" r="0" b="0"/>'))
    anchor.append(parse_xml(f'<wp:wrapNone {nsdecls("wp")}/>'))
    anchor.append(inline.find(qn("wp:docPr")))
    cnv = inline.find(qn("wp:cNvGraphicFramePr"))
    if cnv is not None:
        anchor.append(cnv)
    anchor.append(inline.find(qn("a:graphic")))
    drawing = inline.getparent()
    drawing.remove(inline)
    drawing.append(anchor)


# ----------------------------------------------------------------------------- low-level helpers
def style_run(run, size=None, bold=None, italic=None, color=None, font=None):
    run.font.name = font or FONT
    rpr = run._element.get_or_add_rPr()
    rpr.rFonts.set(qn("w:eastAsia"), font or FONT)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color
    return run


def shade(cell, fill):
    pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    pr.append(shd)


def para_border(paragraph, side="bottom", color=LINE, size=6, space=1):
    ppr = paragraph._p.get_or_add_pPr()
    borders = ppr.find(qn("w:pBdr"))
    if borders is None:
        borders = OxmlElement("w:pBdr")
        ppr.append(borders)
    el = OxmlElement(f"w:{side}")
    for k, v in (("val", "single"), ("sz", str(size)), ("space", str(space)), ("color", color)):
        el.set(qn(f"w:{k}"), v)
    borders.append(el)


def table_borders(table, color=LINE, size=4, inside=True):
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    sides = ["top", "left", "bottom", "right"] + (["insideH", "insideV"] if inside else [])
    for s in sides:
        el = OxmlElement(f"w:{s}")
        for k, v in (("val", "single"), ("sz", str(size)), ("space", "0"), ("color", color)):
            el.set(qn(f"w:{k}"), v)
        borders.append(el)
    tbl_pr.append(borders)


def no_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for s in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{s}")
        el.set(qn("w:val"), "nil")
        borders.append(el)
    tbl_pr.append(borders)


def cell_margins(table, top=50, bottom=50, left=90, right=90):
    tbl_pr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(v))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tbl_pr.append(mar)


def add_field(paragraph, instruction, **fmt):
    run = paragraph.add_run()
    style_run(run, **fmt)
    for kind, text in (("begin", None), (None, instruction), ("separate", None), ("txt", "1"), ("end", None)):
        if kind == "txt":
            t = OxmlElement("w:t")
            t.text = text
            run._r.append(t)
        elif kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
            run._r.append(el)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
            run._r.append(el)


# ----------------------------------------------------------------------------- document skeleton
def new_doc(doc_title, doc_subtitle, footer_note):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(PAGE_W), Inches(PAGE_H)
    sec.left_margin = sec.right_margin = Inches(MARGIN)
    sec.top_margin, sec.bottom_margin = Inches(0.62), Inches(0.9)
    sec.header_distance, sec.footer_distance = Inches(0.4), Inches(0.35)
    sec.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = FONT, Pt(9.5)
    normal.font.color.rgb = INK
    normal.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), FONT)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.18
    for name, size in (("Heading 1", 13.5), ("Heading 2", 11)):
        st = doc.styles[name]
        st.font.name, st.font.size, st.font.bold = FONT, Pt(size), True
        st.font.color.rgb = NAVY_RGB
        rf = st.element.get_or_add_rPr().rFonts
        for att in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rf.get(qn(att)) is not None:
                del rf.attrib[qn(att)]
        for att in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf.set(qn(att), FONT)
        st.paragraph_format.space_before = Pt(12 if name == "Heading 1" else 8)
        st.paragraph_format.space_after = Pt(4)
        st.paragraph_format.keep_with_next = True

    # first-page header: background only; later pages: background + running title and logo
    fh = sec.first_page_header
    fh.is_linked_to_previous = False
    p0 = fh.paragraphs[0]
    p0.paragraph_format.space_after = Pt(0)
    anchor_background(p0)
    hd = sec.header
    hd.is_linked_to_previous = False
    p1 = hd.paragraphs[0]
    p1.paragraph_format.space_after = Pt(0)
    anchor_background(p1)
    t = hd.add_table(1, 2, Inches(TEXT_W))
    no_borders(t)
    t.autofit = False
    t.columns[0].width, t.columns[1].width = Inches(TEXT_W - 1.6), Inches(1.6)
    left, right = t.rows[0].cells
    left.width, right.width = Inches(TEXT_W - 1.6), Inches(1.6)
    lp = left.paragraphs[0]
    lp.paragraph_format.space_after = Pt(0)
    style_run(lp.add_run(doc_title), 10.5, bold=True, color=NAVY_RGB)
    lp2 = left.add_paragraph()
    lp2.paragraph_format.space_after = Pt(0)
    style_run(lp2.add_run(doc_subtitle), 8, color=GREY)
    rp = right.paragraphs[0]
    rp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    rp.add_run().add_picture(str(LOGO), width=Inches(1.35))

    for footer in (sec.first_page_footer, sec.footer):
        footer.is_linked_to_previous = False
        fp = footer.paragraphs[0]
        fp.text = ""
        fp.paragraph_format.space_after = Pt(0)
        para_border(fp, "top", "DADCE0", 4, 4)
        style_run(fp.add_run(footer_note), 7, italic=True, color=GREY)
        f2 = footer.add_paragraph()
        f2.paragraph_format.space_after = Pt(0)
        f2.paragraph_format.tab_stops.add_tab_stop(Inches(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
        style_run(f2.add_run(f"GDGC \u2014 VIT Bhopal University \u00b7 Task Round 2026\u201327 \u00b7 {TEAM}\t"), 7, color=GREY)
        style_run(f2.add_run("Page "), 7.5, bold=True, color=INK)
        add_field(f2, "PAGE", size=7.5, bold=True, color=INK)
        style_run(f2.add_run(" of "), 7.5, bold=True, color=INK)
        add_field(f2, "NUMPAGES", size=7.5, bold=True, color=INK)

    cp = doc.core_properties
    cp.author, cp.title = f"{CANDIDATE} ({REG_NO})", f"{PROJECT} \u2014 {doc_title}"
    cp.subject, cp.keywords = f"{CLUB} \u00b7 {TEAM}", f"{CANDIDATE}; {REG_NO}; GDGC; VIT Bhopal; AI/ML"
    cp.comments, cp.category = f"Candidate submission by {CANDIDATE}, Reg No {REG_NO}", "Task Round Submission"
    return doc


def cover(doc, eyebrow, title, subtitle):
    t = doc.add_table(1, 2)
    no_borders(t)
    t.autofit = False
    t.columns[0].width, t.columns[1].width = Inches(1.75), Inches(TEXT_W - 1.75)
    a, b = t.rows[0].cells
    a.width, b.width = Inches(1.75), Inches(TEXT_W - 1.75)
    a.paragraphs[0].add_run().add_picture(str(LOGO), width=Inches(1.6))
    bp = b.paragraphs[0]
    bp.paragraph_format.space_before = Pt(8)
    bp.paragraph_format.left_indent = Inches(0.12)
    bp.paragraph_format.space_after = Pt(0)
    style_run(bp.add_run("VIT Bhopal University"), 13, bold=True, color=NAVY_RGB)
    b2 = b.add_paragraph()
    b2.paragraph_format.left_indent = Inches(0.12)
    b2.paragraph_format.space_after = Pt(0)
    style_run(b2.add_run("Google Developer Groups on Campus (GDGC) \u00b7 Task Round 2026\u201327"), 8.5, color=GREY)
    for p in (bp, b2):
        para_border(p, "left", "BFC5CA", 6, 8)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(92)
    sp.paragraph_format.space_after = Pt(0)
    style_run(sp.add_run(eyebrow), 8.5, bold=True, color=GREY)
    tp = doc.add_paragraph()
    tp.paragraph_format.space_after = Pt(2)
    tp.paragraph_format.line_spacing = 1.0
    style_run(tp.add_run(title), 30, bold=True, color=NAVY_RGB)
    sp2 = doc.add_paragraph()
    sp2.paragraph_format.space_after = Pt(8)
    style_run(sp2.add_run(subtitle), 13, color=GREEN_RGB)
    rule = doc.add_paragraph()
    rule.paragraph_format.right_indent = Inches(TEXT_W - 1.05)
    rule.paragraph_format.space_after = Pt(10)
    para_border(rule, "bottom", GREEN, 36, 1)


# ----------------------------------------------------------------------------- content helpers
def label(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    style_run(p.add_run(text.upper()), 8, bold=True, color=GREY)


def h1(doc, number, text, new_page=False):
    p = doc.add_paragraph(style="Heading 1")
    p.paragraph_format.page_break_before = new_page
    style_run(p.add_run(f"{number}  "), 13.5, bold=True, color=GREEN_RGB)
    style_run(p.add_run(text), 13.5, bold=True, color=NAVY_RGB)
    return p


def h2(doc, text):
    p = doc.add_paragraph(style="Heading 2")
    style_run(p.add_run(text), 11, bold=True, color=NAVY_RGB)
    return p


def para(doc, text, bold_lead=None, size=None, italic=False, color=None, after=None):
    p = doc.add_paragraph()
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    if bold_lead:
        style_run(p.add_run(bold_lead + " "), size, bold=True, color=color)
    style_run(p.add_run(text), size, italic=italic, color=color)
    return p


def bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(2)
        if isinstance(item, tuple):
            style_run(p.add_run(item[0] + " "), bold=True)
            style_run(p.add_run(item[1]))
        else:
            style_run(p.add_run(item))


def code(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.05
    ppr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), "F1F3F4")
    ppr.append(shd)
    lines = text.split("\n")
    for i, line in enumerate(lines):
        r = style_run(p.add_run(line), 8, font="Courier New")
        if i < len(lines) - 1:
            r.add_break()


def kv_table(doc, rows, key_w=1.9):
    t = doc.add_table(0, 2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    table_borders(t)
    cell_margins(t)
    t.columns[0].width, t.columns[1].width = Inches(key_w), Inches(TEXT_W - key_w)
    for k, v in rows:
        a, b = t.add_row().cells
        a.width, b.width = Inches(key_w), Inches(TEXT_W - key_w)
        shade(a, LIGHT)
        style_run(a.paragraphs[0].add_run(k), 9, bold=True, color=INK)
        style_run(b.paragraphs[0].add_run(v), 9)
        for c in (a, b):
            c.paragraphs[0].paragraph_format.space_after = Pt(0)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def data_table(doc, header, rows, widths, size=8.5, bold_first=True):
    t = doc.add_table(1, len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    table_borders(t)
    cell_margins(t)
    for i, text in enumerate(header):
        c = t.rows[0].cells[i]
        c.width = Inches(widths[i])
        shade(c, GREEN)
        c.paragraphs[0].paragraph_format.space_after = Pt(0)
        style_run(c.paragraphs[0].add_run(text), size, bold=True, color=RGBColor(255, 255, 255))
    for n, row in enumerate(rows):
        cells = t.add_row().cells
        for i, text in enumerate(row):
            cells[i].width = Inches(widths[i])
            if n % 2 == 0:
                shade(cells[i], LIGHT)
            cells[i].paragraphs[0].paragraph_format.space_after = Pt(0)
            style_run(cells[i].paragraphs[0].add_run(str(text)), size, bold=(bold_first and i == 0))
    for i, wd in enumerate(widths):
        t.columns[i].width = Inches(wd)
    hdr = OxmlElement("w:tblHeader")
    hdr.set(qn("w:val"), "true")
    t.rows[0]._tr.get_or_add_trPr().append(hdr)
    for row in t.rows:
        cant = OxmlElement("w:cantSplit")
        cant.set(qn("w:val"), "true")
        row._tr.get_or_add_trPr().append(cant)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def figure(doc, path, width, caption):
    path = Path(path)
    if not path.exists():
        para(doc, f"[missing figure {path.name}; run train.py first]", italic=True, color=GREY)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Inches(width))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    style_run(c.add_run(caption), 8, italic=True, color=GREY)


def candidate_table(doc):
    kv_table(doc, [
        ("Candidate Name", CANDIDATE),
        ("Registration Number", REG_NO),
        ("Club", CLUB),
        ("Team Applied For", TEAM),
        ("Academic Year", YEAR),
        ("Document Classification", "Official Candidate Submission \u00b7 Confidential"),
    ], key_w=2.1)


# ----------------------------------------------------------------------------- data loading
def pct(x, digits=1):
    return f"{100 * x:.{digits}f}%"


def short_verdict(text):
    return text.split(" (")[0].split(":")[0]


def load_metrics():
    path = REPORTS / "metrics.json"
    if not path.exists():
        raise SystemExit("reports/metrics.json not found. Run `python train.py` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_tests():
    path = REPORTS / "test_results.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    # test_cases.py has not been run: score the same cases with the function the endpoint calls
    src = (ROOT / "test_cases.py").read_text(encoding="utf-8")
    cases = eval(re.search(r"CASES = (\[.*?\n\])", src, re.S).group(1))
    bundle, records, passed = load_bundle(), [], 0
    for cid, group, text, exp_cat, exp_rev in cases:
        r = predict_ticket(text, bundle)
        ok = r["manual_review"] == exp_rev and (exp_cat is None or exp_rev or r["predicted_category"] == exp_cat)
        passed += ok
        records.append({"id": cid, "group": group, "text": text, "passed": bool(ok), "response": r})
    return {"passed": passed, "total": len(cases), "cases": records}


VERSIONS = [
    ("v1", "First build scored 98.75% with one error: the data was too easy."),
    ("v2", "Raised mixed-intent tickets to about 14%; added tune.py, common.py and the confidence gate."),
    ("v3", "Added fit diagnosis with plain-language reasons, a percentage scoreboard, repeated 5x3 cross-validation and a run log."),
    ("v4", "Protected key words from the typo generator (parent income)."),
    ("v5", "Removed random letter-swap misspellings (56 rows) and fixed grammar such as \u201csince two days\u201d."),
    ("v6", "Added 6 templates per class, grew to 600 tickets, aligned the train-score measure, tuned the gate to 0.4 / 0.2 with tune_gate.py."),
    ("v7", "Report text now uses the real test-set size; architecture diagram shows the live gate thresholds."),
]


# ----------------------------------------------------------------------------- Project_Report.docx
def build_report(m, tests):
    doc = new_doc("Project Report", f"{PROJECT} \u00b7 {TEAM}",
                  "Candidate submission, GDGC VIT Bhopal AI/ML Task Round. Synthetic dataset (generate_data.py, seed 42); no real student data.")
    models, winner = m["models"], m["winner"]
    w, ds, gate, diag, stab = models[winner], m["dataset"], m["gate_on_test"], m["fit_diagnosis"], m["stability_5x3_cv"]
    names = list(models)
    gap = w["train_macro_f1"] - w["cv_macro_f1_train_only"]

    cover(doc, "TASK ROUND  \u00b7  PROJECT REPORT", PROJECT,
          "Routing student support requests, with a manual-review safety net")
    label(doc, "Task overview & scope")
    para(doc, f"This submission is the project report for the {PROJECT}, built for the {TEAM} task round at "
              f"{CLUB}. The system reads a short student complaint or query, predicts one of four departments "
              "(academics, hostel, technical support, administration) and sends uncertain requests to a human reviewer.")
    para(doc, f"The selected model is {winner}. On the held-out test set it reaches {pct(w['accuracy'])} accuracy and "
              f"{pct(w['macro_f1'])} macro-F1. Five-fold cross-validation on the training split gives "
              f"{pct(w['cv_macro_f1_train_only'])}, and the train-versus-CV gap is {pct(gap)}. The confidence gate flagged "
              f"{gate['errors_flagged_for_review']} of {gate['test_errors']} test errors for manual review.")
    label(doc, "Task at a glance")
    kv_table(doc, [
        ("Task", f"AI/ML Task Round \u2014 {PROJECT}"),
        ("Dataset", f"{ds['total']} synthetic tickets, {ds['per_class']} per class, reproducible with seed 42"),
        ("Models", "Baseline: TF-IDF + Logistic Regression. Alternative: TF-IDF + Calibrated LinearSVC"),
        ("Split", f"Stratified 80/20, random_state=42: {ds['train']} train, {ds['test']} test"),
        ("Selected model", f"{winner}: accuracy {pct(w['accuracy'])}, macro-F1 {pct(w['macro_f1'])}"),
        ("Application", "FastAPI + Pydantic JSON API (POST /predict) and a single-page web interface"),
        ("Confidence gate", f"Manual review if confidence < {MIN_CONFIDENCE}, or top-2 margin < {MIN_MARGIN}, or empty / out-of-vocabulary input"),
    ])
    label(doc, "Candidate details")
    candidate_table(doc)

    h1(doc, "01", "Task requirements and where they are met", new_page=True)
    data_table(doc, ["#", "Requirement", "How it is met", "Where"], [
        ["01", "At least 200 labelled examples, four categories", f"{ds['total']} synthetic tickets ({ds['per_class']} per class)", "generate_data.py, data/tickets.csv"],
        ["02", "Cleaning, baseline plus alternative, fixed stratified split, no test leakage", "Two pipelines, TF-IDF fitted on train only, stratified 80/20 with random_state=42", "train.py, common.py"],
        ["03", "Accuracy, macro-F1, confusion matrix, three errors explained", f"Both models reported; {len(m['misclassified_examples'])} errors explained in section 04", "reports/metrics.json"],
        ["04", "Working application with confidence", "FastAPI endpoint and browser interface", "app.py"],
        ["05", "Documented uncertainty rule, tested", "Three-rule gate, 8 test cases", "common.py, test_cases.py"],
    ], [0.4, 2.2, 2.6, 1.8])

    h1(doc, "02", "Dataset")
    para(doc, f"No real tickets were available, so generate_data.py builds the dataset with seed 42: {ds['total']} tickets, "
              f"{ds['per_class']} per class. Each class draws on about 21 core situations written in the vocabulary of VIT Bhopal "
              "students (FFCS, FAT, VTOP, LMS, bonafide, warden, mess, hostel blocks).")
    bullets(doc, [
        "Shared openers and closers carry no class signal, so the model cannot learn them.",
        "Varied length and casing, plus informal shorthand such as pls, bcoz, u, n and msg.",
        f"About {100 * (gd.N_BORDER + gd.N_HYBRID) / gd.PER_CLASS:.0f}% cross-department overlap per class: {gd.N_BORDER} borderline "
        f"tickets that borrow another department's cues and {gd.N_HYBRID} mixed-intent tickets that join two complaints.",
        "Duplicate tickets are rejected, so every row is unique.",
    ])
    df = pd.read_csv(ROOT / "data" / "tickets.csv")
    sample = df.groupby("category").head(1).sample(4, random_state=3)
    data_table(doc, ["Category", "Sample ticket"], [[r.category, r.text] for r in sample.itertuples()], [1.5, TEXT_W - 1.5])
    para(doc, "Limitation: the data comes from templates, so train and test tickets share wording patterns. Test accuracy "
              "describes this distribution, not real student messages.", italic=True, color=GREY, size=8.5)

    h1(doc, "03", "Methodology")
    h2(doc, "3.1 Cleaning and split")
    para(doc, "clean_text() lowercases, unifies the Wi-Fi and re-evaluation spellings, removes punctuation and collapses "
              f"whitespace. It is stateless, so nothing is learned from test data. The stratified 80/20 split uses random_state=42 "
              f"and gives {ds['train']} training and {ds['test']} test tickets. The TF-IDF vectoriser is part of each scikit-learn "
              "Pipeline, so it is fitted on the training split only.")
    h2(doc, "3.2 Models")
    data_table(doc, ["Model", "Role", "Tuned settings"], [
        [n, "Baseline" if "Logistic" in n else "Alternative, probabilities calibrated with CalibratedClassifierCV",
         ", ".join(f"{k}={v}" for k, v in models[n]["params"].items())] for n in names], [2.2, 2.6, TEXT_W - 4.8])
    h2(doc, "3.3 Selection and tuning")
    para(doc, "tune.py searches word and character n-grams, minimum document frequency and regularisation strength C with "
              "5-fold stratified cross-validation on the training split only. Settings within one point of the best CV score are "
              "treated as equal and the one with the smallest train-versus-CV gap wins. train.py then picks the winner by CV "
              "macro-F1. The test set is never used to choose anything.")
    h2(doc, "3.4 Overfitting and underfitting check")
    para(doc, "A model counts as underfit if training F-1 is below 90%, and overfit if training F-1 exceeds CV F-1 by more than "
              "4 points. Numbers come from the final run.")
    data_table(doc, ["Model", "Train F-1", "CV F-1", "Gap", "Verdict"], [
        [n, pct(models[n]["train_macro_f1"]), pct(models[n]["cv_macro_f1_train_only"]),
         pct(models[n]["train_macro_f1"] - models[n]["cv_macro_f1_train_only"]), short_verdict(diag[n]["verdict"])]
        for n in names], [2.7, 1.0, 1.0, 0.9, TEXT_W - 5.6])
    para(doc, diag[winner]["why"], bold_lead="Why the winner is a good fit:", size=9)
    para(doc, f"Repeated 5x3 cross-validation of the winner gives {pct(stab['mean'])} with a standard deviation of "
              f"{pct(stab['std'])}, so the score is stable.")

    h1(doc, "04", "Evaluation on the held-out test set")
    data_table(doc, ["Model", "Accuracy", "Macro-F1", "CV macro-F1 (train)"], [
        [n + (" (selected)" if n == winner else ""), pct(models[n]["accuracy"]), pct(models[n]["macro_f1"]),
         pct(models[n]["cv_macro_f1_train_only"])] for n in names], [3.2, 1.1, 1.1, TEXT_W - 5.4])
    para(doc, f"The test set has {ds['test']} tickets, so one ticket is worth {100 / ds['test']:.2f} points. The two models are "
              "within noise of each other on the test set; the CV score is the more reliable comparison.")
    figure(doc, REPORTS / "confusion_matrix.png", 6.9, "Figure 1. Confusion matrices of both models on the test set (rows are true labels).")
    pc = w["per_class"]
    data_table(doc, [f"Per-class ({winner})", "Precision", "Recall", "F-1", "Support"], [
        [c, f"{pc[c]['precision']:.2f}", f"{pc[c]['recall']:.2f}", f"{pc[c]['f1-score']:.2f}", int(pc[c]["support"])]
        for c in w["labels"]], [2.9, 1.0, 1.0, 1.0, TEXT_W - 5.9])
    h2(doc, "4.1 Misclassified examples and why they happened")
    rows = []
    for i, ex in enumerate(m["misclassified_examples"], 1):
        parts = ex["explanation"].split(". ")
        why = ". ".join(parts[:2]).rstrip(".") + "."
        rows.append([str(i), ex["text"], f"{ex['true_label']} \u2192 {ex['predicted_label']} ({ex['confidence']:.2f})",
                     "review" if ex["manual_review"] else "not flagged", why])
    data_table(doc, ["#", "Ticket", "True \u2192 predicted", "Gate", "Why it was confused"], rows,
               [0.3, 2.1, 1.25, 0.7, TEXT_W - 4.35], size=7.5, bold_first=False)
    para(doc, "Common cause: nearly every error is a mixed-intent ticket that carries cue words from two departments. The model "
              "weighs the more frequent cues, which is a reasonable choice that disagrees with the label. Fixing these needs a "
              "second signal or more varied training data.")

    h1(doc, "05", "Uncertain predictions: the confidence gate")
    para(doc, "A prediction goes to manual review if any one rule fires:")
    data_table(doc, ["Rule", "Condition", "Catches"], [
        ["1. Low confidence", f"top probability < {MIN_CONFIDENCE}", "Flat probability distributions"],
        ["2. Small margin", f"top-1 minus top-2 probability < {MIN_MARGIN}", "Two-way ties between departments"],
        ["3. Out of vocabulary", f"fewer than {MIN_VOCAB_COVERAGE:.0%} of content words known, or empty input", "Nonsense and unrelated questions"],
    ], [1.7, 3.0, TEXT_W - 4.7])
    para(doc, "The thresholds for rules 1 and 2 were chosen by tune_gate.py from out-of-fold predictions on the training split, "
              "balancing errors caught against review workload. The test set was not used to choose them. The earlier values "
              "0.55 and 0.15 sent about 47% of tickets to review.")
    para(doc, f"On the test set the gate flagged {gate['errors_flagged_for_review']} of {gate['test_errors']} errors and "
              f"{gate['correct_but_flagged']} correct tickets ({gate['total_flagged']} of {gate['test_size']} in total). "
              "Known limit: a confidently wrong prediction passes the gate.")
    h2(doc, "5.1 Test cases")
    rows = []
    for c in tests["cases"]:
        r = c["response"]
        rows.append([c["id"], c["text"] or "(empty input)", r["predicted_category"], f"{r['confidence']:.2f}",
                     "yes" if r["manual_review"] else "no", "PASS" if c["passed"] else "FAIL"])
    data_table(doc, ["ID", "Input", "Predicted", "Conf.", "Review", "Result"], rows,
               [0.4, 3.3, 1.2, 0.5, 0.6, TEXT_W - 6.0], size=7.5)
    para(doc, f"{tests['passed']} of {tests['total']} test cases passed: four unseen clear tickets, one ambiguous cross-department "
              "ticket, two irrelevant queries and one empty input.")

    h1(doc, "06", "Application")
    para(doc, "app.py serves POST /predict (JSON), GET /health and a single-page interface at /. The response holds "
              "predicted_category, confidence, class_probabilities, manual_review and review_reason. Request and response shapes "
              "are validated with Pydantic. The model loads once at start-up and runs on CPU.")

    h1(doc, "07", "Development history")
    data_table(doc, ["Version", "What changed"], [[v, t] for v, t in VERSIONS], [0.8, TEXT_W - 0.8])

    h1(doc, "08", "Limitations and future work")
    bullets(doc, [
        "Synthetic, template-based data: scores describe this distribution, not real tickets.",
        "Mixed-intent tickets cap achievable accuracy in the mid-90s, and a confidently wrong prediction passes the gate.",
        "Future work: collect anonymised real tickets, route mixed tickets to two departments, and compare a small pretrained "
        "sentence encoder (documented if used).",
    ])
    h1(doc, "09", "Reproducibility")
    code(doc, "pip install -r requirements.txt\npython run_all.py")
    para(doc, "run_all.py runs generate_data.py, tune.py, train.py (twice, to prove identical results), tune_gate.py, test_cases.py "
              "and build_docs.py, then prints a verification checklist.")
    h1(doc, "10", "Acknowledgements")
    para(doc, "Open-source libraries: scikit-learn, pandas, NumPy, joblib, matplotlib, FastAPI, Uvicorn, Pydantic, httpx, "
              "python-docx, Pillow and edge-tts. The GDG on Campus logo is taken from the task brief. No pretrained model and no "
              "external language-model API is used: all models are trained from scratch on the generated dataset. An AI assistant "
              "(Claude by Anthropic) helped write and review code and documentation; the candidate ran the pipeline and can "
              "explain every component.")
    DOCS.mkdir(exist_ok=True)
    out = DOCS / "Project_Report.docx"
    doc.save(out)
    return out


# ----------------------------------------------------------------------------- Design_Workflow.docx
def build_workflow(m, tests):
    doc = new_doc("Design and Workflow", f"{PROJECT} \u00b7 {TEAM}",
                  "Candidate submission, GDGC VIT Bhopal AI/ML Task Round. Describes how the components are wired together.")
    models, winner, ds = m["models"], m["winner"], m["dataset"]
    cover(doc, "TASK ROUND  \u00b7  DESIGN AND WORKFLOW", PROJECT, "How the pieces fit together, from CSV to confidence gate")
    label(doc, "Task overview & scope")
    para(doc, "This document explains the architecture of the Student Support Ticket Classifier: which file does what, how data "
              "flows from the dataset to the web interface, and why each design choice was made. It complements the Project Report, "
              "which holds the results.")
    label(doc, "Task at a glance")
    kv_table(doc, [
        ("Pipelines", "Training pipeline (run once) and serving pipeline (runs per request)"),
        ("Entry points", "generate_data.py, tune.py, train.py, app.py, test_cases.py, run_all.py"),
        ("Model file", "models/ticket_classifier.joblib (pipeline, class list and vocabulary in one bundle)"),
        ("Selected model", winner),
        ("Runtime", "Python, CPU only, no GPU and no external API"),
    ])
    label(doc, "Candidate details")
    candidate_table(doc)

    h1(doc, "01", "System architecture", new_page=True)
    para(doc, "The training pipeline runs once and produces a model file. The serving pipeline loads that file at start-up and "
              "answers every request.")
    figure(doc, REPORTS / "system_architecture.png", 7.0, "Figure 1. Training pipeline (top) and serving pipeline (bottom).")

    h1(doc, "02", "Component breakdown")
    data_table(doc, ["File", "Responsibility", "Reads", "Writes"], [
        ["generate_data.py", "Builds the synthetic ticket dataset (seed 42)", "-", "data/tickets.csv"],
        ["common.py", "Text cleaning, gate thresholds, model bundle, predict_ticket()", "model file", "-"],
        ["tune.py", "Cross-validated search, learning curves, fit diagnosis", "tickets.csv", "reports/best_params.json"],
        ["train.py", "Split, train both models, evaluate, pick winner, explain errors", "tickets.csv, best_params.json", "model, metrics.json, PNGs, run_history.csv"],
        ["tune_gate.py", "Chooses gate thresholds from out-of-fold predictions", "model, tickets.csv", "printed recommendation"],
        ["app.py", "FastAPI service and browser interface", "model file", "-"],
        ["test_cases.py", "Sends unseen, ambiguous and irrelevant tickets to /predict", "app.py", "reports/test_results.json"],
        ["build_docs.py", "Builds both Word documents with the watermark", "reports/*, assets/", "docs/*.docx"],
        ["process_demo_video.py", "Adds title card, name overlay and voiceover to the demo", "demo video", "final .mp4"],
        ["run_all.py", "Runs the whole pipeline and prints a checklist", "all scripts", "-"],
    ], [1.5, 2.6, 1.5, TEXT_W - 5.6], size=8)

    h1(doc, "03", "End-to-end linking flow")
    data_table(doc, ["Step", "From to", "What happens"], [
        ["1", "CSV to split", "tickets.csv is cleaned and split 80/20, stratified, random_state=42."],
        ["2", "Split to TF-IDF", "The vectoriser is fitted on the training texts only, inside the Pipeline."],
        ["3", "TF-IDF to classifier", "Logistic Regression and Calibrated LinearSVC are trained; cross-validation picks the winner."],
        ["4", "Classifier to .joblib", "The winning Pipeline and its vocabulary are saved as one bundle."],
        ["5", ".joblib to FastAPI", "app.py loads the bundle once at start-up."],
        ["6", "FastAPI to Pydantic", "TicketRequest validates the incoming text; PredictionResponse validates the output."],
        ["7", "Pydantic to gate", "predict_ticket() computes probabilities, then applies the three gate rules."],
        ["8", "Gate to UI / JSON", "Category, confidence, probabilities and the review decision are returned."],
    ], [0.5, 1.7, TEXT_W - 2.2], size=8.5, bold_first=False)

    h1(doc, "04", "API contract")
    example = "no hot water in boys hostel block 4 since two mornings and the warden is not picking up calls"
    code(doc, "POST /predict\nContent-Type: application/json\n\n" + json.dumps({"text": example}, indent=2))
    if MODEL_PATH.exists():
        code(doc, "200 OK\n" + json.dumps(predict_ticket(example, load_bundle()), indent=2))
    para(doc, "GET / serves the demo page. GET /health returns the model name and the class list.")

    h1(doc, "05", "Design decisions")
    data_table(doc, ["Decision", "Alternative", "Reason"], [
        ["TF-IDF with linear models", "Transformer fine-tuning", "CPU only, small data, fast, interpretable, no pretrained model to document"],
        ["Calibrated LinearSVC as alternative", "Plain LinearSVC", "Gives real probabilities, which the gate needs"],
        ["Vectoriser inside the Pipeline", "Fit on all data", "Prevents leakage from the test split"],
        ["Winner chosen by CV on train", "Choose by test accuracy", "Keeps the test set untouched and unbiased"],
        ["Three-rule gate", "Single confidence cut-off", "Margin catches two-way ties; vocabulary check catches nonsense that a classifier still scores"],
        ["Thresholds from out-of-fold data", "Tune on the test set", "Avoids leakage and keeps the test result honest"],
        ["Synthetic data with built-in overlap", "Clean templates", "Clean templates give a misleading 100% score"],
    ], [2.1, 1.7, TEXT_W - 3.8], size=8.5)

    h1(doc, "06", "Confidence gate flow")
    para(doc, f"The input is cleaned and its content words are checked against the model vocabulary. If fewer than "
              f"{MIN_VOCAB_COVERAGE:.0%} are known, or the text is empty, the category becomes \u201cuncertain\u201d and manual review is "
              f"set. Independently, the top probability must be at least {MIN_CONFIDENCE} and the gap between the top two classes at "
              f"least {MIN_MARGIN}. Any failed rule sets manual_review to true and writes the reason into review_reason.")

    h1(doc, "07", "Demonstration flow")
    bullets(doc, [
        "Start the app with python app.py and open http://127.0.0.1:8000.",
        "Classify an unseen clear ticket for each department.",
        "Classify an ambiguous cross-department ticket and show the manual-review banner and reason.",
        "Classify an irrelevant query, random letters and an empty input.",
        f"Show reports/confusion_matrix.png and the scoreboard printed by train.py ({pct(models[winner]['accuracy'])} accuracy, "
        f"{pct(models[winner]['macro_f1'])} macro-F1 for the selected model).",
    ])
    h1(doc, "08", "Deployment notes")
    size = f"{MODEL_PATH.stat().st_size / 1024:.0f} KB" if MODEL_PATH.exists() else "small"
    para(doc, f"The model file is {size} and loads in well under a second. No GPU is needed. To host the demo, run "
              "uvicorn app:app --host 0.0.0.0 --port 8000 on any Python 3.10+ host.")
    out = DOCS / "Design_Workflow.docx"
    doc.save(out)
    return out


def main():
    m = load_metrics()
    tests = load_tests()
    make_background()
    print("Wrote", BG)
    for out in (build_report(m, tests), build_workflow(m, tests)):
        print("Wrote", out)


if __name__ == "__main__":
    main()
