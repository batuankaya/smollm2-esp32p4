"""Tez bölümlerini birleştirir: docs/tez.md ve docs/tez.docx üretir.

Çalıştırma (proje kökünden):
    python docs/tez/make_figures.py   # şekiller (CSV'den)
    python docs/tez/build_tez.py      # tez.md + tez.docx

Kaynak dosyalar docs/tez/NN_*.md'dir. Yalnızca onları düzenleyin, çıktılar her seferinde yeniden üretilir.
Biçim kuralları (kaynak md'lerde):
  # / ## / ###          bölüm / alt bölüm başlıkları ({.on} = numarasız ön/arka kısım başlığı)
  <!-- pagebreak -->    sayfa sonu
  <!-- kapak --> ... <!-- /kapak -->, <!-- ickapak --> ...   ortalanmış kapak satırları
  <!-- icindekiler -->, <!-- sekil_listesi -->, <!-- tablo_listesi -->   otomatik listeler
  <!-- bolum_baslangic -->   bundan sonra arap rakamıyla sayfa numarası (1'den)
  <!-- landscape --> ... <!-- /landscape -->   yatay sayfa (geniş tablolar)
  **Tablo X.Y.** başlık   tablo başlığı (tablonun üstünde)
  ![Şekil X.Y. başlık](figures/x.png)   şekil ve başlığı (şeklin altında)
  ```denklem ... ```     ortalanmış denklem
Word'de dosya açılınca alanların güncellenmesi istenir: "Evet" deyin (İçindekiler/listeler/sayfa numaraları).
"""
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
PARTS = sorted(HERE.glob("[0-9][0-9]_*.md"))
FONT = "Times New Roman"

# ------------------------------------------------------------------ ön işlem
src = "\n\n".join(p.read_text(encoding="utf-8").rstrip() for p in PARTS) + "\n"
lines = src.split("\n")

H_RE = re.compile(r"^(#{1,3}) (.+?)(\s*\{\.on\})?\s*$")
FIG_RE = re.compile(r"^!\[(Şekil [\d.]+\.?)\s*(.*?)\]\((.+?)\)\s*$")
TAB_RE = re.compile(r"^\*\*(Tablo [A-Z]?[\d.]+\.?)\*\*\s*(.*)$")

headings, figures, tables = [], [], []
in_code = False
for ln in lines:
    if ln.startswith("```"):
        in_code = not in_code
        continue
    if in_code:
        continue
    m = H_RE.match(ln)
    if m:
        headings.append((len(m.group(1)), m.group(2)))
    m = FIG_RE.match(ln)
    if m:
        figures.append((m.group(1).rstrip("."), m.group(2)))
    m = TAB_RE.match(ln)
    if m:
        tables.append((m.group(1).rstrip("."), m.group(2)))


def short(cap):
    """Liste için başlığın ilk cümlesi."""
    return cap.split(". ")[0].rstrip(".") + "."


# ------------------------------------------------------------------ Markdown
def build_md():
    out, skip_to = [], None
    toc_entries = [h for h in headings if h[1] not in ("ONAY SAYFASI", "BİLİMSEL ETİK BİLDİRİM SAYFASI", "ÖNSÖZ", "ÖZET", "ABSTRACT")]
    for ln in lines:
        s = ln.strip()
        if s in ("<!-- kapak -->", "<!-- ickapak -->"):
            out.append('<div align="center">\n')
            skip_to = "cover"
            continue
        if s in ("<!-- /kapak -->", "<!-- /ickapak -->"):
            out.append("\n</div>")
            skip_to = None
            continue
        if skip_to == "cover":
            out.append(f"**{s}**<br>" if s else "<br>")
            continue
        if s == "<!-- icindekiler -->":
            out.append("# İÇİNDEKİLER\n")
            for lvl, t in toc_entries:
                out.append("  " * (lvl - 1) + f"- {t}")
            continue
        if s == "<!-- sekil_listesi -->":
            out.append("# ŞEKİLLER DİZİNİ\n")
            out += [f"- **{n}.** {short(c)}" for n, c in figures]
            continue
        if s == "<!-- tablo_listesi -->":
            out.append("# TABLOLAR DİZİNİ\n")
            out += [f"- **{n}.** {short(c)}" for n, c in tables]
            continue
        if s == "<!-- pagebreak -->":
            out.append("\n---\n")
            continue
        if s.startswith("<!--"):
            continue
        m = H_RE.match(ln)
        if m:
            out.append(f"{m.group(1)} {m.group(2)}")
            continue
        m = FIG_RE.match(ln)
        if m:
            out.append(f"![{m.group(1)} {m.group(2)}](tez/{m.group(3)})\n\n*{m.group(1)} {m.group(2)}*")
            continue
        out.append(ln)
    (DOCS / "tez.md").write_text("\n".join(out), encoding="utf-8")
    print("yazıldı:", DOCS / "tez.md")


# ------------------------------------------------------------------ Word yardımcıları
def set_cell_shading(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def add_field(paragraph, instr):
    r = paragraph.add_run()
    b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin"); r._r.append(b)
    r = paragraph.add_run()
    t = OxmlElement("w:instrText"); t.set(qn("xml:space"), "preserve"); t.text = instr; r._r.append(t)
    r = paragraph.add_run()
    s = OxmlElement("w:fldChar"); s.set(qn("w:fldCharType"), "separate"); r._r.append(s)
    paragraph.add_run("(Alanı güncellemek için sağ tık → Alanı Güncelleştir / F9)")
    r = paragraph.add_run()
    e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end"); r._r.append(e)


def set_page_numbers(section, fmt, start=None):
    sectPr = section._sectPr
    pg = sectPr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType"); sectPr.append(pg)
    pg.set(qn("w:fmt"), fmt)
    if start is not None:
        pg.set(qn("w:start"), str(start))


def footer_page_field(section, show=True):
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    p.text = ""
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    if show:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_field(p, "PAGE")
        # alan yer tutucu metnini sayfa no için kısa tut
        for r in p.runs:
            if r.text.startswith("(Alanı"):
                r.text = "1"


INLINE_RE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\*[^*\s][^*]*?\*|\{\{.+?\}\})")


def add_inline(p, text, size=None, bold=False, italic=False):
    for part in INLINE_RE.split(text):
        if not part:
            continue
        b, i, code, ph = bold, italic, False, False
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            part, b = part[2:-2], True
        elif part.startswith("`") and part.endswith("`"):
            part, code = part[1:-1], True
        elif part.startswith("{{") and part.endswith("}}"):
            ph = True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            part, i = part[1:-1], True
        # iç içe biçim (ör. **`x`**)
        if b and ("`" in part or "*" in part) and not code:
            add_inline(p, part, size, True, i)
            continue
        r = p.add_run(part)
        r.bold, r.italic = b, i
        if code:
            r.font.name = "Consolas"
            r._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Consolas")
            r.font.size = Pt((size or 12) - 1.5)
        elif size:
            r.font.size = Pt(size)
        if ph:
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW


def para(doc, text="", style=None, align=None, size=None, bold=False, italic=False,
         space_after=6, line=1.5, first_indent=None, keep_next=False):
    p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(0)
    pf.line_spacing = line
    if align is not None:
        pf.alignment = align
    if first_indent is not None:
        pf.first_line_indent = first_indent
    if keep_next:
        pf.keep_with_next = True
    if text:
        add_inline(p, text, size, bold, italic)
    return p


def page_break(doc):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def setup_styles(doc):
    st = doc.styles["Normal"]
    st.font.name = FONT
    st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    for name, size, align, italic in (("Heading 1", 14, WD_ALIGN_PARAGRAPH.CENTER, False),
                                       ("Heading 2", 12, WD_ALIGN_PARAGRAPH.LEFT, False),
                                       ("Heading 3", 12, WD_ALIGN_PARAGRAPH.LEFT, True)):
        h = doc.styles[name]
        h.font.name = FONT
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.italic = italic
        h.font.color.rgb = RGBColor(0, 0, 0)
        rpr = h.element.get_or_add_rPr()
        rpr.get_or_add_rFonts().set(qn("w:ascii"), FONT)
        rpr.get_or_add_rFonts().set(qn("w:hAnsi"), FONT)
        rpr.get_or_add_rFonts().set(qn("w:eastAsia"), FONT)
        rf = rpr.get_or_add_rFonts()
        for att in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rf.get(qn(att)) is not None:
                del rf.attrib[qn(att)]
        h.paragraph_format.alignment = align
        h.paragraph_format.space_before = Pt(12)
        h.paragraph_format.space_after = Pt(12 if name == "Heading 1" else 6)
        h.paragraph_format.keep_with_next = True
        h.paragraph_format.line_spacing = 1.5
    for name in ("Sekil Basligi", "Tablo Basligi"):
        s = doc.styles.add_style(name, 1)  # paragraph
        s.base_style = doc.styles["Normal"]
        s.font.size = Pt(11)
        s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER if name.startswith("Sekil") else WD_ALIGN_PARAGRAPH.LEFT
        s.paragraph_format.space_after = Pt(6)
        s.paragraph_format.line_spacing = 1.0
    # açılışta alanları güncelle
    settings = doc.settings.element
    upd = OxmlElement("w:updateFields"); upd.set(qn("w:val"), "true")
    settings.append(upd)


def set_margins(section, landscape=False):
    section.page_height, section.page_width = (Cm(21.0), Cm(29.7)) if landscape else (Cm(29.7), Cm(21.0))
    section.orientation = WD_ORIENT.LANDSCAPE if landscape else WD_ORIENT.PORTRAIT
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(3.0) if not landscape else Cm(2.5)
    section.right_margin = Cm(2.5)
    section.footer_distance = Cm(1.25)


def add_table(doc, rows, landscape):
    header = rows[0]
    body = [r for r in rows[2:]]
    ncol = len(header)
    t = doc.add_table(rows=1 + len(body), cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    fs = 6.5 if landscape and ncol > 12 else (7.5 if ncol > 9 else (9 if ncol > 5 else 10))
    for ci, txt in enumerate(header):
        c = t.rows[0].cells[ci]
        c.paragraphs[0].paragraph_format.line_spacing = 1.0
        c.paragraphs[0].paragraph_format.space_after = Pt(0)
        add_inline(c.paragraphs[0], txt, fs, bold=True)
        set_cell_shading(c, "E7EEF8")
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
    for ri, r in enumerate(body, start=1):
        for ci in range(ncol):
            txt = r[ci] if ci < len(r) else ""
            c = t.rows[ri].cells[ci]
            c.paragraphs[0].paragraph_format.line_spacing = 1.0
            c.paragraphs[0].paragraph_format.space_after = Pt(0)
            add_inline(c.paragraphs[0], txt, fs)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def split_row(ln):
    s = ln.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


# ------------------------------------------------------------------ Word
def build_docx():
    doc = Document()
    setup_styles(doc)
    sec = doc.sections[0]
    set_margins(sec)
    footer_page_field(sec, show=False)  # kapak: numarasız
    state = {"landscape": False, "front_started": False}

    def new_section(landscape=None, numbering=None, start=None):
        s = doc.add_section(WD_SECTION.NEW_PAGE)
        if landscape is not None:
            state["landscape"] = landscape
        set_margins(s, state["landscape"])
        if numbering:
            set_page_numbers(s, numbering, start)
            footer_page_field(s)
        return s

    i, n = 0, len(lines)
    in_cover, cover_kind = False, None
    first_chapter = True
    after_body = False
    while i < n:
        ln = lines[i]
        s = ln.strip()
        # --- yönergeler
        if s in ("<!-- kapak -->", "<!-- ickapak -->"):
            in_cover, cover_kind = True, s
            i += 1
            continue
        if s in ("<!-- /kapak -->", "<!-- /ickapak -->"):
            in_cover = False
            i += 1
            continue
        if in_cover:
            if s:
                big = s.isupper() and len(s) > 40
                para(doc, s, align=WD_ALIGN_PARAGRAPH.CENTER, size=14 if big else 12,
                     bold=True, space_after=4, line=1.15)
            else:
                para(doc, "", space_after=10, line=1.0)
            i += 1
            continue
        if s == "<!-- pagebreak -->":
            # kapaktan sonra ön kısım bölümü (roma rakamı) başlar
            if cover_kind and not state["front_started"] and cover_kind == "<!-- ickapak -->":
                new_section(numbering="lowerRoman", start=1)
                state["front_started"] = True
            else:
                page_break(doc)
                first_chapter = True
            i += 1
            continue
        if s == "<!-- bolum_baslangic -->":
            new_section(numbering="decimal", start=1)
            after_body = True
            first_chapter = True
            i += 1
            continue
        if s == "<!-- landscape -->":
            new_section(landscape=True, numbering="decimal")
            i += 1
            continue
        if s == "<!-- /landscape -->":
            new_section(landscape=False, numbering="decimal")
            first_chapter = True
            i += 1
            continue
        if s in ("<!-- icindekiler -->", "<!-- sekil_listesi -->", "<!-- tablo_listesi -->"):
            title = {"<!-- icindekiler -->": "İÇİNDEKİLER", "<!-- sekil_listesi -->": "ŞEKİLLER DİZİNİ",
                     "<!-- tablo_listesi -->": "TABLOLAR DİZİNİ"}[s]
            if s == "<!-- icindekiler -->":
                para(doc, title, align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=12)
            else:
                doc.add_heading(title, level=1)
            p = para(doc, line=1.15)
            instr = {"<!-- icindekiler -->": 'TOC \\o "1-3" \\h \\z \\u',
                     "<!-- sekil_listesi -->": 'TOC \\h \\z \\t "Sekil Basligi,1"',
                     "<!-- tablo_listesi -->": 'TOC \\h \\z \\t "Tablo Basligi,1"'}[s]
            add_field(p, instr)
            i += 1
            continue
        if s.startswith("<!--"):
            i += 1
            continue
        # --- başlık
        m = H_RE.match(ln)
        if m:
            lvl, text = len(m.group(1)), m.group(2)
            if lvl == 1 and after_body and not first_chapter:
                page_break(doc)
            first_chapter = False
            h = doc.add_heading(text, level=lvl)
            i += 1
            continue
        # --- kod / denklem
        if s.startswith("```"):
            kind = s[3:].strip()
            body = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                body.append(lines[i])
                i += 1
            i += 1
            for b in body:
                if kind == "denklem":
                    p = para(doc, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2, line=1.15)
                    r = p.add_run(b.strip())
                    r.font.name = "Cambria Math"
                    r.font.size = Pt(12)
                else:
                    p = para(doc, space_after=0, line=1.0)
                    r = p.add_run(b)
                    r.font.name = "Consolas"
                    r.font.size = Pt(9)
            para(doc, "", space_after=4, line=1.0)
            continue
        # --- tablo
        if s.startswith("|"):
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            add_table(doc, rows, state["landscape"])
            continue
        # --- şekil
        m = FIG_RE.match(s)
        if m:
            img = HERE / m.group(3)
            p = para(doc, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2, line=1.0, keep_next=True)
            p.add_run().add_picture(str(img), width=Cm(15.5))
            cp = doc.add_paragraph(style="Sekil Basligi")
            add_inline(cp, f"**{m.group(1)}** {m.group(2)}", 11)
            i += 1
            continue
        # --- tablo başlığı
        m = TAB_RE.match(s)
        if m:
            cp = doc.add_paragraph(style="Tablo Basligi")
            cp.paragraph_format.keep_with_next = True
            add_inline(cp, f"**{m.group(1)}** {m.group(2)}", 11)
            i += 1
            continue
        # --- liste
        mb = re.match(r"^(\s*)- (.*)$", ln)
        mn = re.match(r"^(\s*)(\d+(?:[–-]\d+)?)\. (.*)$", ln)
        if mb or mn:
            indent = len((mb or mn).group(1))
            p = para(doc, space_after=3, line=1.5)
            pf = p.paragraph_format
            base = Cm(0.6 + 0.6 * (indent // 2))
            pf.left_indent = base
            pf.first_line_indent = Cm(-0.5)
            if mb:
                p.add_run("•\u00a0\u00a0")
                add_inline(p, mb.group(2))
            else:
                p.add_run(f"{mn.group(2)}.\u00a0")
                add_inline(p, mn.group(3))
            i += 1
            continue
        # --- boş satır
        if not s:
            i += 1
            continue
        # --- girintili devam satırı (liste içi paragraf)
        # --- normal paragraf (ardışık satırları birleştir)
        buf = [s]
        i += 1
        while i < n and lines[i].strip() and not re.match(r"^(#|\||```|<!--|!\[|\s*- |\s*\d+\. |\*\*Tablo)", lines[i].strip()):
            buf.append(lines[i].strip())
            i += 1
        text = " ".join(buf)
        small = text.startswith("*Kaynak:*") or text.startswith("*Not:*") or text[:1] in "ᵃᵇ"
        if small:
            # kaynak satırları ve dipnotlar: küçük, tek aralık; satır sonlarını koru
            for k, t in enumerate(buf):
                para(doc, t, size=10, space_after=2 if k < len(buf) - 1 else 10, line=1.0,
                     align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        else:
            para(doc, text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_indent=Cm(1.0) if after_body else None)

    out = DOCS / "tez.docx"
    doc.save(out)
    print("yazıldı:", out)


if __name__ == "__main__":
    build_md()
    build_docx()
