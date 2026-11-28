"""Builds the final SDP report (KLE Tech CSE-AI template) as .docx, then PDF.

    python build_report.py            # two passes: render, read page numbers, re-render
Numbers: outputs/logs/* (repository root). The unknown-object
tables are read from outputs/logs/unknown_eval_*.json when those files exist.
Placeholders the team must fill (names, USNs, guide, team number) are highlighted yellow.
"""
from __future__ import annotations

import json
from collections import Counter
import re
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX, WD_LINE_SPACING, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).parent
FIG = HERE / "figures"
LOGS = HERE.parents[1] / "outputs" / "logs"
OUTPUT = HERE / "Trustworthy_3D_Affordance_Final_Report.docx"
TITLE = "Trustworthy 3D Affordance Detection for Known and Unknown Objects"
SHORT = "Trustworthy 3D Affordance"
FONT = "Times New Roman"
TEXT_W = 6.0  # inches

# ============================================================== low-level helpers
def set_font(run, size=None, bold=None, italic=None, color=None, font=FONT):
    run.font.name = font
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), font)
    if size: run.font.size = Pt(size)
    if bold is not None: run.font.bold = bold
    if italic is not None: run.font.italic = italic
    if color: run.font.color.rgb = RGBColor.from_string(color)
    return run


def spacing(p, before=0, after=6, line=1.5, keep=False):
    f = p.paragraph_format
    f.space_before, f.space_after = Pt(before), Pt(after)
    f.line_spacing = line
    if keep: f.keep_with_next = True
    return p


def add_field(par, instr, size=None):
    for kind, text in (("begin", None), (None, instr), ("separate", None), (None, "1"), ("end", None)):
        r = par.add_run()
        set_font(r, size)
        if kind:
            fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), kind); r._element.append(fc)
        elif text == instr:
            it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = f" {instr} "; r._element.append(it)
        else:
            r.text = text


def border(p, sides=("top", "bottom"), sz=6, color="000000", space=1):
    ppr = p._p.get_or_add_pPr()
    pb = ppr.find(qn("w:pBdr"))
    if pb is None:
        pb = OxmlElement("w:pBdr"); ppr.append(pb)
    for s in sides:
        e = OxmlElement(f"w:{s}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz)); e.set(qn("w:space"), str(space)); e.set(qn("w:color"), color)
        pb.append(e)


def shade(cell, fill):
    tcpr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill)
    tcpr.append(sh)


def page_numbering(section, fmt, start=1):
    sp = section._sectPr
    pg = sp.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType"); sp.append(pg)
    pg.set(qn("w:fmt"), fmt); pg.set(qn("w:start"), str(start))


# ============================================================== document model
class Report:
    def __init__(self, page_map: dict | None = None):
        self.doc = Document()
        self.page_map = page_map or {}
        self.toc, self.lot, self.lof = [], [], []          # (level, label, key)
        self.chapter, self.sec, self.sub = 0, 0, 0
        self.fig_n, self.tab_n, self.alg_n = 0, 0, 0
        self.refs, self.ref_order = REFS, []
        st = self.doc.styles["Normal"]
        st.font.name, st.font.size = FONT, Pt(12)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        s = self.doc.sections[0]
        s.page_width, s.page_height = Inches(8.27), Inches(11.69)
        s.left_margin, s.right_margin = Inches(1.25), Inches(1.0)
        s.top_margin, s.bottom_margin = Inches(1.0), Inches(0.9)
        s.header_distance, s.footer_distance = Inches(0.45), Inches(0.4)
        for name, size in (("Heading 1", 20), ("Heading 2", 15), ("Heading 3", 13)):
            h = self.doc.styles[name]
            h.font.name, h.font.size, h.font.bold, h.font.italic = FONT, Pt(size), False, False
            h.font.color.rgb = RGBColor(0, 0, 0)
            rpr = h.element.get_or_add_rPr()
            rf = rpr.find(qn("w:rFonts"))
            if rf is None:
                rf = OxmlElement("w:rFonts"); rpr.append(rf)
            for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
                rf.set(qn(a), FONT)
            for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
                if rf.get(qn(a)) is not None:
                    del rf.attrib[qn(a)]

    # ---------------- citations
    def cite(self, *keys) -> str:
        nums = []
        for k in keys:
            if k not in self.refs:
                raise KeyError(k)
            if k not in self.ref_order:
                self.ref_order.append(k)
            nums.append(self.ref_order.index(k) + 1)
        return "[" + ", ".join(str(n) for n in nums) + "]"

    # ---------------- text
    def para(self, text, align="justify", size=12, indent=True, after=6, before=0, line=1.5, bold=False, italic=False, keep=False):
        p = self.doc.add_paragraph()
        p.alignment = {"justify": WD_ALIGN_PARAGRAPH.JUSTIFY, "center": WD_ALIGN_PARAGRAPH.CENTER,
                       "left": WD_ALIGN_PARAGRAPH.LEFT, "right": WD_ALIGN_PARAGRAPH.RIGHT}[align]
        if indent and align == "justify":
            p.paragraph_format.first_line_indent = Inches(0.25)
        self._runs(p, text, size, bold, italic)
        return spacing(p, before, after, line, keep)

    def _runs(self, p, text, size=12, bold=False, italic=False):
        """**bold** and *italic* inline markup; {PLACEHOLDER} highlighted yellow."""
        for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|\{\{[^}]+\}\})", text):
            if not part:
                continue
            if part.startswith("**"):
                set_font(p.add_run(part[2:-2]), size, True, italic)
            elif part.startswith("{{"):
                r = set_font(p.add_run(part[2:-2]), size, bold, italic)
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            elif part.startswith("*") and len(part) > 2:
                set_font(p.add_run(part[1:-1]), size, bold, True)
            else:
                set_font(p.add_run(part), size, bold, italic)

    def bullets(self, items, size=12, after=3):
        for it in items:
            p = self.doc.add_paragraph(style="List Bullet")
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            self._runs(p, it, size)
            spacing(p, 0, after, 1.4)

    def numbered(self, items, size=12):
        for i, it in enumerate(items, 1):
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.45)
            p.paragraph_format.first_line_indent = Inches(-0.3)
            self._runs(p, f"{i}.\t" + it, size)
            p.paragraph_format.tab_stops.add_tab_stop(Inches(0.45))
            spacing(p, 0, 3, 1.4)

    def labelled(self, label, text):
        """Requirement-style entry: bold label then text."""
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Inches(0.6)
        p.paragraph_format.first_line_indent = Inches(-0.6)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(0.6))
        set_font(p.add_run(label + "\t"), 12, True)
        self._runs(p, text)
        spacing(p, 0, 4, 1.4)

    def equation(self, text, label=None):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(p.add_run(text), 12, italic=True)
        if label:
            set_font(p.add_run(f"\t\t({label})"), 12)
        return spacing(p, 4, 8, 1.2)

    def page_break(self):
        p = self.doc.add_paragraph()
        p.add_run().add_break(WD_BREAK.PAGE)
        spacing(p, 0, 0, 1.0)

    # ---------------- headings
    def chapter_heading(self, title):
        self.chapter += 1; self.sec = 0; self.fig_n = self.tab_n = 0
        if self.chapter > 1:
            self.page_break()
        p = self.doc.add_paragraph()
        r = set_font(p.add_run(f"Chapter {self.chapter}"), 22)
        spacing(p, 0, 6, 1.0, keep=True)
        self._spaced(r, 30)
        h = self.doc.add_paragraph(style="Heading 1")
        h.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = set_font(h.add_run(title.upper()), 20)
        self._spaced(r, 30)
        spacing(h, 6, 18, 1.0, keep=True)
        key = f"{self.chapter} {title.upper()}"
        self.toc.append((0, f"{self.chapter} {title.upper()}", key))

    def unnumbered_heading(self, title, toc_level=0, size=20, align="center", spaced=True, in_toc=True):
        h = self.doc.add_paragraph(style="Heading 1")
        h.alignment = WD_ALIGN_PARAGRAPH.CENTER if align == "center" else WD_ALIGN_PARAGRAPH.LEFT
        r = set_font(h.add_run(title), size)
        if spaced:
            self._spaced(r, 30)
        spacing(h, 0, 18, 1.0, keep=True)
        if in_toc:
            self.toc.append((toc_level, title, title))

    def section(self, title):
        self.sec += 1; self.sub = 0
        label = f"{self.chapter}.{self.sec} {title}"
        h = self.doc.add_paragraph(style="Heading 2")
        set_font(h.add_run(label), 15)
        spacing(h, 12, 6, 1.15, keep=True)
        self.toc.append((1, label, label))

    def subsection(self, title):
        self.sub += 1
        label = f"{self.chapter}.{self.sec}.{self.sub} {title}"
        h = self.doc.add_paragraph(style="Heading 3")
        set_font(h.add_run(label), 13)
        spacing(h, 8, 4, 1.15, keep=True)
        self.toc.append((2, label, label))

    @staticmethod
    def _spaced(run, twips):
        rpr = run._element.get_or_add_rPr()
        sp = OxmlElement("w:spacing"); sp.set(qn("w:val"), str(twips)); rpr.append(sp)

    # ---------------- figures, tables, algorithms
    def figure(self, path, caption, width=TEXT_W):
        self.fig_n += 1
        label = f"Figure {self.chapter}.{self.fig_n}"
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(path), width=Inches(width))
        spacing(p, 6, 2, 1.0, keep=True)
        c = self.doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(c.add_run(f"{label}: "), 11, True)
        set_font(c.add_run(caption), 11)
        spacing(c, 2, 10, 1.15)
        self.lof.append((label, caption.split(". ")[0].rstrip("."), f"{label}:"))
        return label

    def table(self, header, rows, caption, widths=None, size=10, align=None, bold_last=False):
        self.tab_n += 1
        label = f"Table {self.chapter}.{self.tab_n}"
        c = self.doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(c.add_run(f"{label}: "), 11, True)
        set_font(c.add_run(caption), 11)
        spacing(c, 8, 4, 1.15, keep=True)
        self.lot.append((label, caption.split(". ")[0].rstrip("."), f"{label}:"))
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
        widths = widths or [TEXT_W / len(header)] * len(header)
        for j, h in enumerate(header):
            cell = t.rows[0].cells[j]; shade(cell, "E7EBF0")
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            self._runs(cell.paragraphs[0], f"**{h}**", size)
        for i, row in enumerate(rows, 1):
            for j, v in enumerate(row):
                cell = t.rows[i].cells[j]
                pp = cell.paragraphs[0]
                pp.alignment = (WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER) if align is None else align[j]
                self._runs(pp, str(v), size, bold=(bold_last and i == len(rows)))
        for row in t.rows:
            for j, cell in enumerate(row.cells):
                cell.width = Inches(widths[j])
                for pp in cell.paragraphs:
                    spacing(pp, 1, 1, 1.0)
            tr = row._tr.get_or_add_trPr()
            cs = OxmlElement("w:cantSplit"); tr.append(cs)
        # fixed layout + explicit grid so Word and LibreOffice both honour the widths
        tblPr = t._tbl.tblPr
        tw = OxmlElement("w:tblW"); tw.set(qn("w:w"), str(int(sum(widths) * 1440))); tw.set(qn("w:type"), "dxa")
        for old_ in tblPr.findall(qn("w:tblW")):
            tblPr.remove(old_)
        tblPr.append(tw)
        lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
        grid = t._tbl.tblGrid
        for j, gc in enumerate(grid.findall(qn("w:gridCol"))):
            gc.set(qn("w:w"), str(int(widths[j] * 1440)))
        # repeat header row
        hdr = t.rows[0]._tr.get_or_add_trPr(); th = OxmlElement("w:tblHeader"); hdr.append(th)
        sp = self.doc.add_paragraph(); spacing(sp, 0, 6, 1.0)
        return label

    def algorithm(self, title, require, ensure, lines):
        self.alg_n += 1
        p = self.doc.add_paragraph()
        set_font(p.add_run(f"Algorithm {self.alg_n} "), 12, True)
        set_font(p.add_run(title), 12)
        border(p, ("top", "bottom"), 8)
        spacing(p, 8, 2, 1.2, keep=True)
        for lab, val in (("Require:", require), ("Ensure:", ensure)):
            q = self.doc.add_paragraph()
            set_font(q.add_run(lab + " "), 11, True)
            self._runs(q, val, 11)
            spacing(q, 0, 0, 1.15, keep=True)
        for k, line in enumerate(lines):
            depth = len(line) - len(line.lstrip(" "))
            q = self.doc.add_paragraph()
            q.paragraph_format.left_indent = Inches(0.25 + 0.3 * (depth // 2))
            set_font(q.add_run(f"{k + 1:>2}:  "), 9.5, color="555555")
            body = line.strip()
            m = re.match(r"^(for|end for|if|else if|else|end if|while|end while|return|function|end function)\b", body)
            if m:
                set_font(q.add_run(m.group(1)), 11, True)
                self._runs(q, body[len(m.group(1)):], 11)
            else:
                self._runs(q, body, 11)
            spacing(q, 0, 0, 1.15, keep=k < len(lines) - 1)
            if k == len(lines) - 1:
                border(q, ("bottom",), 8)
        sp = self.doc.add_paragraph(); spacing(sp, 0, 6, 1.0)
        return f"Algorithm {self.alg_n}"

    # ---------------- front matter lists
    def contents_page(self):
        self.unnumbered_heading("CONTENTS", size=22, align="left", spaced=False, in_toc=False)
        static = [(0, "ABSTRACT", "ABSTRACT"), (0, "ACKNOWLEDGEMENT", "ACKNOWLEDGEMENT"),
                  (0, "CONTENTS", "CONTENTS"), (0, "LIST OF TABLES", "LIST OF TABLES"),
                  (0, "LIST OF FIGURES", "LIST OF FIGURES")]
        self._toc_lines(static + TOC_BODY)

    def _toc_lines(self, entries, size=12):
        for level, text, key in entries:
            p = self.doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.3 * level)
            p.paragraph_format.tab_stops.add_tab_stop(Inches(TEXT_W), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
            set_font(p.add_run(f"{text}\t{self.page_map.get(key, '0')}"), size)
            spacing(p, 6 if level == 0 else 0, 2, 1.15)

    def list_page(self, title, items):
        self.unnumbered_heading(title, size=22, align="center", in_toc=False)
        self._toc_lines([(0, f"{lab} {cap}", key) for lab, cap, key in items], size=11.5)


# ============================================================== references (IEEE style)
REFS = {
    "gibson": "J. J. Gibson, *The Ecological Approach to Visual Perception*. Boston, MA, USA: Houghton Mifflin, 1979.",
    "deng": "S. Deng, X. Xu, C. Wu, K. Chen, and K. Jia, \"3D AffordanceNet: A benchmark for visual object affordance understanding,\" in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2021, pp. 1778–1787.",
    "partnet": "K. Mo, S. Zhu, A. X. Chang, L. Yi, S. Tripathi, L. J. Guibas, and H. Su, \"PartNet: A large-scale benchmark for fine-grained and hierarchical part-level 3D object understanding,\" in *Proc. CVPR*, 2019, pp. 909–918.",
    "myers": "A. Myers, C. L. Teo, C. Fermüller, and Y. Aloimonos, \"Affordance detection of tool parts from geometric features,\" in *Proc. IEEE Int. Conf. Robotics and Automation (ICRA)*, 2015, pp. 1374–1381.",
    "affnet": "T.-T. Do, A. Nguyen, and I. Reid, \"AffordanceNet: An end-to-end deep learning approach for object affordance detection,\" in *Proc. ICRA*, 2018, pp. 5882–5889.",
    "where2act": "K. Mo, L. J. Guibas, M. Mukadam, A. Gupta, and S. Tulsiani, \"Where2Act: From pixels to actions for articulated 3D objects,\" in *Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)*, 2021, pp. 6813–6823.",
    "pointnet": "C. R. Qi, H. Su, K. Mo, and L. J. Guibas, \"PointNet: Deep learning on point sets for 3D classification and segmentation,\" in *Proc. CVPR*, 2017, pp. 652–660.",
    "pointnet2": "C. R. Qi, L. Yi, H. Su, and L. J. Guibas, \"PointNet++: Deep hierarchical feature learning on point sets in a metric space,\" in *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.",
    "dgcnn": "Y. Wang, Y. Sun, Z. Liu, S. E. Sarma, M. M. Bronstein, and J. M. Solomon, \"Dynamic graph CNN for learning on point clouds,\" *ACM Trans. Graphics*, vol. 38, no. 5, pp. 146:1–146:12, 2019.",
    "clip": "A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell, P. Mishkin, J. Clark, G. Krueger, and I. Sutskever, \"Learning transferable visual models from natural language supervision,\" in *Proc. Int. Conf. Machine Learning (ICML)*, 2021, pp. 8748–8763.",
    "openclip": "M. Cherti, R. Beaumont, R. Wightman, M. Wortsman, G. Ilharco, C. Gordon, C. Schuhmann, L. Schmidt, and J. Jitsev, \"Reproducible scaling laws for contrastive language-image learning,\" in *Proc. CVPR*, 2023, pp. 2818–2829.",
    "openad": "T. Nguyen, M. N. Vu, A. Vuong, D. Nguyen, T. Vo, N. Le, and A. Nguyen, \"Open-vocabulary affordance detection in 3D point clouds,\" in *Proc. IEEE/RSJ Int. Conf. Intelligent Robots and Systems (IROS)*, 2023, pp. 5692–5698.",
    "maskclip": "C. Zhou, C. C. Loy, and B. Dai, \"Extract free dense labels from CLIP,\" in *Proc. European Conf. Computer Vision (ECCV)*, 2022, pp. 696–712.",
    "saycan": "M. Ahn *et al.*, \"Do as I can, not as I say: Grounding language in robotic affordances,\" in *Proc. Conf. Robot Learning (CoRL)*, 2022.",
    "voxposer": "W. Huang, C. Wang, R. Zhang, Y. Li, J. Wu, and L. Fei-Fei, \"VoxPoser: Composable 3D value maps for robotic manipulation with language models,\" in *Proc. CoRL*, 2023.",
    "guo": "C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, \"On calibration of modern neural networks,\" in *Proc. ICML*, 2017, pp. 1321–1330.",
    "minderer": "M. Minderer, J. Djolonga, R. Romijnders, F. Hubis, X. Zhai, N. Houlsby, D. Tran, and M. Lucic, \"Revisiting the calibration of modern neural networks,\" in *Advances in NeurIPS*, 2021.",
    "naeini": "M. P. Naeini, G. F. Cooper, and M. Hauskrecht, \"Obtaining well calibrated probabilities using Bayesian binning,\" in *Proc. AAAI Conf. Artificial Intelligence*, 2015, pp. 2901–2907.",
    "platt": "J. Platt, \"Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods,\" in *Advances in Large Margin Classifiers*. Cambridge, MA, USA: MIT Press, 1999, pp. 61–74.",
    "brier": "G. W. Brier, \"Verification of forecasts expressed in terms of probability,\" *Monthly Weather Review*, vol. 78, no. 1, pp. 1–3, 1950.",
    "kingzeng": "G. King and L. Zeng, \"Logistic regression in rare events data,\" *Political Analysis*, vol. 9, no. 2, pp. 137–163, 2001.",
    "menon": "A. K. Menon, S. Jayasumana, A. S. Rawat, H. Jain, A. Veit, and S. Kumar, \"Long-tail learning via logit adjustment,\" in *Proc. Int. Conf. Learning Representations (ICLR)*, 2021.",
    "saerens": "M. Saerens, P. Latinne, and C. Decaestecker, \"Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure,\" *Neural Computation*, vol. 14, no. 1, pp. 21–41, 2002.",
    "calib3d": "L. Kong, X. Xu, J. Cen, W. Zhang, L. Pan, K. Chen, and Z. Liu, \"Calib3D: Calibrating model preferences for reliable 3D scene understanding,\" in *Proc. IEEE/CVF Winter Conf. Applications of Computer Vision (WACV)*, 2025.",
    "hendrycks": "D. Hendrycks and K. Gimpel, \"A baseline for detecting misclassified and out-of-distribution examples in neural networks,\" in *Proc. ICLR*, 2017.",
    "ensembles": "B. Lakshminarayanan, A. Pritzel, and C. Blundell, \"Simple and scalable predictive uncertainty estimation using deep ensembles,\" in *Advances in NeurIPS*, 2017.",
    "kendall": "A. Kendall and Y. Gal, \"What uncertainties do we need in Bayesian deep learning for computer vision?\" in *Advances in NeurIPS*, 2017.",
    "gemma3": "Gemma Team, Google DeepMind, \"Gemma 3 technical report,\" arXiv:2503.19786, 2025.",
    "qwen25vl": "S. Bai *et al.*, \"Qwen2.5-VL technical report,\" arXiv:2502.13923, 2025.",
    "modelnet": "Z. Wu, S. Song, A. Khosla, F. Yu, L. Zhang, X. Tang, and J. Xiao, \"3D ShapeNets: A deep representation for volumetric shapes,\" in *Proc. CVPR*, 2015, pp. 1912–1920.",
    "adamw": "I. Loshchilov and F. Hutter, \"Decoupled weight decay regularization,\" in *Proc. ICLR*, 2019.",
    "pytorch": "A. Paszke *et al.*, \"PyTorch: An imperative style, high-performance deep learning library,\" in *Advances in NeurIPS*, 2019.",
    "ollama": "Ollama, \"Ollama: Run large language models locally,\" 2026. [Online]. Available: https://ollama.com",
    "sdg": "United Nations, \"Transforming our world: The 2030 Agenda for Sustainable Development,\" UN General Assembly Resolution A/RES/70/1, 2015.",
}

# body TOC, filled while building (module-level so contents_page can see it on pass 2)
TOC_BODY: list = []


# ============================================================== unknown-object results (from logs)
EVAL_CONFIGS = [("Gemma 3 4B", "gemma3_4b", "vocab", "full_3d"), ("Gemma 3 4B", "gemma3_4b", "vocab", "single_view"),
                ("Gemma 3 4B", "gemma3_4b", "free", "full_3d"), ("Qwen2.5-VL 7B", "qwen2_5vl_7b", "vocab", "full_3d"),
                ("Qwen2.5-VL 7B", "qwen2_5vl_7b", "free", "full_3d"), ("Qwen2.5-VL 7B", "qwen2_5vl_7b", "vocab", "single_view")]


def load_eval(slug, prompt, view):
    f = LOGS / f"unknown_eval_{view}_{slug}_{prompt}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    d["_seconds"] = [o["llm_seconds"] for o in d["objects"] if o.get("llm_seconds")]
    return d


def fmt(v, nd=2, pct=False):
    if v is None:
        return "–"
    return f"{100 * v:.0f}%" if pct else f"{v:.{nd}f}"


def view_name(v):
    return "full 3D" if v == "full_3d" else "single view"


def stats(e):
    """Extra statistics from the per-object records: what the system commits to, and what the LLM filter removes."""
    used = [o for o in e["objects"] if o["llm_used"]]
    ans = [o for o in used if o["final"]]
    scan = [o for o in e["objects"] if o["scan"]]
    prec = lambda objs, k: sum(len(set(o[k]) & set(o["truth"])) / len(o[k]) for o in objs) / len(objs) if objs else None
    reg = [(a in o["final"], r["in_truth"]) for o in used for a, r in o["regions"].items()]
    ov = [w for o in used for w in o["open_vocab"]]
    return {"used": len(used), "answered": len(ans), "prec_answered": prec(ans, "final"),
            "scan_answered": len(scan), "scan_prec_answered": prec(scan, "scan"),
            "true_regions": sum(t for _, t in reg), "true_kept": sum(k and t for k, t in reg),
            "false_regions": sum(not t for _, t in reg), "false_kept": sum(k and not t for k, t in reg),
            "trusted": sum(r["verdict"] == "Trusted" for o in e["objects"] for r in o["regions"].values()),
            "words": len(ov), "unmapped": sum(not w["mapped_to"] for w in ov),
            "unmapped_supported": sum((not w["mapped_to"]) and w["supported"] for w in ov)}


def unknown_abstract() -> str:
    e = load_eval("gemma3_4b", "vocab", "full_3d")
    if e is None:
        return "{{One sentence with the held-out unknown-object results goes here.}}"
    r = e["report"]; rel = r["affordance_relevance"]; st = stats(e)
    return (f"On 109 objects of four held-out types, the LLM identified {100 * r['identification']['all']:.0f}% "
            f"of the objects and its proposals covered {100 * rel['LLM proposals']['recall']:.0f}% of their true actions, "
            f"against {100 * rel['scan (no LLM)']['recall']:.0f}% for the 3D model alone; when the system committed to a map, "
            f"{100 * st['prec_answered']:.0f}% of its actions were correct, and with the trust configuration unchanged no "
            "region on an unseen object was ever rated Trusted.")


# ============================================================== content
TEAM = [("Nakul Singh", "01FE23BCI074"), ("Surabhi Petkar", "01FE23BCI109"), ("Rohit Yandigeri", "01FE23BCI001")]
GUIDES = ["Dr. Ramesh Tabib", "Dr. Uma Mudenagudi"]


def build(page_map=None) -> Report:
    global TOC_BODY
    R = Report(page_map)
    d = R.doc

    # ---------------------------------------------------------------- cover
    def logo_block():
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(FIG / "tpl_p0_10.png"), width=Inches(4.6)); spacing(p, 0, 0, 1.0)
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(FIG / "tpl_p0_11.png"), width=Inches(6.2)); spacing(p, 0, 18, 1.0)

    logo_block()
    for txt, sz, after in (("SCHOOL OF COMPUTER SCIENCE AND ENGINEERING", 13, 14), ("Project report on", 12, 8)):
        R.para(txt, "center", sz, after=after, line=1.15)
    R.para(f"**{TITLE}**", "center", 16, after=10, line=1.15)
    for txt, after in (("Submitted", 6), ("in partial fulfillment of the requirements for the award of the degree of", 6),
                       ("Bachelor of Engineering", 6), ("IN", 6), ("COMPUTER SCIENCE AND ENGINEERING (AI)", 14),
                       ("Submitted By", 4)):
        R.para(txt, "center", 12, after=after, line=1.15)
    for name, usn in TEAM:
        R.para(f"{name}          {usn}", "center", 12, after=0, line=1.15)
    R.para("", "center", after=14)
    for txt, after in (("Under the guidance of", 6), (GUIDES[0], 2), (GUIDES[1], 4),
                       ("School of Computer Science and Engineering", 6), ("2026-2027", 0)):
        R.para(txt, "center", 12, after=after, line=1.15)

    # ---------------------------------------------------------------- certificate
    R.page_break()
    logo_block()
    R.para("SCHOOL OF COMPUTER SCIENCE AND ENGINEERING", "center", 13, after=10, line=1.15)
    R.para("2026-2027", "center", 12, after=10, line=1.15)
    R.para("CERTIFICATE", "center", 13, after=14, line=1.15)
    R.para(f"This is to certify that project entitled “{TITLE}” is a bonafide work carried out by the student "
           "team " + ", ".join(f"{n} – {u}" for n, u in TEAM) + ", in partial "
           "fulfillment of the completion of 7th semester B. E. course during the year 2026-2027. The project report "
           "has been approved as it satisfies the academic requirement with respect to the project work prescribed "
           "for the above said course.", indent=False, line=1.5, after=60)
    t = d.add_table(rows=3, cols=2)
    for (r_, c_), txt in {(0, 0): "Guides", (1, 0): GUIDES[0], (2, 0): GUIDES[1], (0, 1): "HoD CSE(AI)",
                          (1, 1): "Dr. Narayan D.G.", (2, 1): ""}.items():
        cell = t.cell(r_, c_); pp = cell.paragraphs[0]
        pp.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_ == 0 else WD_ALIGN_PARAGRAPH.RIGHT
        R._runs(pp, txt); spacing(pp, 0, 0, 1.2)
    R.para("", after=50)
    R.para("External Viva-Voce", "center", 12, after=30)
    t = d.add_table(rows=3, cols=2)
    for (r_, c_), txt in {(0, 0): "Name of the examiners", (0, 1): "Signature with date",
                          (1, 0): "1 ______________________________", (1, 1): "______________________",
                          (2, 0): "2 ______________________________", (2, 1): "______________________"}.items():
        pp = t.cell(r_, c_).paragraphs[0]; R._runs(pp, txt); spacing(pp, 0, 22, 1.2)

    # ---------------------------------------------------------------- front matter (roman)
    sec = d.add_section(WD_SECTION.NEW_PAGE)
    page_numbering(sec, "lowerRoman", 1)
    R.unnumbered_heading("ABSTRACT", size=22, in_toc=False)
    R.para(ABSTRACT.replace("{UNKNOWN_ABSTRACT}", unknown_abstract()), indent=False)
    R.para("**Keywords:** 3D affordance detection; point clouds; vision-language models; CLIP; calibration; "
           "trustworthy AI; large language models; open-vocabulary recognition; robot manipulation.", indent=False, before=4)
    R.page_break()
    R.unnumbered_heading("ACKNOWLEDGEMENT", size=22, in_toc=False)
    for t_ in ACK:
        R.para(t_)
    R.para("", after=30)
    for name, usn in TEAM:
        R.para(f"{name} - {usn}", "right", after=0, line=1.3)
    R.page_break()
    R.contents_page()
    R.page_break()
    R.list_page("LIST OF TABLES", LOT_PREV)
    R.page_break()
    R.list_page("LIST OF FIGURES", LOF_PREV)

    # ---------------------------------------------------------------- body (arabic)
    sec = d.add_section(WD_SECTION.NEW_PAGE)
    page_numbering(sec, "decimal", 1)
    body_toc_start = len(R.toc)
    chapter1(R); chapter2(R); chapter3(R); chapter4(R); chapter5(R); chapter6(R)
    # references + appendix
    R.page_break()
    R.unnumbered_heading("REFERENCES", size=20)
    for i, k in enumerate(R.ref_order, 1):
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Inches(0.45); p.paragraph_format.first_line_indent = Inches(-0.45)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(0.45))
        R._runs(p, f"[{i}]\t" + REFS[k], 11)
        spacing(p, 0, 4, 1.2)
    appendix(R)
    TOC_BODY[:] = R.toc[body_toc_start:]
    LOT_PREV[:] = R.lot; LOF_PREV[:] = R.lof

    # headers / footers
    for i, s in enumerate(d.sections):
        s.header.is_linked_to_previous = False
        s.footer.is_linked_to_previous = False
        if i == 0:
            continue
        hp = s.header.paragraphs[0]; hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        set_font(hp.add_run(SHORT), 8, italic=True)
        fp = s.footer.paragraphs[0]
        fp.paragraph_format.tab_stops.add_tab_stop(Inches(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
        set_font(fp.add_run("School of Computer Science & Engineering, KLE Technological University, Hubballi - 31\t"), 7.5)
        add_field(fp, "PAGE", 10)
    return R


LOT_PREV: list = []
LOF_PREV: list = []

ABSTRACT = (
    "A robot that handles everyday objects must know which part of an object supports which action — grasp the "
    "handle, cut with the blade, pour from the rim — and, just as importantly, when that knowledge can be trusted. "
    "This project studies the trustworthiness of vision-language models for point-level 3D affordance detection on "
    "3D AffordanceNet (22,949 shapes, 23 types, 18 actions). Three models sharing a DGCNN "
    "backbone were trained on all 18 actions: a shape-only baseline, a language-grounded model that scores each point "
    "against frozen CLIP text vectors of the action words, and a vision-language model that also uses CLIP image "
    "features from rendered views. A trust suite shows that every model is over-confident by an amount set by the class weighting used in "
    "training; the standard fix, temperature scaling, makes this worse, whereas subtracting the known offset removes "
    "91–94% of the calibration error with no data and no retraining. Trust degrades on single-camera views and on "
    "object types never seen in training; training on simulated single views reduces the language model's "
    "single-view promise gap from 0.32 to 0.14. The language-grounded model learns a new object type from five "
    "examples (mIoU 0.190 vs 0.156 for shape-only). An explainable decision layer turns calibrated "
    "scores into candidate regions, a 0–100 trust score, mandatory safety checks and verdicts. Finally, the system is "
    "extended to unknown objects: a local open-source vision language model (Gemma 3 4B) "
    "identifies the rendered object and proposes action words, which are mapped to trained actions or encoded "
    "directly with CLIP and scored on the 3D points, while the trust layer is left unchanged. {UNKNOWN_ABSTRACT} "
    "Tests on six asymmetric held-out types and 72 harder meshes show that small parts, not symmetry, cause most "
    "misses, and that the LLM removes most wrong 3D proposals on unseen shapes. "
    "Honest confidence and explicit refusal are both achievable and necessary for robot manipulation.")

ACK = [
    "The satisfaction and euphoria that accompany the successful completion of any task would be incomplete without "
    "the mention of a number of individuals whose professional guidance and encouragement helped us in the successful "
    "completion of this report work.",
    "We take this opportunity to thank Dr. P G Tewari, Vice-chancellor and Dr. B. S. Anami, Registrar, KLE "
    "Technological University, Hubballi.",
    "We also take this opportunity to thank Dr. Meena S M, Professor and Dean of Faculty, School of Computer Science "
    "and Engineering and Dr. Narayan D.G., Head of Department, Department of Computer Science and Engineering (AI), "
    "for having provided us an academic environment which nurtured our practical skills contributing to the success "
    "of our project.",
    "We sincerely thank our guides Dr. Ramesh Tabib and Dr. Uma Mudenagudi, School of Computer Science and "
    "Engineering, for the guidance, inspiration and wholehearted co-operation during the course of completion. The "
    "direction given at each review shaped this project, in particular the extension to unknown objects with "
    "feedback from a large language model.",
    "We sincerely thank our project co-ordinator Prof. Pooja Shettar for her support, inspiration and wholehearted "
    "co-operation during the course of completion. We also thank the Center for Visual Intelligence "
    "(CEV) for the review sessions.",
    "Our gratitude will not be complete without thanking the Almighty God, our beloved parents, our seniors and our "
    "friends who have been a constant source of blessings and aspirations.",
]


# ---------------------------------------------------------------------------------------------- chapter 1
def chapter1(R: Report):
    c = R.cite
    R.chapter_heading("Introduction")
    R.para("An *affordance* is what an object offers an agent: a mug affords grasping at its handle, containing "
           "liquid in its body and pouring from its rim; a knife affords grasping at its handle and cutting with its "
           f"edge {c('gibson')}. For a robot, recognising an object is not enough. It must know *where* on the object "
           "each action can be performed, at the level of individual surface points, before it can plan a grasp, "
           f"a cut or a pour. 3D AffordanceNet {c('deng')} turned this into a benchmark: for every point of a 3D "
           "object, predict how strongly that point supports each of 18 actions.")
    R.para("Deep networks for point clouds now reach useful accuracy on this task, and vision-language models (VLMs) "
           f"such as CLIP {c('clip')} promise more: action words can be compared with geometry, so a model can in "
           f"principle reason about actions and objects it was not trained on {c('openad')}. But a robot acts on "
           "these predictions. A wrong answer delivered with high confidence — \"grasp here\" on the blade of a "
           "knife — is far worse than an honest \"I am not sure\". This project therefore asks a question that "
           "accuracy alone does not answer: **can a robot trust a vision-language model that tells it where to "
           "grasp, cut and pour?** We measure whether the confidence of such models is honest, where it breaks, how "
           "it can be repaired, how scores can be turned into explainable act / don't-act decisions, and — following "
           "the final review — how the same trusted pipeline can be extended to objects the models have never seen, "
           "using feedback from a large language model (LLM).")

    R.section("Sustainable Development Goal (SDG)")
    R.para(f"The project contributes to **SDG 9 — Industry, Innovation and Infrastructure** {c('sdg')}, target "
           "**9.5** (enhance scientific research and upgrade the technological capabilities of industrial sectors): "
           "it develops and evaluates trustworthy perception for robot manipulation, an enabling technology for "
           "assistive, domestic and industrial automation, and it runs entirely on a laptop with free, open-source "
           "models, which keeps the research reproducible in low-resource settings. It also supports **SDG 8 — "
           "Decent Work and Economic Growth**, target **8.8** (safe and secure working environments): a robot that "
           "knows when not to act, and never grasps a blade, is a prerequisite for robots that share space with people.")

    R.section("Motivation")
    R.para("Three observations motivated the work. First, affordance models are trained on very unbalanced data: "
           "in 3D AffordanceNet only about 1% of point–action pairs are positive, so training re-weights the rare "
           "positives — and that re-weighting silently changes what the output scores mean. A model that says 0.8 "
           "may be right less than 10% of the time. Second, robots rarely see a whole object: a single depth camera "
           "sees one side (a 2.5-D view), and handles or spouts are often hidden. Benchmarks report accuracy on "
           "complete shapes. Third, the open world is full of object types that no training set contains. Large "
           "vision-language models can name almost any object and list what it is used for, but they cannot point at "
           "the exact 3D region, and their answers are not calibrated either.")
    R.para("A useful system must combine these strengths and guard against their weaknesses: use the LLM's broad "
           "knowledge to propose *what* an unknown object affords, use a 3D model to find *where*, and use a "
           "calibrated, rule-based trust layer to decide *whether to act* — and explain why.")

    R.section("Literature Review / Survey")
    R.para("**Affordance detection.** Early work detected affordances of tool parts from hand-crafted geometric "
           f"features {c('myers')}; AffordanceNet {c('affnet')} learned pixel-level affordance masks in images. "
           f"Where2Act {c('where2act')} predicts actionable points on articulated 3D objects from interaction. "
           f"3D AffordanceNet {c('deng')}, built on PartNet shapes {c('partnet')}, provides 22,949 shapes with "
           "per-point soft labels for 18 affordances and full-shape, partial-view and rotation settings; its "
           "baselines use PointNet++ and DGCNN backbones.")
    R.para(f"**Point-cloud learning.** PointNet {c('pointnet')} and PointNet++ {c('pointnet2')} process unordered "
           f"point sets directly; DGCNN {c('dgcnn')} builds a k-nearest-neighbour graph in feature space at each "
           "layer (EdgeConv) and captures local geometry well, which suits part-level tasks. We use DGCNN as the "
           "common backbone of all our models.")
    R.para(f"**Vision-language models.** CLIP {c('clip')} aligns images and text in one embedding space through "
           f"contrastive training on image–caption pairs; OpenCLIP {c('openclip')} provides open reproductions. "
           f"MaskCLIP {c('maskclip')} extracts dense, per-pixel CLIP features without retraining. OpenAD "
           f"{c('openad')} showed that a point-cloud network can be trained to match CLIP text embeddings of "
           "affordance words, so new words can be queried at test time. Language models have also been used to "
           f"ground robot actions: SayCan {c('saycan')} combines an LLM's task knowledge with learned affordance "
           f"values, and VoxPoser {c('voxposer')} composes 3D value maps from LLM-generated code. Small open "
           f"vision-language models such as Gemma 3 {c('gemma3')} and Qwen2.5-VL {c('qwen25vl')} now run locally "
           f"on a laptop through runtimes such as Ollama {c('ollama')}.")
    R.para(f"**Calibration and uncertainty.** Guo *et al.* {c('guo')} showed that modern networks are over-confident "
           "and that temperature scaling, a single learned divisor of the logits, fixes most of the error for "
           f"multi-class classifiers; later work re-examined this for newer architectures {c('minderer')}. Calibration "
           f"is measured with the expected calibration error (ECE) {c('naeini')}, proper scoring rules such as the "
           f"Brier score {c('brier')} and log-loss, and fixed with Platt scaling {c('platt')} when labelled data is "
           f"available. For rare events, King and Zeng {c('kingzeng')} derived the bias that case-weighting introduces "
           f"into logistic regression, and logit adjustment {c('menon')} uses log class priors in long-tail "
           f"learning; Saerens *et al.* {c('saerens')} re-estimate priors under label shift with EM. Calib3D "
           f"{c('calib3d')} studied calibration for 3D scene segmentation. For detecting failures, the maximum "
           f"softmax probability {c('hendrycks')}, deep ensembles {c('ensembles')} and Bayesian uncertainty "
           f"{c('kendall')} are standard baselines.")
    R.para("Table 1.1 summarises the works closest to this project and the gap each leaves.")
    R.table(["Work", "What it does", "Gap for a robot that must trust the output"], [
        [f"3D AffordanceNet {c('deng')}", "Benchmark, per-point affordance, PointNet++/DGCNN baselines", "Reports accuracy only; no confidence quality, no decisions"],
        [f"OpenAD {c('openad')}", "Points matched to CLIP text vectors; open vocabulary", "No calibration study; no safety rules; new words untested for trust"],
        [f"Guo et al. {c('guo')}", "Temperature scaling for over-confidence", "Assumes a stretch error; fails when the error is an offset (our case)"],
        [f"Menon et al. {c('menon')}, King & Zeng {c('kingzeng')}", "Log-prior correction for weighted / rare-class training", "Not applied to multi-label 3D affordance or to robot decisions"],
        [f"Calib3D {c('calib3d')}", "Calibration of 3D scene segmentation", "Scenes, not part affordances; no single-view or unseen-object trust"],
        [f"SayCan {c('saycan')}, VoxPoser {c('voxposer')}", "LLM knowledge + affordance/value maps for robot actions", "Large cloud models; no per-point calibrated trust; no refusal rules"],
        [f"Gemma 3 {c('gemma3')}, Qwen2.5-VL {c('qwen25vl')}", "Open vision-language models that run locally", "Name objects and actions, but cannot localise regions in 3D"],
    ], "Related work and the gap addressed by this project", widths=[1.45, 2.25, 2.3], size=9.5)

    R.section("Problem Statement")
    R.para("Given a 3D point cloud of an object — complete or seen from a single camera, of a known or an unknown "
           "type — produce, for each action the object affords, the region of points that supports it, together with "
           "a confidence that can be trusted and an explicit, explainable decision on whether a robot should act; and "
           "for an object type never seen in training, identify the object and derive its affordances using feedback "
           "from a large language model, while keeping the trust scores and safety rules unchanged.")
    R.figure(FIG / "fig1_1_knife.png", "Ground-truth affordances of a knife from 3D AffordanceNet: grasp on the handle, "
             "cut along the edge, stab at the tip. Grasping a point labelled cut is a safety failure, not a small error",
             width=5.8)

    R.section("Problem Analysis")
    R.para("The problem decomposes into four questions: (i) are the models' scores honest probabilities; (ii) does "
           "that honesty survive the conditions a robot faces (single views, unseen objects); (iii) how should honest "
           "scores become decisions; and (iv) how can the system handle an object type it has never seen? Two design "
           "principles guided every answer.")
    R.subsection("Design principle 1: Trust is measured, not assumed")
    R.para("Every claim of confidence is checked against data held out from fitting: calibration is fitted on one "
           "half of the test set and reported on the other; trust-score weights are fitted on one half and checked on "
           "the other; each new idea is given an experiment that could disprove it, and two of our own ideas were "
           "rejected this way (Section 5.7). This principle is suitable because a robot cannot verify the model at run "
           "time; only evidence gathered beforehand can tell it how much a score of 0.6 is worth.")
    R.subsection("Design principle 2: Separate proposing, locating and deciding")
    R.para("The system keeps three roles apart. A large language model *proposes* what an object might afford; a "
           "3D model *locates* where on the object each action is supported and with what probability; a fixed, "
           "rule-based decision layer *decides* whether to act. Each part can be replaced or improved without "
           "touching the others — the LLM can be swapped (Gemma, Qwen, Gemini) and new words can be added without "
           "retraining — and the decision layer, its weights and its safety rules stay identical for known and "
           "unknown objects, as the review required. This is suitable because each role has a different failure "
           "mode: LLMs hallucinate plausible actions, 3D models mislocate, and only explicit rules can guarantee "
           "properties such as \"never grasp a blade\".")
    R.subsection("Scope and Constraints")
    R.para("**Scope**", indent=False, after=2)
    R.bullets(["Per-point affordance detection on 3D AffordanceNet, all 18 actions, official split; 1,024 points per object.",
               "Three test conditions: complete objects, real single-camera (2.5-D) views (9,140 clouds) and object types "
               "held out of training (Knife, Mug, Bowl, Bottle).",
               "Trust measurement, post-hoc calibration, few-shot adaptation, single-view training and an explainable decision layer.",
               "Unknown-object module: local vision LLM for identification and affordance proposal, open-vocabulary "
               "scoring, evaluation on held-out types and a demonstration on ModelNet40 objects of types absent from "
               "3D AffordanceNet."])
    R.para("**Constraints**", indent=False, after=2)
    R.bullets(["Compute: one MacBook (Apple M1 Pro, 16 GB); a 25-epoch training run takes 3.6–7.5 hours, so every "
               "experiment had to be planned and queued.",
               "Cost: only free tools; the hosted Gemini API's free tier allows 20 requests per model per day, too few for "
               "evaluation, so open-source LLMs were run locally.",
               "No physical robot: decisions are evaluated against ground-truth labels, not executed.",
               "Ground truth exists only for the 18 trained actions; new LLM words can be checked only through their "
               "mapping to these actions."])

    R.section("Objectives")
    R.numbered(["**Build** vision-language 3D affordance models — shape-only, language-grounded and vision-language — "
                "trained identically on all 18 actions of the official split.",
                "**Measure trust** with a full suite (calibration error, per-action calibration, log-loss, Brier score, "
                "promise curve and promise gap), not one number.",
                "**Stress-test** trust on complete objects, real single-camera views and object types never seen in training.",
                "**Repair** confidence where possible (calibration, single-view training, few-shot adaptation) and show "
                "where it cannot be repaired.",
                "**Decide and explain**: convert scores into regions, a 0–100 trust score, mandatory safety checks, "
                "verdicts and written explanations.",
                "**Extend to unknown objects**: identify an unseen object with LLM feedback, derive its affordances from "
                "the same feedback, and retain the trust scores unchanged; validate identification quality, affordance "
                "relevance, region quality and trust-layer behaviour."])


# ---------------------------------------------------------------------------------------------- chapter 2
def chapter2(R: Report):
    R.chapter_heading("Requirement Analysis")
    R.para("This chapter lists what the system must do, the qualities it must have, and the hardware and software it "
           "was built on. The requirements come from the objectives (Section 1.6) and the points raised at each review.")
    R.section("Functional Requirements")
    for lab, txt in [
        ("FR1", "Load a 3D object as a point cloud (3D AffordanceNet arrays, or OFF/OBJ meshes sampled by surface area) and "
                "normalise it to the model's convention (1,024 points, y axis up)."),
        ("FR2", "For every point, output a score in [0, 1] for each of the 18 trained actions, with each of the three models."),
        ("FR3", "Convert raw scores into calibrated probabilities (offset correction; temperature and Platt scaling for comparison)."),
        ("FR4", "Measure trust: ECE, per-action ECE, log-loss, Brier score, promise curve, promise gap and over-promise@0.5, "
                "per model and per condition."),
        ("FR5", "For a request (object, action), find candidate regions, compute the four trust factors and the trust score, "
                "apply the mandatory checks C1–C3 and advisory checks C4–C6, and return a verdict, a decision and a written "
                "explanation with alternatives."),
        ("FR6", "Adapt a trained model to a new object type from k examples (k = 0–50) by updating only the scoring layer or the whole model."),
        ("FR7", "For an unknown object: render four views, obtain the object type and up to six action words from a vision LLM, "
                "map words to trained actions, score raw words in open vocabulary, scan all 18 actions, and output the "
                "affordance map (LLM ∩ scan) with trust scores and explanations."),
        ("FR8", "Evaluate the unknown-object module on held-out object types: identification accuracy, affordance relevance, "
                "region quality, open-vocabulary behaviour and an unchanged trust configuration."),
        ("FR9", "Cache every LLM answer per model and prompt, so that every result can be reproduced without asking again."),
    ]:
        R.labelled(lab, txt)
    R.section("Use Case Model")
    R.para("Figure 2.1 shows who uses the system and for what. A robot or operator requests an action on an object and "
           "receives a verdict with its explanation; scoring, calibration and the trust checks are always included. "
           "When the object type is not in the training data, the unknown-object use case extends the request and "
           "includes the local vision LLM, a secondary actor. A Conditionally Trusted verdict is extended by a "
           "confirmation step (another view or a human supervisor). The researcher trains the models, runs the "
           "calibration and trust suite, fits the trust-score weights and reproduces results from the cached LLM answers.")
    R.figure(FIG / "fig2_1_use_case.png", "Use case diagram: actors, use cases and their include/extend relations",
             width=5.4)
    R.section("Non Functional Requirements")
    R.bullets([
        "**NFR1 — Honesty (calibration):** after correction, calibration error on complete objects should be at least 80% "
        "lower than as trained; the promise gap is reported for every condition.",
        "**NFR2 — Safety:** a hand-contact action must never be proposed on a region that overlaps a cutting or stabbing "
        "part (≤ 5% of region points); a failed mandatory check cannot be outweighed by a high score.",
        "**NFR3 — Explainability:** every decision carries the factor values, the checks and their outcomes, the "
        "configuration hash and alternative regions, in plain text.",
        "**NFR4 — Reproducibility:** fixed seeds, alternating fit/test split, configuration hashes, cached LLM answers, "
        "and every reported number traceable to a log file.",
        "**NFR5 — Privacy and cost:** inference runs offline on the laptop with free open-source models; no object data "
        "leaves the machine when the local LLM is used.",
        "**NFR6 — Responsiveness:** one unknown object is processed in seconds (LLM about 7–10 s with Gemma 3 4B, 3D "
        "scoring and 18-action scan under 2 s on CPU).",
        "**NFR7 — Maintainability:** modular code (data, models, trust, decision, LLM) with 32 automated tests "
        "(30 unit and 2 integration tests, pytest).",
    ])
    R.section("Hardware Requirements")
    R.table(["Component", "Used in this project", "Minimum suggested"], [
        ["Processor / GPU", "Apple M1 Pro (10-core CPU, 16-core GPU, Metal/MPS)", "Any CUDA or MPS GPU; CPU-only for inference"],
        ["Memory", "16 GB unified memory", "16 GB (8 GB for inference only)"],
        ["Storage", "~6 GB data (raw 2.6 GB + processed 2.5 GB), ~1 GB checkpoints, 9.4 GB LLM weights", "20 GB free"],
        ["LLM runtime", "Gemma 3 4B (3.4 GB), Qwen2.5-VL 7B (6.0 GB) in Ollama", "8 GB memory for the 4B model"],
        ["Sensor (deployment)", "Not used — real single-camera views from the dataset", "One RGB-D / depth camera"],
    ], "Hardware used and suggested", widths=[1.4, 2.6, 2.0], size=9.5)
    R.section("Software Requirements")
    R.table(["Software", "Version", "Purpose"], [
        ["macOS", "27.2", "Operating system"],
        ["Python (miniforge)", "3.12", "All code"],
        [f"PyTorch {R.cite('pytorch')}", "2.7.0 (MPS backend)", "Models, training, inference"],
        ["open_clip_torch", "3.3.0", "CLIP ViT-B/32 (LAION-2B weights) for text and image features"],
        ["NumPy / SciPy / scikit-learn", "2.4.6 / 1.16.2 / 1.7.2", "Arrays, statistics, logistic regression, AUROC"],
        ["Matplotlib / Pillow", "3.11.1 / 11.3.0", "Figures, renders for the LLM"],
        ["Ollama", "0.40.16", "Local LLM server (gemma3:4b, qwen2.5vl:7b)"],
        ["pytest", "7.1.2", "Unit tests of the decision layer"],
        ["python-pptx, LibreOffice", "1.0.2, 25.x", "Review decks and reports"],
    ], "Software stack", widths=[1.8, 1.6, 2.6], size=9.5)


# ---------------------------------------------------------------------------------------------- chapter 3
def chapter3(R: Report):
    R.chapter_heading("System Design")
    R.para("This chapter presents the architecture of the complete system — three 3D affordance models, the "
           "calibration and trust components, the decision layer, and the new front end for unknown objects — "
           "followed by the design principles that shaped it.")
    R.section("Architectural Framework/System Design")
    R.para("Figure 3.1 shows the framework. A DGCNN backbone describes the geometry around each point with 512 numbers, "
           "and three heads turn it into 18 action scores per point. The offset calibration makes the raw scores honest "
           "probabilities; the trust suite measures how honest they are under each condition, which feeds one factor "
           "of the trust score. The decision layer turns probabilities into regions, a trust score and a verdict. The "
           "new unknown-object front end (left) asks a vision LLM what the object is and what it affords, and sends "
           "those actions — mapped, or as raw words — into the same models and decision layer.")
    R.figure(FIG / "fig3_1_architecture.png", "Overall system architecture: shared backbone, three scoring heads, offset "
             "calibration, trust suite and decision layer, with the new unknown-object front end", width=4.3)
    R.para("**Backbone (Figure 3.2, the network layer by layer).** DGCNN with three EdgeConv layers (64, 64 and 128 channels) on the k = 20 nearest neighbours; "
           "the graph is rebuilt in feature space after every layer. The three outputs are concatenated, a max-pooled "
           "global shape code is copied back to every point, and two more layers give a 512-dimensional feature per point.")
    R.figure(FIG / "fig3_0_network.png", "Network architecture of the three 3D affordance models: the shared DGCNN "
             "encoder (top), the three scoring heads (a–c), offset calibration and the per-point output (example: "
             "sit on a chair)", width=6.3)
    R.para("**Shape-only head (baseline).** A point-wise convolution 512 → 256 → 18 — one learned detector per action "
           "(0.95 M parameters). It cannot score an action it was not trained on.")
    R.para("**Language-grounded head.** A three-layer projection maps each point feature into CLIP's text space. Each "
           "action is represented by the frozen CLIP ViT-B/32 text vector of its word, averaged over five sentence "
           "templates and mean-centred. The score is a learned scale times the cosine between point and word, plus "
           "one shared bias. There are no per-action parameters (1.6 M trainable in total), so any new word can be "
           "scored (Figure 3.10).")
    R.para("**Vision-language head.** The language head plus per-point CLIP image features: the object is rendered as "
           "depth images from four cameras, MaskCLIP dense features are extracted, and each point averages the features "
           "of the views in which it is visible (1.87 M trainable parameters).")
    R.para("**Unknown-object module.** Figure 3.3 details the six steps. The rendering shows dense points from the "
           "front, side, top and a three-quarter view, shaded by depth. The LLM returns JSON with the object type, a "
           "short visual rationale and up to six actions, each with a reason. The actions take two routes: an alias "
           "table maps them to the 18 trained actions (\"pick up\" → grasp, \"drink from\" → pour), and in parallel "
           "every raw word is CLIP-encoded exactly like the training words and scored directly by the "
           "language-grounded model (open vocabulary). Independently, all 18 trained actions are scanned with no LLM "
           "at all. The final affordance map keeps the LLM-proposed actions that the 3D evidence supports. One "
           "refinement handles the two kinds of grasp: an LLM says \"grasp\" for any hand grasp, while the dataset "
           "separates *grasp* (handles, thin parts) from *wrap grasp* (a hand around the body), so for a grasp word the "
           "3D model decides which of the two it supports (the grasp family, Section 5.6.2).")
    R.figure(FIG / "fig3_2_unknown_pipeline.png", "Unknown-object affordance discovery: render, ask a local vision LLM, "
             "turn words into actions, score points, judge with the unchanged trust layer", width=5.4)
    R.para("**Decision layer.** Figure 3.4 shows the request pipeline. Candidate regions are points with calibrated "
           "probability ≥ 0.3, connected on a 10-nearest-neighbour graph, with at least 20 points. Four factors "
           "(0–1) are computed per region: *support* (mean calibrated probability), *coherence* (share of neighbour "
           "links that stay inside the region), *corroboration* (share of points the other model also supports) and "
           "*condition reliability* (1 − promise gap of this model in this viewing condition). The trust score is a "
           "weighted sum fitted by logistic regression. Mandatory checks — C1 valid input, C2 sufficient evidence, "
           "C3 no hand-contact action on a blade — cannot be outweighed; advisory checks C4–C6 (reliable condition, "
           "familiar object type, all factors measured) cap the verdict at *Conditionally Trusted*.")
    R.figure(FIG / "fig3_3_decision_layer.png", "Decision layer: from a request to a verdict with explanation", width=6.0)

    R.section("Detailed Design")
    R.para("The diagrams in this section describe the same system at a finer grain: how data moves (Figure 3.5), how "
           "the code is organised (Figure 3.6), the order of calls for an unknown object (Figure 3.7), the decision "
           "logic (Figure 3.8) and where each part runs (Figure 3.9). Names in the diagrams are the names in the code.")
    R.subsection("Data flow")
    R.para("At level 0 the system exchanges data with four external entities. At level 1 a cloud is normalised (1.0), "
           "scored by the three models (2.0) and calibrated (3.0); the decision layer (4.0, 5.0) forms regions, computes "
           "the trust score and writes the verdict. For an unknown object, process 6.0 renders the cloud, asks the LLM "
           "or reads its cached answer (D3), and passes trained actions and raw words to the models. Checkpoints (D1) "
           "and the hashed trust configuration (D2) are only read at inference time, and every decision is logged (D4).")
    R.figure(FIG / "fig3_d1_dfd.png", "Data flow diagram: (a) level 0 context diagram, (b) level 1 processes and data "
             "stores", width=6.0)
    R.subsection("Class structure")
    R.para("The three models share one DGCNNEncoder built from three EdgeConv layers; the vision-language model extends "
           "the language-grounded model with a frozen CLIP image featuriser, and OpenVocabEncoder supplies vectors for "
           "new words. The decision layer is a set of plain functions over an Observation record: discovery builds the "
           "Observation (18 trained actions plus any new words) and calls evaluate_request for each action, which reads "
           "the hashed configuration.")
    R.figure(FIG / "fig3_d2_class.png", "Class diagram of the main modules (composition, inheritance and use relations)",
             width=6.0)
    R.subsection("Interaction for an unknown object")
    R.para("Figure 3.7 follows one unknown object through scripts/18_unknown_affordance.py. The LLM is called only when "
           "no cached answer exists; otherwise the stored answer is read, which is what makes every evaluation "
           "reproducible. The decision layer is called once per proposed action.")
    R.figure(FIG / "fig3_d3_sequence.png", "Sequence diagram of the unknown-object pipeline", width=6.0)
    R.subsection("Decision logic")
    R.para("Figure 3.8 is the verdict logic of evaluate_request and classify. Mandatory checks act as gates; advisory "
           "checks can only lower a verdict to Conditionally Trusted. In the fitted configuration the Trusted threshold "
           "is 100, because no trust-score band reached the 80% target precision (Section 5.5), so the system never "
           "declares Trusted outright.")
    R.figure(FIG / "fig3_d4_activity.png", "Activity diagram of a request in the decision layer", width=6.0)
    R.subsection("Deployment")
    R.para("Everything runs on one laptop: PyTorch on the Apple GPU (MPS) for the models and CLIP, and an Ollama server "
           "on the same machine for the LLMs, reached over HTTP on localhost, so no object data leaves the machine "
           "(NFR5). The Gemini API was used only for the 8-object pilot. A robot with a depth camera is the intended "
           "deployment target and would replace the mesh input.")
    R.figure(FIG / "fig3_d5_deployment.png", "Deployment diagram", width=5.0)

    R.section("Design Principles")
    R.para("Two design principles, identified in Section 1.5, were turned into concrete design choices: *words as "
           "detectors*, which makes the language-grounded model open-vocabulary, and *interchangeable components "
           "around a fixed decision interface*, which lets the LLM and the source of candidate actions change while "
           "the trust layer stays fixed.")
    R.subsection("Design Principle 1: Words as detectors (open vocabulary by construction)")
    R.para("Instead of learning one detector per action, the language-grounded model learns a single mapping from "
           "geometry into the space of CLIP word vectors (Figure 3.10). An action is \"detected\" wherever a point lies "
           "close to the action's word. Because the word vectors are frozen and there is no per-action weight or bias, "
           "a word never seen in training — \"strum\", \"drink from\" — is scored by the same function as \"grasp\". "
           "Before any new word is trusted, the encoder is checked to reproduce the 18 stored training vectors "
           "(minimum cosine 1.0000). This is suitable because the unknown-object task needs exactly this ability: the "
           "LLM may propose any action word, and adding a word must not require retraining.")
    R.figure(FIG / "fig3_4_language_head.png", "Words as detectors: the language-grounded head compares each point with "
             "frozen CLIP word vectors, so trained and new words are scored the same way", width=4.4)
    R.subsection("Design Principle 2: Interchangeable components around a fixed decision interface")
    R.para("The decision layer exposes one function, *evaluate_request(observation, action, configuration)*. "
           "Candidate actions can come from three interchangeable sources — LLM words mapped to trained actions, LLM "
           "words scored in open vocabulary, or a scan of all 18 actions — and the LLM itself is a pluggable backend "
           "selected by one string (*ollama:gemma3:4b*, *ollama:qwen2.5vl:7b* or *gemini:<model>*), in the manner of "
           "the strategy pattern (Figure 3.11). The configuration file, with fitted weights and thresholds, is "
           "identified by a hash (954bbcf91900) recorded with every result, which makes \"retain the trust scores as "
           "is\" checkable rather than a promise. This is suitable because the project changed LLMs during development "
           "(the hosted model's quota was exhausted) without any change to the rest of the system.")
    R.figure(FIG / "fig3_5_strategies.png", "Interchangeable action sources and LLM backends around one fixed "
             "decision-layer interface", width=3.5)


# ---------------------------------------------------------------------------------------------- chapter 4
def chapter4(R: Report):
    c = R.cite
    R.chapter_heading("Implementation")
    R.para("This chapter gives a brief description of the implementation of the system by describing each component "
           "with its code skeleton in terms of algorithms. The code base has about 5,900 lines of Python in two "
           "packages, *src/* (data, models, trust, decision, LLM) and *scripts/* (21 numbered experiment scripts), "
           "plus job scripts that queue long runs.")

    R.section("Data Preparation")
    R.para(f"3D AffordanceNet {c('deng')} was downloaded from the authors' release (full shapes and partial views). "
           "The training split has 16,082 shapes; the official validation split of 2,285 shapes is our test set, and "
           "its real single-camera views give 2,285 × 4 = 9,140 partial clouds. Each cloud has 2,048 points; models "
           "use a random subset of 1,024. Soft labels are binarised at 0.5. Two traps were handled: the validation "
           "set is stored grouped by category, so it is split by alternating index (even = fit, odd = test) so that "
           "both halves contain all 23 types; and the up axis is y. For few-shot and unknown-object experiments, Knife, "
           "Mug, Bowl and Bottle (109 test shapes) are held out entirely; all 18 actions remain represented by the "
           "other 19 types (for example cut and stab through Scissors, pour through Vase).")
    R.algorithm("Pre-processing and sampling", "raw 3D AffordanceNet pickles; split s",
                "arrays coords [N, 2048, 3], labels [N, 2048, 18], meta",
                ["for each shape in split s",
                 "  read 2,048 points and 18 soft labels; keep category, shape id (and view index for partial views)",
                 "end for",
                 "save coords (float32), labels (float16), meta.json",
                 "at access time: draw 1,024 of the 2,048 points at random; binarise labels at 0.5",
                 "training only: rotate about the vertical (y) axis by a random angle; add jitter σ = 0.005",
                 "if view augmentation p > 0 then with probability p keep only points visible from one random camera",
                 "return the cloud, labels and category"])

    R.section("Model Training")
    R.para("All three models are trained with the same recipe: 25 epochs, batch 8, AdamW "
           f"{c('adamw')} (learning rate 10⁻³, weight decay 10⁻⁴), cosine schedule, gradient clipping at 5. Because "
           "only about 1% of point–action pairs are positive, the loss is binary cross-entropy with a per-action "
           "positive weight w = (1 − p)/p, capped at 50, where p is the action's positive rate in training. The "
           "checkpoint is selected by AUC on a strided 320-shape validation subset, and the last epoch is also kept. "
           "On the M1 Pro GPU a run takes about 3.6 h (shape-only), 4 h (language) and 7.5 h (vision-language).")
    R.algorithm("Weighted training of an affordance model", "training clouds X, labels Y; model f; positive rates p_a",
                "trained parameters θ",
                ["w_a ← min((1 − p_a) / p_a, 50) for each action a",
                 "for epoch = 1 … 25",
                 "  for each batch (x, y)",
                 "    z ← f(x)                      # logits [B, 1024, 18]",
                 "    L ← mean over points, actions of BCE(z, y) with positive weight w_a",
                 "    θ ← AdamW step on L (gradients clipped at 5)",
                 "  end for",
                 "  evaluate AUC on the strided validation subset; keep best and last checkpoints",
                 "end for"])
    R.para("For the language-grounded model, *f* computes z = s · cos(g(h_i), t_a) + b, where h_i is the backbone "
           "feature of point i, g the projection, t_a the frozen text vector of action a, s a learned scale "
           "(initialised at 1/0.07) and b one shared bias (initialised at −2). For the vision-language model the "
           "object is rendered from four cameras at 30° elevation (320 px), CLIP ViT-B/32 features are read with "
           f"MaskCLIP {c('maskclip')} on a 10 × 10 patch grid, and each point averages the features of the views in "
           "which it is visible; Figure 4.1 shows example renders.")
    R.figure(FIG / "fig4_1_clip_views.png", "Depth renders used for CLIP image features (chair, mug, knife from six "
             "cameras; the model uses four)", width=5.2)

    R.section("Offset Calibration and Trust Suite")
    R.para(f"Weighted cross-entropy with positive weight w changes the optimum: the learned logit equals the "
           "calibrated logit plus log w (the case-weighting result of King and Zeng "
           f"{c('kingzeng')}, also the basis of logit adjustment {c('menon')}). The scores can therefore be corrected "
           "in closed form, with no data and no training:")
    R.equation("p_calibrated = σ( z − log w_a )", "4.1")
    R.para("log w ranges from 2.95 to 3.91 across actions. Temperature scaling, σ(z / T), divides by one fitted "
           "number; it stretches or squeezes scores but cannot shift them, and cannot move the 0.5 decision point. "
           "Platt scaling, σ(α_a z + β_a), is fitted per action on the fit half and serves as the upper bound when "
           "labelled data exist.")
    R.para("The trust suite (*src/utils/trust.py*) computes ECE with 15 bins, per-action ECE, negative log-likelihood "
           f"(log-loss) and the Brier score {c('naeini', 'brier')}. Because about 99% of point–action pairs are easy "
           "negatives, pooled ECE can look good while positive claims are wrong, so we added a robot-facing measure, "
           "the **promise curve**: for each threshold t ∈ {0.1, …, 0.9}, among points scored ≥ t, compare the mean "
           "claimed probability with the share that is truly positive (delivered).")
    R.algorithm("Promise curve and promise gap", "calibrated probabilities P, binary labels Y",
                "promise curve, promise gap, over-promise@0.5",
                ["for t in 0.1, 0.2, …, 0.9",
                 "  S ← {(i, a) : P[i, a] ≥ t}",
                 "  if |S| ≥ 200 then",
                 "    claimed_t ← mean of P over S;  delivered_t ← mean of Y over S",
                 "  end if",
                 "end for",
                 "gap ← mean over measured t of |claimed_t − delivered_t|",
                 "over-promise@0.5 ← claimed_0.5 − delivered_0.5",
                 "return curve, gap, over-promise@0.5"])

    R.section("Decision Layer")
    R.para("The decision layer (*src/decision/*) evaluates one request — an object and an action — and returns a "
           "record that keeps the model's confidence, the trust score, the status of each rule and the decision "
           "separate. Weights and thresholds live in *configs/trust_config.json*; they were fitted by logistic "
           "regression on 7,227 candidate regions from the fit half (complete objects and single views) with the "
           "label \"region correct\" (≥ 50% of its points truly afford the action). Coherence received a negative "
           "coefficient and was set to 0, giving:")
    R.equation("Trust = 100 × (0.848·support + 0.000·coherence + 0.067·corroboration + 0.085·condition reliability)", "4.2")
    R.algorithm("evaluate_request(observation, action, configuration)",
                "points xyz, calibrated probabilities P (primary) and P_ref (reference model), view, object type",
                "verdict, decision, selected region, trust score, explanation",
                ["C1: check input (finite points, probabilities in [0, 1], known action or vocabulary word)",
                 "R ← connected components of {i : P[i, a] ≥ 0.3} on the 10-NN graph with ≥ 20 points",
                 "if a is a hand-contact action then also add R minus hazard points (cut/stab ≥ 0.3)",
                 "C2: if R is empty then return Insufficient Evidence (defer)",
                 "for each region r in R",
                 "  support ← mean P[r, a];  coherence ← share of kNN links inside r",
                 "  corroboration ← share of r with P_ref[r, a] ≥ 0.3 (absent if the reference cannot score a)",
                 "  reliability ← 1 − promise gap of this model in this view (from the fit half)",
                 "  trust ← 100 × Σ weight × factor (missing factors count as 0)",
                 "  C3: if a is hand-contact and > 5% of r is a blade then mark r Not Trusted",
                 "  C4–C6 (advisory): unreliable condition, unseen object type or missing factor cap the verdict",
                 "end for",
                 "select the highest-trust region that passes C1–C3; map trust to a verdict with the fitted thresholds",
                 "return verdict, decision (act / act after confirmation / do not act / defer), explanation, alternatives"])
    R.para("The verdict thresholds are fitted too: *Trusted* requires a score band that reached 80% correct with at "
           "least 100 regions, *Not Trusted* a band at or below 20%. No band met either (Section 5.5), so the fitted "
           "configuration never declares a region Trusted on score alone — an honest consequence of the evidence. "
           "Its behaviour is covered by 13 of the unit tests described in the Testing chapter.")

    R.section("Few-shot Adaptation and Single-view Training")
    R.para("To add a new object type, a base model trained without Knife, Mug, Bowl and Bottle is updated for 300 "
           "steps with k ∈ {0, 1, 2, 5, 10, 20, 50} examples of each new type, mixed half-and-half with replay of 200 "
           "known shapes. Two variants are compared: *head* (backbone and batch-norm statistics frozen; 136,210 "
           "parameters for shape-only, 788,994 for language) and *full* (all parameters). Each setting is repeated "
           "with three seeds from the same base checkpoint and scored on identical pre-sampled clouds. For single "
           "views, the shape-only and language models were retrained with view augmentation (*--view-aug 0.5*): with "
           "probability 0.5 a training cloud is cut to the points visible from one random camera.")

    R.section("Unknown-object Discovery")
    R.para("Following the review's direction (identify unknown objects and their affordances with LLM feedback, and "
           "retain the trust scores as is), the module has three files: *src/decision/llm.py* (rendering, LLM "
           "backends), *src/models/open_vocab.py* (new words) and *src/decision/discovery.py* (mapping, scan, final "
           "map), driven by *scripts/18_unknown_affordance.py* and *scripts/19_unknown_eval.py*.")
    R.subsection("LLM selection")
    R.para(f"Google Gemini's free tier allows only 20 requests per model per day, while one evaluation needs over 100, "
           f"so open-source vision models run locally with Ollama {c('ollama')}: **Gemma 3 4B** {c('gemma3')} as the "
           f"primary model and **Qwen2.5-VL 7B** {c('qwen25vl')} for comparison (temperature 0.2, JSON mode; a failed "
           "request is retried with the next seed). Every answer is cached with its rendering, prompt, model and "
           "latency; the Gemini backend remains available.")
    R.subsection("Prompts")
    R.para("Two prompts are used. The *vocab* prompt asks the model to identify the object from the four views, then "
           "list at most six physical actions a robot could perform with specific parts, conservatively, as JSON "
           "(object_type, summary, affordances with action and rationale), and it lists the 18-action vocabulary while "
           "allowing other actions. The *free* prompt is identical without the vocabulary, so the LLM must use its own "
           "words — this is what genuinely tests the alias mapping and the open-vocabulary scoring.")
    R.algorithm("Discovering the affordances of an unknown object", "point cloud X (dense for rendering, 1,024 points for "
                "scoring); vision LLM M; language model f_L; reference model f_S; configuration C",
                "affordance map: supported actions, 3D regions, trust scores, verdicts, explanations",
                ["img ← render front, side, top and 3/4 depth views of X",
                 "A ← cached answer of M for img, else ask M (retry with a new seed on failure) and cache it",
                 "words ← distinct action phrases in A;  type ← A.object_type",
                 "for each word u in words",
                 "  mapped(u) ← exact alias match, else unique word-boundary containment, else none",
                 "end for",
                 "P18 ← σ(f_L(X) − log w);  P_ref ← σ(f_S(X) − log w)",
                 "T ← CLIP-encode words with the 5 training templates; mean-centre with the training mean",
                 "P_new ← σ(s · cos(g(X), T) + b − log 50)     # new words: capped offset, treated as hand-contact",
                 "for each trained action a: scan[a] ← evaluate_request(X, P18 ⊕ P_new, a, C)",
                 "for each word u: open[u] ← evaluate_request(X, P18 ⊕ P_new, \"llm:u\", C)",
                 "final ← {mapped(u) : scan[mapped(u)] is supported}",
                 "return final with regions, trust, verdicts, LLM rationale and open-vocabulary results"])
    R.para("Three choices keep the module honest. New words have no training frequency, so their calibration uses "
           "log 50, the cap that applies to 14 of the 18 trained actions. New words are treated as hand-contact "
           "actions, so the blade rule applies to them. The reference model cannot score new words, so their "
           "corroboration is missing and caps the verdict (C6); unknown objects are marked unseen, so C5 caps every "
           "verdict at Conditionally Trusted. Meshes are sampled by triangle area and rotated so that y is up.")
    R.subsection("Evaluation harness")
    R.para("*scripts/19_unknown_eval.py* runs the module on the 109 held-out test objects (31 knives, 19 mugs, 18 bowls, "
           "41 bottles) with the base models that never saw these types, on complete objects and on one real camera "
           "view per object. An action counts as truly present when at least 0.5% of the object's points carry it. "
           "It reports (i) identification accuracy (object name against the true type, with synonyms such as cup → "
           "mug); (ii) precision and recall of the 18-action scan, the LLM's proposals and the final map; (iii) region "
           "quality; (iv) open-vocabulary statistics; and (v) the trust configuration hash.")


# ---------------------------------------------------------------------------------------------- chapter 5
def chapter5(R: Report):
    c = R.cite
    R.chapter_heading("Results and Discussions")
    R.para("All results below are on the held-out half of the official test split unless stated otherwise; every "
           "number comes from a log file in *outputs/logs/*. Accuracy is the mean intersection-over-union at the best "
           "per-action threshold (mIoU@best), reported because a threshold of 0.5 is meaningless for an over-confident "
           "model; ranking quality is the AUC.")

    R.section("Accuracy of the Three Models")
    R.table(["", "Shape-only", "Language-grounded", "Vision-language"], [
        ["mIoU@best, complete objects", "0.185", "0.185", "0.178"],
        ["mIoU@best, single view (2.5-D)", "0.121", "0.102", "0.093"],
        ["AUC, complete / single view", "0.976 / 0.938", "0.974 / 0.927", "0.972 / 0.926"],
        ["Trainable parameters", "0.95 M", "1.60 M", "1.87 M"],
    ], "Accuracy of the three models (test half)", widths=[2.4, 1.2, 1.2, 1.2])
    R.para("On complete objects the language-grounded model ties the shape-only baseline while having no "
           "action-specific detectors, so language grounding comes at no cost. A single camera view costs a third to "
           "a half of the accuracy, and the language and vision-language models lose more (16% and 24% behind "
           "shape-only). CLIP's image side does not help with ViT-B/32 on grey depth renders: zero-shot, its "
           "per-action AUC is 0.47–0.51, a coin flip. Our absolute accuracy is not directly comparable with the "
           "original benchmark, which uses 2,048 points and a different IoU protocol.")

    R.section("Calibration: Over-confidence and the Offset Fix")
    R.para("Every model, as trained, is over-confident. At the 0.5 level the language model claims 79% but is right "
           "9% of the time (over-promise +0.69), and about 10% of all point–action pairs score above 0.5 against a true "
           "positive rate of about 1%. Table 5.2 and Figure 5.1 compare the calibration methods.")
    R.table(["Model", "As trained", "Temperature", "Offset fix (ours)", "Platt (fitted)", "Reduction by offset fix"], [
        ["Shape-only", "0.0811", "0.0875", "**0.0074**", "0.0004", "−91%"],
        ["Language-grounded", "0.0877", "0.0972", "**0.0080**", "0.0009", "−91%"],
        ["Vision-language", "0.0895", "0.0991", "**0.0077**", "0.0007", "−91%"],
        ["Earlier runs (7 models, all settings)", "0.088–0.102", "0.096–0.111", "0.0070–0.0086", "0.0005–0.0010", "−91% to −94%"],
    ], "Expected calibration error (ECE) by calibration method", widths=[1.6, 0.8, 0.85, 0.95, 0.85, 0.95], size=9.5)
    R.figure(FIG / "fig5_1_ece.png", "Calibration error of the three bug-fixed models: temperature scaling makes every "
             "model worse; the zero-data offset fix removes about 91% of the error", width=5.6)
    R.para("Figure 5.2 shows the same effect on individual test objects (for each of six types, the first validation "
           "object with the action labelled, not a hand-picked one). As trained, the language model paints large parts "
           "of every object: points without the action average 0.22–0.80. After the offset fix those points fall to "
           "0.01–0.14, and the labelled part still scores higher in all six (0.10–0.53 on average). The shape-only and "
           "vision-language models give the same picture. The last column shows one camera view: the chair seat and "
           "the laptop screen are still found, but the bottle's mouth almost disappears, the single-view weakness "
           "measured in the next section.")
    R.figure(FIG / "fig6_known_gallery.png", "Visual results on objects of known types: ground truth and the "
             "per-point probability of each model for one action per object; the raw language-grounded scores "
             "(third column) over-promise, the calibrated ones do not", width=6.3)
    R.para(f"Temperature scaling, the field's default {c('guo')}, makes every model worse, because the error is a shift, "
           "not a stretch. The offset fix needs no data: the predicted shift log w (2.95–3.91) points in the same "
           "direction as the shift Platt scaling learns from labels (3.9–6.6, scale ≈ 1), and recovers most of the "
           "gain. The result holds under stricter tests (Table 5.3): log-loss falls from 0.17 to 0.03 and the promise "
           "gap from 0.67 to 0.09–0.17 on complete objects. After the fix, the models rarely exceed 0.5 (0.17–0.22% of "
           "points): honest means cautious, and the robot can choose its own confidence level knowing that the level "
           "means what it says.")
    R.table(["Complete objects", "Shape-only", "Language-grounded", "Vision-language"], [
        ["Log-loss, as trained → offset fix", "0.166 → 0.030", "0.174 → 0.030", "0.176 → 0.030"],
        ["Promise gap, as trained → offset fix", "0.667 → 0.165", "0.671 → 0.122", "0.669 → 0.091"],
        ["Points scored ≥ 0.5, as trained → fix", "9.6% → 0.22%", "9.9% → 0.17%", "10.0% → 0.17%"],
        ["Mistake-catching AUROC (own confidence)", "0.845", "0.861", "0.854"],
    ], "Stricter honesty tests on complete objects", widths=[2.4, 1.2, 1.2, 1.2])
    R.figure(FIG / "fig5_2_promise_curves.png", "Promise curves (claimed vs delivered) for complete objects (top) and "
             "single views (bottom). The diagonal is perfect honesty", width=6.0)

    R.section("Trust on Single Views and Single-view Training")
    R.para("Figure 5.3 (bottom row) shows that on single views the vision-language models stay far from honest under "
           "every calibrator (promise gap 0.32–0.40), while the shape-only model can still be calibrated (Platt 0.075). "
           "Their most confident points are often the wrong ones — the curves fall at high claims — which is a ranking "
           "error that no monotone post-hoc calibration can repair. The remedy therefore has to act in training. "
           "Table 5.4 compares models trained with simulated single views (final epoch) with the original models.")
    R.table(["Model", "mIoU complete", "mIoU single view", "Promise gap single, offset", "Promise gap single, Platt"], [
        ["Shape-only, original", "0.185", "0.121", "0.237", "0.075"],
        ["Shape-only, view-trained", "0.181", "0.150", "0.306", "0.078"],
        ["Language, original", "0.185", "0.102", "0.319", "0.354"],
        ["**Language, view-trained**", "0.180", "**0.149**", "**0.142**", "**0.145**"],
    ], "Effect of single-view training (view augmentation p = 0.5)", widths=[1.8, 0.95, 1.05, 1.1, 1.1], size=9.5)
    R.para("Single-view training improves single-view accuracy by 24% for shape-only and 46% for the language model "
           "(0.102 → 0.149) at a small cost on complete objects (−0.004 to −0.005), and it more than halves the language model's "
           "single-view promise gap (0.319 → 0.142 with the zero-data fix), meeting the target of ≤ 0.20 we set at the "
           "third review. For the shape-only model, Platt scaling remains the better calibrator. Figure 5.4 shows the "
           "corresponding promise curves.")
    R.figure(FIG / "fig5_3_viewaug_promise.png", "Promise curves of the view-trained models (final epoch); the language "
             "model's single-view curve now follows the diagonal up to claims of about 0.6", width=5.2)

    R.section("Learning New Object Types from Few Examples")
    R.table(["k", "Shape head", "Shape full", "Language head", "Language full"], [
        ["0", "0.100", "0.100", "0.098", "0.098"], ["1", "0.153", "0.152", "0.167", "0.159"],
        ["2", "0.155", "0.163", "0.155", "0.149"], ["5", "0.156", "0.169", "**0.190**", "0.157"],
        ["10", "0.148", "0.165", "0.173", "0.163"], ["20", "0.164", "0.176", "**0.194**", "0.169"],
        ["50", "0.163", "0.173", "**0.194**", "0.171"],
    ], "Few-shot adaptation to held-out types, complete objects, mIoU@best (mean of 3 seeds)", widths=[0.6, 1.3, 1.3, 1.4, 1.4])
    R.figure(FIG / "fig5_4_fewshot.png", "Few-shot adaptation: the language-grounded model with only its scoring layer "
             "updated reaches its known-object level from five examples", width=5.0)
    R.para("Never seen (k = 0), both models reach only 0.10 on the held-out types. With five examples per type, the "
           "language-grounded model updating only its scoring layer reaches 0.190 — its level on known objects — "
           "against 0.156 for shape-only (+22%); one example already gives most of the gain. The language model wins "
           "or ties on every held-out type, most clearly on knives (0.197 vs 0.131 at k = 50) and bowls (0.226 vs "
           "0.163). Two problems remain: trust on new objects (after the offset fix the models still over-promise by "
           "0.30–0.49 at the 0.5 level) and forgetting (accuracy on known objects drops from about 0.20 to 0.14–0.17 "
           "despite replay).")

    R.section("Decision Layer")
    R.para("The trust score ranks regions better than the model's own confidence, though modestly: AUROC 0.650 against "
           "0.637 for support alone (corroboration 0.586, coherence 0.488, condition reliability 0.488). Its bands are "
           "honest and monotone, and they agree between the fit and test halves (Figure 5.6).")
    R.figure(FIG / "fig5_5_trust_bands.png", "Share of correct regions per trust-score band on the fit and test halves",
             width=4.6)
    R.para("End to end, over both models and both conditions, requests for actions an object does not afford are "
           "refused 98–99.9% of the time; genuine requests are deferred as Insufficient Evidence 37–61% of the time; "
           "and the regions that are proposed (all Conditionally Trusted) are correct 37–44% of the time. No band "
           "reaches 80% correct, so nothing is ever declared Trusted outright — the layer asks for confirmation "
           "instead of overclaiming. Figure 5.7 shows a complete decision: for \"sit on this chair\" the layer selects "
           "the seat with trust 56.9 = 100 × (0.848 × 0.505 + 0 × 0.839 + 0.067 × 1.0 + 0.085 × 0.869), passes "
           "every check and returns *Conditionally Trusted — act after confirmation*; 89% of the selected points are "
           "truly sittable. For grasping knives and mugs, the models produce no handle region above 0.3, so the layer "
           "defers rather than guess.")
    R.figure(FIG / "fig5_6_chair_example.png", "Worked example: \"sit on\" a chair — selected region, factor "
             "contributions and the checklist behind the verdict", width=6.0)

    unknown_results(R)
    robustness_results(R)

    R.section("Ideas Tested and Rejected")
    R.para("Two of our own ideas were rejected by experiments designed to break them. **Two-expert disagreement as "
           "uncertainty:** a two-path model with a language path and a shape path, expecting their disagreement to flag "
           "mistakes; the model's own confidence caught mistakes better (AUROC 0.87 vs 0.83) and disagreement added only "
           "+0.0006. **Correcting action frequencies for new objects:** re-estimating priors with EM "
           f"{c('saerens')} ran away (ECE 0.015 → 0.19), and matching frequencies from 20 examples doubled the promise gap.")

    R.section("Discussion")
    R.bullets([
        "**Honest confidence is cheap on complete objects.** One line of code, with no data, removes about 91% of the "
        "calibration error; the standard fix does harm.",
        "**Trust breaks where robots operate.** On single views and unseen objects the ranking itself is wrong, so "
        "post-hoc calibration cannot repair it; training on single views can (promise gap 0.32 → 0.14).",
        "**Language grounding pays off for the unknown.** It costs nothing on known objects, adapts best from a few "
        "examples, and makes open-vocabulary scoring of LLM words possible.",
        "**LLMs know what, 3D models know where, rules decide whether.** The 3D evidence and the unchanged trust layer "
        "filter the LLM's broad proposals, and the system defers instead of inventing a region.",
        "**Limitations.** Modest accuracy (mIoU ≈ 0.19 at 1,024 points); one training seed per model; small trust gains "
        "over raw confidence; no physical robot; identification depends on rendering quality; on unseen asymmetric "
        "types most remaining actions are still wrong.",
    ])


def unknown_results(R: Report):
    """Section 5.6, filled from outputs/logs/unknown_eval_*.json."""
    c = R.cite
    R.section("Unknown-object Affordance Discovery")
    evals = {(slug, pr, v): load_eval(slug, pr, v) for _, slug, pr, v in EVAL_CONFIGS}
    primary = evals[("gemma3_4b", "vocab", "full_3d")]

    R.subsection("Choice of LLM")
    R.para("A pilot on eight held-out objects (two per type) compared hosted Gemini models and local open models. "
           "Gemini 3 Flash (preview) answered all eight in about 6 s and identified five; most other Gemini variants "
           "were blocked by the free-tier quota (20 requests per model per day). Locally, Gemma 3 4B was the fastest "
           "(about 8 s per object) and proposed more of the true actions than Qwen2.5-VL 7B (about 19 s), so it was "
           "chosen as the primary model. The pilot also exposed a rendering problem: sparse, edge-on views made the "
           "LLMs see a cup as a shotgun and a guitar as a key. Rendering v2 — dense points and an added three-quarter "
           "view — fixed this (Section 5.6.3).")

    R.subsection("Evaluation on held-out object types")
    if primary is None:
        R.para("{{The held-out evaluation is still running; results will be inserted here.}}")
    else:
        rows = []
        for name, slug, pr, v in EVAL_CONFIGS:
            e = evals[(slug, pr, v)]
            if e is None:
                continue
            idn = e["report"].get("identification", {})
            fails = len(e["report"]["setup"].get("llm_failures", []))
            secs = statistics.median(e["_seconds"]) if e["_seconds"] else None
            rows.append([f"{name}, {pr} prompt, {view_name(v)}"] + [fmt(idn.get(k), pct=True) for k in ("Knife", "Mug", "Bowl", "Bottle", "all")]
                        + [f"{secs:.1f}" if secs else "–", str(fails)])
        R.table(["LLM, prompt, view", "Knife", "Mug", "Bowl", "Bottle", "All", "Median s", "No answer"], rows,
                "Identification accuracy of the LLM on the 109 held-out objects", widths=[2.0, 0.55, 0.55, 0.55, 0.6, 0.55, 0.65, 0.55], size=9)
        p_rel = primary["report"]["affordance_relevance"]
        rows = [[k, fmt(v["precision"]), fmt(v["recall"]), fmt(v["actions_per_object"], 1)] for k, v in p_rel.items()]
        R.table(["Action set", "Precision", "Recall", "Actions / object"], rows,
                "Affordance relevance against ground truth (Gemma 3 4B, vocab prompt, complete objects)",
                widths=[2.7, 1.1, 1.1, 1.1])
        rel_tab = f"{R.chapter}.{R.tab_n}"
        reg = primary["report"]["region_quality"]
        rows = [[k, str(v["n"]), fmt(v["mean_precision"]), fmt(v["correct_rate"], pct=True), fmt(v["mean_trust"], 1),
                 ", ".join(f"{kk.replace('Conditionally Trusted', 'Cond. Trusted')} {vv}" for kk, vv in v["verdicts"].items())]
                for k, v in reg.items()]
        R.table(["Regions", "n", "Mean precision", "≥ 50% correct", "Mean trust", "Verdicts"], rows,
                "Region quality of supported regions (Gemma 3 4B, vocab prompt, complete objects)",
                widths=[1.6, 0.4, 0.8, 0.8, 0.7, 1.7], size=9)
        rows = []
        for name, slug, pr, v in EVAL_CONFIGS:
            e = evals[(slug, pr, v)]
            if e is None:
                continue
            rel = e["report"]["affordance_relevance"]
            fm = rel.get("LLM ∩ scan (final map)", {}); lp = rel.get("LLM proposals", {}); sc = rel.get("scan (no LLM)", {})
            rq = e["report"]["region_quality"].get("final map (LLM ∩ scan)", {})
            rows.append([f"{name}, {pr}, {view_name(v)}", fmt(sc.get("precision")), fmt(lp.get("precision")), fmt(lp.get("recall")),
                         fmt(fm.get("precision")), fmt(fm.get("recall")), fmt(rq.get("correct_rate"), pct=True)])
        R.table(["LLM, prompt, view", "Scan P", "LLM P", "LLM R", "Final P", "Final R", "Final regions correct"], rows,
                "All configurations: precision (P) and recall (R) of the scan, the LLM's proposals and the final map",
                widths=[2.0, 0.6, 0.6, 0.6, 0.6, 0.6, 1.0], size=9)
        rows = []
        for name, slug, pr, v in EVAL_CONFIGS:
            e = evals[(slug, pr, v)]
            ov = e and e["report"].get("open_vocabulary")
            if not ov:
                continue
            rows.append([f"{name}, {pr}, {view_name(v)}", str(ov["llm_words"]), str(ov["mapped_words"]), str(ov["unmapped_words"]),
                         fmt(ov["supported_rate_mapped"], pct=True), fmt(ov["supported_rate_unmapped"], pct=True),
                         fmt(ov["mean_iou_with_mapped_region"])])
        R.table(["LLM, prompt, view", "Words", "Mapped", "Not mapped", "Supported, mapped", "Supported, not mapped", "IoU vs mapped"],
                rows, "Open-vocabulary scoring of the LLM's raw words", widths=[1.7, 0.55, 0.65, 0.75, 0.8, 0.85, 0.7], size=9)
        for para in unknown_discussion(evals, rel_tab):
            R.para(para)
        grasp_family_section(R, evals)

    R.subsection("Demonstration on objects from outside the dataset")
    R.para(f"To test the module on objects from outside our dataset, thirteen meshes were taken from the ModelNet40 test "
           f"split {c('modelnet')} and run end to end with Gemma 3 4B and the *language_base* / *baseline_base* models — the "
           "checkpoints trained without Knife, Mug, Bowl and Bottle — so the cups, bottles and bowl are unseen both as "
           "instances and as object types. The guitars, lamp, toilet, bench, stool, vase and laptop are types that 3D "
           "AffordanceNet does not contain at all. Table 5.x summarises what the LLM proposed and what the system "
           "accepted; Figures 5.8 and 5.9 show the input and the map for one cup, and Figure 5.10 shows eight objects side by side.".replace("Table 5.x", f"Table {R.chapter}.{R.tab_n + 1}"))
    demo = []
    root = LOGS.parent / "unknown_affordance"
    order = ("cup_0091", "cup_0099", "bottle_0340", "bottle_0360", "bowl_0074", "vase_0480", "stool_0099",
             "toilet_0420", "guitar_0176", "guitar_0224", "lamp_0139", "bench_0175", "laptop_0168")
    for name in order:
        f = root / name / "summary.json"
        if not f.exists():
            continue
        s_ = json.loads(f.read_text())
        final = [f"{x['label']} ({x['trust']:.0f})" for x in s_["supported"]]
        demo.append([name, s_["llm_object"].lower(), ", ".join(a["llm_action"] for a in s_["llm_actions"]),
                     ", ".join(final) or "none — defer", ", ".join(s_["scan_supported_without_llm"]) or "none"])
    R.table(["ModelNet40 object", "LLM says", "LLM proposes", "Final map (trust)", "Scan without LLM"], demo,
            "Objects from ModelNet40 (models trained without knife, mug, bowl and bottle): LLM proposals versus "
            "3D-supported affordances; every supported region is Conditionally Trusted",
            widths=[1.0, 0.7, 1.95, 1.2, 1.15], size=9)
    R.figure(FIG / "demo_cup_0091_views.png", "Rendering sent to the LLM for an unseen cup (front, side, top, 3/4 view; "
             "darker = closer); Gemma 3 4B answers \"mug\"", width=2.6)
    R.figure(FIG / "demo_cup_0091_map.png", "Affordance map of the unseen cup: pour at the rim and contain on the inner "
             "floor (the raw LLM word gives the same region, IoU 1.00); the LLM's other proposals have no 3D support and "
             "are reported as Insufficient Evidence", width=6.0)
    R.figure(FIG / "fig6_unknown_gallery.png", "Eight objects from outside the dataset: the rendering the LLM saw, its "
             "answer, and the actions kept by the agreement rule (one colour per action, with trust score); the guitar "
             "and the laptop (called a box) get no 3D support and every proposal is deferred", width=6.3)
    R.para("The containers — two cups, two bottles, a bowl and a vase — behave consistently: pour is found at the rim or "
           "mouth and contain on the inner floor, by models that never saw these types, even when the LLM misnames them "
           "(the bowl is called a vase). The stool gets sit on and support on its seat. For the guitars and the lamp the "
           "names are correct but no proposed action reaches the threshold, so the system defers. The bench and the "
           "laptop are both called a box; for the laptop the scan alone finds display and press, but the LLM never "
           "proposed them. Lift and lay on, often proposed, are not labelled on these types in 3D AffordanceNet, so not "
           "drawing them is correct.")


# ============================================================== final-review additions (threshold, asymmetry, failures)
def load_json(name):
    f = LOGS / name
    return json.loads(f.read_text()) if f.exists() else None


def committed(e):
    """(objects with a map, share of marked actions that are true, scan-alone share, false actions scan -> final)."""
    used = [o for o in e["objects"] if o["llm_used"]]
    ans = [o for o in used if o["final"]]
    sc = [o for o in used if o["scan"]]
    p = lambda objs, k: sum(len(set(o[k]) & set(o["truth"])) / len(o[k]) for o in objs) / len(objs) if objs else 0.0
    return {"used": len(used), "maps": len(ans), "prec": p(ans, "final"), "scan_prec": p(sc, "scan"),
            "scan_false": sum(len(set(o["scan"]) - set(o["truth"])) for o in used),
            "final_false": sum(len(set(o["final"]) - set(o["truth"])) for o in used),
            "trusted": sum(r["verdict"] == "Trusted" for o in e["objects"] for r in o["regions"].values())}


def robustness_results(R: Report):
    """Section added after the final review: agreement threshold, asymmetric objects, failure analysis."""
    c = R.cite
    thr, thr_a = load_json("agreement_threshold_base.json"), load_json("agreement_threshold_asym.json")
    if thr is None:
        return
    R.section("Agreement Threshold, Asymmetric Objects and Failure Analysis")
    R.para("The final review asked how much 3D evidence is needed before an LLM action is accepted, whether the results "
           "hold for asymmetric objects, and where and why the system fails. Three further experiments answer this: a "
           "sweep of the agreement threshold, a hold-out set of six asymmetric types with new models, and 72 harder "
           "ModelNet40 meshes. The trust configuration was not changed.")

    # ---- 1. threshold
    R.subsection("The agreement threshold")
    cfg = thr["setup"]["configured"]
    R.para(f"An action proposed by the LLM enters the final map only if the 3D model supports it: the trust layer must "
           f"find a connected part of at least **{cfg['min_points']} points** (joined on the {cfg['knn']}-nearest-neighbour "
           f"graph) whose calibrated probability for that action is at least **{cfg['support_threshold']}**, and for "
           "hand-contact actions the part must also pass the blade check C3. Both numbers were set by hand before the "
           "unknown-object module existed. The selection was therefore repeated for every support level (0.20–0.40) and "
           "minimum part size (5–80 points) on the 109 held-out objects (cached LLM answers) and on 210 known objects; "
           "at the configured setting it reproduces the evaluation exactly (109 of 109).")
    pick = lambda rows, t, m: next(r for r in rows if r["support_threshold"] == t and r["min_points"] == m)
    rows = []
    for t, m in [(0.2, 20), (0.25, 20), (0.3, 5), (0.3, 10), (0.3, 20), (0.3, 40), (0.3, 80), (0.35, 20), (0.4, 20)]:
        u, k = pick(thr["sweep"], t, m), pick(thr["known"]["sweep"], t, m)
        g, q = u["gemma3_4b"], u["qwen2_5vl_7b"]
        rows.append([f"{t:.2f}" + (" ◄" if (t, m) == (0.3, 20) else ""), str(m), fmt(g["precision"], pct=True),
                     fmt(g["recall"], pct=True), str(g["objects_with_map"]), fmt(q["precision"], pct=True), fmt(q["recall"], pct=True),
                     fmt(k["scan"]["precision"], pct=True), fmt(k["scan"]["recall"], pct=True)])
    R.table(["Support ≥", "Min. points", "Gemma P", "Gemma R", "Maps", "Qwen P", "Qwen R", "Known P", "Known R"], rows,
            "Agreement-threshold sweep: precision when the system commits (P) and share of true actions found (R); "
            "unknown objects with each LLM, known objects with the 3D model alone; ◄ = configured setting",
            widths=[0.75, 0.75, 0.65, 0.65, 0.55, 0.65, 0.65, 0.65, 0.65], size=9)
    fig = R.figure(FIG / "fig5_11_threshold_sweep.png", "(a) Precision against recall for all 25 settings (circles: "
                   "unknown objects with Gemma 3 4B; squares: known objects; marker size = minimum points). (b) Share of "
                   "true actions the 3D model finds, by the size of the true part", width=6.4)
    d0, d5, d80 = pick(thr["sweep"], 0.3, 20)["gemma3_4b"], pick(thr["sweep"], 0.3, 5)["gemma3_4b"], pick(thr["sweep"], 0.3, 80)["gemma3_4b"]
    l2, l4 = pick(thr["sweep"], 0.2, 20)["gemma3_4b"], pick(thr["sweep"], 0.4, 20)["gemma3_4b"]
    R.para(f"Two findings follow ({fig}). First, **the minimum part size matters little**: lowering it from 20 to 5 "
           f"points raises recall only from {100 * d0['recall']:.0f}% to {100 * d5['recall']:.0f}%, and raising it to 80 "
           f"costs recall ({100 * d80['recall']:.0f}%) for a small gain in precision. Its job is to discard scattered "
           f"points, and 20 does that. Second, **the support level is the real control**: at 0.20 the system finds "
           f"{100 * l2['recall']:.0f}% of the true actions but only {100 * l2['precision']:.0f}% of what it marks is right; at "
           f"0.40 it is right {100 * l4['precision']:.0f}% of the time but finds only {100 * l4['recall']:.0f}% and draws a map "
           f"for {l4['objects_with_map']} objects instead of {d0['objects_with_map']}. The configured 0.3 / 20 is the "
           f"point where precision reaches 85% on unknown objects and 92% on known ones without giving up most "
           "detections; the same setting is best for both LLMs and for known objects, so it was kept.")

    # ---- 2. failures
    R.subsection("Where and why the system fails")
    mr, ma = thr["miss_reasons"], (thr_a or {}).get("miss_reasons", {})
    order = ["found", "LLM did not propose it", "3D: no point above threshold", "3D: largest connected part < 20 points",
             "3D: blocked by safety check C3"]
    label = {"found": "Found (in the final map)", "LLM did not propose it": "LLM did not propose it",
             "3D: no point above threshold": "3D model: no point reaches 0.3",
             "3D: largest connected part < 20 points": "3D model: part smaller than 20 points",
             "3D: blocked by safety check C3": "Blocked by the safety check C3"}
    cols = [("Gemma", mr.get("gemma3_4b", {})), ("Qwen", mr.get("qwen2_5vl_7b", {}))]
    if ma:
        cols += [("Gemma, asym.", ma.get("gemma3_4b", {})), ("Qwen, asym.", ma.get("qwen2_5vl_7b", {}))]
    rows = [[label[k]] + [str(v.get(k, 0)) for _, v in cols] for k in order if any(v.get(k) for _, v in cols)]
    rows.append(["Total true actions"] + [str(sum(v.values())) for _, v in cols])
    R.table(["Outcome of each true action"] + [n for n, _ in cols], rows,
            "Why true actions are missed, at the configured threshold (first hold-out set; asym. = asymmetric set, "
            "Section 5.7.4)", widths=[2.6] + [0.95] * len(cols), size=9.5, bold_last=True)
    g = mr["gemma3_4b"]
    kp, up = thr["known"]["found_by_true_part_size"], thr["found_by_true_part_size"]
    R.para(f"The 20-point rule is almost never the reason for a miss ({g.get('3D: largest connected part < 20 points', 0)} "
           f"of {sum(g.values())} true actions with Gemma). The two large causes are that the LLM did not propose the "
           f"action ({g['LLM did not propose it']}) and, most often, that the 3D model gives no point of the object a "
           f"probability of 0.3 for it ({g['3D: no point above threshold']}). These misses concentrate on **small parts**: "
           f"on known objects the 3D model finds {100 * kp['0-19']['found']:.0f}% of the actions whose true part has fewer "
           f"than 20 points, against {100 * kp['100-199']['found']:.0f}% for parts of 100–199 points and "
           f"{100 * kp['200+']['found']:.0f}% above 200 ({fig}b). The cup handle in the demonstration is a typical case. "
           "The handle is about 3% of the cup's points; the model that never saw a mug gives it a grasp probability of "
           "at most 0.004, and wrap grasp peaks at 0.275, so no point reaches 0.3 and the 20-point rule never comes into "
           "play. Lowering the threshold would not recover it without also accepting many wrong regions.")

    # ---- 3. symmetry
    R.subsection("Does symmetry matter?")
    R.para("To make \"asymmetric\" measurable, every object was given an **asymmetry score**: the shape is rotated by "
           "90°, 180° and 270° about each of its principal axes, the mean nearest-neighbour distance between the "
           "original and each rotated copy is taken, the most symmetric axis is kept, and the result is divided by the "
           "object's size. A solid of revolution such as a bottle scores near 0; a handle, a hinge or a spout raises it.")
    rows = []
    for cat, v in sorted(thr["known"]["per_type"].items(), key=lambda x: x[1]["asymmetry"]):
        rows.append([cat, f"{v['asymmetry']:.3f}", fmt(v["recall"], pct=True), fmt(v["region_correct"], pct=True)])
    half = (len(rows) + 1) // 2
    rows2 = [a + b for a, b in zip(rows[:half], rows[half:] + [["", "", "", ""]])]
    R.table(["Type", "Asym.", "Found", "Regions OK"] * 2, rows2,
            "Known object types (language model trained on all types, ten test objects per type), sorted by asymmetry: share of "
            "true actions found and of regions that are ≥ 50% correct", widths=[1.05, 0.55, 0.55, 0.7] * 2, size=9)
    sp = thr["known"]["spearman_over_types"]
    R.para(f"Across the 23 known types, asymmetry is barely related to performance (Spearman correlation "
           f"{sp['asymmetry_vs_recall']:.2f} with the share of actions found and {sp['asymmetry_vs_region_correct']:.2f} "
           "with region correctness). The hardest types are both symmetric and asymmetric — knife, clock, keyboard, door, "
           "scissors, faucet — and what they share is that the action sits on a **thin or small part** (a blade, a "
           "handle, a key, a dial). Symmetry is therefore not the cause on known objects; part size is. On "
           "*unseen* types the picture changes, as the next experiment shows.")

    # ---- 4. asymmetric hold-out
    ga, qa = load_json("unknown_eval_asym_full_3d_gemma3_4b_vocab.json"), load_json("unknown_eval_asym_full_3d_qwen2_5vl_7b_vocab.json")
    gb, qb = load_eval("gemma3_4b", "vocab", "full_3d"), load_eval("qwen2_5vl_7b", "vocab", "full_3d")
    if ga and qa:
        held = ga["report"]["setup"]["held_out"]
        n = {cat: sum(o["category"] == cat for o in ga["objects"]) for cat in held}
        hist = {t: max(json.loads((LOGS / f"{t}_history.json").read_text()), key=lambda r: r["AUC"])
                for t in ("baseline_asym", "language_asym", "baseline_base", "language_base")}
        R.subsection("Unknown asymmetric objects")
        R.para("A second pair of models (*baseline_asym*, *language_asym*) was trained with the same recipe — 25 epochs, "
               "1,024 points, checkpoint chosen by AUC — but with six **asymmetric** types held out entirely: "
               + ", ".join(f"{k} ({v})" for k, v in n.items()) + f" test objects, {sum(n.values())} in all. The six were "
               "chosen so that every one of the 18 actions is still learned from the remaining 17 types (cut and stab "
               "from knives, press from keyboards, display from clocks, open from cabinets and bottles). Their "
               f"validation AUC is unchanged ({hist['baseline_asym']['AUC']:.3f} and {hist['language_asym']['AUC']:.3f}, against "
               f"{hist['baseline_base']['AUC']:.3f} and {hist['language_base']['AUC']:.3f} for the first hold-out models). Both LLMs "
               "were then run on every held-out object exactly as in Section 5.6.")
        rows = []
        for name, e, setname in (("Gemma 3 4B", gb, "first set (knife, mug, bowl, bottle)"), ("Qwen2.5-VL 7B", qb, "first set (knife, mug, bowl, bottle)"),
                                 ("Gemma 3 4B", ga, "asymmetric set (six types)"), ("Qwen2.5-VL 7B", qa, "asymmetric set (six types)")):
            s = committed(e); r = e["report"]
            rows.append([setname, name, fmt(r["identification"]["all"], pct=True), fmt(r["affordance_relevance"]["LLM proposals"]["recall"], pct=True),
                         f"{s['maps']} / {s['used']}", fmt(s["scan_prec"], pct=True), fmt(s["prec"], pct=True),
                         f"{s['scan_false']} → {s['final_false']}", str(s["trusted"])])
        R.table(["Hold-out set", "LLM", "ID", "LLM recall", "Maps", "3D alone: right", "LLM ∩ 3D: right",
                 "Wrong actions, 3D → final", "Trusted"], rows,
                "Symmetric against asymmetric unknown objects (complete objects, vocabulary prompt). \"Right\" = share of "
                "marked actions that are true actions of the object, over objects with a map",
                widths=[1.2, 0.8, 0.5, 0.55, 0.65, 0.6, 0.65, 0.8, 0.6], size=8.5)
        per = []
        for cat in held:
            os_ = [o for o in qa["objects"] if o["category"] == cat]
            og = [o for o in ga["objects"] if o["category"] == cat]
            ans = [o for o in os_ if o["final"]]
            right = sum(len(set(o["final"]) & set(o["truth"])) / len(o["final"]) for o in ans) / len(ans) if ans else None
            top = lambda objs, k: ", ".join(f"{a} {m}" for a, m in Counter(a for o in objs for a in o[k]).most_common(2)) or "none"
            per.append([cat, str(len(os_)), fmt(np.mean([o["identified"] for o in og]), pct=True),
                        fmt(np.mean([o["identified"] for o in os_]), pct=True),
                        ", ".join(sorted({a for o in os_ for a in o["truth"]})), top(os_, "scan"), fmt(right, pct=True)])
        R.table(["Type", "n", "Gemma ID", "Qwen ID", "True actions", "3D model supports (most frequent)", "Qwen: right"], per,
                "Asymmetric hold-out set, per type: identification by each LLM, the actions the 3D model supports without "
                "any LLM, and the share of marked actions that are right (Qwen2.5-VL 7B)",
                widths=[0.8, 0.35, 0.6, 0.6, 1.4, 1.75, 0.6], size=8.5)
        sa, sg = committed(qa), committed(ga)
        rqa = qa["report"]["region_quality"]
        lap = [o for o in qa["objects"] if o["category"] == "Laptop"]
        lap_sit = sum("sittable" in o["scan"] for o in lap)
        lap_g = Counter(o["llm_object"].lower() for o in ga["objects"] if o["category"] == "Laptop").most_common(3)
        R.para("**On unseen asymmetric types the 3D model is the weak link.** The LLMs still know what these objects "
               f"afford: Qwen's proposals cover {100 * qa['report']['affordance_relevance']['LLM proposals']['recall']:.0f}% "
               "of the true actions, more than on the first set. But the 3D model, which has never seen these shapes, "
               "transfers what it learned from similar-looking types: it marks *sit on* on "
               f"{lap_sit} of {len(lap)} laptops (an open laptop has the L-shaped profile of a chair), *contain* on "
               "monitors, and nothing at all on scissors. Only "
               f"{100 * sa['scan_prec']:.0f}% of what the 3D scan alone marks is right, against "
               f"{100 * committed(qb)['scan_prec']:.0f}% on the first set.")
        R.para("**Here the LLM's answer matters most.** Because the final map keeps only actions that the LLM proposes, "
               f"the LLM removes {sa['scan_false'] - sa['final_false']} of the {sa['scan_false']} wrong actions the 3D model "
               f"would have marked with Qwen ({sg['scan_false'] - sg['final_false']} with Gemma) — for example *sit on* is never "
               "proposed for a laptop — and the share of marked actions that are right rises from "
               f"{100 * sa['scan_prec']:.0f}% to {100 * sa['prec']:.0f}% (Qwen) and {100 * sg['prec']:.0f}% (Gemma). On the "
               "first, near-symmetric set the 3D model was already precise and the LLM changed little; on hard objects "
               "the agreement between the two is what keeps most wrong actions out. It is still not enough to act on: "
               "about two thirds of the actions that remain are wrong.")
        R.para("Figure 5.12 shows these outcomes on six held-out objects, one per type (for each type, the first object "
               "whose outcome is the most common one for that type). On the mug the 3D model alone finds *contain* and "
               "*pour*, both right, but misses *wrap grasp*. On the laptop it marks *sit on*, *move* and *support*, all "
               "wrong; the LLM removes *sit on*, but *move* and *support* remain. On the monitor the wrong *contain* is "
               "removed and the true *display* is never found. On the faucet *grasp* is right, but *display* is wrong and "
               "survives because the LLM also proposed it. The microwave is called a box, yet *contain* is still right. On "
               "the scissors the blades and handles are too small for any point to reach 0.3, so nothing is marked and "
               "the system defers.")
        R.figure(FIG / "fig6_asym_gallery.png", "Unseen asymmetric types: ground truth, what the 3D model marks on its "
                 "own, and what remains after the LLM agreement (Qwen2.5-VL 7B; a tick marks a true action, a cross a "
                 "wrong one)",
                 width=6.3)
        R.para("**Identification drops for box-like shapes.** Qwen names every mug and pair of scissors, but Gemma calls "
               f"laptops {', '.join(f'{w} ({k})' for w, k in lap_g)}, and both call most microwaves a box: without colour "
               "or texture a closed microwave is a box (Qwen 63%, Gemma 29%). **The trust score does not separate right "
               f"from wrong** (mean trust {rqa['regions for true actions']['mean_trust']:.1f} against "
               f"{rqa['regions for false actions']['mean_trust']:.1f}); what protects the robot is the verdict: every region "
               "was capped at Conditionally Trusted by the unseen-type check C5, and "
               f"{'none' if sa['trusted'] + sg['trusted'] == 0 else sa['trusted'] + sg['trusted']} was rated Trusted.")

    # ---- 5. ModelNet40 hard types
    mh = load_json("modelnet_hard.json")
    if mh:
        R.subsection("Harder object types from outside the dataset")
        R.para(f"Finally, {mh['objects']} ModelNet40 test meshes {c('modelnet')} — four each of 18 types, 15 of which "
               "do not exist in 3D AffordanceNet at all (airplane, car, guitar, piano, toilet, sink, bathtub, lamp, radio, "
               "range hood, person, stairs, sofa, bench, desk) plus cups, laptops and monitors — were run end to end "
               "with Gemma 3 4B and the asymmetric hold-out models. These meshes have no affordance labels, but their "
               "ModelNet40 class tells whether the LLM identified the object.")
        rows = []
        for cls, v in mh["per_class"].items():
            kept = Counter(k[0] for r in mh["rows"] if r["class"] == cls for k in r["kept"])
            rows.append([cls.replace("_", " "), f"{v['identified']} / {v['n']}", ", ".join(f"{w} ({k})" for w, k in v["names"][:2]),
                         f"{v['with_map']} / {v['n']}", ", ".join(f"{a} {k}" for a, k in kept.most_common(3)) or "none — defer"])
        R.table(["Type", "Identified", "Most frequent names", "With a map", "Actions kept (count)"], rows,
                f"Harder ModelNet40 types (Gemma 3 4B, asymmetric hold-out models): identification, and the actions kept after the "
                f"LLM–3D agreement; all {mh['actions_kept']} kept actions are Conditionally Trusted",
                widths=[0.85, 0.65, 1.9, 0.65, 2.0], size=8.5)
        R.figure(FIG / "hard_sofa_0682_map.png", "A sofa (a type absent from the dataset), called an armchair: sit on "
                 "is placed on the seat with trust 50.5, the highest of any unseen object", width=4.6)
        R.figure(FIG / "hard_laptop_0152_map.png", "A failure: a laptop called a box. The 3D model marks move on the "
                 "screen's top edge (a chair-back cue) and grasp, lift and contain are deferred; the verdict asks for "
                 "confirmation", width=5.6)
        R.para(f"Gemma names {100 * mh['identified_novel_types']:.0f}% of the objects of the 15 new types: vehicles, "
               "guitars and lamps almost always, but sinks, bathtubs, radios, range hoods and stairs almost never — they "
               "become a box, a brick or a chair. The system proposes "
               f"{mh['actions_proposed']} actions and keeps {mh['actions_kept']}, on {mh['objects_with_map']} of the "
               f"{mh['objects']} objects. The kept actions are mostly sensible — *sit on* on sofas, *support* on benches, "
               "desks and a piano top, *contain* and *pour* on cups and a bathtub — but some are not (*move* on a laptop, "
               "*wrap grasp* on a staircase), and every one is Conditionally Trusted. For airplanes, guitars, persons and "
               "range hoods nothing the LLM proposed had 3D support, so the system deferred on every action.")

    # ---- 6. summary
    R.subsection("Summary of failure modes")
    R.bullets([
        "**Small and thin parts.** Handles, blades, keys and knobs cover a few percent of the points and get low "
        "probabilities; this is the most common cause of a missed action on known and unknown objects alike.",
        "**Misleading shape cues on unseen types.** The 3D model transfers actions from similar silhouettes (laptop → "
        "chair, monitor → container). The LLM–3D agreement removes most of these, but not all.",
        "**Identification from depth alone.** Box-like objects (microwaves, radios, range hoods, closed laptops) are "
        "named \"box\"; colour or texture would help. The 7B model identifies far more than the 4B model.",
        "**LLM omissions and over-proposals.** The LLM sometimes omits a true action (a laptop's display) and often "
        "proposes actions the dataset never labels (lift, lay on); the 3D check defers on the latter.",
        "**The trust score does not transfer to unseen types.** Right and wrong regions score alike; the unseen-type "
        "check C5 and the Conditionally Trusted verdict are what keep the robot from acting without confirmation.",
    ])


def grasp_family_section(R: Report, evals) -> None:
    """v1 (grasp → grasp only) against v2 (grasp family), both from the logs."""
    v1dir = LOGS / "v1_grasp_only"
    rows = []
    for name, slug, pr, v in EVAL_CONFIGS:
        f1 = v1dir / f"unknown_eval_{v}_{slug}_{pr}.json"
        e2 = evals[(slug, pr, v)]
        if not f1.exists() or e2 is None or not e2["report"]["setup"].get("grasp_family"):
            continue
        e1 = json.loads(f1.read_text())
        s1, s2 = stats(e1), stats(e2)
        r1 = e1["report"]["affordance_relevance"]["LLM ∩ scan (final map)"]["recall"]
        r2 = e2["report"]["affordance_relevance"]["LLM ∩ scan (final map)"]["recall"]
        rows.append([f"{name}, {pr}, {view_name(v)}", f"{s1['answered']} → {s2['answered']}",
                     f"{fmt(r1)} → {fmt(r2)}", f"{fmt(s1['prec_answered'], pct=True)} → {fmt(s2['prec_answered'], pct=True)}"])
    if not rows:
        return
    R.para("**Grasp family (added after the first evaluation).** The first run of this evaluation mapped the LLM's "
           "\"grasp\" only to the dataset's *grasp* label. Inspecting the outputs showed that the 3D model often "
           "found *wrap grasp* on bottles and bowls while the LLM had said \"grasp\" — the same action in everyday "
           "language. We therefore let the 3D model choose the supported member of the grasp family and re-ran all six "
           f"configurations from the cached LLM answers. Because this change was made after seeing test results, "
           f"Table {R.chapter}.{R.tab_n + 1} reports both versions; the earlier results are kept in "
           "*outputs/logs/v1_grasp_only/*. The trust configuration is the same in both. On complete objects the "
           "rule increases how often the system commits and how many true actions it finds, at the same precision; on "
           "single views, where the scan is noisier, the extra commitments come at a cost in precision.")
    R.table(["LLM, prompt, view", "Objects with a map", "Final-map recall", "Right when it commits"], rows,
            "Effect of the grasp family: first run (grasp → grasp only) → final run (grasp or wrap grasp)",
            widths=[2.4, 1.2, 1.2, 1.3], size=9)


def unknown_discussion(evals, rel_tab) -> list[str]:
    """Section 5.6.2 discussion, every number read from the evaluation files."""
    E = lambda s_, p_, v_: evals[(s_, p_, v_)]
    gv, gf, qv, qf = (E("gemma3_4b", "vocab", "full_3d"), E("gemma3_4b", "free", "full_3d"),
                      E("qwen2_5vl_7b", "vocab", "full_3d"), E("qwen2_5vl_7b", "free", "full_3d"))
    gs, qs = E("gemma3_4b", "vocab", "single_view"), E("qwen2_5vl_7b", "vocab", "single_view")
    if not all((gv, gf, qv, qf, gs, qs)):
        return ["{{Discussion pending: not all six evaluations have finished.}}"]
    idn = lambda e: 100 * e["report"]["identification"]["all"]
    rel = lambda e, k: e["report"]["affordance_relevance"][k]
    S = {k: stats(v) for k, v in (("gv", gv), ("gf", gf), ("qv", qv), ("qf", qf), ("gs", gs), ("qs", qs))}
    names = gv["report"]["llm_object_names"]
    sword = sum(n for w, n in names["Knife"] if w.lower() in ("sword", "dagger"))
    rq = gv["report"]["region_quality"]
    trusted_total = sum(v["trusted"] for v in S.values())
    return [
        f"**Identification.** On complete objects the LLMs named {idn(gv):.0f}% (Gemma 3 4B) and {idn(qv):.0f}% "
        f"(Qwen2.5-VL 7B) of the 109 held-out objects correctly with the vocabulary prompt, and {idn(gf):.0f}% and "
        f"{idn(qf):.0f}% with the free prompt; on single views the rates were {idn(gs):.0f}% and {idn(qs):.0f}%. Most "
        f"errors are near misses rather than nonsense: {sword} of the {sum(o['category'] == 'Knife' for o in gv['objects'])} knives were called a sword or a dagger, bowls a "
        "ball, mugs a jar or a pot. Naming the object is therefore the part of the brief the LLM does well.",

        f"**What the LLM's answer adds.** The LLM's proposals cover {100 * rel(gv, 'LLM proposals')['recall']:.0f}% "
        f"(Gemma) and {100 * rel(qv, 'LLM proposals')['recall']:.0f}% (Qwen) of the true actions of each object, against "
        f"{100 * rel(gv, 'scan (no LLM)')['recall']:.0f}% for a scan of all 18 actions by the 3D model alone: the LLM knows "
        "much more about what an object affords than the 3D model can locate. Its proposals are broad, however — about "
        f"{rel(gv, 'LLM proposals')['actions_per_object']:.0f} actions per object with precision "
        f"{rel(gv, 'LLM proposals')['precision']:.2f} — so the final map keeps only proposed actions that the 3D model "
        f"supports. Its precision in Table {rel_tab} is lower than the scan's because an empty map counts as 0. Counted over the objects where the system does commit ({S['gv']['answered']} of "
        f"{S['gv']['used']} for Gemma, {S['qv']['answered']} for Qwen), {100 * S['gv']['prec_answered']:.0f}% and "
        f"{100 * S['qv']['prec_answered']:.0f}% of the actions it marks are true actions of the object — the same level as "
        f"the scan alone ({100 * S['gv']['scan_prec_answered']:.0f}% on {S['gv']['scan_answered']} objects).",

        "**Where the LLM acts as a filter.** On complete objects the LLM rarely removes a wrong region: Gemma's final map "
        f"keeps {S['gv']['true_kept']} of {S['gv']['true_regions']} regions for true actions and {S['gv']['false_kept']} of "
        f"{S['gv']['false_regions']} for false ones, because the scan already makes few mistakes there. On single views the "
        f"scan is far noisier ({S['gs']['false_regions']} of {S['gs']['true_regions'] + S['gs']['false_regions']} supported "
        "regions belong to actions the object does not afford), and here the LLM's answer does filter: it removes "
        f"{S['gs']['false_regions'] - S['gs']['false_kept']} of the {S['gs']['false_regions']} wrong regions while keeping "
        f"{S['gs']['true_kept']} of {S['gs']['true_regions']} right ones, raising the precision of committed maps from "
        f"{100 * S['gs']['scan_prec_answered']:.0f}% to {100 * S['gs']['prec_answered']:.0f}% (Gemma; "
        f"{100 * S['qs']['prec_answered']:.0f}% with Qwen).",

        "**Trust on unknown objects.** Regions for true actions overlap the ground truth far better than regions for false "
        f"actions (mean point precision {rq['regions for true actions']['mean_precision']:.2f} against "
        f"{rq['regions for false actions']['mean_precision']:.2f}), yet their trust scores are almost identical "
        f"({rq['regions for true actions']['mean_trust']:.1f} against {rq['regions for false actions']['mean_trust']:.1f}): the "
        "score was fitted on known object types and does not transfer to new ones — the situation the unseen-object "
        "check C5 was designed for. Every supported region on an unknown object was rated Conditionally "
        f"Trusted ({'no region was' if trusted_total == 0 else str(trusted_total) + ' regions were'} rated Trusted in six runs), so the robot is always told to confirm "
        "before acting.",

        "**Open vocabulary.** With the vocabulary prompt almost every LLM word maps onto one of the 18 trained actions, and "
        "scoring the raw word through CLIP gives the same region as the mapped action. With the free prompt the LLMs use "
        f"their own words, and {S['gf']['unmapped']} of {S['gf']['words']} (Gemma) and {S['qf']['unmapped']} of "
        f"{S['qf']['words']} (Qwen) fall outside the trained actions; on complete objects "
        f"{(S['gf']['unmapped_supported'] + S['qf']['unmapped_supported']) or 'none'} of these produced a supported region: "
        "with only 18 training actions the text space does not yet reach beyond them, so listing the vocabulary in the "
        "prompt is the better choice.",

        f"**Choice of model.** Qwen2.5-VL 7B identifies more objects ({idn(qv):.0f}% against {idn(gv):.0f}%) and proposes "
        f"more of the true actions; Gemma 3 4B answers faster (median {statistics.median(gv['_seconds']):.0f} s per object "
        f"against {statistics.median(qv['_seconds']):.0f} s); both run locally at no cost. Gemma is used for the "
        "demonstration, Qwen when accuracy matters. The trust configuration hash is "
        f"{gv['report']['trust_layer']['config_hash']} in every run, so the trust scores are retained as is.",
    ]


# ---------------------------------------------------------------------------------------------- chapter 6
def chapter6(R: Report):
    R.chapter_heading("Conclusion and Future Scope of the Work")
    R.para("This project asked whether a robot can trust a vision-language model that tells it where to grasp, cut "
           "and pour. Three models were trained on all 18 actions of 3D AffordanceNet. All are over-confident by an "
           "amount the rare-label weighting predicts; temperature scaling makes this worse, and a zero-data offset "
           "correction removes 91–94% of the calibration error. Trust breaks on single views and unseen types because "
           "the ranking itself is wrong; training on simulated single views repairs much of it (promise gap 0.32 → "
           "0.14). The language-grounded model learns a new type from five examples. An explainable decision layer with "
           "mandatory safety rules refuses impossible requests 98–99.9% of the time and defers rather than guesses. "
           "Following the review, a free, local vision LLM now names unknown objects and proposes actions, the "
           "language-grounded model locates them in 3D, and the unchanged trust layer decides. The final-review "
           "tests — the agreement threshold, six asymmetric held-out types and 72 harder meshes — confirmed the "
           "threshold, located the main failures (small parts, misleading silhouettes, box-like shapes) and showed that "
           "no region on an unseen object is ever rated Trusted.")
    R.para("**Future scope.**", indent=False, after=2)
    R.bullets([
        "**Part-aware evidence for small parts:** sample more points on thin parts (handles, blades, knobs) or use "
        "part segmentation, since small parts are the main cause of missed actions.",
        "**Better LLM grounding:** give the LLM coloured part segments or the candidate regions themselves, and let it "
        "choose among them, so that its knowledge is used for *where* as well as *what*.",
        "**Learning unseen actions:** collect a few labelled examples for actions such as \"strum\" or \"switch on\" and "
        "use the open-vocabulary head with few-shot updates, measuring trust as in Chapter 5.",
        "**Trust on unseen objects:** reduce forgetting (15–25%) with parameter-efficient adapters, and calibrate new "
        "types with a few labelled examples.",
        "**Stronger backbones and more points:** 2,048 points and point-transformer backbones to close the accuracy gap "
        "to the benchmark, with the same trust suite.",
        "**Real robot and real sensors:** run on a depth camera and a robot arm, where an action's outcome provides the "
        "label that refines the trust score online.",
    ])


# ---------------------------------------------------------------------------------------------- appendix
def appendix(R: Report):
    R.unnumbered_heading("Appendix A", size=20)
    R.para("This appendix shows outputs of the running system and how to reproduce every result. The code is in "
           "*second-opinion/* (data, models, trust, decision and LLM packages, numbered scripts and job files).", indent=False)
    h = R.doc.add_paragraph(style="Heading 2"); set_font(h.add_run("A.1 Screen Shots"), 15); spacing(h, 12, 6, 1.15, keep=True)
    R.toc.append((1, "A.1 Screen Shots", "A.1 Screen Shots"))
    for img, cap in APPENDIX_SHOTS:
        if img.exists():
            p = R.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str(img), width=Inches(5.8)); spacing(p, 6, 2, 1.0, keep=True)
            q = R.doc.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_font(q.add_run(cap), 10.5, italic=True); spacing(q, 0, 10, 1.15)
    h = R.doc.add_paragraph(style="Heading 2"); set_font(h.add_run("A.2 Reproducing the Results"), 15); spacing(h, 12, 6, 1.15, keep=True)
    R.toc.append((1, "A.2 Reproducing the Results", "A.2 Reproducing the Results"))
    for cmd, what in APPENDIX_CMDS:
        p = R.doc.add_paragraph(); p.paragraph_format.left_indent = Inches(0.2)
        set_font(p.add_run(cmd), 9.5, font="Courier New"); spacing(p, 2, 0, 1.0, keep=True)
        q = R.doc.add_paragraph(); q.paragraph_format.left_indent = Inches(0.4)
        set_font(q.add_run(what), 11, italic=True); spacing(q, 0, 4, 1.0)


APPENDIX_CMDS = [
    ("python scripts/00_preprocess.py", "convert the dataset to arrays"),
    ("python scripts/03_train.py --model language --tag language_fix", "train a model (25 epochs)"),
    ("python scripts/14_trust_report.py", "calibration and trust tables, promise curves"),
    ("python scripts/13_few_shot.py --model language", "few-shot study (k = 0–50, 3 seeds)"),
    ("python scripts/16_fit_trust_score.py", "fit trust-score weights and thresholds"),
    ("python scripts/17_explain_action.py --demo", "worked decision with explanation"),
    ("python scripts/18_unknown_affordance.py cup.off --up z --llm ollama:gemma3:4b", "unknown object → affordance map"),
    ("bash demo/run_demo.sh cup_0091", "live end-to-end demo (OFFLINE=1 reuses the saved LLM answer)"),
    ("python scripts/19_unknown_eval.py --llm ollama:gemma3:4b --prompt vocab --view full_3d", "held-out evaluation"),
    ("python scripts/21_agreement_threshold.py --known", "agreement-threshold sweep, failure reasons, symmetry"),
    ("bash scripts/jobs/18_asymmetric_holdout.sh", "asymmetric hold-out: train *_asym models, evaluate both LLMs"),
    ("python scripts/21_agreement_threshold.py --set asym", "failure analysis on the asymmetric set"),
    ("python scripts/22_modelnet_hard.py --per-class 4", "72 harder ModelNet40 meshes, end to end"),
    ("python scripts/23_llm_repeatability.py --llm ollama:gemma3:4b --n 30", "LLM repeatability: re-ask with the same seed"),
    ("python -m pytest tests/ -v", "32 automated tests: 30 unit and 2 integration tests"),
]

APPENDIX_SHOTS = [
    (FIG / "shot_unknown_run.png", "Figure A.1: Terminal output of the unknown-object module on an unseen cup"),
    (FIG / "shot_llm_answer.png", "Figure A.2: Cached answer of Gemma 3 4B (JSON) for the unseen cup"),
    (FIG / "shot_explanation.png", "Figure A.3: Written explanation produced by the decision layer"),
    (FIG / "shot_tests.png", "Figure A.4: Automated unit and integration tests (32 passed)"),
]


# ============================================================== render + page numbers
def to_pdf(docx: Path) -> Path:
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(docx.parent), str(docx)],
                   check=True, capture_output=True)
    return docx.with_suffix(".pdf")


def roman(n):
    vals = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s; n -= v
    return out


def read_pages(pdf: Path, keys: list[str]) -> dict:
    import pymupdf
    doc = pymupdf.open(pdf)
    texts = [re.sub(r"\s+", " ", p.get_text()) for p in doc]
    # front matter starts at the ABSTRACT page; body at "Chapter 1"
    fm = next(i for i, t in enumerate(texts) if "ABSTRACT" in t.replace(" ", "") or "A B S T R A C T" in t)
    body = next(i for i, t in enumerate(texts) if re.search(r"Chapter\s*1\b", t) and i > fm + 2)
    out = {}
    for k in keys:
        norm = re.sub(r"\s+", " ", k)
        front = k in ("ABSTRACT", "ACKNOWLEDGEMENT", "CONTENTS", "LIST OF TABLES", "LIST OF FIGURES")
        start = fm if front else body
        for i in range(start, len(texts)):
            t = texts[i]
            if front and k in ("LIST OF TABLES", "LIST OF FIGURES") and "CONTENTS" in t:
                continue
            hit = norm in t or norm.replace(" ", "") in t.replace(" ", "")
            if hit:
                out[k] = roman(i - fm + 1) if i < body else str(i - body + 1)
                break
    return out


if __name__ == "__main__":
    # pass 1: layout, so that the TOC/lists have the right number of lines
    R = build({})
    R.doc.save(OUTPUT)
    R = build({})                       # rebuild with TOC_BODY/LOT/LOF known (same length as final)
    R.doc.save(OUTPUT)
    pdf = to_pdf(OUTPUT)
    keys = ["ABSTRACT", "ACKNOWLEDGEMENT", "CONTENTS", "LIST OF TABLES", "LIST OF FIGURES"] + \
           [k for _, _, k in TOC_BODY] + [k for _, _, k in LOT_PREV] + [k for _, _, k in LOF_PREV]
    pm = read_pages(pdf, keys)
    missing = [k for k in keys if k not in pm]
    R = build(pm)
    R.doc.save(OUTPUT)
    pdf = to_pdf(OUTPUT)
    print(f"saved {OUTPUT.name} and {pdf.name}; page refs missing: {missing}")
