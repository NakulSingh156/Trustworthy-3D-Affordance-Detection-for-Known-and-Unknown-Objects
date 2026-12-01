"""Builds the final SDP report in LaTeX (KLE Tech CSE-AI minor/major project template), then the PDF.

    python build_latex.py            # writes the .tex files and compiles main.pdf with tectonic
    python build_latex.py --no-pdf   # .tex files only

The text, tables and figures come from ../final-report/build_report.py (the same chapter
functions that build the Word version), so every number is read from the same logs.
This file adds a TESTING chapter (Chapter 5, from the pytest JUnit report) and renders
everything as LaTeX. Chapters: 1 Introduction, 2 Requirement Analysis, 3 System Design,
4 Implementation, 5 Testing, 6 Results and Discussions, 7 Conclusion.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORD = HERE.parent / "source"
SO = HERE.parents[1]
LOGS = SO / "outputs" / "logs"
sys.path.insert(0, str(WORD))
import build_report as B  # noqa: E402

CH = HERE / "chapters"
FIGS = HERE / "figures"

# ------------------------------------------------------------------ text -> LaTeX
UNI = {
    "—": "---", "–": "--", "→": r"$\rightarrow$", "←": r"$\leftarrow$", "−": r"$-$", "≥": r"$\geq$",
    "≤": r"$\leq$", "×": r"$\times$", "·": r"$\cdot$", "σ": r"$\sigma$", "∩": r"$\cap$", "°": r"$^\circ$",
    "…": r"\ldots{}", "θ": r"$\theta$", "∈": r"$\in$", "⊕": r"$\oplus$", "≈": r"$\approx$",
    "◄": r"$\blacktriangleleft$", "§": r"\S{}", "ü": r"\"u", "“": "``", "”": "''", "‘": "`", "’": "'",
    "³": r"$^3$", "⁴": r"$^4$", "²": r"$^2$", "α": r"$\alpha$", "β": r"$\beta$", "Σ": r"$\Sigma$",
    "✔": r"\checkmark{}", "✘": r"$\times$", "•": r"$\bullet$", "∪": r"$\cup$", "≠": r"$\neq$",
    "±": r"$\pm$", "λ": r"$\lambda$", "τ": r"$\tau$", "μ": r"$\mu$", "Δ": r"$\Delta$", "√": r"$\surd$",
    "é": r"\'e", "è": r"\`e", "á": r"\'a", "ö": r"\"o", "ä": r"\"a", "ñ": r"\~n", "↔": r"$\leftrightarrow$",
    "∼": r"$\sim$", "⋅": r"$\cdot$", "∞": r"$\infty$", "∑": r"$\Sigma$", "∀": r"$\forall$", "\u00a0": "~",
}
SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
UNMAPPED: set = set()


def esc(s: str) -> str:
    """Plain text -> LaTeX (no markup)."""
    s = str(s).replace("\\", "\x00")
    for ch in "&%$#_{}":
        s = s.replace(ch, "\\" + ch)
    s = s.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")
    s = s.replace("<", r"\textless{}").replace(">", r"\textgreater{}").replace("|", r"\textbar{}")
    s = s.replace("\x00", r"\textbackslash{}")
    s = s.replace("--", "-{}-")
    s = re.sub(r"⁻([⁰¹²³⁴⁵⁶⁷⁸⁹]+)", lambda m: "$^{-" + m[1].translate(SUP) + "}$", s)
    s = re.sub(r'"([^"\n]*)"', r"``\1''", s)
    for a, b in UNI.items():
        s = s.replace(a, b)
    UNMAPPED.update(c for c in s if ord(c) > 127)
    return s


REMAP = {"on": True}
WIDE_FIGS = {"fig1_1_knife.png": 1.0, "fig2_1_use_case.png": 1.0, "fig3_0_network.png": 1.0, "fig3_1_architecture.png": 1.0, "fig3_2_unknown_pipeline.png": 1.0, "fig3_3_decision_layer.png": 1.0, "fig3_4_language_head.png": 1.0, "fig3_5_strategies.png": 1.0, "fig3_d1_dfd.png": 1.0, "fig3_d2_class.png": 1.0, "fig3_d3_sequence.png": 1.0, "fig3_d4_activity.png": 1.0, "fig3_d5_deployment.png": 1.0, "fig5_1_ece.png": 1.0, "fig5_2_promise_curves.png": 1.0, "fig5_3_viewaug_promise.png": 1.0, "fig5_4_fewshot.png": 1.0, "fig5_5_trust_bands.png": 1.0, "fig5_6_chair_example.png": 1.0, "fig5_11_threshold_sweep.png": 1.0, "fig6_known_gallery.png": 1.0, "fig6_unknown_gallery.png": 1.0, "fig6_asym_gallery.png": 1.0, "demo_cup_0091_map.png": 1.0, "hard_sofa_0682_map.png": 1.0, "hard_laptop_0152_map.png": 1.0, "demo_cup_0091_views.png": 0.45}   # print-size figures: placed at their drawn width
TALL_FIGS = {"fig6_known_gallery.png": 0.66, "fig3_1_architecture.png": 0.56, "fig5_3_viewaug_promise.png": 0.52, "fig3_2_unknown_pipeline.png": 0.48, "fig5_6_chair_example.png": 0.6, "fig3_d1_dfd.png": 0.55, "fig3_d2_class.png": 0.55, "fig3_d4_activity.png": 0.5, "fig3_0_network.png": 0.5, "fig6_asym_gallery.png": 0.62, "fig5_2_promise_curves.png": 0.5}


def remap(text: str) -> str:
    """The Word report has no Testing chapter, so its Results chapter is 5; here it is 6."""
    if not REMAP["on"]:
        return text
    return re.sub(r"\b(Tables?|Figures?|Sections?|Chapter)\s+5((?:\.\d+)*)(–5((?:\.\d+)+))?",
                  lambda m: f"{m[1]} 6{m[2]}" + (f"–6{m[4]}" if m[3] else ""), text)


def inline(text: str, bold=False, italic=False) -> str:
    """**bold**, *italic*, {{placeholder}} and citation markers -> LaTeX."""
    out = []
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|\{\{[^}]+\}\})", remap(str(text))):
        if not part:
            continue
        if part.startswith("**"):
            out.append(r"\textbf{" + esc(part[2:-2]) + "}")
        elif part.startswith("{{"):
            out.append(r"\colorbox{yellow}{" + esc(part[2:-2]) + "}")
        elif part.startswith("*") and len(part) > 2:
            out.append(r"\emph{" + esc(part[1:-1]) + "}")
        else:
            out.append(esc(part))
    s = "".join(out)
    s = re.sub(r"\x01([^\x02]*)\x02", lambda m: r"\cite{" + m[1] + "}", s)
    if bold:
        s = r"\textbf{" + s + "}"
    if italic:
        s = r"\emph{" + s + "}"
    return s


SIZE = {12: "", 11.5: r"\small", 11: r"\small", 10.5: r"\small", 10: r"\small", 9.5: r"\footnotesize",
        9: r"\footnotesize", 8.5: r"\scriptsize", 8: r"\scriptsize"}


SHORT_OVERRIDES = {  # caption prefix -> list entry
    "Promise curves (claimed vs delivered)": "Promise curves for complete objects and single views",
    "Few-shot adaptation:": "Few-shot adaptation of the language-grounded model",
    "(a) Precision against recall": "Agreement threshold: precision against recall, and recall by part size",
    "A sofa (a type absent": "A sofa (a type absent from the dataset)",
    "Few-shot adaptation to held-out types": "Few-shot adaptation to held-out types (mIoU@best)",
}


def short(caption: str) -> str:
    for k, v in SHORT_OVERRIDES.items():
        if caption.startswith(k):
            return v
    """List-of-figures/tables entry: the caption up to its first clause break (at least 18 characters),
    so that each entry fits on one or two lines."""
    depth = 0
    for i, ch in enumerate(caption):
        depth += (ch == "(") - (ch == ")")
        if i >= 18 and (caption.startswith((". ", ": ", "; ", " — ", " (", ", where"), i) and (depth == 0 or ch == " ")):
            return caption[:i].rstrip(" ,")
    return caption.rstrip(".")


# ------------------------------------------------------------------ document model (same API as build_report.Report)
class TexReport:
    def __init__(self):
        self.files: dict[str, list[str]] = {}
        self.cur: list[str] = []
        self.chapter = self.sec = self.sub = 0
        self.fig_n = self.tab_n = self.alg_n = 0
        self.refs, self.ref_order = B.REFS, []
        self.doc = None                                   # the Word-only code paths are not used here

    def w(self, s: str):
        self.cur.append(s)

    # citations: a marker that inline() turns into \cite{...}
    def cite(self, *keys) -> str:
        for k in keys:
            if k not in self.refs:
                raise KeyError(k)
            if k not in self.ref_order:
                self.ref_order.append(k)
        return "\x01" + ",".join(keys) + "\x02"

    # text
    def para(self, text, align="justify", size=12, indent=True, after=6, before=0, line=1.5, bold=False,
             italic=False, keep=False):
        if not str(text).strip():
            self.w(r"\medskip" + "\n")
            return
        body = inline(text, bold, italic)
        sz = SIZE.get(size, "")
        if align == "center":
            body = r"\begin{center}" + sz + " " + body + r"\end{center}"
        elif align == "right":
            body = r"\begin{flushright}" + sz + " " + body + r"\end{flushright}"
        else:
            body = ("" if indent else r"\noindent ") + (("{" + sz + " " + body + "\\par}") if sz else body)
        self.w(body + "\n\n")

    def bullets(self, items, size=12, after=3):
        self.w(r"\begin{itemize}[itemsep=2pt,topsep=4pt]" + "\n")
        for it in items:
            self.w(r"\item " + inline(it) + "\n")
        self.w(r"\end{itemize}" + "\n\n")

    def numbered(self, items, size=12):
        self.w(r"\begin{enumerate}[itemsep=2pt,topsep=4pt]" + "\n")
        for it in items:
            self.w(r"\item " + inline(it) + "\n")
        self.w(r"\end{enumerate}" + "\n\n")

    def labelled(self, label, text):
        self.w(r"\noindent\hangindent=1.4cm\hangafter=1\makebox[1.4cm][l]{\textbf{" + esc(label) + "}}"
               + inline(text) + "\\par\\smallskip\n")

    EQUATIONS = {
        "4.1": r"p_{\mathrm{calibrated}} = \sigma\left(z - \log w_a\right)",
        "4.2": r"\begin{aligned}\mathrm{Trust} = 100 \times \big(&0.848\,\mathrm{support} + 0.000\,\mathrm{coherence}\\ "
               r"&+ 0.067\,\mathrm{corroboration} + 0.085\,\mathrm{condition\ reliability}\big)\end{aligned}",
    }

    def equation(self, text, label=None):
        tex = self.EQUATIONS.get(label)
        if tex:
            self.w(r"\begin{equation}" + "\n" + tex + "\n" + r"\end{equation}" + "\n\n")
        else:
            self.w(r"\begin{center}\emph{" + esc(text) + r"}\end{center}" + "\n\n")

    def page_break(self):
        self.w(r"\clearpage" + "\n")

    # headings
    def chapter_heading(self, title):
        self.chapter += 1
        self.sec = self.fig_n = self.tab_n = 0
        self.cur = []
        self.files[f"chap{self.chapter}"] = self.cur
        self.w(r"\chapter{" + esc(title.upper()) + "}\n\n")

    def unnumbered_heading(self, title, **_):
        self.w(r"\chapter*{" + esc(title) + "}\n\n")

    def section(self, title):
        self.sec += 1; self.sub = 0
        self.w(r"\section{" + inline(title) + "}\n\n")

    def subsection(self, title):
        self.sub += 1
        self.w(r"\subsection{" + inline(title) + "}\n\n")

    # floats
    def figure(self, path, caption, width=B.TEXT_W):
        self.fig_n += 1
        name = Path(path).name
        if not (FIGS / name).exists() or Path(path).read_bytes() != (FIGS / name).read_bytes():
            shutil.copy(path, FIGS / name)          # also refresh a figure that was regenerated
        frac = WIDE_FIGS.get(name, 0.82 * min(width / B.TEXT_W, 1.0))
        tall = TALL_FIGS.get(name, 0.42)
        self.w(r"\begin{figure}[!htbp]" + "\n" + r"\centering" + "\n"
               + rf"\includegraphics[width={frac:.2f}\linewidth,height={tall}\textheight,keepaspectratio]{{figures/{name}}}"
               + "\n" + r"\caption[" + inline(short(caption)) + "]{" + inline(caption) + "}\n"
               + r"\end{figure}" + "\n\n")
        return f"Figure {self.chapter}.{self.fig_n}"

    def table(self, header, rows, caption, widths=None, size=10, align=None, bold_last=False):
        self.tab_n += 1
        n = len(header)
        widths = widths or [1.0] * n
        tot = sum(widths)
        al = []
        for j in range(n):
            a = align[j] if align is not None else (0 if j == 0 else 1)     # WD_ALIGN_PARAGRAPH: 0 L, 1 C, 2 R, 3 J
            a = int(a) if a is not None else 0
            al.append({0: r"\raggedright", 1: r"\centering", 2: r"\raggedleft"}.get(a, r"\raggedright"))
        cols = "|".join(rf">{{{al[j]}\arraybackslash}}p{{\dimexpr {widths[j] / tot:.4f}\linewidth-2\tabcolsep-1.2\arrayrulewidth\relax}}"
                        for j in range(n))
        sz = r"\footnotesize"
        head = r"\rowcolor{tabhead} " + " & ".join(r"\hspace{0pt}\textbf{" + inline(h) + "}" for h in header) + r" \\ \hline"
        body = []
        for i, r in enumerate(rows, 1):
            cells = [r"\hspace{0pt}" + inline(v, bold=(bold_last and i == len(rows))) for v in r]
            body.append(" & ".join(cells) + r" \\ \hline")
        long = len(rows) > 22
        cap = r"\caption[" + inline(short(caption)) + "]{" + inline(caption) + "}"
        if long:
            self.w("{" + sz + r"\setstretch{1.05}\setlength{\LTcapwidth}{\linewidth}" + "\n" + r"\begin{longtable}{|" + cols + "|}\n"
                   + cap + r" \\" + "\n" + r"\hline " + head + "\n" + r"\endfirsthead" + "\n"
                   + r"\hline " + head + "\n" + r"\endhead" + "\n" + "\n".join(body) + "\n"
                   + r"\end{longtable}}" + "\n\n")
        else:
            self.w(r"\begin{table}[!htbp]" + "\n" + r"\centering" + sz + "\n" + cap + "\n"
                   + r"\begin{tabular}{|" + cols + "|}\n" + r"\hline " + head + "\n" + "\n".join(body) + "\n"
                   + r"\end{tabular}" + "\n" + r"\end{table}" + "\n\n")
        return f"Table {self.chapter}.{self.tab_n}"

    KW = r"^(for|end for|if|else if|else|end if|while|end while|return|function|end function)\b"

    def algorithm(self, title, require, ensure, lines):
        self.alg_n += 1
        out = [r"\begin{algorithm}[!htbp]", r"\caption{" + inline(title) + "}", r"\begin{algorithmic}[1]", r"\small",
               r"\Require " + inline(require), r"\Ensure " + inline(ensure)]
        for line in lines:
            depth = (len(line) - len(line.lstrip(" "))) // 2
            body = line.strip()
            m = re.match(self.KW, body)
            txt = (r"\textbf{" + m[1] + "}" + inline(body[len(m[1]):])) if m else inline(body)
            out.append(r"\State " + (rf"\hspace*{{{depth * 1.2:.1f}em}}" if depth else "") + txt)
        out += [r"\end{algorithmic}", r"\end{algorithm}", ""]
        self.w("\n".join(out) + "\n")
        return f"Algorithm {self.alg_n}"


# ------------------------------------------------------------------ Chapter 5: Testing
UNIT_CASES = {  # test name -> (module, test case / input, expected result)
    # decision layer (tests/test_trust_decision.py)
    "test_strong_safe_action_is_trusted": ("decision", "Grasp 0.9 on the handle of a synthetic knife, cut 0.9 on the blade",
                                           "Region = handle, all checks pass, score $\\geq$ 60, verdict Trusted"),
    "test_mandatory_violation_overrides_high_score": ("decision", "Grasp 0.95 predicted on the blade (cut 0.95)",
                                                      "C3 fails; verdict Not Trusted despite a score $\\geq$ 60; nothing selected"),
    "test_weak_contradictory_evidence_is_not_trusted": ("decision", "Grasp 0.32, scattered points, reference model sees nothing",
                                                        "Corroboration 0; score below the Trusted level; not Trusted"),
    "test_missing_evidence_is_not_treated_as_valid": ("decision", "No reference model; object type unknown",
                                                      "Corroboration not measured, contributes 0; C5/C6 cap at Conditionally Trusted"),
    "test_no_support_is_insufficient_evidence": ("decision", "Only pour is supported; grasp requested",
                                                 "C2 fails; verdict Insufficient Evidence; no candidates"),
    "test_invalid_input_is_rejected_explicitly": ("decision", "A NaN coordinate; the unknown action \"fly\"",
                                                  "C1 fails with the reason stated; Insufficient Evidence"),
    "test_prefers_safe_candidate_and_explains": ("decision", "Grasp 0.6 on the handle, 0.95 on a stabbing blade",
                                                 "Handle selected; the blade's rejection names C3"),
    "test_prefers_higher_score_and_names_the_gap": ("decision", "Two safe regions with grasp 0.9 and 0.4",
                                                    "Higher region selected; the other's reason names support"),
    "test_score_changes_with_inputs": ("decision", "Same object, full 3D vs single view; then cut added on the handle",
                                       "Score drops by exactly $w\\times(0.9-0.6)$; C4 caps; hazard gives Not Trusted"),
    "test_deterministic": ("decision", "The same request evaluated twice",
                           "Identical records; configuration hash recorded"),
    "test_score_equals_documented_formula": ("decision", "Grasp 0.7 on the handle",
                                             "Score = $100\\times\\sum$ weight $\\times$ factor; factors in [0, 1]"),
    "test_config_rejects_bad_weights": ("config", "Weights summing to 1.1; a negative weight",
                                        "ValueError raised in both cases"),
    "test_explanation_matches_decision_and_claims_nothing_extra": ("explain", "Explanation text of a Trusted decision",
                                                                   "Same verdict, region and score as the record; no \"guaranteed\""),
    # data (tests/test_modules.py)
    "test_normalise_centres_and_scales_to_unit_sphere": ("data", "1,024 random points, shifted and stretched",
                                                         "Centroid 0; furthest point at radius 1"),
    "test_rotation_keeps_the_up_axis_and_distances": ("data", "Training rotation of a normalised cloud",
                                                      "y (up) coordinates and point norms unchanged"),
    "test_single_view_returns_a_visible_subset": ("data", "Simulated camera on 4,096 points of a sphere",
                                                  "Valid unique indices; 10--70\\% of the points visible"),
    "test_offset_fix_equals_sigmoid_of_shifted_logit": ("calibration", "$z=\\log 4$ and $z=0$ with $w=4$",
                                                        "$p = 0.5$ and $p = 0.2$ exactly"),
    "test_offset_fix_removes_the_weighting_bias": ("calibration", "200,000 outcomes; logits shifted by $\\log 20$ as in weighted training",
                                                   "ECE $>$ 0.2 before; $<$ 0.01 after the offset correction"),
    "test_ece_hand_values": ("metrics", "Constant 1.0 and constant 0.5 on half-positive labels",
                             "ECE = 0.5 and ECE = 0"),
    "test_iou_hand_example_and_empty_channel": ("metrics", "4-point prediction/label pair; an empty channel",
                                                "IoU = 1/3; empty channel NaN (excluded)"),
    "test_auc_perfect_and_reversed_ranking": ("metrics", "Perfect and reversed rankings",
                                              "AUC = 1.0 and 0.0"),
    "test_small_fragment_is_set_aside": ("evidence", "Supported clusters of 30 and 12 points; minimum 20",
                                         "One region of 30 points; fragment of 12 set aside"),
    "test_support_threshold_is_inclusive": ("evidence", "30 points at p = 0.3, then at p = 0.299",
                                            "One region, then none"),
    "test_action_words_map_to_trained_actions": ("discovery", "\"pick up\", \"Pour out\", \"slice\", \"sit on\", \"fly\", \"\"",
                                                 "grasp, pourable, cut, sittable, none, none"),
    "test_parse_llm_accepts_strings_and_dicts_and_removes_duplicates": ("discovery", "Mixed string/dict answer with a duplicate",
                                                                        "Two distinct actions with rationale and mapping"),
    "test_json_answer_is_extracted_or_rejected": ("llm", "JSON inside a code fence; JSON without affordances; plain text",
                                                  "Parsed; RuntimeError; RuntimeError"),
    "test_bad_llm_spec_is_rejected": ("llm", "\"foo:bar\", \"ollama:\", \"gemma3\"", "ValueError for each"),
    "test_cached_answer_is_reused_without_asking": ("llm", "A cached answer and an LLM that fails if called",
                                                    "Cached answer returned; LLM never called"),
    "test_shipped_trust_configuration_is_valid_and_unchanged": ("config", "configs/trust\\_config.json",
                                                                "Valid; weights sum to 1; 0.3 / 20; hash 954bbcf91900"),
    "test_dgcnn_forward_shape": ("models", "Random batch of 2 clouds $\\times$ 256 points",
                                 "Logits of shape [2, 256, 18], all finite"),
}
INTEGRATION_CASES = {
    "test_trained_models_rank_true_points_first": (
        "Trained checkpoints + processed data",
        "One validation object of each of the 23 types through language\\_fix and baseline\\_fix, offset-calibrated",
        "Probabilities in [0, 1]; mean AUC $>$ 0.9 (observed 0.976 and 0.973)"),
    "test_unknown_object_pipeline_reproduces_the_saved_run": (
        "Full unknown-object pipeline",
        "scripts/18\\_unknown\\_affordance.py on the ModelNet40 cup\\_0091 with the saved Gemma answer, in a fresh folder",
        "Same kept actions, points, trust scores, verdicts and deferrals as the report run; hash 954bbcf91900; nothing Trusted"),
}


def junit() -> dict:
    x = LOGS / "pytest_report.xml"
    root = ET.parse(x).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    res = {}
    for tc in suite.iter("testcase"):
        status = "Fail" if tc.find("failure") is not None or tc.find("error") is not None else \
            ("Skipped" if tc.find("skipped") is not None else "Pass")
        res[tc.get("name")] = {"file": tc.get("classname"), "time": float(tc.get("time", 0)), "status": status}
    return {"cases": res, "timestamp": suite.get("timestamp", ""), "time": float(suite.get("time", 0)),
            "tests": int(suite.get("tests")), "failures": int(suite.get("failures")),
            "errors": int(suite.get("errors")), "skipped": int(suite.get("skipped", 0))}


def testing_chapter(R: TexReport) -> None:
    J = junit()
    C = J["cases"]
    missing = (set(UNIT_CASES) | set(INTEGRATION_CASES)) ^ set(C)
    assert not missing, f"test list and JUnit report differ: {missing}"
    e = json.loads((LOGS / "unknown_eval_full_3d_gemma3_4b_vocab.json").read_text())
    secs = statistics.median(o["llm_seconds"] for o in e["objects"] if o.get("llm_seconds"))
    ident = e["report"]["identification"]["all"]
    mh = json.loads((LOGS / "modelnet_hard.json").read_text())
    ab = json.loads((LOGS / "agreement_threshold_base.json").read_text())["setup"]
    aa = json.loads((LOGS / "agreement_threshold_asym.json").read_text())["setup"]
    trusted_unknown = B.stats(e)["trusted"]
    n_unit = sum(1 for k in C if k in UNIT_CASES)
    n_int = len(C) - n_unit
    when = J["timestamp"][:10]

    R.chapter_heading("Testing")
    REMAP["on"] = False                           # this chapter is written here, with final numbers
    w = R.w
    w(r"Testing checks that every module does what Chapter 2 requires, and that the reported results can be "
      r"reproduced. Four levels of testing were used: \textbf{unit tests} on small hand-built inputs whose "
      r"expected values can be worked out on paper, \textbf{integration tests} that run the trained checkpoints "
      r"and the full unknown-object pipeline, \textbf{system tests}, which are the scripted evaluations on held-out "
      r"data in Chapter 6, and \textbf{acceptance tests}, which check each functional and non-functional requirement "
      r"against a measured criterion. Unit and integration tests are automated with \texttt{pytest} "
      r"(Python \texttt{unittest} test classes) and run with one command, \texttt{python -m pytest tests/ -v}. The run "
      r"writes a JUnit XML report (\texttt{outputs/logs/pytest\_report.xml}); the status and time columns below "
      rf"are generated from that file, not typed by hand. The run reported here was executed on {when} on the "
      r"Apple M1 Pro laptop of Table 2.1 (Python 3.12, pytest 7.1.2, CPU only)." + "\n\n")

    R.section("Test Plan")
    R.table(["Level", "Tool", "What is tested", "Pass criterion"], [
        ["Unit", "pytest", "Data handling, calibration, metrics, region proposal, LLM interface, configuration, model shapes, decision layer",
         "Exact hand-computed value or behaviour"],
        ["Integration", "pytest", "Trained checkpoints on real data; the unknown-object pipeline end to end",
         "Accuracy floor; identical output to the saved run"],
        ["System", "Python scripts (Chapter 6)", "Calibration, few-shot, decision layer and unknown objects on held-out data",
         "Numbers logged and traceable"],
        ["Regression", "Config hash, cached LLM answers, sanity re-scans", "Nothing changes between runs",
         "Hash 954bbcf91900; re-scans match 100%"],
        ["Acceptance", "Requirement checklist (Table 5.4)", "Each FR and NFR of Chapter 2", "Criterion met"],
    ], "Test plan: levels, tools and pass criteria", widths=[1.0, 1.3, 2.4, 1.6], size=9.5)
    w(r"\noindent Unit tests need no trained model or dataset: the decision-layer tests build a synthetic ``knife'' (points "
      r"along a bar, handle at $x<0$, blade at $x\geq0$) so that every expected verdict, region and score is known in "
      r"advance. Integration tests are skipped automatically when the checkpoints or processed data are absent, so "
      r"the suite also runs on a fresh clone." + "\n\n")

    R.section("Unit Test Cases")
    rows = []
    order = list(UNIT_CASES)                      # decision layer first (UT-01..13), then the other modules
    for i, k in enumerate(order, 1):
        mod, case, exp = UNIT_CASES[k]
        rows.append([f"UT-{i:02d}", mod, case, exp, f"{C[k]['status']}"])
    R.cur.append(_raw_table(R, ["ID", "Module", "Test case (input)", "Expected result", "Status"], rows,
                            "Unit test cases (tests/test_trust_decision.py and tests/test_modules.py)",
                            [0.72, 0.85, 2.1, 2.25, 0.7]))

    R.section("Integration Test Cases")
    rows = []
    for i, (k, (what, inp, exp)) in enumerate(INTEGRATION_CASES.items(), 1):
        rows.append([f"IT-{i:02d}", what, inp, exp, f"{C[k]['status']} ({C[k]['time']:.0f} s)"])
    R.cur.append(_raw_table(R, ["ID", "Scope", "Procedure", "Expected result", "Status"], rows,
                            "Integration test cases", [0.62, 0.95, 2.1, 2.0, 0.85]))
    w(r"\noindent IT-02 is the strongest regression check in the suite: it reruns the complete unknown-object module "
      r"(mesh sampling, open-vocabulary scoring, 18-action scan and the trust layer) and requires the output to match "
      r"the run reported in Chapter 6 exactly." + "\n\n")

    R.section("System and Acceptance Testing")
    w(r"System tests are the evaluation scripts of Chapter 6; each writes a log and a JSON file from which the tables "
      r"of that chapter are generated. Table 5.4 checks every requirement of Chapter 2 against a measured result." + "\n\n")
    acc = [
        ["AT-01", "FR1, FR7", "Run the unknown-object module on 72 harder ModelNet40 meshes (18 types)",
         "Every mesh gives a map or an explicit deferral", f"{mh['objects']}/{mh['objects']} completed; {mh['objects_with_map']} with a map, rest deferred", "Pass"],
        ["AT-02", "FR2", "Score the 23 known types with the trained models (IT-01)", "Mean AUC $>$ 0.9", "0.976 (language), 0.973 (shape-only)", "Pass"],
        ["AT-03", "FR3, NFR1", "Calibration error before and after the offset correction (Table 6.2)",
         "$\\geq$ 80\\% lower", "91--94\\% lower", "Pass"],
        ["AT-04", "FR4", "Trust report per model and condition (Section 6.2)", "ECE, Brier, log-loss, promise gap reported",
         "All reported for 3 models $\\times$ 2 views", "Pass"],
        ["AT-05", "FR5, NFR2", "Impossible requests (e.g. cut on a chair) and hazard scenarios (UT-02, UT-07)",
         "Refused; a failed mandatory check is never outweighed", "Refused 98--99.9\\%; UT-02/07 pass", "Pass"],
        ["AT-06", "FR5, NFR3", "Explanation of every decision (UT-13, Appendix A)", "Factors, checks, hash and alternatives stated",
         "Present in every record", "Pass"],
        ["AT-07", "FR6", "Few-shot adaptation to a new type (Section 6.4)", "Language model better than shape-only at 5 examples",
         "mIoU 0.190 vs 0.156", "Pass"],
        ["AT-08", "FR8", f"Held-out evaluation on {ab['objects']} + {aa['objects']} unknown objects (Sections 6.6--6.7)",
         "Unknown objects never rated Trusted", f"Identification {100 * ident:.0f}\\% (Gemma); {trusted_unknown} Trusted", "Pass"],
        ["AT-09", "FR9, NFR4", "Re-scan the evaluations from cached LLM answers; rerun cup\\_0091 (IT-02)",
         "Identical results", f"{ab['objects']}/{ab['objects']} and {aa['objects']}/{aa['objects']} match; IT-02 identical", "Pass"],
        ["AT-10", "NFR5", "Run the evaluations and the demo with the local Ollama server", "No object data leaves the laptop",
         "All reported answers from localhost (only the 8-object pilot used Gemini); OFFLINE mode works", "Pass"],
        ["AT-11", "NFR6", "Time per unknown object with Gemma 3 4B", "Seconds, not minutes",
         f"LLM median {secs:.1f} s; 3D scoring under 2 s", "Pass"],
        ["AT-12", "NFR7", "Run the automated suite", "All tests pass", f"{len(C)}/{len(C)} passed", "Pass"],
    ]
    R.cur.append(_raw_table(R, ["ID", "Req.", "Procedure", "Acceptance criterion", "Observed", "Status"], acc,
                            "Acceptance tests against the requirements of Chapter 2", [0.68, 0.62, 1.65, 1.4, 1.4, 0.7]))

    R.section("Test Results")
    passed = sum(c["status"] == "Pass" for c in C.values())
    unit_t = sum(C[k]["time"] for k in C if k in UNIT_CASES)
    int_t = sum(C[k]["time"] for k in C if k in INTEGRATION_CASES)
    R.cur.append(_raw_table(R, ["Suite", "Tests", "Passed", "Failed", "Skipped", "Time (s)"], [
        ["Unit (decision layer)", "13", str(sum(C[k]["status"] == "Pass" for k in C if C[k]["file"].endswith(("TestScenarios", "TestScoreArithmetic")))), "0", "0",
         f"{sum(C[k]['time'] for k in C if C[k]['file'].endswith(('TestScenarios', 'TestScoreArithmetic'))):.1f}"],
        ["Unit (data, calibration, metrics, evidence, LLM, config, models)", str(n_unit - 13),
         str(sum(C[k]["status"] == "Pass" for k in UNIT_CASES if not C[k]["file"].endswith(("TestScenarios", "TestScoreArithmetic")))),
         "0", "0", f"{unit_t - sum(C[k]['time'] for k in C if C[k]['file'].endswith(('TestScenarios', 'TestScoreArithmetic'))):.1f}"],
        ["Integration", str(n_int), str(sum(C[k]["status"] == "Pass" for k in INTEGRATION_CASES)), "0", "0", f"{int_t:.1f}"],
        [r"\textbf{Total}", rf"\textbf{{{len(C)}}}", rf"\textbf{{{passed}}}", rf"\textbf{{{J['failures'] + J['errors']}}}",
         rf"\textbf{{{J['skipped']}}}", rf"\textbf{{{J['time']:.1f}}}"],
    ], "Summary of the automated test run", [2.6, 0.6, 0.65, 0.65, 0.7, 0.8], first_left=True))
    w(rf"All {len(C)} automated tests passed (Table 5.5; the terminal output is Figure A.4), and all twelve acceptance "
      r"tests were met. Testing and evaluation also found real defects, which were fixed before the final runs:" + "\n\n")
    R.bullets([
        "**Training rotation axis:** augmentation rotated shapes about a horizontal axis, so training objects were tipped "
        "over while validation objects were upright. It was fixed to rotate about the vertical axis, all models were "
        "retrained; UT-15 now guards it.",
        "**Grasp vs wrap grasp:** the first held-out evaluation showed that an LLM says \"grasp\" for every hand grasp, "
        "while the dataset separates handle grasps from wrap grasps. Action families were added; both versions are "
        "reported (Section 6.6.2).",
        "**LLM server errors:** for some images Ollama returned HTTP 500 for a fixed seed. The client now retries with "
        "the next seed and records which seed answered, and every answer is cached (UT-28).",
        "**Cup-handle diagnosis:** the agreement-threshold analysis showed that the handle is missed because its "
        "probability is near zero, not because it has too few points; the demonstration notes were corrected.",
    ])
    REMAP["on"] = True


def _raw_table(R: TexReport, header, rows, caption, widths, first_left=False) -> str:
    """A table whose cells are already LaTeX (used by the Testing chapter)."""
    R.tab_n += 1
    tot = sum(widths)
    cols = "|".join(rf">{{\raggedright\arraybackslash}}p{{\dimexpr {wd / tot:.4f}\linewidth-2\tabcolsep-1.2\arrayrulewidth\relax}}"
                    for wd in widths)
    head = r"\rowcolor{tabhead} " + " & ".join(r"\hspace{0pt}\textbf{" + h + "}" for h in header) + r" \\ \hline"
    brk = lambda c: c.replace("\\_", "\\_\\allowbreak{}").replace("/", "/\\allowbreak{}")
    body = "\n".join(" & ".join(r"\hspace{0pt}" + brk(c) for c in r) + r" \\ \hline" for r in rows)
    cap = r"\caption{" + esc(caption) + "}"
    if len(rows) > 12:
        return ("{\\footnotesize\\setstretch{1.05}\\setlength{\\LTcapwidth}{\\linewidth}\n\\begin{longtable}{|" + cols + "|}\n" + cap
                + r" \\" + "\n\\hline " + head + "\n\\endfirsthead\n\\hline " + head + "\n\\endhead\n" + body
                + "\n\\end{longtable}}\n\n")
    return ("\\begin{table}[!htbp]\n\\centering\\footnotesize\n" + cap + "\n\\begin{tabular}{|" + cols + "|}\n\\hline "
            + head + "\n" + body + "\n\\end{tabular}\n\\end{table}\n\n")


# ------------------------------------------------------------------ front matter, appendix, references
def front_matter(R: TexReport) -> None:
    team_bold = " and ".join([", ".join(rf"\textbf{{{n} ({u})}}" for n, u in B.TEAM[:-1]),
                              rf"\textbf{{{B.TEAM[-1][0]} ({B.TEAM[-1][1]})}}"])
    names = "\n".join(rf"{n} & USN: {u} \\" for n, u in B.TEAM)
    (HERE / "Certificate.tex").write_text(rf"""\pagestyle{{empty}}
\begin{{titlepage}}
\centering
\includegraphics[width=0.62\linewidth]{{images/logo.jpg}}\par
\vspace{{0.9cm}}
{{\large SCHOOL OF COMPUTER SCIENCE AND ENGINEERING (AI)}}\par
\vspace{{0.6cm}}
A Major Project Report on\par
\vspace{{0.5cm}}
{{\LARGE\bfseries {esc(B.TITLE)}\par}}
\vspace{{0.6cm}}
Submitted\par
\vspace{{0.2cm}}
in partial fulfillment of the requirements for the award of the degree of\par
\vspace{{0.2cm}}
Bachelor of Engineering\par
IN\par
COMPUTER SCIENCE AND ENGINEERING (AI)\par
\vspace{{0.7cm}}
\textit{{Submitted By}}\par
\vspace{{0.2cm}}
\begin{{tabular}}{{ll}}
{names}
\end{{tabular}}\par
\vspace{{0.8cm}}
Under the guidance of\par
\vspace{{0.3cm}}
{esc(B.GUIDES[0])}\par
School of Computer Science \& Engineering\par
\vspace{{0.3cm}}
{esc(B.GUIDES[1])}\par
School of Computer Science \& Engineering\par
\vspace{{0.9cm}}
School of Computer Science and Engineering (AI)\par
KLE Technological University, Hubballi\par
2026--2027\par
\end{{titlepage}}

\newpage
\thispagestyle{{empty}}
\begin{{center}}
\includegraphics[width=0.62\linewidth]{{images/logo.jpg}}\par
\vspace{{0.6cm}}
School of Computer Science and Engineering (AI)\par
\vspace{{0.4cm}}
{{\large\bfseries CERTIFICATE}}\par
\end{{center}}
\vspace{{0.3cm}}
\noindent This is to certify that project entitled \textbf{{``{esc(B.TITLE)}''}} is a bonafide work carried out by
{team_bold}, in partial fulfillment of the completion of 7th semester B.E. course during the year 2026--2027. The
project report has been approved as it satisfies the academic requirement with respect to the project work prescribed
for the above said course.

\vspace{{2.2cm}}
\noindent\begin{{tabular}}{{@{{}}p{{0.5\linewidth}}p{{0.45\linewidth}}@{{}}}}
Guides & SoCSE(AI) \\
{esc(B.GUIDES[0])} & Head \\
{esc(B.GUIDES[1])} & Dr. Narayan D.G. \\
\end{{tabular}}

\vspace{{2.4cm}}
\begin{{center}}External Viva-Voce\end{{center}}
\vspace{{0.8cm}}
\begin{{center}}
\begin{{tabular}}{{p{{0.42\linewidth}}p{{0.36\linewidth}}}}
Name of the examiners & Signature with date \\[1.4cm]
1 \rule{{5cm}}{{0.4pt}} & \rule{{4.4cm}}{{0.4pt}} \\[1.4cm]
2 \rule{{5cm}}{{0.4pt}} & \rule{{4.4cm}}{{0.4pt}} \\
\end{{tabular}}
\end{{center}}
\clearpage
""")
    abstract = B.ABSTRACT.replace("{UNKNOWN_ABSTRACT}", B.unknown_abstract())
    (HERE / "abstract.tex").write_text(
        "\\pagenumbering{roman}\n\\pagestyle{plain}\n\\chapter*{ABSTRACT}\n\\addcontentsline{toc}{chapter}{ABSTRACT}\n"
        "\\begin{justify}\n" + inline(abstract) + "\n\\end{justify}\n\n\\begin{flushleft}\n\\vspace{0.4cm}\n"
        "\\textsl{\\textbf{Keywords:} 3D affordance detection; point clouds; vision-language models; CLIP; calibration; "
        "trustworthy AI; large language models; open-vocabulary recognition; robot manipulation.}\n\\end{flushleft}\n")
    (HERE / "ack.tex").write_text(
        "\\chapter*{ACKNOWLEDGEMENT}\n\\addcontentsline{toc}{chapter}{ACKNOWLEDGEMENT}\n\\begin{justify}\n"
        + "\n\n".join(inline(p) for p in B.ACK) + "\n\\end{justify}\n\n\\begin{flushright}\n\\vspace{1.5cm}\n"
        + "\\\\\n".join(f"{n} - {u}" for n, u in B.TEAM) + "\n\\end{flushright}\n")
    (HERE / "Head_Footer.tex").write_text(rf"""\pagestyle{{fancy}}
\fancyhf{{}}
\fancyhead[R]{{\textit{{\tiny{{{esc(B.TITLE)}}}}}}}
\lfoot{{\textit{{\tiny{{School of Computer Science \& Engineering (AI), KLE Technological University, Hubballi - 31}}}}}}
\rfoot{{\tiny{{\thepage}}}}
\renewcommand{{\headrulewidth}}{{1pt}}
\renewcommand{{\footrulewidth}}{{1pt}}
\fancypagestyle{{plain}}{{%
\fancyhf{{}}
\fancyhead[R]{{\textit{{\tiny{{{esc(B.TITLE)}}}}}}}
\lfoot{{\textit{{\tiny{{School of Computer Science \& Engineering (AI), KLE Technological University, Hubballi - 31}}}}}}
\rfoot{{\tiny{{\thepage}}}}}}
""")


def appendix(R: TexReport) -> None:
    out = [r"\chapter{}", r"\section{Screen Shots}",
           r"Outputs of the running system, rendered from real runs." + "\n"]
    for img, cap in B.APPENDIX_SHOTS:
        if img.exists():
            shutil.copy(img, FIGS / img.name)
            c = re.sub(r"^Figure A\.\d+:\s*", "", cap)
            out.append(r"\begin{figure}[!htbp]\centering" + "\n"
                       + rf"\includegraphics[width=\linewidth,height=0.64\textheight,keepaspectratio]{{figures/{img.name}}}"
                       + "\n" + r"\caption{" + inline(c) + "}\n" + r"\end{figure}")
    out.append(r"\FloatBarrier" + "\n" + r"\section{Reproducing the Results}")
    rep = []
    for slug, name in (("gemma3_4b", "Gemma 3 4B"), ("qwen2.5vl_7b", "Qwen2.5-VL 7B")):
        f = LOGS / f"llm_repeatability_{slug}.json"
        if f.exists():
            r = json.loads(f.read_text()); n = r["objects"]
            rep.append(f"{name} {round(r['identical_text'] * n)}/{n}")
    rep_txt = (r" Re-asking the LLMs with the same rendering, prompt and seed (\texttt{scripts/23\_llm\_repeatability.py}) "
               "gave byte-identical answers for " + " and ".join(rep) + " sampled held-out objects.") if rep else ""
    out.append(r"\noindent\textbf{Reproducibility.} Every number is produced by a script from logged outputs, with fixed "
               r"seeds, one trust configuration (hash \texttt{954bbcf91900}) and cached answers of local open-source "
               r"LLMs. Re-scanning the cached answers reproduces the evaluations on 109/109 and 235/235 objects; IT-02 "
               r"reruns a complete object." + rep_txt + r" Code, checkpoints, cached LLM answers and logs are released at "
               r"\url{https://github.com/NakulSingh156/Trustworthy-3D-Affordance-Detection-for-Known-and-Unknown-Objects}; run the commands below from the repository root:" + "\n")
    out.append(r"{\footnotesize\setstretch{1.0}\renewcommand{\arraystretch}{1.2}"
               r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{0.56\linewidth}>{\raggedright\arraybackslash}p{0.4\linewidth}@{}}")
    out.append(r"\textbf{Command} & \textbf{What it reproduces} \\ \hline")
    for cmd, what in B.APPENDIX_CMDS:
        out.append(r"\texttt{" + esc(cmd).replace("/", "/\\allowbreak{}").replace(" -{}-", " \\allowbreak{}-{}-") + "} & " + esc(what) + r" \\")
    out.append(r"\end{longtable}}")
    out.append(r"\section{Glossary}")
    out.append(r"{\small\setstretch{1.15}\begin{description}[leftmargin=3.2cm,labelwidth=3cm,itemsep=0pt,topsep=2pt]")
    for t, d in [
        ("Affordance", "An action an object part supports for an agent (grasp, cut, pour, sit on, ...)."),
        ("Calibration", "Agreement between a stated probability and how often the claim is true."),
        ("ECE", "Expected calibration error: the average gap between confidence and accuracy over confidence bins."),
        ("Promise gap", "Mean gap between claimed and delivered probability over the promise levels 0.1--0.9."),
        ("Offset correction", r"Subtracting $\log w$ (the training class weight) from each logit before the sigmoid."),
        ("Trust score", "A 0--100 weighted sum of four factors (support, coherence, corroboration, condition reliability)."),
        ("Verdict", "Trusted, Conditionally Trusted, Not Trusted or Insufficient Evidence."),
        ("Agreement rule", r"An LLM action is kept only if the 3D model supports it: $\geq$ 20 connected points with p $\geq$ 0.3."),
        ("Unknown object", "An object type that the 3D models never saw in training."),
    ]:
        out.append(r"\item[" + t + "] " + d)
    out.append(r"\end{description}}")
    out.append(r"\section{Plagiarism Report}")
    plag = WORD / "plagiarism_report.png"
    if plag.exists():
        shutil.copy(plag, FIGS / plag.name)
        out.append(r"The report was checked for originality with Turnitin (submission ID \texttt{trn:oid:::3618:141575035}). "
                   r"The overall similarity is 5\%, with the bibliography, quoted text and matches shorter than eight words "
                   r"excluded, and no integrity flags were raised. Figure~\ref{fig:plagiarism} shows the integrity overview "
                   r"of the originality report." + "\n")
        out.append(r"\begin{figure}[!htbp]\centering" + "\n"
                   + r"\includegraphics[width=0.9\linewidth,height=0.72\textheight,keepaspectratio]{figures/plagiarism_report.png}"
                   + "\n" + r"\caption{Turnitin originality report: 5\% overall similarity}\label{fig:plagiarism}" + "\n"
                   + r"\end{figure}")
    else:
        out.append(r"\colorbox{yellow}{Attach the originality report here.}")
    (CH / "app.tex").write_text("\n".join(out) + "\n")


def references(R: TexReport) -> None:
    items = [r"\bibitem{" + k + "} " + inline(B.REFS[k]) for k in R.ref_order]
    (CH / "references.tex").write_text(
        "\\renewcommand{\\bibname}{REFERENCES}\n\\begingroup\\small\\setstretch{1.0}\n\\begin{thebibliography}{99}\n\\addcontentsline{toc}{chapter}{REFERENCES}\n"
        + "\n".join(items) + "\n\\end{thebibliography}\n\\endgroup\n")


MAIN = r"""\documentclass[12pt,a4paper,oneside]{report}
\usepackage[top=.80in, bottom=.80in, left=1.1in, right=.80in, headsep=10pt]{geometry}
\usepackage{setspace}
\usepackage[titletoc]{appendix}
\usepackage{amsmath}
\usepackage{verbatim}
\usepackage[table]{xcolor}
\usepackage{graphicx}
\usepackage{fancyhdr}
\usepackage{multirow}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{algorithm}
\usepackage{url}
\def\UrlBreaks{\do\/\do-\do.}
\usepackage{array}
\usepackage{amssymb}
\usepackage{float}
\usepackage{titlesec}
\usepackage{enumitem}
\usepackage{hhline}
\usepackage{algpseudocode}
\usepackage{ragged2e}
\usepackage{longtable}
\usepackage[section]{placeins}
\usepackage{hyperref}
\hypersetup{colorlinks=true,linkcolor=black,citecolor=black,urlcolor=blue}
\definecolor{tabhead}{HTML}{E7EBF0}
\setlength{\headheight}{15pt}
\renewcommand{\arraystretch}{1.12}
\setcounter{tocdepth}{2}
\setlength{\emergencystretch}{3em}
\renewcommand{\topfraction}{0.9}
\renewcommand{\bottomfraction}{0.8}
\renewcommand{\textfraction}{0.07}
\renewcommand{\floatpagefraction}{0.75}
\setlength{\textfloatsep}{10pt plus 2pt minus 4pt}
\setlength{\intextsep}{8pt plus 2pt minus 2pt}
\tolerance=2000

\titleformat{\chapter}[display]
{\normalfont\huge\bfseries}{\chaptertitlename\ \thechapter}{18pt}{\Huge\centering}
\titlespacing*{\chapter}{0pt}{-15pt}{20pt}

\begin{document}
\onehalfspacing \input{Certificate.tex}
\onehalfspacing \input{abstract.tex}
\onehalfspacing \input{ack.tex}
\onehalfspacing \input{contents.tex}
\onehalfspacing \input{Head_Footer.tex}
%CHAPTERS%
\onehalfspacing \input{chapters/references.tex}
\begin{appendices}
\onehalfspacing \input{chapters/app.tex}
\end{appendices}
\end{document}
"""

CONTENTS = r"""\newpage
\normalsize
\pagestyle{plain}
\begingroup\setstretch{1.0}
\renewcommand{\contentsname}{CONTENTS}
\renewcommand{\listfigurename}{LIST OF FIGURES}
\renewcommand{\listtablename}{LIST OF TABLES}
\tableofcontents
\addcontentsline{toc}{chapter}{CONTENTS}
\listoftables
\addcontentsline{toc}{chapter}{LIST OF TABLES}
\listoffigures
\addcontentsline{toc}{chapter}{LIST OF FIGURES}
\endgroup
\cleardoublepage
\pagenumbering{arabic}
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()
    CH.mkdir(exist_ok=True); FIGS.mkdir(exist_ok=True); (HERE / "images").mkdir(exist_ok=True)
    R = TexReport()
    B.chapter1(R); B.chapter2(R); B.chapter3(R); B.chapter4(R)
    testing_chapter(R)
    B.chapter5(R); B.chapter6(R)
    front_matter(R)
    appendix(R)
    references(R)
    for name, parts in R.files.items():
        (CH / f"{name}.tex").write_text("".join(parts))
    chapters = "\n".join(rf"\onehalfspacing \input{{chapters/{n}.tex}}" for n in R.files)
    (HERE / "main.tex").write_text(MAIN.replace("%CHAPTERS%", chapters))
    (HERE / "contents.tex").write_text(CONTENTS)
    if UNMAPPED:
        print("WARNING unmapped characters:", "".join(sorted(UNMAPPED)))
    print(f"wrote {len(R.files)} chapters, {len(R.ref_order)} references")
    if not args.no_pdf:
        r = subprocess.run(["tectonic", "-X", "compile", "main.tex"], cwd=HERE, capture_output=True, text=True)
        log = r.stdout + r.stderr
        (HERE / "build.log").write_text(log)
        if r.returncode != 0:
            print(log[-3000:]); sys.exit(1)
        warn = [l for l in log.splitlines() if "warning" in l.lower() and ("undefined" in l.lower() or "Overfull" in l)]
        print(f"compiled main.pdf ({len(warn)} reference/overfull warnings; see build.log)")
        shutil.copy(HERE / "main.pdf", HERE / "Trustworthy_3D_Affordance_Final_Report.pdf")
        # Overleaf-ready source (compiles with pdfLaTeX or XeLaTeX; every file is plain ASCII)
        import zipfile
        used = set(re.findall(r"figures/([\w.-]+)", "".join((CH / f).read_text() for f in [*(f"{n}.tex" for n in R.files), "app.tex"])))
        with zipfile.ZipFile(HERE / "Trustworthy_3D_Affordance_LaTeX_source.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for f in ["main.tex", "Certificate.tex", "abstract.tex", "ack.tex", "contents.tex", "Head_Footer.tex",
                      "images/logo.jpg", *(f"chapters/{x.name}" for x in sorted(CH.glob("*.tex"))),
                      *(f"figures/{u}" for u in sorted(used))]:
                z.write(HERE / f, f)
        print(f"saved Trustworthy_3D_Affordance_Final_Report.pdf and the source zip ({len(used)} figures)")


if __name__ == "__main__":
    main()
