"""System-design diagrams for the report (29 Nov 2026, guide feedback): use case, data flow (levels 0 and 1),
class, sequence, activity and deployment diagrams. Names, rules and numbers are taken from the code
(src/, configs/trust_config.json, scripts/18_unknown_affordance.py), not invented.

    python make_uml_figures.py    # -> figures/fig2_1_use_case.png, fig3_d*_*.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

FIG = Path(__file__).resolve().parent / "figures"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8})
K = 1.4          # text scale: diagrams print at full text width; K makes the text ~8-9 pt on paper
INK, MUTED, FAINT = "#1f2430", "#6b7280", "#DDE3E9"
BLUE, GREEN, ORANGE, PURPLE, RED = "#2a5d9f", "#1a7a4c", "#c2610c", "#5b3f8f", "#a33b3b"
FILL = {BLUE: "#eaf1fb", GREEN: "#e8f5ee", ORANGE: "#fdf0e2", PURPLE: "#f1ecf8", RED: "#fbecec", MUTED: "#f2f3f5"}


def canvas(w, h, xmax=100, ymax=None):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ymax = ymax or xmax * h / w
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax); ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(FIG / name, dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)


def arrow(ax, p0, p1, color=INK, ls="-", lw=0.8, rad=0.0, head="-|>", ms=7):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=head, mutation_scale=ms, lw=lw, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def label(ax, x, y, s, fs=6.6, color=INK, **kw):
    kw.setdefault("ha", "center"); kw.setdefault("va", "center")
    ax.text(x, y, s, fontsize=fs * K, color=color, linespacing=1.2, **kw)


def rbox(ax, x, y, w, h, text="", color=BLUE, fs=6.6, weight="normal", fc=None, ls="-", round_=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.2,rounding_size={round_}",
                                fc=fc or FILL.get(color, "#ffffff"), ec=color, lw=0.8, ls=ls))
    if text:
        label(ax, x + w / 2, y + h / 2, text, fs=fs, weight=weight)


# ------------------------------------------------------------------------------------------ use case
def actor(ax, x, y, name, s=1.0):
    ax.add_patch(Circle((x, y + 3.4 * s), 1.0 * s, fc="white", ec=INK, lw=0.8))
    ax.plot([x, x], [y + 2.4 * s, y - 0.2 * s], color=INK, lw=0.8)
    ax.plot([x - 1.8 * s, x + 1.8 * s], [y + 1.6 * s, y + 1.6 * s], color=INK, lw=0.8)
    ax.plot([x, x - 1.4 * s], [y - 0.2 * s, y - 2.4 * s], color=INK, lw=0.8)
    ax.plot([x, x + 1.4 * s], [y - 0.2 * s, y - 2.4 * s], color=INK, lw=0.8)
    label(ax, x, y - 3.3 * s, name, fs=6.6, va="top")


def usecase(ax, x, y, text, w=21, h=6.2, color=BLUE):
    ax.add_patch(Ellipse((x, y), w, h, fc=FILL[color], ec=color, lw=0.8))
    label(ax, x, y, text, fs=6.2)


def stereo(ax, p0, p1, kind, rad=0.0, off=(0, 0.9)):
    arrow(ax, p0, p1, color=MUTED, ls=(0, (3, 2)), lw=0.7, rad=rad, head="->", ms=6)
    label(ax, (p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1], f"«{kind}»", fs=5.4, color=MUTED)


def fig_use_case():
    fig, ax = canvas(7.2, 4.55, 100, 63.5)
    ax.add_patch(Rectangle((17, 1.5), 66, 60.5, fc="#fbfcfe", ec=INK, lw=0.9))
    label(ax, 50, 61.0, "Trustworthy 3D affordance system", fs=7.4, weight="bold", va="top")
    ax.plot([18.5, 81.5], [25.0, 25.0], color=FAINT, lw=0.8, ls="--")
    label(ax, 19.0, 57.5, "Operation", fs=6.0, color=MUTED, ha="left", style="italic")

    U = {"req": (36, 50.0, "Request an action\non an object"),
         "score": (64.5, 53.0, "Score points and\ncalibrate probabilities"),
         "trust": (64.5, 45.6, "Compute trust score;\nrun checks C1–C6"),
         "unk": (36, 40.8, "Discover affordances\nof an unknown object"),
         "llm": (64.5, 37.6, "Identify the object and\npropose action words"),
         "verdict": (36, 30.6, "Receive verdict\nand explanation"),
         "confirm": (64.5, 29.6, "Confirm before acting\n(second view or human)")}
    R = {"train": (38, 20.2, "Train the three 3D models"),
         "eval": (38, 15.2, "Evaluate calibration and trust suite"),
         "fit": (38, 10.2, "Fit trust-score weights"),
         "repro": (38, 5.2, "Reproduce results from cached answers")}
    for k, (x, y, t) in U.items():
        usecase(ax, x, y, t, color=PURPLE if k in ("unk", "llm") else BLUE, h=5.8, w=20.5)
    for k, (x, y, t) in R.items():
        usecase(ax, x, y, t, color=GREEN, h=4.3, w=34.0)

    actor(ax, 8, 37.5, "Robot or\noperator")
    actor(ax, 8, 11.0, "Researcher")
    actor(ax, 92, 43, "Local vision\nLLM (Ollama)")
    actor(ax, 92, 26, "Human\nsupervisor")
    for k in ("req", "verdict"):
        ax.plot([10.2, U[k][0] - 10.25], [39.1, U[k][1]], color=INK, lw=0.7)
    for k in R:
        ax.plot([10.2, R[k][0] - 17.0], [12.6, R[k][1]], color=INK, lw=0.7)
    ax.plot([89.8, U["llm"][0] + 10.25], [44.6, U["llm"][1]], color=INK, lw=0.7)
    ax.plot([89.8, U["confirm"][0] + 10.25], [27.6, U["confirm"][1]], color=INK, lw=0.7)

    stereo(ax, (46.3, 51.4), (54.2, 52.6), "include", off=(-0.6, 1.5))
    stereo(ax, (46.3, 48.6), (54.2, 46.2), "include", off=(-0.6, -1.9))
    stereo(ax, (36, 43.7), (36, 47.1), "extend", off=(4.4, 0.0))
    label(ax, 28.0, 45.4, "[object type not\nin training data]", fs=5.0, color=MUTED)
    stereo(ax, (46.3, 40.0), (54.2, 38.4), "include", off=(-0.4, 1.5))
    stereo(ax, (54.2, 29.8), (46.3, 30.4), "extend", off=(0.0, 1.4))
    label(ax, 50.2, 27.4, "[Conditionally\nTrusted]", fs=5.0, color=MUTED)
    label(ax, 81.5, 22.8, "Development and evaluation", fs=6.0, color=MUTED, ha="right", style="italic")
    save(fig, "fig2_1_use_case.png")


# ------------------------------------------------------------------------------------------ data flow
def process(ax, x, y, r, text, color=BLUE, fs=6.2):
    ax.add_patch(Circle((x, y), r, fc=FILL[color], ec=color, lw=0.9))
    label(ax, x, y, text, fs=fs)


def entity(ax, x, y, w, h, text, fs=6.4):
    ax.add_patch(Rectangle((x, y), w, h, fc="#ffffff", ec=INK, lw=0.9))
    label(ax, x + w / 2, y + h / 2, text, fs=fs)


def store(ax, x, y, w, h, tag, text, fs=6.0):
    ax.add_patch(Rectangle((x, y), w, h, fc="#f7f7f8", ec="none"))
    ax.plot([x, x + w], [y, y], color=INK, lw=0.8)
    ax.plot([x, x + w], [y + h, y + h], color=INK, lw=0.8)
    ax.plot([x + 4.2, x + 4.2], [y, y + h], color=INK, lw=0.8)
    ax.plot([x, x], [y, y + h], color=INK, lw=0.8)
    label(ax, x + 2.1, y + h / 2, tag, fs=fs, weight="bold")
    label(ax, x + 4.2 + (w - 4.2) / 2, y + h / 2, text, fs=fs)


def flow(ax, p0, p1, text="", off=(0, 1.0), rad=0.0, fs=5.6, color=INK, ha="center"):
    arrow(ax, p0, p1, rad=rad, lw=0.7, color=color)
    if text:
        label(ax, (p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1], text, fs=fs, color=MUTED, ha=ha)


def fig_dfd():
    fig, ax = canvas(7.2, 5.6, 100, 78)
    # level 0
    label(ax, 1, 76.6, "(a) Level 0 — context diagram", fs=7.2, weight="bold", ha="left", va="top")
    process(ax, 50, 64, 7.2, "0\nTrustworthy\naffordance\nsystem", color=PURPLE, fs=6.0)
    entity(ax, 2, 65, 17, 6, "Robot / operator")
    entity(ax, 2, 55, 17, 6, "Researcher")
    entity(ax, 81, 65, 17, 6, "Local vision LLM")
    entity(ax, 81, 55, 17, 6, "Datasets: 3D Afford-\nanceNet, ModelNet40")
    flow(ax, (19, 69.6), (43.4, 66.8), "point cloud + action", off=(0, 1.9))
    flow(ax, (43.2, 64.2), (19, 66.6), "verdict, map, explanation", off=(0.6, -2.4))
    flow(ax, (19, 58.0), (43.6, 60.6), "training / evaluation runs", off=(0, -2.3))
    flow(ax, (56.8, 66.2), (81, 69.4), "4 depth renders + prompt", off=(0, 1.9))
    flow(ax, (81, 66.6), (57.2, 64.0), "object type + action words", off=(0, -2.4))
    flow(ax, (81, 58.0), (56.6, 60.8), "labelled clouds, meshes", off=(0, -2.3))
    ax.plot([1, 99], [51.0, 51.0], color=FAINT, lw=0.8)

    # level 1
    label(ax, 1, 49.6, "(b) Level 1 — main processes and data stores", fs=7.2, weight="bold", ha="left", va="top")
    Y = 31.5
    P = {"1": (12, Y, "1.0\nLoad and\nnormalise\n1,024 points", BLUE),
         "2": (33, Y, "2.0\nScore points\n(3 models)", GREEN),
         "3": (54, Y, "3.0\nCalibrate\n(offset fix)", ORANGE),
         "4": (75, Y, "4.0\nRegions, factors,\ntrust score,\nchecks C1–C6", PURPLE),
         "5": (92, 15.5, "5.0\nVerdict and\nexplanation", PURPLE),
         "6": (33, 11.5, "6.0\nUnknown-object\nfront end: render,\nask LLM, map words", RED)}
    for k, (x, y, t, c) in P.items():
        process(ax, x, y, 6.6 if k != "6" else 7.4, t, color=c, fs=5.6)
    entity(ax, 2, 41.6, 15, 4.4, "Robot / operator", fs=5.8)
    flow(ax, (9.5, 41.6), (11, 38.1), "point cloud,\naction", off=(-5.6, 0.0), fs=5.2)
    flow(ax, (18.6, Y), (26.4, Y), "xyz", off=(0, 1.2))
    flow(ax, (39.6, Y), (47.4, Y), "logits $z$", off=(0, 1.2))
    flow(ax, (60.6, Y), (68.4, Y), "$p \\in [0, 1]$", off=(0, 1.2))
    flow(ax, (79.8, 26.8), (87.4, 20.4), "best region,\nscore, checks", off=(5.4, 1.6), fs=5.2)
    flow(ax, (97.8, 19.6), (97.8, 41.6), "verdict,\nexplanation", off=(-4.6, 3.0), fs=5.2)
    entity(ax, 84, 41.6, 15, 4.4, "Robot / operator", fs=5.8)
    entity(ax, 2, 1.6, 16, 5.0, "Local vision LLM", fs=5.8)
    flow(ax, (14.6, 25.4), (27.6, 16.8), "unknown type", off=(-3.6, -2.0), fs=5.2)
    flow(ax, (18, 5.4), (26.0, 8.6), "", fs=5.2)
    flow(ax, (25.8, 10.0), (18.0, 6.8), "", fs=5.2)
    label(ax, 13.6, 11.0, "renders out,\nJSON answer back", fs=5.2, color=MUTED)
    flow(ax, (33, 18.9), (33, 24.9), "trained actions +\nraw words", off=(5.8, 0.0), fs=5.2)
    # stores
    store(ax, 24, 42.6, 18, 3.6, "D1", "checkpoints (*.pt)")
    flow(ax, (33, 42.6), (33, 38.1))
    store(ax, 51.5, 42.6, 30, 3.6, "D2", "trust config (954bbcf91900)")
    flow(ax, (70, 42.6), (74.0, 38.1))
    store(ax, 45, 1.6, 26, 3.6, "D3", "LLM answer cache (JSON)")
    flow(ax, (40.0, 8.0), (49.0, 5.2), "", fs=5.2)
    flow(ax, (51.0, 5.2), (40.4, 9.6), "", fs=5.2)
    store(ax, 72, 1.6, 25, 3.6, "D4", "decision records and logs")
    flow(ax, (89.0, 9.4), (86.0, 5.2))
    save(fig, "fig3_d1_dfd.png")


# ------------------------------------------------------------------------------------------ class diagram
def uml_class(ax, x, y, w, name, attrs, methods, color=BLUE, stereotype=None, fs=5.7):
    """Draws a class box top-down from (x, y = top). Returns (x, y_top, w, y_bottom)."""
    lh = 2.15
    head = (2 if stereotype else 1) * lh + 1.0
    h = head + (0 if attrs is None else max(len(attrs), 1) * lh + 0.8) + max(len(methods), 1) * lh + 0.8
    ax.add_patch(Rectangle((x, y - h), w, h, fc="#ffffff", ec=color, lw=0.85))
    ax.add_patch(Rectangle((x, y - head), w, head, fc=FILL.get(color, "#fff"), ec=color, lw=0.85))
    yy = y - 0.6
    if stereotype:
        label(ax, x + w / 2, yy - lh / 2, f"«{stereotype}»", fs=fs - 0.4, color=MUTED); yy -= lh
    label(ax, x + w / 2, yy - lh / 2, name, fs=fs + 0.5, weight="bold")
    yy = y - head - 0.4
    if attrs is not None:
        for a in attrs or [""]:
            label(ax, x + 0.8, yy - lh / 2, a, fs=fs, ha="left"); yy -= lh
        ax.plot([x, x + w], [yy - 0.2, yy - 0.2], color=color, lw=0.7)
        yy -= 0.6
    for m in methods or [""]:
        label(ax, x + 0.8, yy - lh / 2, m, fs=fs, ha="left"); yy -= lh
    return x, y, w, y - h


def link(ax, p0, p1, kind="assoc", text="", off=(0, 0.9), fs=5.2):
    if kind == "inherit":
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, lw=0.7, color=INK,
                                     shrinkA=0, shrinkB=0))
        # hollow triangle look: draw a white inner arrow head
    elif kind == "compose":
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-", lw=0.7, color=INK, shrinkA=0, shrinkB=0))
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        n = max((dx * dx + dy * dy) ** 0.5, 1e-6)
        ux, uy = dx / n, dy / n
        px, py = -uy, ux
        L, Wd = 2.0, 0.8
        pts = [p1, (p1[0] - ux * L / 2 + px * Wd, p1[1] - uy * L / 2 + py * Wd),
               (p1[0] - ux * L, p1[1] - uy * L), (p1[0] - ux * L / 2 - px * Wd, p1[1] - uy * L / 2 - py * Wd)]
        ax.add_patch(Polygon(pts, closed=True, fc=INK, ec=INK, lw=0.6))
    else:
        arrow(ax, p0, p1, color=MUTED, ls=(0, (3, 2)), lw=0.7, head="->", ms=6)
    if text:
        label(ax, (p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1], text, fs=fs, color=MUTED)


def fig_class():
    fig, ax = canvas(7.2, 5.5, 100, 76)
    label(ax, 1, 75.4, "models (PyTorch)", fs=6.4, color=MUTED, ha="left", va="top", style="italic")
    label(ax, 99, 35.6, "decision layer and unknown-object module", fs=6.4, color=MUTED, ha="right", va="bottom",
          style="italic")
    ax.plot([1, 99], [35.2, 35.2], color=FAINT, lw=0.8, ls="--")

    enc = uml_class(ax, 1, 72.5, 21, "DGCNNEncoder", ["k = 20", "widths = (64, 64, 128)"],
                    ["forward(xyz) → [B, 512, N]"])
    ec = uml_class(ax, 1, 54.0, 21, "EdgeConv", ["cin, cout, k"], ["forward(x): max over k"])
    base = uml_class(ax, 27, 72.5, 22, "BaselineAffordanceNet", ["encoder", "head: 512 → 256 → 18"],
                     ["forward(xyz) → logits [B, N, 18]"], color=GREEN)
    lang = uml_class(ax, 53, 72.5, 24, "LanguageAffordanceNet",
                     ["encoder, proj → CLIP space", "text: frozen $t_a$ [18, 512]", "logit_scale $s$, bias $b$"],
                     ["point_embeddings(xyz)", "score(emb, text) → logits", "forward(xyz) → [B, N, 18]"], color=GREEN)
    vl = uml_class(ax, 53, 50.0, 24, "VisionLanguageAffordanceNet", ["clip: ClipPointFeaturizer", "img_in: 513 → 256"],
                   ["point_embeddings(xyz)"], color=GREEN)
    cf = uml_class(ax, 80.5, 50.0, 18.5, "ClipPointFeaturizer", ["visual: frozen CLIP", "n_views = 4"],
                   ["forward(xyz) → [B, 513, N]"], color=MUTED)
    ov = uml_class(ax, 80.5, 72.5, 18.5, "OpenVocabEncoder", ["templates (5)"],
                   ["encode(words) → $t$", "check_reproduces_", "   training_vectors()"], color=MUTED)
    ds = uml_class(ax, 27, 52.0, 22, "AffordanceDataset", ["split, coords, labels", "view_aug, num_points"],
                   ["__getitem__(i) → xyz, label", "positive_fraction()"], color=BLUE)
    link(ax, (11.5, 54.0), (11.5, enc[3]), "compose", "3", off=(1.4, 0))
    link(ax, (22, 66.0), (27, 66.0), "compose")
    ax.plot([22, 24.5, 24.5, 51.0], [61.5, 61.5, 59.0, 59.0], color=INK, lw=0.7)
    ax.add_patch(Polygon([(53, 59.0), (52.0, 59.8), (51.0, 59.0), (52.0, 58.2)], closed=True, fc=INK, ec=INK))
    link(ax, (65, vl[1]), (65, lang[3]), "inherit")
    ax.add_patch(Polygon([(65, lang[3]), (64.0, lang[3] - 1.6), (66.0, lang[3] - 1.6)], closed=True, fc="white",
                         ec=INK, lw=0.7))
    link(ax, (80.5, 46.0), (77.0, 46.0), "compose")
    link(ax, (80.5, 67.0), (77.0, 67.0), "")

    obs = uml_class(ax, 1, 31.0, 24, "Observation", ["xyz [N, 3], prob [N, C]", "prob_ref, model, view",
                                                      "object_type, seen_in_training", "vocab (18 + new words)"],
                    [], color=PURPLE, stereotype="dataclass")
    ts = uml_class(ax, 29, 31.0, 25, "decision.trust_score", None,
                   ["evaluate_request(obs, action, cfg)", "candidate_regions(obs, a, knn)",
                    "factor_values() · aggregate()", "check_input/evidence/hazard()", "advisory_checks() · classify()"],
                   color=PURPLE, stereotype="module")
    dsc = uml_class(ax, 58, 31.0, 20, "decision.discovery", None,
                    ["discover(xyz, p, p_ref, ...)", "parse_llm(answer)", "map_action(word)"], color=RED,
                    stereotype="module")
    llm = uml_class(ax, 81.5, 31.0, 17.5, "LLM", ["backend, model", "prompt, slug"], ["ask(image) → JSON"],
                    color=RED)
    cfg = uml_class(ax, 58, dsc[3] - 3.4, 20, "decision.config", None, ["load_config()", "config_hash()"],
                    color=MUTED, stereotype="module")
    tr = uml_class(ax, 29, ts[3] - 3.4, 25, "utils.trust", None, ["offset_fix(z, w) → p", "ece(), promise_curve()"],
                   color=ORANGE, stereotype="module")
    link(ax, (29, 22.0), (25, 22.0), "", "reads", off=(0, 1.0))
    link(ax, (58, 24.0), (54, 24.0), "", "calls", off=(0, 1.0))
    link(ax, (81.5, 24.5), (78.0, 24.5), "", "")
    link(ax, (68, dsc[3]), (68, cfg[1]), "", "cfg", off=(1.8, 0))
    ax.plot([70, 70, 13], [31.0, 32.6, 32.6], color=MUTED, lw=0.7, ls=(0, (3, 2)))
    arrow(ax, (13, 32.6), (13, 31.0), color=MUTED, ls=(0, (3, 2)), lw=0.7, head="->", ms=6)
    label(ax, 40.0, 33.4, "creates", fs=5.2, color=MUTED)
    save(fig, "fig3_d2_class.png")


# ------------------------------------------------------------------------------------------ sequence
def fig_sequence():
    fig, ax = canvas(7.2, 5.0, 100, 70)
    L = [("Operator", 7), ("Pipeline\n(scripts/18)", 21), ("Renderer", 35), ("Vision LLM\n(Ollama)", 49),
         ("CLIP text\nencoder", 63), ("3D models +\ncalibration", 77), ("Decision\nlayer", 92)]
    top, bot = 64.0, 1.0
    for name, x in L:
        rbox(ax, x - 6.0, top, 12.0, 4.6, name, color=INK if name == "Operator" else BLUE, fs=5.9, fc="#ffffff")
        ax.plot([x, x], [top, bot], color=MUTED, lw=0.6, ls=(0, (4, 3)))
    X = {n.split("\n")[0].replace(" +", ""): x for n, x in L}
    box = dict(fc="white", ec="none", pad=0.15)

    def msg(y, a, b, text, ret=False, fs=5.6):
        xa, xb = X[a], X[b]
        arrow(ax, (xa + (0.6 if xb > xa else -0.6), y), (xb + (-0.6 if xb > xa else 0.6), y),
              color=MUTED if ret else INK, ls=(0, (3, 2)) if ret else "-", lw=0.7, head="->" if ret else "-|>", ms=6)
        ax.text((xa + xb) / 2, y + 1.15, text, fontsize=fs * K, color=MUTED if ret else INK, ha="center", va="center",
                bbox=box, zorder=4)

    def act(x, y0, y1):
        ax.add_patch(Rectangle((x - 0.7, y1), 1.4, y0 - y1, fc="#ffffff", ec=INK, lw=0.6, zorder=3))

    def frame(x, y, w, h, tag, guard):
        ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=INK, lw=0.6, zorder=2))
        tw = 2.2 + 1.3 * len(tag)
        ax.add_patch(Polygon([(x, y + h), (x + tw, y + h), (x + tw, y + h - 1.2), (x + tw - 1.0, y + h - 2.0),
                              (x, y + h - 2.0)], fc="#ffffff", ec=INK, lw=0.6, zorder=4))
        ax.text(x + tw / 2 - 0.4, y + h - 1.0, tag, fontsize=5.8 * K, weight="bold", ha="center", va="center", zorder=5)
        ax.text(x + tw + 1.0, y + h - 1.0, guard, fontsize=5.2 * K, color=MUTED, ha="left", va="center", bbox=box, zorder=5)

    act(X["Pipeline"], 61.5, 3.2)
    msg(61.0, "Operator", "Pipeline", "mesh (.off/.obj)")
    ax.add_patch(FancyArrowPatch((X["Pipeline"] + 0.7, 57.6), (X["Pipeline"] + 0.7, 55.2), arrowstyle="-|>",
                                 mutation_scale=6, lw=0.7, color=INK, connectionstyle="arc3,rad=-1.4"))
    ax.text(X["Pipeline"] + 3.0, 56.4, "sample 1,024 points, normalise", fontsize=5.4 * K, ha="left", va="center",
            bbox=box, zorder=4)
    msg(52.4, "Pipeline", "Renderer", "render 4 depth views")
    msg(49.4, "Renderer", "Pipeline", "views.png", ret=True)
    frame(15.5, 36.6, 40.5, 11.2, "alt", "[no cached answer]")
    msg(43.4, "Pipeline", "Vision LLM", "ask(views, prompt, seed 0)")
    msg(40.4, "Vision LLM", "Pipeline", "JSON: object type, ≤ 6 actions + reasons", ret=True, fs=5.3)
    act(X["Vision LLM"], 43.8, 39.9)
    ax.plot([15.5, 56.0], [38.9, 38.9], color=INK, lw=0.5, ls=(0, (4, 2)))
    ax.text(23.0, 37.7, "[cached] read the stored answer (identical JSON)", fontsize=5.2 * K, color=MUTED, ha="left",
            va="center", bbox=box, zorder=4)
    msg(33.6, "Pipeline", "3D models", "score 18 trained actions (language + reference)")
    act(X["3D models"], 34.0, 28.4)
    msg(30.4, "3D models", "Pipeline", "$p = \\sigma(z - \\log w_a)$, [1024, 18] each", ret=True, fs=5.3)
    msg(26.6, "Pipeline", "CLIP text", "encode raw LLM words")
    msg(23.8, "CLIP text", "Pipeline", "word vectors $t$", ret=True)
    msg(20.6, "Pipeline", "3D models", "score raw words (open vocabulary)")
    frame(15.5, 7.6, 83.0, 10.8, "loop", "[each proposed action]")
    msg(14.0, "Pipeline", "Decision", "evaluate_request(observation, action, cfg)")
    act(X["Decision"], 14.4, 9.0)
    msg(10.2, "Decision", "Pipeline", "verdict, trust score, region, reasons, alternatives", ret=True, fs=5.3)
    msg(4.6, "Pipeline", "Operator", "map + explanations", ret=True, fs=5.3)
    ax.text(29.0, 4.6, "kept: LLM-proposed actions with 3D support; others → Insufficient Evidence (deferred)",
            fontsize=5.2 * K, color=MUTED, ha="left", va="center", bbox=box, zorder=4)
    save(fig, "fig3_d3_sequence.png")


# ------------------------------------------------------------------------------------------ activity
def diamond(ax, x, y, text, w=15.0, h=6.6, fs=5.8):
    ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)], closed=True,
                         fc="#fffaf2", ec=ORANGE, lw=0.8))
    label(ax, x, y, text, fs=fs)


def outcome(ax, x, y, text, color, w=19.0, h=4.2):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.2,rounding_size=1.6",
                                fc=FILL.get(color, "#fff"), ec=color, lw=1.0))
    label(ax, x, y, text, fs=6.0, weight="bold", color=color)


def action(ax, x, y, text, w=30.0, h=5.0, fs=5.9):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.2,rounding_size=1.4",
                                fc="#ffffff", ec=INK, lw=0.8))
    label(ax, x, y, text, fs=fs)


def end_node(ax, x, y):
    ax.add_patch(Circle((x, y), 1.1, fc="white", ec=INK, lw=0.8)); ax.add_patch(Circle((x, y), 0.6, fc=INK))


def yn(ax, x, y, t):
    label(ax, x, y, t, fs=5.6, color=MUTED)


def fig_activity():
    fig, ax = canvas(7.2, 5.0, 100, 70)
    cx = 24
    ax.add_patch(Circle((cx, 68.0), 1.1, fc=INK, ec=INK))
    action(ax, cx, 62.5, "Receive request (observation, action)", w=32)
    arrow(ax, (cx, 66.9), (cx, 65.0))
    diamond(ax, cx, 55.0, "C1: valid input?\n(≥ 256 finite points,\nknown action)", w=24.0, h=9.4)
    arrow(ax, (cx, 60.0), (cx, 59.7))
    action(ax, cx, 45.2, "Propose candidate regions: $p \\geq 0.3$,\nconnected on 10-NN graph, ≥ 20 points", w=32,
           h=6.0)
    arrow(ax, (cx, 50.3), (cx, 48.2)); yn(ax, cx + 2.2, 49.3, "yes")
    diamond(ax, cx, 36.6, "C2: at least one\nregion found?", w=21.0, h=7.6)
    arrow(ax, (cx, 42.2), (cx, 40.4))
    action(ax, cx, 26.8, "For each region: 4 factors → trust score $T$;\nC3 hazard (mandatory); C4–C6 (advisory)", w=32,
           h=6.0)
    arrow(ax, (cx, 32.8), (cx, 29.8)); yn(ax, cx + 2.2, 31.3, "yes")
    action(ax, cx, 19.6, "Rank: passes mandatory checks first,\nthen by trust score", w=32, h=5.0)
    arrow(ax, (cx, 23.8), (cx, 22.1))
    diamond(ax, cx, 12.4, "best region\npasses C1–C3?", w=20.0, h=7.6)
    arrow(ax, (cx, 17.1), (cx, 16.2))

    ox, ow = 84, 19.0
    # Insufficient Evidence (from C1 and C2)
    outcome(ax, ox, 45.8, "Insufficient Evidence", MUTED, w=ow)
    ax.plot([cx + 12.0, ox, ox], [55.0, 55.0, 48.4], color=INK, lw=0.8); arrow(ax, (ox, 49.0), (ox, 47.9))
    yn(ax, cx + 11.0, 56.2, "no")
    ax.plot([cx + 10.5, ox, ox], [36.6, 36.6, 43.2], color=INK, lw=0.8); arrow(ax, (ox, 42.6), (ox, 43.7))
    yn(ax, cx + 11.0, 37.8, "no")
    # Not Trusted
    outcome(ax, ox, 4.0, "Not Trusted", RED, w=ow)
    ax.plot([cx, cx], [8.6, 4.0], color=INK, lw=0.8); arrow(ax, (cx, 4.0), (ox - ow / 2, 4.0))
    yn(ax, cx + 2.2, 7.0, "no")
    # advisory caps -> Conditionally Trusted
    dx = 50
    diamond(ax, dx, 12.4, "an advisory check\n(C4–C6) caps it?", w=23.0, h=8.4)
    arrow(ax, (cx + 10.0, 12.4), (dx - 11.5, 12.4)); yn(ax, cx + 10.6, 13.6, "yes")
    outcome(ax, ox, 12.4, "Conditionally Trusted", ORANGE, w=ow)
    arrow(ax, (dx + 11.5, 12.4), (ox - ow / 2, 12.4)); yn(ax, dx + 11.0, 13.6, "yes")
    # threshold
    tx, ty = 66, 23.0
    diamond(ax, tx, ty, "$T \\geq$ trusted\nthreshold?", w=17.0, h=7.6)
    ax.plot([dx, dx, tx - 8.5], [16.6, ty, ty], color=INK, lw=0.8); arrow(ax, (tx - 9.1, ty), (tx - 8.5, ty))
    yn(ax, dx + 2.0, 18.6, "no")
    outcome(ax, ox, 31.0, "Trusted", GREEN, w=ow)
    ax.plot([tx, tx], [ty + 3.8, 31.0], color=INK, lw=0.8); arrow(ax, (tx, 31.0), (ox - ow / 2, 31.0))
    yn(ax, tx - 2.2, 28.4, "yes")
    ax.plot([tx, tx, ox - 4.0], [ty - 3.8, 17.4, 17.4], color=INK, lw=0.8); arrow(ax, (ox - 4.0, 17.4), (ox - 4.0, 14.6))
    yn(ax, tx + 2.2, 18.6, "no")
    label(ax, ox, 25.2, "threshold = 100 in the fitted\nconfiguration (no score band\nreached 80% precision)", fs=5.0,
          color=MUTED)
    for y in (45.8, 31.0, 12.4, 4.0):
        arrow(ax, (ox + ow / 2 + 0.2, y), (ox + ow / 2 + 2.4, y), lw=0.7)
        end_node(ax, ox + ow / 2 + 3.6, y)
    label(ax, ox, 58.5, "Every outcome ends with a decision\nrecord: verdict, reasons, factor values,\n"
          "alternative regions, config hash", fs=5.4, color=MUTED)
    save(fig, "fig3_d4_activity.png")


# ------------------------------------------------------------------------------------------ deployment
def node(ax, x, y, w, h, title, color=INK, ls="-", d=1.6):
    ax.add_patch(Polygon([(x, y + h), (x + d, y + h + d), (x + w + d, y + h + d), (x + w, y + h)], closed=True,
                         fc="#eef0f3", ec=color, lw=0.8, ls=ls))
    ax.add_patch(Polygon([(x + w, y), (x + w + d, y + d), (x + w + d, y + h + d), (x + w, y + h)], closed=True,
                         fc="#e2e5ea", ec=color, lw=0.8, ls=ls))
    ax.add_patch(Rectangle((x, y), w, h, fc="#fbfbfc", ec=color, lw=0.9, ls=ls))
    label(ax, x + 1.0, y + h - 1.0, title, fs=6.4, ha="left", va="top", weight="bold")


def comp(ax, x, y, w, h, text, color=BLUE, fs=5.7):
    ax.add_patch(Rectangle((x, y), w, h, fc=FILL.get(color, "#fff"), ec=color, lw=0.75))
    ax.add_patch(Rectangle((x + w - 2.2, y + h - 1.9), 1.6, 1.2, fc="white", ec=color, lw=0.5))
    ax.add_patch(Rectangle((x + w - 2.6, y + h - 1.7), 0.8, 0.3, fc="white", ec=color, lw=0.5))
    ax.add_patch(Rectangle((x + w - 2.6, y + h - 1.2), 0.8, 0.3, fc="white", ec=color, lw=0.5))
    label(ax, x + (w - 2.4) / 2 + 0.2, y + h / 2, text, fs=fs)


def artifact(ax, x, y, w, h, text, fs=5.5):
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h - 1.2), (x + w - 1.2, y + h), (x, y + h)], closed=True,
                         fc="#ffffff", ec=MUTED, lw=0.7))
    label(ax, x + w / 2, y + h / 2, text, fs=fs)


def fig_deployment():
    fig, ax = canvas(7.2, 3.6, 100, 50)
    node(ax, 1, 3, 70, 42, "«device» Laptop: Apple M1 Pro, 16 GB, macOS")
    node(ax, 3, 15, 41, 25, "«execution env.» Python 3.12, PyTorch 2.7 (MPS)", color=BLUE)
    comp(ax, 5, 28.5, 18, 6.0, "affordance pipeline\n(scripts/18, 19)")
    comp(ax, 24.5, 28.5, 17.5, 6.0, "3D models\n(DGCNN + heads)", color=GREEN)
    comp(ax, 5, 18.5, 18, 6.0, "decision layer\n(trust score, C1–C6)", color=PURPLE)
    comp(ax, 24.5, 18.5, 17.5, 6.0, "CLIP ViT-B/32\n(open_clip, frozen)", color=MUTED)
    node(ax, 48, 22, 20, 18, "«execution env.»\nOllama server", color=RED)
    comp(ax, 50, 27.5, 16, 4.2, "gemma3:4b", color=RED)
    comp(ax, 50, 23.0, 16, 4.2, "qwen2.5vl:7b", color=RED)
    ax.plot([44, 48], [31.5, 31.5], color=INK, lw=0.8)
    ax.text(46.0, 28.6, "HTTP\nlocal-\nhost", fontsize=4.8 * K, color=MUTED, ha="center", va="center", linespacing=1.1)
    artifact(ax, 4, 5.5, 15, 6.0, "checkpoints\n(*.pt, 4–8 MB)")
    artifact(ax, 21, 5.5, 15, 6.0, "trust_config.json\n(954bbcf91900)")
    artifact(ax, 38, 5.5, 14.5, 6.0, "LLM answer cache\n(JSON + render)")
    artifact(ax, 54.5, 5.5, 14.5, 6.0, "decision records,\nlogs (JSON)")
    node(ax, 77, 27, 20, 15, "«device» Robot +\ndepth camera", ls=(0, (4, 3)))
    label(ax, 87, 31.0, "future deployment:\npoint cloud in,\nverdict out", fs=5.4, color=MUTED)
    ax.plot([71, 77], [34.0, 34.0], color=INK, lw=0.8, ls=(0, (4, 3)))
    node(ax, 77, 5, 20, 15, "«cloud» Gemini API", ls=(0, (4, 3)), color=MUTED)
    label(ax, 87, 9.8, "8-object pilot only;\nnot used in final\nresults (HTTPS)", fs=5.4, color=MUTED)
    ax.plot([71, 77], [12.0, 12.0], color=MUTED, lw=0.8, ls=(0, (4, 3)))
    save(fig, "fig3_d5_deployment.png")


if __name__ == "__main__":
    fig_use_case(); fig_dfd(); fig_class(); fig_sequence(); fig_activity(); fig_deployment()
    print(sorted(p.name for p in FIG.glob("fig*_d*_*.png")) + ["fig2_1_use_case.png"])
