"""Figures for the IEEE paper (SDP/paper/). Built from saved runs and report figures; no new results.

    python make_paper_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

HERE = Path(__file__).resolve().parent
SDP = HERE.parent
SO = SDP
RF = SDP / "report" / "source" / "figures"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8})
INK, MUTED = "#1f2430", "#6b7280"
ORANGE, GREEN, BLUE, PURPLE, RED = "#c2610c", "#1a7a4c", "#2a5d9f", "#5b3f8f", "#a33b3b"


def arrow(fig, x0, y0, x1, y1, color=INK):
    fig.add_artist(FancyArrowPatch((x0, y0), (x1, y1), transform=fig.transFigure, arrowstyle="-|>",
                                   mutation_scale=9, lw=1.0, color=color))


def teaser():
    run = SO / "outputs/unknown_affordance/cup_0091"
    s = json.loads((run / "summary.json").read_text())
    views = Image.open(run / "views.png")
    w, h = views.size
    mesh = views.crop((int(w * 0.55), int(h * 0.53), int(w * 0.95), int(h * 0.96)))     # 3/4 view
    amap = Image.open(run / "affordance_map.png")
    W, H = amap.size
    maps = amap.crop((0, int(H * 0.40), int(W * 0.63), H))                              # pour + contain panels

    fig = plt.figure(figsize=(7.16, 1.9))
    ax = fig.add_axes([0.0, 0.10, 0.15, 0.78]); ax.imshow(mesh); ax.axis("off")
    fig.text(0.075, 0.93, "(a) Unseen object", ha="center", weight="bold", fontsize=8)
    fig.text(0.075, 0.03, "ModelNet40 cup; the 3D models\nnever saw a mug or cup", ha="center", fontsize=6.5, color=MUTED)

    # (b) LLM answer
    fig.text(0.265, 0.93, "(b) Local vision LLM", ha="center", weight="bold", fontsize=8)
    fig.add_artist(FancyBboxPatch((0.175, 0.12), 0.18, 0.74, boxstyle="round,pad=0.006,rounding_size=0.01",
                                  transform=fig.transFigure, fc="#f6f1fa", ec=PURPLE, lw=0.8))
    lines = [("object:", f"\"{s['llm_object'].lower()}\""), ("", "")]
    for a in s["llm_actions"]:
        lines.append((a["llm_action"], (a.get("rationale") or "").split(" - ")[0].split(" – ")[0][:14]))
    y = 0.80
    fig.text(0.185, y, "Gemma 3 4B: action, part named", fontsize=6.5, color=MUTED); y -= 0.085
    for k, v in lines:
        if not k:
            y -= 0.03; continue
        fig.text(0.185, y, k, fontsize=7, weight="bold", color=INK, family="monospace")
        fig.text(0.268, y, v, fontsize=7, color=INK, family="monospace"); y -= 0.083

    # (c) 3D evidence
    ax = fig.add_axes([0.37, 0.10, 0.36, 0.70]); ax.imshow(maps); ax.axis("off")
    for x, lab in ((0.452, "pour"), (0.635, "contain")):
        fig.text(x, 0.80, lab, ha="center", fontsize=7.5, color=ORANGE, weight="bold")
    fig.text(0.55, 0.02, r"regions with calibrated $p \geq 0.3$; raw words give the same regions (IoU 1.00)",
             ha="center", fontsize=6.5, color=MUTED)
    fig.text(0.55, 0.93, "(c) 3D evidence for the LLM's words", ha="center", weight="bold", fontsize=8)

    # (d) decision
    fig.text(0.865, 0.93, "(d) Unchanged trust layer", ha="center", weight="bold", fontsize=8)
    y = 0.79
    for it in s["supported"]:
        fig.text(0.745, y, "✓", color=GREEN, fontsize=9, weight="bold", family="DejaVu Sans")
        fig.text(0.765, y, f"{it['label']}: trust {it['trust']:.1f}", fontsize=7.5, color=INK)
        fig.text(0.765, y - 0.075, "Conditionally Trusted", fontsize=7, color=ORANGE); y -= 0.19
    fig.text(0.745, y, "✗", color=RED, fontsize=9, weight="bold", family="DejaVu Sans")
    fig.text(0.765, y, ", ".join(s["deferred"]), fontsize=7.5, color=INK)
    fig.text(0.765, y - 0.075, "no 3D support → Insufficient", fontsize=7, color=MUTED, family="DejaVu Serif")
    fig.text(0.765, y - 0.145, "Evidence (deferred, not drawn)", fontsize=7, color=MUTED)
    fig.text(0.745, 0.10, "Robot must confirm before acting;\nconfig hash " + s["trust_config_hash"], fontsize=6.5,
             color=MUTED)
    for x0, x1 in ((0.152, 0.172), (0.358, 0.375), (0.727, 0.742)):
        arrow(fig, x0, 0.49, x1, 0.49)
    fig.savefig(OUT / "fig1_teaser.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / "fig1_teaser.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def box(fig, x, y, w, h, title, body, color, fc):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                  transform=fig.transFigure, fc=fc, ec=color, lw=0.9))
    fig.text(x + w / 2, y + h - 0.075, title, ha="center", va="top", weight="bold", fontsize=7.5, color=INK)
    fig.text(x + w / 2, y + (h - 0.09) / 2, body, ha="center", va="center", fontsize=6.6, color=INK, linespacing=1.25)


def overview():
    """End-to-end system architecture: the shared 3D path (top) and the unknown-object path (bottom)."""
    fig = plt.figure(figsize=(7.16, 2.3))
    fig.text(0.005, 0.955, "Known and unknown objects", fontsize=7, color=MUTED, style="italic")
    y1, h = 0.50, 0.42
    B = [("Point cloud", "1,024 points\n(complete object or\none camera view)", BLUE, "#eaf1fb"),
         ("DGCNN encoder", "3 EdgeConv layers\n($k$ = 20) + global\nshape code; 512\nfeatures per point", BLUE, "#eaf1fb"),
         ("Three scoring heads", "shape-only: 18 detectors\nlanguage: $s\\cos(g(h_i), t_a) + b$,\nfrozen CLIP text $t_a$\nvision-language: + image", GREEN, "#e8f5ee"),
         ("Offset calibration", "$p = \\sigma(z - \\log w_a)$\n$w_a$ = training class\nweight; no data,\nno fitting", ORANGE, "#fdf0e2"),
         ("Decision layer", "regions: $p \\geq 0.3$,\n$\\geq 20$ points; trust\nscore 0–100; checks\nC1–C3 + C4–C6", PURPLE, "#f1ecf8"),
         ("Verdict", "Trusted / Cond.\nTrusted / Not Trusted /\nInsufficient Evidence\n+ explanation", MUTED, "#f2f3f5")]
    ws = [0.128, 0.142, 0.19, 0.15, 0.16, 0.15]
    xs = [0.005]
    for w in ws[:-1]:
        xs.append(xs[-1] + w + 0.0115)
    for (t, b, c, f), x, w in zip(B, xs, ws):
        box(fig, x, y1, w, h, t, b, c, f)
    for i in range(5):
        arrow(fig, xs[i] + ws[i] + 0.002, y1 + h / 2, xs[i + 1] - 0.002, y1 + h / 2)
    # bottom row: unknown-object front end
    fig.text(xs[3] + ws[3] / 2, 0.07, "unknown objects only", fontsize=7, color=MUTED, style="italic", ha="center")
    y2, h2 = 0.02, 0.33
    C = [(0, "4 depth renders", "front, side, top, 3/4", BLUE, "#eaf1fb"),
         (1, "Local vision LLM", "Gemma 3 4B or\nQwen2.5-VL 7B:\nobject + up to 6 actions", RED, "#fbecec"),
         (2, "Words to actions", "alias map to the 18 actions;\nraw words scored directly", ORANGE, "#fdf0e2"),
         (4, "Agreement", "keep an LLM action only\nif it has a 3D region", PURPLE, "#f1ecf8")]
    for k, t, b, c, f in C:
        box(fig, xs[k], y2, ws[k], h2, t, b, c, f)
    arrow(fig, xs[0] + ws[0] + 0.002, y2 + h2 / 2, xs[1] - 0.002, y2 + h2 / 2)
    arrow(fig, xs[1] + ws[1] + 0.002, y2 + h2 / 2, xs[2] - 0.002, y2 + h2 / 2)
    arrow(fig, xs[2] + ws[2] + 0.002, y2 + h2 / 2, xs[4] - 0.002, y2 + h2 / 2)
    arrow(fig, xs[0] + ws[0] / 2, y1 - 0.004, xs[0] + ws[0] / 2, y2 + h2 + 0.004)            # cloud -> renders
    arrow(fig, xs[2] + ws[2] / 2, y2 + h2 + 0.004, xs[2] + ws[2] / 2, y1 - 0.004)            # words -> heads
    arrow(fig, xs[4] + ws[4] / 2, y1 - 0.004, xs[4] + ws[4] / 2, y2 + h2 + 0.004)            # decision -> agreement
    arrow(fig, xs[4] + ws[4] + 0.002, y2 + h2 / 2, xs[5] + ws[5] / 2, y1 - 0.004)            # agreement -> verdict
    fig.savefig(OUT / "fig2_overview.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / "fig2_overview.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def qualitative():
    panels = [(RF / "hard_sofa_0682_map.png", "(a) Sofa, called \u201carmchair\u201d: sit on, trust 50.5"),
              (RF / "demo_guitar_0176_map.png", "(b) Guitar: no 3D support, all deferred"),
              (RF / "hard_laptop_0152_map.png", "(c) Failure: laptop called \u201cbox\u201d; move")]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.75), gridspec_kw={"wspace": 0.03})
    for ax, (p, cap) in zip(axes, panels):
        im = Image.open(p)
        w, h = im.size
        ax.imshow(im.crop((0, int(h * 0.27), w, h))); ax.axis("off")
        ax.set_title(cap, fontsize=7, pad=2)
    fig.savefig(OUT / "fig5_qualitative.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / "fig5_qualitative.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def copies():
    for name in ("fig5_1_ece.png", "fig5_11_threshold_sweep.png"):
        Image.open(RF / name).save(OUT / name)


if __name__ == "__main__":
    teaser(); overview(); qualitative(); copies()
    print("ok")
