"""New report figures (29 Nov 2026, guide feedback): a layer-level network architecture and more
visual results. All drawn from the trained checkpoints, the validation split and the saved unknown-object
runs; no new training and no new numbers in the text.

    python make_visual_results.py      # -> figures/fig3_0_network.png, fig6_known_gallery.png, fig6_unknown_gallery.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
SO = HERE.parents[1]
sys.path.insert(0, str(SO))
from src.data.constants import AFFORDANCES, AFFORDANCE_DISPLAY  # noqa: E402
from src.models.load import load_model  # noqa: E402
from src.utils.trust import offset_fix  # noqa: E402

FIG = HERE / "figures"
OUT = SO / "outputs"
PROC = SO / "data" / "processed"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8})
INK, MUTED, FAINT = "#1f2430", "#6b7280", "#DDE3E9"
BLUE, GREEN, ORANGE, PURPLE, RED = "#2a5d9f", "#1a7a4c", "#c2610c", "#5b3f8f", "#a33b3b"
HEAT = LinearSegmentedColormap.from_list("heat", [FAINT, "#f3c27a", ORANGE, "#7a2400"])
PF = np.load(OUT / "pos_fraction_train.npy")
W = np.clip((1 - PF) / np.maximum(PF, 1e-6), 1.0, 50.0)


def project(xyz, az=-60, el=20):
    a, e = np.radians(az), np.radians(el)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    p = xyz @ (rx @ ry).T
    return p, np.argsort(p[:, 2])          # far first, near drawn on top


def cloud(ax, xyz, values=None, colors=None, s=3.0, az=-60, el=20):
    p, o = project(xyz, az, el)
    if colors is not None:
        c = np.asarray(colors, dtype=object)[o]
        ax.scatter(p[o, 0], p[o, 1], c=list(c), s=s, linewidths=0)
    elif values is None:
        ax.scatter(p[o, 0], p[o, 1], c="#8a94a3", s=s, linewidths=0)
    else:
        ax.scatter(p[o, 0], p[o, 1], c=values[o], cmap=HEAT, vmin=0, vmax=1, s=s, linewidths=0)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)


# --------------------------------------------------------------------------------------------- data
VAL = json.loads((PROC / "val" / "meta.json").read_text())
PV = json.loads((PROC / "partial_val" / "meta.json").read_text())
VC = np.load(PROC / "val" / "coords.npy", mmap_mode="r")
VL_ = np.load(PROC / "val" / "labels.npy", mmap_mode="r")
PC = np.load(PROC / "partial_val" / "coords.npy", mmap_mode="r")
PL = np.load(PROC / "partial_val" / "labels.npy", mmap_mode="r")


def unit(x):
    x = x - x.mean(0)
    return (x / np.linalg.norm(x, axis=1).max()).astype(np.float32)


def sample(coords, labels, j, n=1024, seed=0):
    x, y = np.asarray(coords[j], np.float32), np.asarray(labels[j], np.float32)
    sel = np.random.default_rng(seed).choice(len(x), n, replace=len(x) < n)
    return unit(x[sel]), y[sel]


def pick(category, action, min_frac=0.04):
    """First validation object of this type whose labels mark the action on >= min_frac of its points
    (the first such object, not the best-looking one)."""
    a = AFFORDANCES.index(action)
    for j, c in enumerate(VAL["categories"]):
        if c == category and float((np.asarray(VL_[j][:, a]) >= 0.5).mean()) >= min_frac:
            return j
    raise ValueError(category, action)


MODELS = {}


def model(tag, kind):
    if tag not in MODELS:
        MODELS[tag] = load_model(tag, kind)[0].eval()
    return MODELS[tag]


@torch.no_grad()
def logits(tag, kind, xyz):
    return model(tag, kind)(torch.from_numpy(xyz[None])).numpy()


KG = 1.25      # gallery text scale
KN = 1.3       # network diagram text scale (prints at full text width)
# ----------------------------------------------------------------------------- network architecture
def slab(ax, x, y, w, h, fc, ec, depth=1.2, label=None, sub=None, fs=6.6 * KN):
    """A tensor drawn as a slab with a little depth."""
    ax.add_patch(Polygon([(x, y + h), (x + depth, y + h + depth), (x + w + depth, y + h + depth), (x + w, y + h)],
                         closed=True, fc=ec, ec=ec, lw=0.6, alpha=0.35))
    ax.add_patch(Polygon([(x + w, y), (x + w + depth, y + depth), (x + w + depth, y + h + depth), (x + w, y + h)],
                         closed=True, fc=ec, ec=ec, lw=0.6, alpha=0.55))
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=0.8))
    if label:
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs, color=INK)
    if sub:
        ax.text(x + w / 2 + depth / 2, y - 1.0, sub, ha="center", va="top", fontsize=5.8 * KN, color=MUTED)


def rbox(ax, x, y, w, h, text, fc, ec, fs=6.6 * KN, weight="normal", ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=0.8,
                                ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, weight=weight,
            linespacing=1.2)


def arr(ax, x0, y0, x1, y1, color=INK, ls="-", rad=0.0, lw=0.8):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, lw=lw, color=color,
                                 ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def depth_views(ax, xyz):
    """The 4 cameras of the vision-language model, drawn as depth-shaded point renders (2 x 2)."""
    cams = [(0, 0), (90, 0), (180, 0), (45, 30)]
    for k, (az, el) in enumerate(cams):
        p, o = project(xyz, az, el)
        ox, oy = (k % 2) * 2.3, -(k // 2) * 2.3
        d = (p[:, 2] - p[:, 2].min()) / max(np.ptp(p[:, 2]), 1e-6)
        ax.scatter(p[o, 0] + ox, p[o, 1] + oy, c=1 - d[o], cmap="Greys", vmin=-0.3, vmax=1.2, s=0.25, linewidths=0)
        ax.add_patch(Rectangle((ox - 1.1, oy - 1.1), 2.2, 2.2, fc="none", ec=FAINT, lw=0.5))
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.2, 3.5); ax.set_ylim(-3.5, 1.2)


def fig_network():
    j = pick("Chair", "sittable")
    xyz, _ = sample(VC, VL_, j)
    p = offset_fix(logits("language_fix", "language", xyz), W)[0]

    fig = plt.figure(figsize=(7.2, 4.7))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 65); ax.axis("off")
    X = lambda x: x / 100
    Y = lambda y: y / 65

    # ------------------------------------------------------------------ input
    ia = fig.add_axes([X(0.3), Y(45.0), X(9.2), Y(14.0)]); cloud(ia, xyz, s=0.9)
    ax.text(5.0, 44.5, "Input: $N\\times3$\n($N = 1{,}024$)", ha="center", va="top", fontsize=6.2 * KN)

    # ------------------------------------------------------------------ encoder
    ax.add_patch(FancyBboxPatch((11.0, 41.0), 63.5, 23.0, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc="#f4f8fd", ec=BLUE, lw=0.9))
    ax.text(12.0, 63.4, "Shared DGCNN encoder", fontsize=7.2 * KN, weight="bold", color=BLUE, va="top")
    yc = 51.0                                      # centre line of the encoder row
    arr(ax, 9.8, yc, 12.4, yc)
    rbox(ax, 12.8, yc - 3.0, 6.8, 6.0, "$k$-NN\ngraph\n$k = 20$", "#ffffff", BLUE, fs=5.8 * KN)
    xs, ws = [22.2, 28.0, 33.8], (64, 64, 128)
    ax.text(28.6, yc + 5.6, "3 × EdgeConv", ha="center", va="bottom", fontsize=5.8 * KN)
    prev = 19.9
    for x, c in zip(xs, ws):
        h = 7.0 if c == 64 else 11.0
        slab(ax, x, yc - h / 2, 3.0, h, "#dbe8f7", BLUE, sub=f"$N\\times{c}$")
        arr(ax, prev, yc, x - 0.2, yc)
        prev = x + 4.3
    slab(ax, 40.4, yc - 5.5, 2.4, 11.0, "#c9dbf2", BLUE, sub="$N\\times256$")
    ax.text(42.0, yc + 7.6, "concat\nall three", ha="center", va="bottom", fontsize=5.8 * KN, linespacing=1.1)
    arr(ax, prev, yc, 40.2, yc)
    rbox(ax, 46.0, yc + 2.6, 7.6, 4.6, "Conv1d 512\n+ max-pool", "#ffffff", BLUE, fs=5.6 * KN)
    arr(ax, 44.2, yc + 3.0, 45.8, yc + 4.4)
    slab(ax, 55.4, yc + 3.4, 2.8, 2.8, "#b7cdea", BLUE, depth=0.9)
    ax.text(56.8, yc + 7.6, "global\nshape code", ha="center", va="bottom", fontsize=5.6 * KN, linespacing=1.1)
    arr(ax, 53.9, yc + 4.8, 55.2, yc + 4.8)
    rbox(ax, 61.0, yc - 4.4, 5.0, 6.0, "MLP\n512, 512", "#ffffff", BLUE, fs=5.6 * KN)
    arr(ax, 44.2, yc - 1.4, 60.8, yc - 1.4)
    arr(ax, 57.4, yc + 3.2, 60.8, yc + 0.4, rad=0.25)
    ax.text(52.0, yc - 2.4, "concat; global code copied\nto every point ($N\\times768$)", ha="center", va="top",
            fontsize=5.4 * KN, color=MUTED, linespacing=1.15)
    slab(ax, 68.2, yc - 7.0, 2.6, 14.0, "#9fbde4", BLUE, sub="$N\\times512$")
    ax.text(69.6, yc + 8.4, "point\nfeature $h_i$", ha="center", va="bottom", fontsize=5.8 * KN, linespacing=1.1)
    arr(ax, 66.3, yc - 1.4, 68.0, yc - 1.4)

    # EdgeConv inset
    ax.add_patch(FancyBboxPatch((77.0, 45.0), 22.3, 18.6, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc="#ffffff", ec=MUTED, lw=0.7, ls="--"))
    ax.text(78.0, 63.0, "Inside one EdgeConv layer", fontsize=6.8 * KN, weight="bold", va="top")
    c0 = np.array([82.6, 53.6])
    t = np.linspace(0, 2 * np.pi, 7, endpoint=False) + 0.3
    nb = c0 + np.c_[np.cos(t) * 3.6, np.sin(t) * 4.6] * (1 + 0.15 * np.sin(3 * t))[:, None]
    for q in nb:
        ax.plot([c0[0], q[0]], [c0[1], q[1]], color=BLUE, lw=0.6, zorder=2)
        ax.scatter(*q, s=7, color="#8a94a3", zorder=3)
    ax.scatter(*c0, s=16, color=ORANGE, zorder=4)
    ax.text(c0[0] + 0.6, c0[1] - 1.6, "$x_i$", fontsize=6.4 * KN)
    ax.text(nb[1][0] + 0.5, nb[1][1] + 0.3, "$x_j$", fontsize=6.2 * KN)
    ax.text(87.7, 54.0, "for each of the $k$\nneighbours $j$:\n$[\\,x_i,\; x_j - x_i\\,]$\n→ shared MLP\n"
            "→ max over $j$", fontsize=5.9 * KN, va="center", linespacing=1.25)
    ax.text(88.1, 45.8, "graph rebuilt in feature space\nafter every layer", fontsize=5.3 * KN, color=MUTED, ha="center", linespacing=1.1)

    # ------------------------------------------------------------------ heads (left to right)
    bus = 11.8
    ax.plot([71.0, 72.9, 72.9, bus, bus], [yc - 1.4, yc - 1.4, 39.4, 39.4, 10.6], color=INK, lw=0.8)
    ax.text(40.0, 38.0, "$h_i$ to each head", fontsize=5.6 * KN, color=MUTED, ha="center")
    zx = 68.0                                       # x of the logit slabs

    def head(y0, h, title):
        ax.add_patch(FancyBboxPatch((13.6, y0), 60.6, h, boxstyle="round,pad=0.2,rounding_size=1.0",
                                    fc="#eef7f2", ec=GREEN, lw=0.7))
        ax.text(14.4, y0 + h - 0.5, title, fontsize=6.8 * KN, weight="bold", color=GREEN, va="top")

    def zslab(y):
        slab(ax, zx, y - 1.6, 4.2, 3.2, "#cfe8da", GREEN, depth=0.7, label="$N\\times18$", fs=5.4 * KN)

    # (a) shape-only
    y = 33.0
    head(29.8, 7.6, "(a) Shape-only")
    arr(ax, bus, y, 31.8, y)
    rbox(ax, 30.0, y - 1.8, 16.5, 3.6, "Conv1d 512 → 256 → 18", "#ffffff", GREEN, fs=5.8 * KN)
    ax.text(57.0, y - 1.9, "cannot score a new word", fontsize=5.5 * KN, color=MUTED,
            ha="center", va="center", linespacing=1.15)
    arr(ax, 46.7, y, zx - 0.2, y)
    zslab(y)

    # (b) language-grounded
    y = 23.6
    head(15.2, 13.0, "(b) Language-grounded")
    arr(ax, bus, y, 20.8, y)
    rbox(ax, 21.0, y - 2.2, 11.0, 4.4, "MLP 512, 512, 512\n→ unit vector $g(h_i)$", "#ffffff", GREEN, fs=5.5 * KN)
    arr(ax, 32.2, y, 43.8, y)
    rbox(ax, 44.0, y - 2.2, 17.4, 4.4, "$z_{ia} = s\\,\\cos(g(h_i),\\,t_a) + b$\n"
         "no per-action weights", "#ffffff", GREEN, fs=5.7 * KN)
    rbox(ax, 21.0, 15.8, 20.0, 4.4, "Frozen CLIP text encoder\n(5 templates) → $t_a$",
         "#ffffff", MUTED, fs=5.3 * KN)
    arr(ax, 41.2, 18.1, 46.0, y - 2.4, rad=0.2)
    ax.text(51.4, 17.0, "any new word can be scored", fontsize=5.4 * KN, color=ORANGE, style="italic", ha="center")
    arr(ax, 61.6, y, zx - 0.2, y)
    zslab(y)

    # (c) vision-language
    y = 10.6
    head(0.6, 13.0, "(c) Vision-language")
    va = fig.add_axes([X(15.0), Y(2.6), X(5.6), Y(7.6)]); depth_views(va, xyz)
    ax.text(17.8, 1.0, "4 depth renders", fontsize=5.0 * KN, color=MUTED, ha="center", va="bottom")
    arr(ax, 21.6, 5.0, 23.4, 5.0)
    rbox(ax, 23.6, 3.2, 11.6, 3.6, "Frozen CLIP image\nencoder (dense)", "#ffffff", MUTED, fs=5.3 * KN)
    arr(ax, 35.4, 5.0, 37.0, 5.0)
    rbox(ax, 36.8, 3.2, 12.4, 3.6, "back-project to\nvisible points → 256", "#ffffff", GREEN, fs=5.3 * KN)
    arr(ax, 49.4, 5.0, 51.8, y - 2.4, rad=0.25)
    arr(ax, bus, y, 49.1, y)
    rbox(ax, 49.3, y - 2.2, 13.2, 4.4, "concat → MLP → cos,\nscored as in (b)", "#ffffff", GREEN, fs=5.5 * KN)
    arr(ax, 62.7, y, zx - 0.2, y)
    zslab(y)

    # ------------------------------------------------------------------ calibration and output
    ax.add_patch(FancyBboxPatch((77.4, 25.2), 21.8, 13.6, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc="#fdf0e2", ec=ORANGE, lw=0.9))
    ax.text(88.3, 38.2, "Offset calibration", fontsize=7.2 * KN, weight="bold", color=ORANGE, ha="center", va="top")
    ax.text(88.3, 30.6, "$p_{ia} = \\sigma(z_{ia} - \\log w_a)$\n$w_a$ = training class weight\n"
            "(cap 50); no data, no fitting", fontsize=6.0 * KN, ha="center", va="center", linespacing=1.35)
    for yy in (33.0, 23.6, 10.6):
        ax.add_patch(FancyArrowPatch((zx + 5.1, yy), (77.2, 31.0), arrowstyle="-|>", mutation_scale=6, lw=0.7,
                                     color=INK, shrinkA=0, shrinkB=0))
    arr(ax, 88.3, 24.8, 88.3, 22.2)
    oa = fig.add_axes([X(80.8), Y(5.2), X(15.0), Y(16.4)])
    cloud(oa, xyz, values=p[:, AFFORDANCES.index("sittable")], s=1.0)
    ax.text(88.3, 4.6, "Output: $N\\times18$ probabilities\n(shown: sit on)  → decision layer", ha="center",
            va="top", fontsize=5.8 * KN, linespacing=1.2)
    fig.savefig(FIG / "fig3_0_network.png", dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- known-object gallery
CASES = [("Mug", "grasp"), ("Knife", "cut"), ("Chair", "sittable"), ("Bottle", "pourable"), ("Earphone", "listen"),
         ("Laptop", "displaY")]


def fig_known_gallery(cases=None, out="fig6_known_gallery.png"):
    global CASES
    if cases:
        CASES = cases
    cols = ["Ground truth", "Shape-only", "Language\n(raw, $\\sigma(z)$)", "Language\n(calibrated)",
            "Vision-language\n(calibrated)", "Language, one\ncamera view"]
    fig, axes = plt.subplots(len(CASES), len(cols), figsize=(7.0, 1.02 * len(CASES) + 0.4),
                             gridspec_kw={"wspace": 0.0, "hspace": 0.04})
    rows = []
    for r, (cat, act) in enumerate(CASES):
        a = AFFORDANCES.index(act)
        j = pick(cat, act)
        xyz, y = sample(VC, VL_, j)
        zb = logits("baseline_fix", "baseline", xyz); zl = logits("language_fix", "language", xyz)
        zv = logits("vl_fix", "vl", xyz)
        sig = 1 / (1 + np.exp(-zl[0, :, a]))
        maps = [y[:, a], offset_fix(zb, W)[0, :, a], sig, offset_fix(zl, W)[0, :, a], offset_fix(zv, W)[0, :, a]]
        pv = [i for i, v in enumerate(PV["view_of"]) if v == j]
        # the partial view (of the 4) that keeps the most labelled points for this action
        best = max(pv, key=lambda i: float((np.asarray(PL[i][:, a]) >= 0.5).sum()))
        xp, yp = sample(PC, PL, best)
        # keep the partial cloud in the same frame as the full one (centre/scale of the full shape)
        full = np.asarray(VC[j], np.float32); c0 = full.mean(0); s0 = np.linalg.norm(full - c0, axis=1).max()
        xp = ((np.asarray(PC[best], np.float32)[np.random.default_rng(0).choice(len(PC[best]), 1024)] - c0) / s0
              ).astype(np.float32)
        pp = offset_fix(logits("language_fix", "language", unit(xp)), W)[0, :, a]
        for c, m in enumerate(maps + [pp]):
            cloud(axes[r, c], xp if c == 5 else xyz, values=m, s=1.3)
        axes[r, 0].text(-1.25, 0.0, f"{cat}\n{AFFORDANCE_DISPLAY[act]}", ha="right", va="center", fontsize=7.4 * KG,
                        transform=axes[r, 0].transData)
        gt = y[:, a] >= 0.5
        rows.append({"category": cat, "action": act, "val_index": j, "shape_id": VAL["shape_ids"][j],
                     "gt_points": int(gt.sum()),
                     "mean_p_on_gt_lang_cal": float(maps[3][gt].mean()), "mean_p_off_gt_lang_cal": float(maps[3][~gt].mean()),
                     "mean_p_off_gt_lang_raw": float(sig[~gt].mean())})
    for c, t in enumerate(cols):
        axes[0, c].set_title(t, fontsize=7.4 * KG, pad=2)
    fig.subplots_adjust(bottom=0.075 if len(CASES) > 4 else 0.11)
    cax = fig.add_axes([0.35, 0.06 if len(CASES) > 4 else 0.05, 0.36, 0.009 if len(CASES) > 4 else 0.013])
    sm = plt.cm.ScalarMappable(cmap=HEAT, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal"); cb.ax.tick_params(labelsize=6.5 * KG, length=2)
    cb.set_label("probability that the point affords the action (ground truth: label)", fontsize=6.8 * KG)
    cb.outline.set_linewidth(0.4)
    fig.savefig(FIG / out, dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    if out == "fig6_known_gallery.png":     # the compact paper version does not overwrite the log
        (OUT / "logs" / "report_known_gallery.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r)


# ------------------------------------------------------------------------- unknown-object gallery
UNKNOWN = ["cup_0091", "bowl_0074", "bottle_0340", "vase_0480", "stool_0099", "toilet_0420", "guitar_0176",
           "laptop_0168"]
ACOL = {"pour": ORANGE, "contain": BLUE, "wrap grasp": PURPLE, "grasp": PURPLE, "sit on": GREEN, "support": RED}


def regions(name):
    """Rebuild the exact supported regions of a saved run (same points, cached LLM answer, same models and
    trust configuration as scripts/18_unknown_affordance.py), so they can be drawn in one style."""
    from src.decision.config import load_config
    from src.decision.discovery import discover, parse_llm
    from src.models.open_vocab import OpenVocabEncoder, score_words
    run = OUT / "unknown_affordance" / name
    s = json.loads((run / "summary.json").read_text())
    xyz = np.load(run / "points.npy").astype(np.float32)
    rec = json.loads(next((run / "llm").glob("*/answer.json")).read_text())
    llm = rec["response"] if "response" in rec else rec
    lang, ref = model(s["checkpoints"][0], "language"), model(s["checkpoints"][1], "baseline")
    with torch.no_grad():
        x = torch.from_numpy(xyz[None])
        p18, r18 = offset_fix(lang(x).numpy(), W)[0], offset_fix(ref(x).numpy(), W)[0]
    words = [r["llm_action"] for r in parse_llm(llm)]
    global ENC
    if "ENC" not in globals():
        ENC = OpenVocabEncoder()
    lw = score_words(lang, xyz, ENC.encode(words)) if words else None
    res = discover(xyz, p18, r18, lw, llm, load_config(), model="language", ref_model="baseline", view="full_3d",
                   object_type=llm.get("object_type"), seen_in_training=False, keep_records=True, meta={})
    out = {}
    for r in res["llm_actions"]:
        m = r.get("mapped_result")
        if m and m["supported"]:
            lab = AFFORDANCE_DISPLAY[r.get("resolved_to") or r["mapped_to"]]
            out.setdefault(lab, (m["region_points"], m["trust_score"]))
    kept = {i["label"]: i for i in s["supported"]}
    regs = [(lab, out[lab][0], kept[lab]["trust"]) for lab in kept if lab in out]
    assert all(len(pts) == kept[lab]["n_points"] for lab, pts, _ in regs), name   # same regions as the saved run
    return xyz, s, regs


def fig_unknown_gallery():
    n = len(UNKNOWN)
    fig, axes = plt.subplots(2, n, figsize=(7.2, 2.75), gridspec_kw={"wspace": 0.04, "hspace": 0.0,
                                                                      "height_ratios": [1, 1.0]})
    for c, name in enumerate(UNKNOWN):
        xyz, s, regs = regions(name)
        v = Image.open(OUT / "unknown_affordance" / name / "views.png")
        w, h = v.size
        axes[0, c].imshow(v.crop((w // 2 + 10, h // 2 + 22, w - 10, h - 10))); axes[0, c].axis("off")
        axes[0, c].set_title(f"{name.split('_')[0]}\n“{s['llm_object'].lower()}”",
                             fontsize=6.6 * KG, pad=2)
        col = np.full(len(xyz), FAINT, dtype=object)
        for k, (lab, pts, _) in enumerate(regs):
            col[pts] = ACOL.get(lab, INK)
        # draw supported regions in order so small regions stay visible on top
        cloud(axes[1, c], xyz, colors=col, s=1.5)
        y = -1.12
        for k, (lab, pts, t) in enumerate(regs):
            axes[1, c].text(0, y, f"{lab} {t:.0f}", color=ACOL.get(lab, INK), fontsize=6.2 * KG, ha="center",
                            va="top", transform=axes[1, c].transData); y -= 0.36
        if s["deferred"]:
            d = ", ".join(s["deferred"][:4]) + ("…" if len(s["deferred"]) > 4 else "")
            if not regs:
                axes[1, c].text(0, y, "no 3D support:\nall deferred", color=MUTED, fontsize=6.0 * KG, ha="center",
                                va="top", transform=axes[1, c].transData)
    axes[0, 0].text(-0.08, 0.5, "what the LLM\nsaw (its answer\nin quotes)", transform=axes[0, 0].transAxes, ha="right", va="center",
                    fontsize=6.8 * KG, color=MUTED)
    axes[1, 0].text(-0.08, 0.6, "kept actions\n(trust score)", transform=axes[1, 0].transAxes, ha="right",
                    va="center", fontsize=6.8 * KG, color=MUTED)
    fig.savefig(FIG / "fig6_unknown_gallery.png", dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------------ asymmetric hold-out gallery
ASYM_HELD = ["Mug", "Scissors", "Faucet", "Laptop", "Display", "Microwave"]
ASYM_PICK = ["val_1339", "val_2212", "val_348", "val_277", "val_1088", "val_341"]   # see fig_asym_gallery docstring
ACT_COL = {"contain": "#2a5d9f", "pourable": "#c2610c", "wrap_grasp": "#5b3f8f", "grasp": "#0f8b8d",
           "sittable": "#1a7a4c", "support": "#8c564b", "move": "#d4a017", "displaY": "#d6458f", "press": "#555555",
           "openable": "#9467bd", "cut": "#17becf", "stab": "#7a7a00", "layable": "#e377c2", "listen": "#ff7f0e"}


def fig_asym_gallery():
    """Six objects of the asymmetric hold-out set (types never seen by the *_asym models), with Qwen2.5-VL 7B.
    For each type, the first validation object whose outcome is the most frequent one for that type in
    outputs/logs/unknown_eval_asym_full_3d_qwen2_5vl_7b_vocab.json. The pipeline is rerun exactly as in
    scripts/19_unknown_eval.py (same sampling order, cached LLM answer, models, config) and checked against
    the saved per-object results before anything is drawn."""
    from src.data.dataset import AffordanceDataset
    from src.decision.config import load_config
    from src.decision.discovery import discover, parse_llm
    from src.models.open_vocab import OpenVocabEncoder, score_words
    saved = {o["row"]: o for o in json.loads((OUT / "logs" / "unknown_eval_asym_full_3d_qwen2_5vl_7b_vocab.json")
                                              .read_text())["objects"]}
    ds = AffordanceDataset("val", num_points=1024, include_categories=ASYM_HELD)
    lang, ref = model("language_asym", "language"), model("baseline_asym", "baseline")
    enc, cfg = OpenVocabEncoder(), load_config()
    cache = OUT / "unknown_eval" / "llm_cache" / "qwen2.5vl_7b"
    got = {}
    for i in range(len(ds)):                       # same order as the evaluation, so the same 1,024 points
        it = ds[i]
        name = f"val_{int(ds.index[i])}"
        if name not in ASYM_PICK:
            continue
        xyz, gt = it["xyz"].numpy(), it["label"].numpy()
        answer = json.loads((cache / f"{name}.json").read_text())["response"]
        with torch.no_grad():
            x = torch.from_numpy(xyz[None])
            p18, r18 = offset_fix(lang(x).numpy(), W)[0], offset_fix(ref(x).numpy(), W)[0]
        words = [r["llm_action"] for r in parse_llm(answer)]
        lw = score_words(lang, xyz, enc.encode(words)) if words else None
        res = discover(xyz, p18, r18, lw, answer, cfg, model="language", ref_model="baseline", view="full_3d",
                       object_type=answer.get("object_type"), seen_in_training=False, meta={})
        sv = saved[name]
        scan = {a: res["scan"][a]["region_points"] for a in res["scan_supported"]}
        final = {f["action"]: f["region_points"] for f in res["final_map"]}
        assert sorted(scan) == sv["scan"] and sorted(final) == sorted(sv["final"]), (name, scan.keys(), sv)
        got[name] = dict(xyz=xyz, gt=gt, cat=it["category"], llm=answer.get("object_type"), truth=sv["truth"],
                         scan=scan, final=final)
    fig, axes = plt.subplots(3, len(ASYM_PICK), figsize=(7.2, 4.3), gridspec_kw={"wspace": 0.02, "hspace": 0.55})
    rows = ["Ground truth", "3D model alone", "After LLM agreement"]
    for c, name in enumerate(ASYM_PICK):
        g = got[name]
        disp = lambda a: AFFORDANCE_DISPLAY[a]
        # row 0: ground truth, one colour per true action (largest first so small parts stay visible)
        col = np.full(len(g["xyz"]), FAINT, dtype=object)
        for a in sorted(g["truth"], key=lambda a: -(g["gt"][:, AFFORDANCES.index(a)] >= 0.5).sum()):
            col[g["gt"][:, AFFORDANCES.index(a)] >= 0.5] = ACT_COL.get(a, INK)
        cloud(axes[0, c], g["xyz"], colors=col, s=1.0)
        axes[0, c].set_title(f"{g['cat']}\nLLM: \u201c{g['llm'].lower()}\u201d", fontsize=6.8 * KG, pad=2)
        for r, regs in ((1, g["scan"]), (2, g["final"])):
            col = np.full(len(g["xyz"]), FAINT, dtype=object)
            for a, pts in sorted(regs.items(), key=lambda kv: -len(kv[1])):
                col[pts] = ACT_COL.get(a, INK)
            cloud(axes[r, c], g["xyz"], colors=col, s=1.0)
        # labels under each panel
        def lines(ax, items, mark):
            y = -1.16
            if not items:
                ax.text(0, y, "nothing marked", fontsize=5.6 * KG, color=MUTED, ha="center", va="top"); return
            for a in items:
                ok = a in g["truth"]
                if mark:
                    ax.text(-0.5, y, r"$\checkmark$" if ok else r"$\times$", fontsize=6.4 * KG, ha="center", va="top",
                            color=GREEN if ok else RED, weight="bold")
                    ax.text(-0.34, y, disp(a), fontsize=6.0 * KG, ha="left", va="top", color=ACT_COL.get(a, INK))
                else:
                    ax.text(0, y, disp(a), fontsize=6.0 * KG, ha="center", va="top", color=ACT_COL.get(a, INK))
                y -= 0.3
        lines(axes[0, c], g["truth"], False)
        lines(axes[1, c], sorted(g["scan"]), True)
        lines(axes[2, c], sorted(g["final"]), True)
    fig.text(0.5, 0.005, r"$\checkmark$ true action of the object    $\times$ wrong action    (one colour per action; "
             "Qwen2.5-VL 7B; 3D models never trained on these six types)", ha="center", fontsize=6.2 * KG,
             color=MUTED)
    for r, t in enumerate(rows):
        axes[r, 0].text(-0.12, 0.5, t, transform=axes[r, 0].transAxes, rotation=90, ha="center", va="center",
                        fontsize=7.0 * KG, weight="bold", color=MUTED)
    fig.savefig(FIG / "fig6_asym_gallery.png", dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    for n in ASYM_PICK:
        print(n, got[n]["cat"], got[n]["llm"], "truth", got[n]["truth"], "scan", sorted(got[n]["scan"]),
              "final", sorted(got[n]["final"]))


# ------------------------------------------------------------------------------- dataset samples
DATA_CASES = [("Mug", "grasp"), ("Knife", "cut"), ("Chair", "sittable"), ("Bottle", "pourable"), ("Earphone", "listen"),
              ("Laptop", "displaY"), ("Scissors", "cut")]


def fig_dataset_samples():
    """3D AffordanceNet as the models see it: the first validation object of seven types with every labelled
    action (label >= 0.5) in its own colour, plus one real single-camera view."""
    n = len(DATA_CASES) + 1
    fig, axes = plt.subplots(1, n, figsize=(7.2, 1.75), gridspec_kw={"wspace": 0.02})
    for c, (cat, act) in enumerate(DATA_CASES):
        j = pick(cat, act)
        xyz, y = sample(VC, VL_, j)
        acts = [a for a in AFFORDANCES if (y[:, AFFORDANCES.index(a)] >= 0.5).mean() >= 0.005]
        col = np.full(len(xyz), FAINT, dtype=object)
        for a in sorted(acts, key=lambda a: -(y[:, AFFORDANCES.index(a)] >= 0.5).sum()):
            col[y[:, AFFORDANCES.index(a)] >= 0.5] = ACT_COL.get(a, INK)
        cloud(axes[c], xyz, colors=col, s=0.9)
        axes[c].set_title(cat, fontsize=7.2, pad=1)
        yy = -1.14
        for a in acts[:5]:
            axes[c].text(0, yy, AFFORDANCE_DISPLAY[a], fontsize=5.8, color=ACT_COL.get(a, INK), ha="center", va="top")
            yy -= 0.27
    # one real single-camera view of the chair, coloured the same way
    j = pick("Chair", "sittable")
    pv = [i for i, v in enumerate(PV["view_of"]) if v == j]
    best = max(pv, key=lambda i: float((np.asarray(PL[i][:, AFFORDANCES.index("sittable")]) >= 0.5).sum()))
    full = np.asarray(VC[j], np.float32); c0 = full.mean(0); s0 = np.linalg.norm(full - c0, axis=1).max()
    sel = np.random.default_rng(0).choice(len(PC[best]), 1024)
    xp = ((np.asarray(PC[best], np.float32)[sel] - c0) / s0).astype(np.float32)
    yp = np.asarray(PL[best], np.float32)[sel]
    acts = [a for a in AFFORDANCES if (yp[:, AFFORDANCES.index(a)] >= 0.5).mean() >= 0.005]
    col = np.full(len(xp), FAINT, dtype=object)
    for a in sorted(acts, key=lambda a: -(yp[:, AFFORDANCES.index(a)] >= 0.5).sum()):
        col[yp[:, AFFORDANCES.index(a)] >= 0.5] = ACT_COL.get(a, INK)
    cloud(axes[-1], xp, colors=col, s=0.9)
    axes[-1].set_title("Chair, one\ncamera view", fontsize=7.2, pad=1)
    yy = -1.14
    for a in acts[:5]:
        axes[-1].text(0, yy, AFFORDANCE_DISPLAY[a], fontsize=5.8, color=ACT_COL.get(a, INK), ha="center", va="top")
        yy -= 0.27
    fig.savefig(FIG / "fig_dataset_samples.png", dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["network", "known", "unknown", "asym", "dataset"]
    torch.set_grad_enabled(False)
    if "network" in which:
        fig_network()
    if "known" in which:
        fig_known_gallery()
    if "known4" in which:        # compact version for the paper
        fig_known_gallery([("Mug", "grasp"), ("Knife", "cut"), ("Chair", "sittable"), ("Bottle", "pourable")],
                          "fig6_known_gallery_4.png")
    if "unknown" in which:
        fig_unknown_gallery()
    if "asym" in which:
        fig_asym_gallery()
    if "dataset" in which:
        fig_dataset_samples()
    print("ok")
