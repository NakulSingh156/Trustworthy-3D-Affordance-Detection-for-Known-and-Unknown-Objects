"""Figures for the final SDP report (diagrams + charts). Numbers come from the project logs
(see PROJECT_CONTEXT.md §9); run: python make_figures.py"""
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

HERE = Path(__file__).parent
FIG = HERE / "figures"
OUT = HERE.parents[1] / "outputs"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False})

INK = "#1F2937"
BLUE, BLUE_L = "#1F5A8B", "#DCE8F3"
GREEN, GREEN_L = "#1B6E45", "#DDF0E4"
ORANGE, ORANGE_L = "#B65F00", "#FBE9D3"
GREY, GREY_L = "#6B7280", "#EEF0F3"
RED, RED_L = "#A23A3A", "#F6DEDE"
PURPLE, PURPLE_L = "#5B3C88", "#E9E1F4"


def box(ax, x, y, w, h, title, body="", fc=GREY_L, ec=GREY, tsize=12, bsize=10.5):
    """Rounded box; title (bold) + body centred vertically as one block."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.015",
                                fc=fc, ec=ec, lw=1.4))
    fig_h = ax.figure.get_size_inches()[1]
    lh_t = tsize * 1.25 / 72 / fig_h            # line height in axes units
    lh_b = bsize * 1.3 / 72 / fig_h
    nt, nb = title.count("\n") + 1, (body.count("\n") + 1 if body else 0)
    total = nt * lh_t + (nb * lh_b + 0.3 * lh_b if body else 0)
    top = y + h / 2 + total / 2
    ax.text(x + w / 2, top, title, ha="center", va="top", fontsize=tsize, weight="bold", color=INK, linespacing=1.15)
    if body:
        ax.text(x + w / 2, top - nt * lh_t - 0.3 * lh_b, body, ha="center", va="top", fontsize=bsize,
                color=INK, linespacing=1.3)


def arrow(ax, x1, y1, x2, y2, color=INK, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14, lw=1.4,
                                 color=color, linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 3.1 system architecture
def fig_architecture():
    fig, ax = canvas(10, 7.2)
    box(ax, 0.01, 0.82, 0.17, 0.15, "3D object", "point cloud, 1,024 points\n(full or one view)", BLUE_L, BLUE, bsize=10)
    box(ax, 0.23, 0.82, 0.20, 0.15, "DGCNN backbone", "EdgeConv, k = 20\n512 features / point", BLUE_L, BLUE)
    arrow(ax, 0.18, 0.895, 0.23, 0.895)
    heads = [("Shape-only", "18 learned detectors"), ("Language-grounded", "match frozen CLIP word vectors"),
             ("Vision-language", "+ CLIP image features")]
    ys = [0.86, 0.73, 0.60]
    for (t, b), yy in zip(heads, ys):
        box(ax, 0.48, yy, 0.23, 0.10, t, b, GREEN_L, GREEN, tsize=11.5, bsize=10)
        arrow(ax, 0.43, 0.895, 0.48, yy + 0.05)
        arrow(ax, 0.71, yy + 0.05, 0.76, 0.85)
    box(ax, 0.76, 0.76, 0.23, 0.20, "Offset calibration", "p = σ(z − log w)\nw = pos_weight (cap 50)\nzero data, zero training",
        ORANGE_L, ORANGE)
    box(ax, 0.76, 0.46, 0.23, 0.22, "Trust suite", "ECE · per-action ECE\nNLL · Brier\npromise curve / gap\nover-promise@0.5", GREY_L, GREY)
    arrow(ax, 0.875, 0.76, 0.875, 0.68)
    box(ax, 0.32, 0.05, 0.40, 0.30, "Decision layer (unchanged for unknown objects)",
        "candidate regions (p ≥ 0.3, 10-NN, ≥ 20 points)\nC1 input · C2 evidence · C3 hazard (mandatory)\n"
        "support · coherence · corroboration ·\ncondition reliability → trust score 0–100\n"
        "C4–C6 advisory → verdict + explanation", PURPLE_L, PURPLE, tsize=11.5, bsize=10.5)
    arrow(ax, 0.79, 0.76, 0.66, 0.35, rad=-0.2)
    arrow(ax, 0.80, 0.46, 0.72, 0.30)
    box(ax, 0.77, 0.05, 0.22, 0.30, "Output", "Trusted · Conditionally\nTrusted · Not Trusted ·\nInsufficient Evidence\n→ act · confirm ·\ndon't act · defer",
        GREY_L, GREY)
    arrow(ax, 0.72, 0.20, 0.77, 0.20)
    box(ax, 0.01, 0.05, 0.25, 0.66, "Unknown-object\nfront end (new)",
        "render 4 views\n↓\nlocal vision LLM\n(Gemma 3 4B / Qwen2.5-VL 7B)\n↓\nobject name + action words\n↓\n"
        "alias map → 18 actions;\nraw words CLIP-encoded\n↓\nfinal map = LLM ∩ scan",
        RED_L, RED, bsize=10)
    arrow(ax, 0.095, 0.82, 0.095, 0.71)
    arrow(ax, 0.26, 0.50, 0.48, 0.77, ls="--", rad=-0.15)
    ax.text(0.30, 0.66, "action words", fontsize=10, color=RED, rotation=40)
    arrow(ax, 0.26, 0.20, 0.32, 0.20)
    ax.text(0.262, 0.215, "requests", fontsize=9.5, color=RED)
    save(fig, "fig3_1_architecture.png")


# ---------------------------------------------------------------- 3.2 unknown-object pipeline
def fig_unknown_pipeline():
    fig, ax = canvas(11, 4.3)
    steps = [("1 · Render", "dense points →\nfront, side, top,\n3/4 depth views", BLUE_L, BLUE),
             ("2 · Vision LLM", "Gemma 3 4B (local)\nJSON: object type,\n≤ 6 action words\n+ rationale", RED_L, RED),
             ("3 · Words → actions", "alias table → 18\ntrained actions;\nraw words CLIP-\nencoded (open vocab)", ORANGE_L, ORANGE),
             ("4 · Score points", "language-grounded\nmodel: cosine of\neach point vs each\nword vector", GREEN_L, GREEN),
             ("5 · Same trust layer", "offset calibration,\nregions, checks,\ntrust score, verdict\n(config unchanged)", PURPLE_L, PURPLE),
             ("6 · Affordance map", "supported actions\nwith 3D regions,\ntrust, explanation", GREY_L, GREY)]
    w, gap = 0.145, 0.022
    for i, (t, b, fc, ec) in enumerate(steps):
        x = 0.01 + i * (w + gap)
        box(ax, x, 0.42, w, 0.44, t, b, fc, ec, tsize=11.5, bsize=10.5)
        if i:
            arrow(ax, x - gap + 0.003, 0.64, x - 0.003, 0.64)
    box(ax, 0.345, 0.04, 0.47, 0.22, "Scan of all 18 actions (no LLM)",
        "every trained action is also run through the trust layer;\nfinal map = LLM-proposed actions that the scan supports", GREY_L, GREY, tsize=11, bsize=10.5)
    arrow(ax, 0.58, 0.42, 0.58, 0.26, style="<|-|>")
    arrow(ax, 0.815, 0.15, 0.91, 0.42)
    save(fig, "fig3_2_unknown_pipeline.png")


# ---------------------------------------------------------------- 3.3 decision layer flow
def fig_decision():
    fig, ax = canvas(10, 3.6)
    items = [("Request", "object +\naction", GREY_L, GREY), ("C1", "input\nvalid?", RED_L, RED),
             ("Regions", "p ≥ 0.3,\nconnected,\n≥ 20 pts", BLUE_L, BLUE), ("C2", "enough\nevidence?", RED_L, RED),
             ("Factors", "support, coher.,\ncorrob., cond.\nreliability", GREEN_L, GREEN),
             ("Trust", "100 × weighted\nsum (fitted)", ORANGE_L, ORANGE), ("C3", "hazard:\nno hand on\nblade", RED_L, RED),
             ("C4–C6", "advisory:\ncap verdict", PURPLE_L, PURPLE), ("Verdict", "+ explanation\n+ alternatives", GREY_L, GREY)]
    w, gap = 0.094, 0.0175
    for i, (t, b, fc, ec) in enumerate(items):
        x = 0.005 + i * (w + gap)
        box(ax, x, 0.32, w, 0.48, t, b, fc, ec, tsize=11.5, bsize=10)
        if i:
            arrow(ax, x - gap + 0.003, 0.56, x - 0.003, 0.56)
    ax.text(0.5, 0.10, "Red = mandatory checks: a failure cannot be outweighed by a high score.  "
            "Fitted weights: support 0.848 · coherence 0.000 · corroboration 0.067 · condition reliability 0.085",
            ha="center", fontsize=10.5, color=INK)
    save(fig, "fig3_3_decision_layer.png")


# ---------------------------------------------------------------- 3.4 language head (design principle 1)
def fig_language_head():
    fig, ax = canvas(10, 3.3)
    box(ax, 0.01, 0.30, 0.16, 0.45, "Point features", "DGCNN\n512-d per point", BLUE_L, BLUE)
    box(ax, 0.22, 0.30, 0.19, 0.45, "Projection", "512→512→512→512\ninto CLIP text space", GREEN_L, GREEN)
    box(ax, 0.47, 0.30, 0.21, 0.45, "Cosine score", "s · cos(point, word) + b\none scale s, one shared\nbias b — no per-action\nweights", ORANGE_L, ORANGE, bsize=10)
    box(ax, 0.47, 0.82, 0.21, 0.16, "Frozen CLIP text vectors", "", GREY_L, GREY, tsize=10.5)
    box(ax, 0.75, 0.55, 0.24, 0.43, "Trained words (18)", "“grasp”, “cut”, “pour”, …\n5 templates, averaged,\nmean-centred", GREY_L, GREY, tsize=11, bsize=10)
    box(ax, 0.75, 0.04, 0.24, 0.43, "New words (open vocab)", "“strum”, “drink from”, …\nencoded the same way\n(check: cosine 1.0000\non the 18 trained words)", RED_L, RED, tsize=11, bsize=10)
    arrow(ax, 0.17, 0.525, 0.22, 0.525); arrow(ax, 0.41, 0.525, 0.47, 0.525)
    arrow(ax, 0.75, 0.78, 0.68, 0.90); arrow(ax, 0.75, 0.25, 0.68, 0.86, rad=0.3)
    arrow(ax, 0.575, 0.82, 0.575, 0.75)
    save(fig, "fig3_4_language_head.png")


# ---------------------------------------------------------------- 3.5 pluggable strategies (design principle 2)
def fig_strategies():
    fig, ax = canvas(10, 3.8)
    box(ax, 0.36, 0.38, 0.28, 0.30, "Decision layer", "evaluate_request(obs, action, cfg)\none fixed interface,\nconfig hash 954bbcf91900", PURPLE_L, PURPLE, bsize=10)
    srcs = [("LLM, mapped", "alias table"), ("LLM, open vocab", "CLIP-encoded word"), ("Scan", "all 18 actions")]
    for i, (t, b) in enumerate(srcs):
        y = 0.70 - i * 0.30
        box(ax, 0.01, y, 0.22, 0.24, t, b, ORANGE_L, ORANGE, tsize=11, bsize=10)
        arrow(ax, 0.23, y + 0.12, 0.36, 0.53)
    ax.text(0.12, 0.97, "Action sources (interchangeable)", ha="center", fontsize=11, weight="bold", color=ORANGE)
    llms = [("ollama:gemma3:4b", "local, free"), ("ollama:qwen2.5vl:7b", "local, free"), ("gemini:<model>", "API, 20 req/day")]
    for i, (t, b) in enumerate(llms):
        y = 0.70 - i * 0.30
        box(ax, 0.77, y, 0.22, 0.24, t, b, RED_L, RED, tsize=10.5, bsize=10)
        arrow(ax, 0.77, y + 0.12, 0.64, 0.53, style="-|>")
    ax.text(0.88, 0.97, "LLM backends: LLM(spec).ask()", ha="center", fontsize=11, weight="bold", color=RED)
    ax.text(0.5, 0.18, "Every LLM answer is cached per model and prompt,\nso a result can always be reproduced.",
            ha="center", fontsize=10.5, color=INK)
    save(fig, "fig3_5_strategies.png")


# ---------------------------------------------------------------- 5.x charts
def fig_ece():
    models = ["Shape-only", "Language", "Vision-language"]
    vals = {"As trained": [0.0811, 0.0877, 0.0895], "Temperature": [0.0875, 0.0972, 0.0991],
            "Offset fix (ours)": [0.0074, 0.0080, 0.0077], "Platt (fitted)": [0.0004, 0.0009, 0.0007]}
    cols = [GREY, RED, ORANGE, BLUE]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.2
    for j, (k, v) in enumerate(vals.items()):
        xs = [i + (j - 1.5) * w for i in range(3)]
        ax.bar(xs, v, w * 0.92, label=k, color=cols[j])
        for x, y in zip(xs, v):
            ax.text(x, y + 0.0015, f"{y:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(models)
    ax.set_ylabel("Calibration error (ECE)"); ax.set_ylim(0, 0.11)
    ax.legend(frameon=False, ncol=4, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    save(fig, "fig5_1_ece.png")


def fig_fewshot():
    k = [0, 1, 2, 5, 10, 20, 50]
    d = {"Shape-only, head": [0.100, 0.153, 0.155, 0.156, 0.148, 0.164, 0.163],
         "Shape-only, full": [0.100, 0.152, 0.163, 0.169, 0.165, 0.176, 0.173],
         "Language, head": [0.098, 0.167, 0.155, 0.190, 0.173, 0.194, 0.194],
         "Language, full": [0.098, 0.159, 0.149, 0.157, 0.163, 0.169, 0.171]}
    sty = {"Shape-only, head": (GREY, "-"), "Shape-only, full": (GREY, "--"),
           "Language, head": (GREEN, "-"), "Language, full": (GREEN, "--")}
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = list(range(len(k)))
    for n, v in d.items():
        c, ls = sty[n]
        ax.plot(x, v, ls, color=c, marker="o", ms=4, lw=2 if "head" in n else 1.4, label=n)
    ax.axhline(0.196, color=BLUE, lw=1, ls=":"); ax.text(6, 0.198, "language model on known objects (0.196)", ha="right", fontsize=9.5, color=BLUE)
    ax.set_xticks(x); ax.set_xticklabels(k)
    ax.set_xlabel("examples of each new object (k)"); ax.set_ylabel("mIoU@best, new objects")
    ax.set_ylim(0.08, 0.21); ax.legend(frameon=False, fontsize=10, loc="lower right")
    save(fig, "fig5_4_fewshot.png")


def fig_bands():
    bands = ["20–40", "40–50", "50–60", "60–70"]
    test, fit, n = [28, 31, 61, 73], [26, 30, 59, 74], [1130, 4392, 1477, 154]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    xs = range(4)
    ax.bar([x - 0.18 for x in xs], fit, 0.34, color=GREY_L, edgecolor=GREY, label="fit half")
    ax.bar([x + 0.18 for x in xs], test, 0.34, color=PURPLE, label="test half")
    for x, t, m in zip(xs, test, n):
        ax.text(x + 0.18, t + 1.5, f"{t}%", ha="center", fontsize=10)
    ax.set_xticks(list(xs)); ax.set_xticklabels([f"trust {b}\n(n = {m:,})" for b, m in zip(bands, n)])
    ax.set_ylabel("regions correct (%)"); ax.set_ylim(0, 85)
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    save(fig, "fig5_5_trust_bands.png")


def fig_threshold_sweep():
    """Agreement-threshold sweep (scripts/21_agreement_threshold.py): precision vs recall for every
    (support threshold, minimum points) setting, plus how often a true action is found by part size."""
    import json
    d = json.loads((OUT / "logs/agreement_threshold_base.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    thr_col = {0.2: ORANGE, 0.25: "#D9A441", 0.3: BLUE, 0.35: PURPLE, 0.4: RED}
    for rows, key, mk, lab in ((d["sweep"], "gemma3_4b", "o", "unknown objects (Gemma 3 4B)"),
                               (d["known"]["sweep"], "scan", "s", "known objects (3D model)")):
        for t in sorted(thr_col):
            pts = [(r[key]["recall"], r[key]["precision"], r["min_points"]) for r in rows
                   if r["support_threshold"] == t and r[key]["objects_with_map"] >= 5]   # skip near-empty settings
            ax.plot([x for x, _, _ in pts], [y for _, y, _ in pts], "-", color=thr_col[t], lw=1, alpha=0.6)
            ax.scatter([x for x, _, _ in pts], [y for _, y, _ in pts], s=[12 + m * 0.9 for *_, m in pts],
                       marker=mk, color=thr_col[t], edgecolor="white", lw=0.5, zorder=3,
                       label=f"p ≥ {t}" if key == "gemma3_4b" else None)
        dflt = next(r[key] for r in rows if r["support_threshold"] == 0.3 and r["min_points"] == 20)
        ax.scatter([dflt["recall"]], [dflt["precision"]], s=180, facecolor="none", edgecolor=INK, lw=1.6, zorder=4)
        ax.annotate(f"ours (0.3, 20 points)\n{lab}", (dflt["recall"], dflt["precision"]),
                    xytext=(0.40, 0.965) if key == "scan" else (0.30, 0.745), textcoords="data", fontsize=8.5,
                    color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))
    ax.set_xlabel("recall: true actions found"); ax.set_ylabel("precision when it commits")
    ax.set_ylim(0.7, 1.0); ax.set_xlim(0, 0.7)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", title="support level\n(size = min. points)", title_fontsize=8.5)
    ax.set_title("(a) agreement threshold sweep", fontsize=11)
    ax = axs[1]
    bins = ["0-19", "20-49", "50-99", "100-199", "200+"]
    kn, un = d["known"]["found_by_true_part_size"], d["found_by_true_part_size"]
    xs = range(len(bins))
    ax.bar([x - 0.2 for x in xs], [100 * kn[b]["found"] for b in bins], 0.38, color=BLUE, label="known objects")
    ax.bar([x + 0.2 for x in xs], [100 * un[b]["found"] for b in bins], 0.38, color=GREY_L, edgecolor=GREY, label="unknown objects")
    ax.set_xticks(list(xs)); ax.set_xticklabels([b.replace("-", "–") for b in bins])
    ax.set_xlabel("points in the true part (of 1,024)"); ax.set_ylabel("true actions found by the 3D model (%)")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_ylim(0, 70)
    ax.set_title("(b) small parts are the main failure", fontsize=11)
    fig.tight_layout()
    save(fig, "fig5_11_threshold_sweep.png")


def crop_white(src, dst, pad=12):
    im = Image.open(src).convert("RGB")
    from PIL import ImageChops
    bg = Image.new("RGB", im.size, (255, 255, 255))
    bbox = ImageChops.difference(im, bg).getbbox()
    if bbox:
        im = im.crop((max(bbox[0] - pad, 0), max(bbox[1] - pad, 0), min(bbox[2] + pad, im.width), min(bbox[3] + pad, im.height)))
    im.save(dst)


def copies():
    crop_white(OUT / "figures/sample_Knife_0.png", FIG / "fig1_1_knife.png")
    shutil.copy(OUT / "figures/trust_report_promise_curves.png", FIG / "fig5_2_promise_curves.png")
    shutil.copy(OUT / "figures/trust_report_view_last_promise_curves.png", FIG / "fig5_3_viewaug_promise.png")
    crop_white(OUT / "explanations/chair_sittable_full_3d_language.png", FIG / "fig5_6_chair_example.png")
    crop_white(OUT / "figures/clip_render_views.png", FIG / "fig4_1_clip_views.png")
    # ModelNet demo (language_base / baseline_base: never trained on knife, mug, bowl, bottle)
    for name in ("cup_0091", "stool_0099", "guitar_0176", "toilet_0420", "bottle_0340", "bowl_0074"):
        crop_white(OUT / f"unknown_affordance/{name}/affordance_map.png", FIG / f"demo_{name}_map.png")
        shutil.copy(OUT / f"unknown_affordance/{name}/views.png", FIG / f"demo_{name}_views.png")
    # harder ModelNet40 types, *_asym models (scripts/22_modelnet_hard.py)
    for name in ("sofa_0682", "laptop_0152", "cup_0083"):
        src = OUT / f"modelnet_hard/{name}/affordance_map.png"
        if src.exists():
            crop_white(src, FIG / f"hard_{name}_map.png")


if __name__ == "__main__":
    fig_architecture(); fig_unknown_pipeline(); fig_decision(); fig_language_head(); fig_strategies()
    fig_ece(); fig_fewshot(); fig_bands(); fig_threshold_sweep(); copies()
    print(sorted(p.name for p in FIG.glob("*.png")))
