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
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10.5, "axes.spines.top": False,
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
    fig.savefig(FIG / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 3.1 system architecture
def fig_architecture():
    """Overall system architecture, drawn at print size (6.4 in wide)."""
    fig, ax = canvas(6.4, 5.4)
    T, B = 10, 9
    box(ax, 0.005, 0.80, 0.22, 0.18, "3D object", "point cloud, 1,024\npoints (full or\none view)", BLUE_L, BLUE, T, B)
    box(ax, 0.27, 0.80, 0.30, 0.18, "DGCNN backbone", "EdgeConv, k = 20\n512 features per point", BLUE_L, BLUE, T, B)
    box(ax, 0.615, 0.80, 0.38, 0.18, "Three scoring heads", "shape-only · language-grounded\n(frozen CLIP word vectors) ·\nvision-language", GREEN_L, GREEN, T, B)
    arrow(ax, 0.225, 0.89, 0.27, 0.89); arrow(ax, 0.57, 0.89, 0.615, 0.89)
    box(ax, 0.665, 0.555, 0.33, 0.19, "Offset calibration", "p = σ(z − log w), w = training\nclass weight (cap 50);\nno data, no training", ORANGE_L, ORANGE, T, B)
    box(ax, 0.31, 0.555, 0.31, 0.19, "Trust suite", "ECE, NLL, Brier,\npromise curve and gap", GREY_L, GREY, T, B)
    arrow(ax, 0.83, 0.80, 0.83, 0.745)
    arrow(ax, 0.665, 0.65, 0.62, 0.65)
    box(ax, 0.31, 0.27, 0.685, 0.235, "Decision layer (unchanged for unknown objects)",
        "candidate regions: p ≥ 0.3, connected on the 10-NN graph, ≥ 20 points\n"
        "mandatory checks: C1 input · C2 evidence · C3 hazard (no hand on a blade)\n"
        "4 factors → trust score 0–100; advisory C4–C6 → verdict + explanation", PURPLE_L, PURPLE, T, B)
    arrow(ax, 0.83, 0.555, 0.83, 0.505)
    arrow(ax, 0.465, 0.555, 0.465, 0.505)
    ax.text(0.477, 0.53, "condition reliability", fontsize=8, color=GREY, va="center")
    box(ax, 0.31, 0.02, 0.685, 0.19, "Output",
        "Trusted · Conditionally Trusted · Not Trusted · Insufficient Evidence\n→ act · confirm first · don't act · defer",
        GREY_L, GREY, T, B)
    arrow(ax, 0.6525, 0.27, 0.6525, 0.21)
    box(ax, 0.005, 0.02, 0.265, 0.72, "Unknown-object\nfront end",
        "render 4 depth views\n↓\nlocal vision LLM\n(Gemma 3 4B /\nQwen2.5-VL 7B)\n↓\nobject name +\naction words\n↓\nalias map → 18 actions;\n"
        "raw words CLIP-\nencoded\n↓\nfinal map =\nLLM ∩ 3D scan", RED_L, RED, T, B)
    arrow(ax, 0.115, 0.80, 0.115, 0.74)
    ax.plot([0.235, 0.235, 0.642], [0.74, 0.772, 0.772], color=RED, ls="--", lw=1.4)
    arrow(ax, 0.642, 0.772, 0.642, 0.80, color=RED)
    ax.text(0.45, 0.776, "action words", fontsize=8, color=RED, ha="center", va="bottom")
    arrow(ax, 0.27, 0.385, 0.31, 0.385, color=RED)
    save(fig, "fig3_1_architecture.png")


# ---------------------------------------------------------------- 3.2 unknown-object pipeline
def fig_unknown_pipeline():
    """Drawn at print size (6.4 in wide), so the font sizes below are the sizes on the page."""
    fig, ax = canvas(6.4, 4.5)
    steps = [("1 · Render", "dense points → front,\nside, top, ¾ depth views", BLUE_L, BLUE),
             ("2 · Vision LLM", "Gemma 3 4B (local):\nobject type, ≤ 6 action\nwords + rationale", RED_L, RED),
             ("3 · Words → actions", "alias table → 18 actions;\nraw words CLIP-encoded\n(open vocabulary)", ORANGE_L, ORANGE),
             ("4 · Score points", "language model: cosine\nof each point vs each\nword vector", GREEN_L, GREEN),
             ("5 · Same trust layer", "calibration, regions,\nchecks, trust score,\nverdict (unchanged)", PURPLE_L, PURPLE),
             ("6 · Affordance map", "supported actions with\n3D regions, trust score,\nexplanation", GREY_L, GREY)]
    w, gap, h = 0.31, 0.035, 0.29
    xs = [0.01 + c * (w + gap) for c in range(3)]
    pos = [(xs[0], 0.66), (xs[1], 0.66), (xs[2], 0.66), (xs[2], 0.29), (xs[1], 0.29), (xs[0], 0.29)]   # snake
    for i, ((t, b, fc, ec), (x, y)) in enumerate(zip(steps, pos)):
        box(ax, x, y, w, h, t, b, fc, ec, tsize=10.5, bsize=9.5)
    for k in (0, 1):
        arrow(ax, xs[k] + w + 0.003, 0.805, xs[k + 1] - 0.003, 0.805)            # row 1, left to right
        arrow(ax, xs[k + 1] - 0.003, 0.435, xs[k] + w + 0.003, 0.435)            # row 2, right to left
    arrow(ax, xs[2] + w / 2, 0.66, xs[2] + w / 2, 0.58)                          # 3 down to 4
    box(ax, 0.01, 0.01, 0.98, 0.19, "Scan of all 18 actions (no LLM)",
        "final map = LLM-proposed actions that the scan also supports", GREY_L, GREY, tsize=10, bsize=9.5)
    arrow(ax, xs[1] + w / 2, 0.29, xs[1] + w / 2, 0.20, style="<|-|>")
    save(fig, "fig3_2_unknown_pipeline.png")


# ---------------------------------------------------------------- 3.3 decision layer flow
def fig_decision():
    fig, ax = canvas(6.4, 3.9)
    top = [("Request", "object +\naction", GREY_L, GREY), ("C1", "input\nvalid?", RED_L, RED),
           ("Regions", "p ≥ 0.3,\nconnected,\n≥ 20 points", BLUE_L, BLUE), ("C2", "enough\nevidence?", RED_L, RED),
           ("Factors", "support, coher.,\ncorrob., cond.\nreliability", GREEN_L, GREEN)]
    bot = [("Trust", "100 × weighted\nsum (fitted)", ORANGE_L, ORANGE), ("C3", "hazard: no\nhand on blade", RED_L, RED),
           ("C4–C6", "advisory:\ncap verdict", PURPLE_L, PURPLE), ("Verdict", "+ explanation\n+ alternatives", GREY_L, GREY)]
    w, gap, h = 0.18, 0.025, 0.30
    xs = [0.005 + i * (w + gap) for i in range(5)]
    for i, (t, b, fc, ec) in enumerate(top):
        box(ax, xs[i], 0.64, w, h, t, b, fc, ec, tsize=10.5, bsize=9)
        if i:
            arrow(ax, xs[i] - gap + 0.003, 0.79, xs[i] - 0.003, 0.79)
    for i, (t, b, fc, ec) in enumerate(bot):           # right to left under the top row
        k = 4 - i
        box(ax, xs[k], 0.24, w, h, t, b, fc, ec, tsize=10.5, bsize=9)
        if i:
            arrow(ax, xs[k + 1] - 0.003, 0.39, xs[k] + w + 0.003, 0.39)
    arrow(ax, xs[4] + w / 2, 0.64, xs[4] + w / 2, 0.54)
    ax.text(0.5, 0.11, "Red = mandatory checks: a failure cannot be outweighed by a high score.",
            ha="center", fontsize=9.5, color=INK)
    ax.text(0.5, 0.03, "Fitted weights: support 0.848 · coherence 0 · corroboration 0.067 · condition 0.085",
            ha="center", fontsize=9.5, color=INK)
    save(fig, "fig3_3_decision_layer.png")


# ---------------------------------------------------------------- 3.4 language head (design principle 1)
def fig_language_head():
    fig, ax = canvas(6.4, 3.2)
    y, h = 0.22, 0.56
    box(ax, 0.005, y, 0.155, h, "Point\nfeatures", "DGCNN,\n512 per\npoint", BLUE_L, BLUE, tsize=10, bsize=9)
    box(ax, 0.2, y, 0.175, h, "Projection", "512→512→\n512→512\ninto CLIP\ntext space", GREEN_L, GREEN, tsize=10, bsize=9)
    box(ax, 0.415, y, 0.18, h, "Cosine score", "s · cos(point,\nword) + b;\nno per-action\nweights", ORANGE_L, ORANGE, tsize=10, bsize=9)
    box(ax, 0.635, y, 0.15, h, "Frozen\nCLIP text\nencoder", "5 templates,\nmean-centred", GREY_L, GREY, tsize=10, bsize=9)
    box(ax, 0.825, 0.53, 0.17, 0.45, "Trained\nwords", "“grasp”, “cut”,\n… (18 actions)", GREY_L, GREY, tsize=10, bsize=9)
    box(ax, 0.825, 0.02, 0.17, 0.45, "New words", "“strum”, “drink\nfrom”: scored\nthe same way", RED_L, RED, tsize=10, bsize=9)
    arrow(ax, 0.16, 0.5, 0.2, 0.5); arrow(ax, 0.375, 0.5, 0.415, 0.5)
    arrow(ax, 0.635, 0.5, 0.595, 0.5)
    arrow(ax, 0.825, 0.755, 0.785, 0.6); arrow(ax, 0.825, 0.245, 0.785, 0.4)
    save(fig, "fig3_4_language_head.png")


# ---------------------------------------------------------------- 3.5 pluggable strategies (design principle 2)
def fig_strategies():
    fig, ax = canvas(6.4, 3.9)
    box(ax, 0.355, 0.34, 0.29, 0.34, "Decision layer", "evaluate_request(\nobs, action, cfg):\none fixed interface,\nconfig 954bbcf91900", PURPLE_L, PURPLE, tsize=10.5, bsize=9)
    srcs = [("LLM, mapped", "alias table"), ("LLM, open vocab", "CLIP-encoded word"), ("Scan", "all 18 actions")]
    for i, (t, b) in enumerate(srcs):
        y = 0.66 - i * 0.29
        box(ax, 0.005, y, 0.27, 0.23, t, b, ORANGE_L, ORANGE, tsize=10, bsize=9)
        arrow(ax, 0.275, y + 0.115, 0.355, 0.51)
    ax.text(0.14, 0.95, "Action sources\n(interchangeable)", ha="center", va="center", fontsize=10, weight="bold", color=ORANGE)
    llms = [("ollama:gemma3:4b", "local, free"), ("ollama:qwen2.5vl:7b", "local, free"), ("gemini:<model>", "API, 20 requests/day")]
    for i, (t, b) in enumerate(llms):
        y = 0.66 - i * 0.29
        box(ax, 0.725, y, 0.27, 0.23, t, b, RED_L, RED, tsize=9.5, bsize=9)
        arrow(ax, 0.725, y + 0.115, 0.645, 0.51)
    ax.text(0.86, 0.95, "LLM backends\nLLM(spec).ask()", ha="center", va="center", fontsize=10, weight="bold", color=RED)
    ax.text(0.5, 0.17, "Every LLM answer is cached per model and\nprompt, so any result can be reproduced.",
            ha="center", va="center", fontsize=9.5, color=INK)
    save(fig, "fig3_5_strategies.png")


# ---------------------------------------------------------------- 5.x charts
def fig_ece():
    models = ["Shape-only", "Language", "Vision-language"]
    vals = {"As trained": [0.0811, 0.0877, 0.0895], "Temperature": [0.0875, 0.0972, 0.0991],
            "Offset fix (ours)": [0.0074, 0.0080, 0.0077], "Platt (fitted)": [0.0004, 0.0009, 0.0007]}
    cols = [GREY, RED, ORANGE, BLUE]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    w = 0.2
    for j, (k, v) in enumerate(vals.items()):
        xs = [i + (j - 1.5) * w for i in range(3)]
        ax.bar(xs, v, w * 0.92, label=k, color=cols[j])
        for x, y in zip(xs, v):
            ax.text(x, y + 0.0015, f"{y:.4f}" if y < 0.001 else f"{y:.3f}", ha="center", fontsize=8.5, rotation=90, va="bottom")
    ax.set_xticks(range(3)); ax.set_xticklabels(models)
    ax.set_ylabel("Calibration error (ECE)"); ax.set_ylim(0, 0.125)
    ax.legend(frameon=False, ncol=4, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, 1.13), columnspacing=1.0, handlelength=1.2)
    save(fig, "fig5_1_ece.png")


def fig_fewshot():
    k = [0, 1, 2, 5, 10, 20, 50]
    d = {"Shape-only, head": [0.100, 0.153, 0.155, 0.156, 0.148, 0.164, 0.163],
         "Shape-only, full": [0.100, 0.152, 0.163, 0.169, 0.165, 0.176, 0.173],
         "Language, head": [0.098, 0.167, 0.155, 0.190, 0.173, 0.194, 0.194],
         "Language, full": [0.098, 0.159, 0.149, 0.157, 0.163, 0.169, 0.171]}
    sty = {"Shape-only, head": (GREY, "-"), "Shape-only, full": (GREY, "--"),
           "Language, head": (GREEN, "-"), "Language, full": (GREEN, "--")}
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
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
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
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
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.6), gridspec_kw={"width_ratios": [1.2, 1]})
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
                    xytext=(0.33, 0.965) if key == "scan" else (0.005, 0.712), textcoords="data", fontsize=8,
                    color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))
    ax.set_xlabel("recall: true actions found"); ax.set_ylabel("precision when it commits")
    ax.set_ylim(0.7, 1.0); ax.set_xlim(0, 0.7)
    ax.legend(frameon=False, fontsize=8, loc="lower right", title="support level\n(size = min. points)", title_fontsize=8)
    ax.set_title("(a) agreement threshold sweep", fontsize=10)
    ax = axs[1]
    bins = ["0-19", "20-49", "50-99", "100-199", "200+"]
    kn, un = d["known"]["found_by_true_part_size"], d["found_by_true_part_size"]
    xs = range(len(bins))
    ax.bar([x - 0.2 for x in xs], [100 * kn[b]["found"] for b in bins], 0.38, color=BLUE, label="known objects")
    ax.bar([x + 0.2 for x in xs], [100 * un[b]["found"] for b in bins], 0.38, color=GREY_L, edgecolor=GREY, label="unknown objects")
    ax.set_xticks(list(xs)); ax.set_xticklabels([b.replace("-", "–") for b in bins])
    ax.set_xlabel("points in the true part (of 1,024)"); ax.set_ylabel("true actions found (%)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left"); ax.set_ylim(0, 70)
    ax.set_title("(b) small parts are the main failure", fontsize=10)
    fig.tight_layout()
    save(fig, "fig5_11_threshold_sweep.png")


# ---------------------------------------------------------------- 5.x promise curves (from the saved trust reports)
PROMISE_NAMES = {"baseline": "Shape-only", "language": "Language", "vl": "Vision-language"}
PROMISE_COLS = {"as_trained": GREY, "temperature": RED, "platt": BLUE, "offset_fix": GREEN, "offset_em_cloud": ORANGE}
PROMISE_LABELS = {"as_trained": "as trained", "temperature": "standard fix (temperature)", "platt": "Platt (fitted on data)",
                  "offset_fix": "our fix (no data)", "offset_em_cloud": "our fix + per-view frequency"}


def fig_promise(src, name):
    """Same curves as scripts/14_trust_report.py, read from its JSON and drawn at print size."""
    import json
    report = json.loads((OUT / "logs" / src).read_text())
    tags = list(report)
    fig, axes = plt.subplots(2, len(tags), figsize=(2.2 * len(tags) + 0.1, 4.9), squeeze=False)
    for j, tag in enumerate(tags):
        for i, cond in enumerate(("full_3d", "single_view_2p5d")):
            ax = axes[i, j]
            ax.plot([0, 1], [0, 1], ls="--", color=INK, lw=0.8)
            for v in PROMISE_COLS:
                pts = [(r["claimed"], r["delivered"]) for r in report[tag][cond]["trust"].get(v, {}).get("promise_curve", [])
                       if r["n"] >= 200]
                if pts:
                    x, y = zip(*pts)
                    ax.plot(x, y, "o-", color=PROMISE_COLS[v], lw=1.4, ms=2.8, label=PROMISE_LABELS[v])
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
            ax.tick_params(labelsize=9)
            ax.set_title(f"{PROMISE_NAMES[report[tag]['kind']]} — {'full 3D' if i == 0 else 'single view'}", fontsize=9.5)
            if j == 0:
                ax.set_ylabel("how often it is right", fontsize=9.5)
            if i == 1:
                ax.set_xlabel("what it claims", fontsize=9.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, name)


def crop_white(src, dst, pad=12):
    im = Image.open(src).convert("RGB")
    from PIL import ImageChops
    bg = Image.new("RGB", im.size, (255, 255, 255))
    bbox = ImageChops.difference(im, bg).getbbox()
    if bbox:
        im = im.crop((max(bbox[0] - pad, 0), max(bbox[1] - pad, 0), min(bbox[2] + pad, im.width), min(bbox[3] + pad, im.height)))
    im.save(dst)


REGEN = HERE / "regen"          # print-size re-renders (same runs, cached LLM answers; see README notes in each)


def relabel_views(src, dst, size=34):
    """The 2x2 depth render sent to the LLM, with its four tiny labels redrawn large enough to print."""
    from PIL import ImageDraw, ImageFont
    im = Image.open(src).convert("RGB")
    res = im.width // 2
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf", size)
    for vi, title in enumerate(("FRONT", "SIDE", "TOP", "3/4 VIEW")):
        ox, oy = (vi % 2) * res, (vi // 2) * res
        d.rectangle((ox + 4, oy + 2, ox + res - 4, oy + 26), fill="white")      # the original small label
        d.text((ox + 10, oy + 2), title, fill=(20, 20, 20), font=font)
    im.save(dst)


def copies():
    crop_white(REGEN / "chair/chair_sittable_full_3d_language.png", FIG / "fig5_6_chair_example.png")
    fig_promise("trust_report.json", "fig5_2_promise_curves.png")
    fig_promise("trust_report_view_last.json", "fig5_3_viewaug_promise.png")
    crop_white(OUT / "figures/clip_render_views.png", FIG / "fig4_1_clip_views.png")
    # ModelNet demo (language_base / baseline_base: never trained on knife, mug, bowl, bottle)
    crop_white(REGEN / "unknown/cup_0091/affordance_map.png", FIG / "demo_cup_0091_map.png")
    relabel_views(REGEN / "unknown/cup_0091/views.png", FIG / "demo_cup_0091_views.png")
    # harder ModelNet40 types, *_asym models (scripts/22_modelnet_hard.py)
    for name in ("sofa_0682", "laptop_0152"):
        crop_white(REGEN / f"hard/{name}/affordance_map.png", FIG / f"hard_{name}_map.png")

if __name__ == "__main__":
    fig_architecture(); fig_unknown_pipeline(); fig_decision(); fig_language_head(); fig_strategies()
    fig_ece(); fig_fewshot(); fig_bands(); fig_threshold_sweep(); copies()
    print(sorted(p.name for p in FIG.glob("*.png")))
