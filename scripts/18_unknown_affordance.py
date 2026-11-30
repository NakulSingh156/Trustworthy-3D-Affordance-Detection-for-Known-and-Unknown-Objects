"""Affordance discovery for ONE unknown object, end to end — the demo.

Pipeline (Review 3, slide 31):
  1. load a 3D object (mesh or point cloud) -> 1,024 points, unit sphere, y up
  2. render three depth views -> a vision LLM identifies the object and proposes actions
  3. the LLM's words are (a) mapped onto the 18 trained actions and (b) CLIP-encoded
     and scored directly by the language-grounded model (open vocabulary)
  4. every trained action is also scanned without the LLM (reference)
  5. the existing, unchanged trust layer judges every candidate region
  6. output: summary.json, one explanation per action, one affordance-map figure

Inputs: .off / .obj meshes (points are sampled uniformly over the surface, area
weighted), ASCII .ply, or .npy [N, >=3]. ModelNet40 meshes are z-up; our models
are y-up — pass --up z for them.

Usage (from second-opinion/; local Ollama model by default, no API key needed):
    python scripts/18_unknown_affordance.py data/raw/modelnet40/demo/guitar_0176.off --up z
    python scripts/18_unknown_affordance.py object.off --llm gemini:gemini-3.8-flash
    python scripts/18_unknown_affordance.py object.npy --llm-json saved_answer.json    # offline
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.constants import AFFORDANCES, AFFORDANCE_DISPLAY  # noqa: E402
from src.decision.config import config_hash, load_config  # noqa: E402
from src.decision.discovery import discover, normalize_phrase, parse_llm  # noqa: E402
from src.decision.explain import to_text  # noqa: E402
from src.decision.llm import LLM, cached_ask, render_preview  # noqa: E402
from src.models.load import load_model  # noqa: E402
from src.models.open_vocab import OpenVocabEncoder, score_words  # noqa: E402
from src.utils.trust import offset_fix  # noqa: E402

OUT = ROOT / "outputs"


# ------------------------------------------------------------------ input
def _read_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices [V, 3] and triangle faces [F, 3] from OFF or OBJ."""
    lines = [l.split("#", 1)[0].strip() for l in path.read_text(errors="replace").splitlines()]
    lines = [l for l in lines if l]
    if path.suffix.lower() == ".off":
        head = lines[0]
        if not head.startswith("OFF"):
            raise ValueError("OFF file must start with OFF")
        rest = head[3:].split()                     # ModelNet sometimes writes 'OFF<counts>' on one line
        counts, body = (rest, lines[1:]) if len(rest) >= 3 else (lines[1].split(), lines[2:])
        nv, nf = int(counts[0]), int(counts[1])
        v = np.array([list(map(float, l.split()[:3])) for l in body[:nv]], dtype=np.float64)
        faces = []
        for l in body[nv:nv + nf]:
            idx = list(map(int, l.split()))[1:]
            faces += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]   # fan triangulation
        return v, np.array(faces, dtype=np.int64)
    v, faces = [], []
    for l in lines:
        if l.startswith("v "):
            v.append(list(map(float, l.split()[1:4])))
        elif l.startswith("f "):
            idx = [int(t.split("/")[0]) - 1 for t in l.split()[1:]]
            faces += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.array(v, dtype=np.float64), np.array(faces, dtype=np.int64)


def sample_surface(v: np.ndarray, f: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """n points uniformly over the mesh surface (area-weighted triangles, uniform barycentrics)."""
    tri = v[f]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    pick = rng.choice(len(f), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    t = tri[pick]
    return ((1 - s)[:, None] * t[:, 0] + (s * (1 - r2))[:, None] * t[:, 1] + (s * r2)[:, None] * t[:, 2]).astype(np.float32)


def load_object(path: Path, n: int, up: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    suf = path.suffix.lower()
    if suf in (".off", ".obj"):
        v, f = _read_mesh(path)
        xyz = sample_surface(v, f, n, rng) if len(f) else v[rng.choice(len(v), n, replace=len(v) < n)]
    elif suf == ".npy":
        a = np.load(path)[:, :3]
        xyz = a[rng.choice(len(a), n, replace=len(a) < n)]
    elif suf == ".ply":
        lines = path.read_text(errors="replace").splitlines()
        end = lines.index("end_header")
        nv = int(next(l for l in lines if l.startswith("element vertex")).split()[-1])
        a = np.array([list(map(float, l.split()[:3])) for l in lines[end + 1:end + 1 + nv]])
        xyz = a[rng.choice(len(a), n, replace=len(a) < n)]
    else:
        raise ValueError("input must be .off, .obj, ASCII .ply or .npy")
    xyz = np.asarray(xyz, dtype=np.float32)
    if up == "z":                                   # z-up (ModelNet) -> y-up (3D AffordanceNet)
        xyz = xyz[:, [0, 2, 1]] * np.array([1, 1, -1], dtype=np.float32)
    xyz = xyz - xyz.mean(0)
    return (xyz / max(float(np.linalg.norm(xyz, axis=1).max()), 1e-6)).astype(np.float32)


# ------------------------------------------------------------------ figure
def map_figure(xyz: np.ndarray, items: list[dict], title: str, sub: str, path: Path, deferred: list | None = None) -> None:
    """One panel per supported action (region coloured by verdict), plus a panel listing the LLM's
    proposals that found no 3D support (Insufficient Evidence)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import textwrap as _tw
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10})
    deferred = deferred or []
    n = max(1, len(items)) + (1 if deferred else 0)
    # drawn near print size (about 6.5-7 in wide), so these font sizes are what a printed page shows
    fig, axes = plt.subplots(1, n, figsize=(max(1.75 * n, 5.2), 3.3), squeeze=False)
    a, e = np.radians(-60), np.radians(20)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    p = xyz @ (rx @ ry).T
    o = np.argsort(-p[:, 2])
    col = {"Trusted": "#15703F", "Conditionally Trusted": "#C46A00", "Not Trusted": "#B23B3B"}
    panels = (items or [None]) + (["deferred"] if deferred else [])
    for ax, it in zip(axes[0], panels):
        ax.set_aspect("equal"); ax.axis("off")
        if it == "deferred":
            ax.text(0.5, 0.5, "Proposed by the LLM,\nno 3D support:\n\n" + "\n".join(deferred)
                    + "\n\n→ Insufficient\nEvidence (not drawn)", ha="center", va="center", fontsize=10,
                    color="#7D8894", transform=ax.transAxes)
            continue
        c = np.full(len(xyz), "#DDE3E9", dtype=object)
        if it and it["points"]:
            c[it["points"]] = col.get(it["verdict"], "#1B5C8A")
        ax.scatter(p[o, 0], p[o, 1], c=list(c[o]), s=2.5, linewidths=0)
        if it:
            note = ("\n" + _tw.fill(it["note"], 27)) if it.get("note") else ""
            ax.set_title(f"{it['label']}\ntrust {it['trust']:.1f}\n{it['verdict']}{note}", fontsize=10,
                         color=col.get(it["verdict"], "#1F2933"))
        else:
            ax.set_title("no action supported", fontsize=10)
    fig.suptitle(f"{title}\n" + _tw.fill(sub, int(fig.get_size_inches()[0] * 13)), fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("object", type=Path)
    ap.add_argument("--up", choices=["y", "z"], default="y", help="up axis of the input (ModelNet40: z)")
    ap.add_argument("--model-tag", default="language_base",
                    help="language_base / baseline_base never saw Knife, Mug, Bowl or Bottle in training")
    ap.add_argument("--reference-tag", default="baseline_base")
    ap.add_argument("--view", choices=["full_3d", "single_view"], default="full_3d")
    ap.add_argument("--llm", default="ollama:gemma3:4b", help="ollama:<model> (local) or gemini:<model>")
    ap.add_argument("--llm-json", type=Path, help="saved answer {object_type, summary, affordances[]} (offline)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-dir", type=Path, default=OUT / "unknown_affordance")
    args = ap.parse_args()

    src = args.object.expanduser().resolve()
    run = args.out_dir / src.stem
    run.mkdir(parents=True, exist_ok=True)
    dense = load_object(src, 8192, args.up, args.seed)            # for the LLM's picture
    pick = np.random.default_rng(args.seed).choice(len(dense), 1024, replace=False)
    xyz = dense[pick] - dense[pick].mean(0)                         # the 1,024 points the models score
    xyz = (xyz / max(float(np.linalg.norm(xyz, axis=1).max()), 1e-6)).astype(np.float32)
    np.save(run / "points.npy", xyz)
    render_preview(dense, run / "views.png")

    if args.llm_json:
        saved = json.loads(args.llm_json.read_text())
        if "response" in saved:                     # a full cached record from an earlier run
            llm, llm_model = saved["response"], saved.get("llm_model", "LLM") + " — saved answer"
        else:
            llm, llm_model = saved, "saved answer (offline)"
    else:
        rec = cached_ask(dense, run / "llm", "answer", LLM(args.llm))
        llm, llm_model = rec["response"], rec["llm_model"]

    cfg = load_config()
    pf = np.load(OUT / "pos_fraction_train.npy")
    w = np.clip((1 - pf) / np.maximum(pf, 1e-6), 1.0, 50.0)
    lang, _ = load_model(args.model_tag, "language")
    ref, _ = load_model(args.reference_tag, "baseline")
    with torch.no_grad():
        x = torch.from_numpy(xyz[None])
        p18 = offset_fix(lang.eval()(x).numpy(), w)[0]
        r18 = offset_fix(ref.eval()(x).numpy(), w)[0]
    words = [r["llm_action"] for r in parse_llm(llm)]
    enc = OpenVocabEncoder()
    lw = score_words(lang, xyz, enc.encode(words)) if words else None
    res = discover(xyz, p18, r18, lw, llm, cfg, model="language", ref_model="baseline", view=args.view,
                   object_type=llm.get("object_type"), seen_in_training=False, keep_records=True,
                   meta={"source": str(src), "llm_model": llm_model})

    items, texts, deferred = [], [], []
    for r in res["llm_actions"]:
        m, ov = r.get("mapped_result"), r.get("open_vocab_result")
        m_ok, ov_ok = bool(m and m["supported"]), bool(ov and ov["supported"])
        if m_ok:
            label = AFFORDANCE_DISPLAY[r.get("resolved_to") or r["mapped_to"]]
            if any(i["label"] == label for i in items):
                continue
            agree = ""
            if ov_ok:
                a_, b_ = set(m["region_points"]), set(ov["region_points"])
                agree = f"raw word agrees, IoU {len(a_ & b_) / max(len(a_ | b_), 1):.2f}"
            if r.get("resolved_to") and r["resolved_to"] != r["mapped_to"]:
                agree = f"LLM said '{r['llm_action']}' → {AFFORDANCE_DISPLAY[r['resolved_to']]} (grasp family)"
            items.append({"label": label, "source": "mapped", "llm_word": r["llm_action"], "trust": m["trust_score"],
                          "verdict": m["verdict"], "points": m["region_points"], "note": agree})
            texts.append(f"### {label} (LLM said '{r['llm_action']}': {r['rationale']})\n\n" + to_text(m["record"]))
        elif ov_ok:
            label = f"“{r['llm_action']}”"
            if any(i["label"] == label for i in items):
                continue
            items.append({"label": label, "source": "open vocabulary", "llm_word": r["llm_action"],
                          "trust": ov["trust_score"], "verdict": ov["verdict"], "points": ov["region_points"],
                          "note": "new word, scored directly"})
            texts.append(f"### {label} (open vocabulary; LLM said '{r['llm_action']}': {r['rationale']})\n\n"
                         + to_text(ov["record"]))
        elif r["llm_action"] not in deferred:
            deferred.append(r["llm_action"])
    title = f"Unknown object: {src.stem}  →  {llm_model.split(' (')[0]}: “{llm.get('object_type')}”"
    import textwrap
    sub = textwrap.shorten(llm.get("summary", "") or "", 120, placeholder="…")
    map_figure(xyz, items, title, sub, run / "affordance_map.png", deferred)
    (run / "explanations.txt").write_text("\n\n".join(texts) if texts else "No proposed action was supported.\n")
    summary = {"input": str(src), "up_axis": args.up, "llm_model": llm_model, "llm_object": llm.get("object_type"),
               "llm_summary": llm.get("summary"),
               "llm_actions": [{k: v for k, v in r.items() if k not in ("mapped_result", "open_vocab_result")}
                               for r in res["llm_actions"]],
               "supported": [{k: v for k, v in i.items() if k != "points"} | {"n_points": len(i["points"])} for i in items],
               "deferred": deferred,
               "scan_supported_without_llm": res["scan_supported"],
               "trust_config_hash": config_hash(cfg), "checkpoints": [args.model_tag, args.reference_tag],
               "note": "object type unseen in training → verdicts capped at Conditionally Trusted (C5); "
                       + res["open_vocab_note"]}
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("llm_object", "supported", "scan_supported_without_llm")}, indent=2))
    print(f"[saved] {run}/ (views.png, affordance_map.png, explanations.txt, summary.json)")


if __name__ == "__main__":
    main()
