"""Harder, asymmetric objects from outside the dataset (final-review point 2).

ModelNet40 meshes of object types that 3D AffordanceNet does not contain at all
(airplane, car, piano, toilet, sink, ...) plus three types held out of the *_asym
models (cup = Mug, laptop, monitor = Display). There is no affordance ground truth
for these meshes, but the ModelNet40 class IS ground truth for identification, so
this measures (1) whether the local LLM names the object, and (2) what the full
pipeline does with it: which actions it keeps, with what trust and verdict, and
how often it defers.

    python scripts/22_modelnet_hard.py --per-class 4            # extract, run, summarise
    python scripts/22_modelnet_hard.py --summarise-only

Meshes are read from the local data/raw/modelnet40/ModelNet40.zip (test split,
first N files per class). Output: outputs/modelnet_hard/<object>/ and
outputs/logs/modelnet_hard.json.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "data/raw/modelnet40/ModelNet40.zip"
MESH = ROOT / "data/raw/modelnet40/hard"
OUT = ROOT / "outputs/modelnet_hard"
# class -> words that count as a correct identification
CLASSES = {
    "airplane": ("airplane", "aeroplane", "plane", "jet", "aircraft"),
    "car": ("car", "automobile", "vehicle", "sedan", "truck", "van", "jeep", "suv"),
    "guitar": ("guitar", "bass", "ukulele"),
    "piano": ("piano", "keyboard", "grand piano"),
    "toilet": ("toilet", "commode"),
    "sink": ("sink", "basin", "washbasin"),
    "bathtub": ("bathtub", "bath", "tub"),
    "lamp": ("lamp", "light"),
    "radio": ("radio", "speaker", "stereo", "boombox"),
    "range_hood": ("range hood", "hood", "extractor", "vent", "chimney"),
    "person": ("person", "human", "man", "woman", "figure", "statue", "mannequin"),
    "stairs": ("stairs", "staircase", "steps", "stair", "ladder"),
    "sofa": ("sofa", "couch", "settee", "loveseat"),
    "bench": ("bench",),
    "desk": ("desk", "table", "workstation"),
    "cup": ("cup", "mug", "teacup"),
    "laptop": ("laptop", "notebook", "computer"),
    "monitor": ("monitor", "display", "screen", "television", "tv"),
}
HELD_IN_ASYM = {"cup", "laptop", "monitor"}


def extract(per_class: int) -> list[Path]:
    MESH.mkdir(parents=True, exist_ok=True)
    out = []
    with zipfile.ZipFile(ZIP) as z:
        names = sorted(n for n in z.namelist() if re.match(r"ModelNet40/[a-z_]+/test/.*\.off$", n))
        for c in CLASSES:
            for n in [n for n in names if n.split("/")[1] == c][:per_class]:
                dst = MESH / Path(n).name
                if not dst.exists():
                    dst.write_bytes(z.read(n))
                out.append(dst)
    return out


def identified(cls: str, said: str | None) -> bool:
    s = re.sub(r"[^a-z ]", " ", (said or "").lower())
    return any(re.search(rf"\b{re.escape(w)}s?\b", s) for w in CLASSES[cls])


def summarise() -> dict:
    rows = []
    for run in sorted(OUT.iterdir()):
        sp = run / "summary.json"
        if not sp.exists():
            continue
        s = json.loads(sp.read_text())
        cls = re.sub(r"_\d+$", "", run.name)
        rows.append({"object": run.name, "class": cls, "llm_object": s["llm_object"],
                     "identified": identified(cls, s["llm_object"]),
                     "proposed": [a["llm_action"] for a in s["llm_actions"]],
                     "kept": [(i["label"], round(i["trust"], 1), i["verdict"]) for i in s["supported"]
                              if i["source"] == "mapped"],
                     "deferred": s.get("deferred", []),
                     "scan_without_llm": s["scan_supported_without_llm"]})
    per_class = {}
    for c in CLASSES:
        r = [x for x in rows if x["class"] == c]
        if r:
            per_class[c] = {"n": len(r), "identified": sum(x["identified"] for x in r),
                            "with_map": sum(bool(x["kept"]) for x in r),
                            "names": Counter(x["llm_object"] for x in r).most_common(3)}
    kept = [k for x in rows for k in x["kept"]]
    rep = {"objects": len(rows),
           "identified": sum(x["identified"] for x in rows) / max(len(rows), 1),
           "identified_novel_types": (lambda r: sum(x["identified"] for x in r) / max(len(r), 1))(
               [x for x in rows if x["class"] not in HELD_IN_ASYM]),
           "objects_with_map": sum(bool(x["kept"]) for x in rows),
           "actions_proposed": sum(len(x["proposed"]) for x in rows),
           "actions_kept": len(kept), "verdicts": dict(Counter(k[2] for k in kept)),
           "kept_action_counts": dict(Counter(k[0] for k in kept).most_common()),
           "per_class": per_class, "rows": rows}
    p = ROOT / "outputs/logs/modelnet_hard.json"
    p.write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1))
    print(f"[saved] {p}")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=4)
    ap.add_argument("--llm", default="ollama:gemma3:4b")
    ap.add_argument("--model-tag", default="language_asym")
    ap.add_argument("--reference-tag", default="baseline_asym")
    ap.add_argument("--summarise-only", action="store_true")
    args = ap.parse_args()
    if not args.summarise_only:
        files = extract(args.per_class)
        print(f"{len(files)} meshes from {len(CLASSES)} classes", flush=True)
        for n, f in enumerate(files):
            if (OUT / f.stem / "summary.json").exists():
                continue
            r = subprocess.run([sys.executable, str(ROOT / "scripts/18_unknown_affordance.py"), str(f), "--up", "z",
                                "--llm", args.llm, "--model-tag", args.model_tag,
                                "--reference-tag", args.reference_tag, "--out-dir", str(OUT)],
                               capture_output=True, text=True)
            print(f"  [{n + 1}/{len(files)}] {f.stem}: {'ok' if r.returncode == 0 else 'FAILED ' + r.stderr[-300:]}",
                  flush=True)
    summarise()


if __name__ == "__main__":
    main()
