"""Pilot: which Gemini model should identify unknown objects?

Sends the same rendered unknown objects (2 per held-out type) to several Gemini
models in parallel and records latency, failures and whether the object was
named correctly. Results: outputs/logs/llm_model_pilot.json / .log. Answers are
cached per model under outputs/unknown_eval/pilot/<model>/.

Usage:  python scripts/20_llm_model_pilot.py --models gemini-3.8-flash gemini-3.5-flash ...
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.data.dataset import AffordanceDataset  # noqa: E402
from src.decision.llm import api_key, ask, render_preview  # noqa: E402

ev = __import__("19_unknown_eval")
OUT = ROOT / "outputs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--per-type", type=int, default=2)
    args = ap.parse_args()
    key = api_key()
    ds = AffordanceDataset("val", num_points=1024, include_categories=ev.HELD)
    picks, seen = [], {}
    for i in range(len(ds)):
        c = ds.categories[i]
        if seen.get(c, 0) < args.per_type:
            seen[c] = seen.get(c, 0) + 1
            picks.append(i)
    objs = []
    for i in picks:                      # same points/render the evaluation uses (fresh dataset, same order)
        pass
    ds = AffordanceDataset("val", num_points=1024, include_categories=ev.HELD)
    items = {}
    for i in range(len(ds)):
        it = ds[i]
        if i in picks:
            name = f"val_{int(ds.index[i])}"
            png = OUT / "unknown_eval" / "pilot" / f"{name}.png"
            render_preview(it["xyz"].numpy(), png)
            items[name] = (it["category"], png)

    def run(model, name):
        cat, png = items[name]
        cache = OUT / "unknown_eval" / "pilot" / model / f"{name}.json"
        if cache.exists():
            return json.loads(cache.read_text())
        t = time.time()
        try:
            raw, parsed = ask(png, model, key, retries=2)
            rec = {"model": model, "object": name, "category": cat, "secs": time.time() - t,
                   "object_type": parsed.get("object_type"), "actions": [a.get("action") for a in parsed["affordances"]
                                                                          if isinstance(a, dict)], "error": None}
        except Exception as e:
            rec = {"model": model, "object": name, "category": cat, "secs": time.time() - t, "error": str(e)[:200]}
        rec["identified"] = bool(rec.get("object_type")) and ev.identified(cat, rec.get("object_type"))
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rec, indent=2))
        return rec

    jobs = [(m, n) for m in args.models for n in items]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda mn: run(*mn), jobs))
    summary = {}
    for m in args.models:
        rs = [r for r in results if r["model"] == m]
        ok = [r for r in rs if not r["error"]]
        summary[m] = {"answered": f"{len(ok)}/{len(rs)}", "identified": f"{sum(r['identified'] for r in rs)}/{len(rs)}",
                      "median_secs": float(np.median([r["secs"] for r in ok])) if ok else None,
                      "names": [(r["category"], r.get("object_type")) for r in rs]}
    (OUT / "logs" / "llm_model_pilot.json").write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    for m, s in summary.items():
        print(f"{m:24s} answered {s['answered']}  identified {s['identified']}  median {s['median_secs']}s")
        print("    ", s["names"])


if __name__ == "__main__":
    main()
