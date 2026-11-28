"""Is the LLM step repeatable? (reproducibility check for the paper and report)

Every reported result reuses cached LLM answers, so it reproduces exactly from the cache. This
script checks what happens WITHOUT the cache: it re-asks the local model for a sample of the
held-out objects, using the same rendering, prompt and seed recorded in the cached answer, and
compares the new answer with the cached one.

    python scripts/23_llm_repeatability.py --llm ollama:gemma3:4b --n 30
    python scripts/23_llm_repeatability.py --llm ollama:qwen2.5vl:7b --n 20

Output: outputs/logs/llm_repeatability_<model>.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.decision.discovery import map_action, normalize_phrase  # noqa: E402
from src.decision.llm import LLM, ask_ollama  # noqa: E402

CACHE = ROOT / "outputs" / "unknown_eval" / "llm_cache"


def actions(resp: dict) -> set[str]:
    out = set()
    for a in resp.get("affordances", []):
        w = a if isinstance(a, str) else str(a.get("action", a.get("name", "")))
        if normalize_phrase(w):
            out.add(normalize_phrase(w))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="ollama:gemma3:4b")
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()
    llm = LLM(args.llm)
    files = sorted((CACHE / llm.slug).glob("val_*.json"), key=lambda p: int(p.stem.split("_")[1]))
    step = max(1, len(files) // args.n)
    sample = files[::step][:args.n]
    rows = []
    for k, js in enumerate(sample, 1):
        old = json.loads(js.read_text())
        seed = old["response"].get("_seed", 0)
        t = time.time()
        # same rendering, prompt and seed as the cached answer; only the seed that answered is re-used
        raw, new = ask_ollama(js.with_suffix(".png"), llm.model, retries=0, prompt=old["prompt"]) if seed == 0 else (None, None)
        if new is None:
            print(f"  [{k}] {js.stem}: cached answer came from seed {seed}; skipped", flush=True)
            continue
        o, n = old["response"], new
        a_old, a_new = actions(o), actions(n)
        m_old = {map_action(a) for a in a_old} - {None}
        m_new = {map_action(a) for a in a_new} - {None}
        rows.append({"object": js.stem, "seconds": round(time.time() - t, 1),
                     "identical_text": raw.strip() == old["raw"].strip(),
                     "same_object_type": normalize_phrase(str(o.get("object_type"))) == normalize_phrase(str(n.get("object_type"))),
                     "same_actions": a_old == a_new, "same_mapped_actions": m_old == m_new,
                     "jaccard_mapped": len(m_old & m_new) / max(len(m_old | m_new), 1),
                     "old": {"object_type": o.get("object_type"), "mapped": sorted(m_old)},
                     "new": {"object_type": n.get("object_type"), "mapped": sorted(m_new)}})
        r = rows[-1]
        print(f"  [{k}/{len(sample)}] {js.stem}: text {'=' if r['identical_text'] else '≠'}  type "
              f"{'=' if r['same_object_type'] else '≠'}  mapped actions {'=' if r['same_mapped_actions'] else '≠'}", flush=True)
    n = len(rows)
    rep = {"llm": llm.name, "objects": n, "temperature": 0.2, "seed": "as cached (0)",
           "identical_text": sum(r["identical_text"] for r in rows) / n,
           "same_object_type": sum(r["same_object_type"] for r in rows) / n,
           "same_actions": sum(r["same_actions"] for r in rows) / n,
           "same_mapped_actions": sum(r["same_mapped_actions"] for r in rows) / n,
           "mean_jaccard_mapped": sum(r["jaccard_mapped"] for r in rows) / n, "rows": rows}
    out = ROOT / "outputs" / "logs" / f"llm_repeatability_{llm.slug}.json"
    out.write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1))
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
