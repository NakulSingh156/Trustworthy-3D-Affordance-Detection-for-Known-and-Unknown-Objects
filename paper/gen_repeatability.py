"""Writes repeatability.tex (macros used in paper.tex) from outputs/logs/llm_repeatability_*.json."""
import json
from pathlib import Path

LOGS = Path(__file__).resolve().parents[1] / "outputs" / "logs"
g = json.loads((LOGS / "llm_repeatability_gemma3_4b.json").read_text())
q = json.loads((LOGS / "llm_repeatability_qwen2.5vl_7b.json").read_text())


def part(r, name):
    n = r["objects"]
    k = round(r["identical_text"] * n)
    t = round(r["same_object_type"] * n)
    m = round(r["same_mapped_actions"] * n)
    if k == n:
        return f"with {name}, all {n} answers were byte-identical to the cached ones"
    return (f"with {name}, {k} of {n} answers were byte-identical, {t} named the same object type and {m} proposed "
            f"the same trained actions (mean Jaccard {r['mean_jaccard_mapped']:.2f})")


text = (part(g, "Gemma") + "; " + part(q, "Qwen") + ". With a fixed seed on the same hardware and software the "
        "local LLM step is therefore repeatable; this is not guaranteed across machines or model versions, which is "
        "why the answers themselves are cached and released.")
text = text[0].upper() + text[1:]
(Path(__file__).parent / "repeatability.tex").write_text(
    f"\\newcommand{{\\REPN}}{{{g['objects']}}}\n\\newcommand{{\\REPNQ}}{{{q['objects']}}}\n\\newcommand{{\\REPTEXT}}{{{text}}}\n")
print(text)
