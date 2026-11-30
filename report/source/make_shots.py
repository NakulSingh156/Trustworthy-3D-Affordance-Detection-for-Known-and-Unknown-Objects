"""Terminal-style 'screenshots' for Appendix A, rendered from real outputs."""
import json, subprocess, textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
HERE = Path(__file__).parent; FIG = HERE / "figures"; SO = HERE.parents[1]
PY = "python"
SCR = Path(__file__).resolve().parent      # cup_run.txt: captured output of scripts/18 on cup_0091
font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 22)

def shot(lines, path, title, width=84):     # 84 characters a line: ~8.5 pt when printed at full text width
    out = []
    for l in lines:
        out += textwrap.wrap(l, width, replace_whitespace=False, drop_whitespace=False, subsequent_indent="    ") or [""]
    lh = 30; W = 14 * width + 60; H = lh * len(out) + 90
    im = Image.new("RGB", (W, H), (30, 33, 39)); d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W, 44), fill=(52, 56, 64))
    for i, c in enumerate([(237, 106, 94), (245, 191, 79), (98, 197, 84)]):
        d.ellipse((18 + i * 28, 13, 36 + i * 28, 31), fill=c)
    d.text((120, 10), title, fill=(200, 205, 212), font=font)
    for i, l in enumerate(out):
        col = (152, 195, 121) if l.startswith(("$", "VERDICT", "[saved]")) or " passed" in l else (220, 223, 228)
        if "PASS" in l: col = (152, 195, 121)
        if "FAIL" in l: col = (229, 192, 123)
        d.text((24, 60 + i * lh), l, fill=col, font=font)
    im.save(path)

run = (SCR / "cup_run.txt").read_text().splitlines()
shot(["$ python scripts/18_unknown_affordance.py data/raw/modelnet40/demo/cup_0091.off --up z --llm ollama:gemma3:4b"] + run[:12] + ["    ..."] + run[-8:],
     FIG / "shot_unknown_run.png", "unknown-object module — cup_0091 (ModelNet40)")
ans = json.loads((SO / "outputs/unknown_affordance/cup_0091/llm/gemma3_4b/answer.json").read_text())
resp = json.dumps(ans["response"], indent=2, ensure_ascii=False).splitlines()
shot([f"model: {ans['llm_model']}   render: {ans['render']}   latency: {ans['seconds']} s", ""] + resp[:34],
     FIG / "shot_llm_answer.png", "cached LLM answer — outputs/unknown_affordance/cup_0091/llm/gemma3_4b/answer.json")
ex = (SO / "outputs/unknown_affordance/cup_0091/explanations.txt").read_text().splitlines()
shot([l for l in ex[2:30] if not l.startswith("=")], FIG / "shot_explanation.png", "decision-layer explanation — pour on the unseen cup")
t = subprocess.run([PY, "-m", "pytest", "tests/", "-v", "-p", "no:warnings", "--junitxml=outputs/logs/pytest_report.xml"], cwd=SO, capture_output=True, text=True).stdout.splitlines()
import re as _re
_short = lambda l: _re.sub(r"\s*\[\s*\d+%\]\s*$", "", l.replace("tests/", "")).replace("test_modules.py::", "modules::").replace("test_trust_decision.py::", "decision::")
shot(["$ python -m pytest tests/ -v"] + [_short(l) for l in t if "PASSED" in l or "passed" in l],
     FIG / "shot_tests.png", "unit and integration tests (pytest)")
print("ok")
