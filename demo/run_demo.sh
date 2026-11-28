#!/bin/bash
# Live end-to-end demo: unknown 3D object -> local LLM -> 3D affordance map -> trust verdicts.
#
#   bash demo/run_demo.sh cup_0091              # an object from data/raw/modelnet40/demo or demo_extra
#   bash demo/run_demo.sh path/to/object.off    # any .off/.obj/.ply/.npy
#   bash demo/run_demo.sh bottle_0340 ollama:qwen2.5vl:7b
#   OFFLINE=1 bash demo/run_demo.sh cup_0091    # no LLM call: reuse the saved answer from the report run
#
# Every run writes to a fresh folder, so the LLM is asked live (nothing cached).
# Needs the Ollama app running (`ollama list` should show gemma3:4b).
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
OBJ=${1:?usage: bash demo/run_demo.sh <object name or path> [llm]}
LLM=${2:-ollama:gemma3:4b}
UP=y
if [ ! -f "$OBJ" ]; then
    for d in data/raw/modelnet40/demo data/raw/modelnet40/demo_extra; do
        [ -f "$d/$OBJ.off" ] && OBJ="$d/$OBJ.off" && break
    done
fi
[ -f "$OBJ" ] || { echo "object not found: $OBJ"; exit 1; }
case "$OBJ" in *modelnet40*) UP=z ;; esac              # ModelNet40 meshes are z-up
NAME=$(basename "${OBJ%.*}")
OUT=outputs/live_demo/$(date +%Y%m%d_%H%M%S)
RUN=$OUT/$NAME; mkdir -p "$OUT"

bar() { printf '\n\033[1;34m== %s\033[0m\n' "$1"; }

bar "STEP 1 · Unknown object: $NAME  (from ModelNet40; models: language_base / baseline_base, trained WITHOUT knife, mug, bowl, bottle)"
echo "input: $OBJ"

EXTRA=()
if [ -n "$OFFLINE" ]; then
    ANS=$(find outputs/unknown_affordance/$NAME/llm -name answer.json 2>/dev/null | head -1)
    [ -n "$ANS" ] || { echo "no saved answer for $NAME; run without OFFLINE=1"; exit 1; }
    EXTRA=(--llm-json "$ANS")
    bar "STEP 2-3 · Offline: using the saved LLM answer ($ANS)"
else
    bar "STEP 2-3 · Rendering 4 views and asking $LLM (live, ~8-20 s)..."
    ollama list >/dev/null 2>&1 || { echo "Ollama is not running: open the Ollama app first, or use OFFLINE=1"; exit 1; }
fi

T0=$(date +%s)
$PY scripts/18_unknown_affordance.py "$OBJ" --up $UP --llm "$LLM" --out-dir "$OUT" "${EXTRA[@]}" > "$OUT.log" 2>&1 \
    || { cat "$OUT.log"; exit 1; }
T1=$(date +%s)

[ -n "$NO_OPEN" ] || open "$RUN/views.png" 2>/dev/null || true
bar "What the LLM answered"
$PY - "$RUN" <<'EOF'
import json, sys, pathlib
run = pathlib.Path(sys.argv[1])
s = json.loads((run / "summary.json").read_text())
print(f"  model : {s['llm_model']}")
print(f"  object: {s['llm_object']}")
print(f"  why   : {s.get('llm_summary') or ''}")
for a in s["llm_actions"]:
    m = a.get("mapped_to") or "— (outside the 18 trained actions)"
    print(f"   • {a['llm_action']:<14} → {m:<12} {a.get('rationale', '')[:70]}")
EOF

bar "STEP 4-5 · 3D grounding + the unchanged trust layer"
$PY - "$RUN" <<'EOF'
import json, sys, pathlib
run = pathlib.Path(sys.argv[1])
s = json.loads((run / "summary.json").read_text())
for i in s["supported"]:
    note = f"   ({i['note']})" if i.get("note") else ""
    print(f"  ✔ {i['label']:<10} {i['n_points']:4d} points   trust {i['trust']:5.1f}   {i['verdict']}{note}")
for w in s.get("deferred", []):
    print(f"  ✘ {w:<10} no supported 3D region → Insufficient Evidence (not drawn)")
print(f"  scan of all 18 actions without the LLM supports: {', '.join(s['scan_supported_without_llm']) or 'nothing'}")
print(f"  trust configuration {s['trust_config_hash']} (unchanged) · {s['note'].split(';')[0]}")
EOF

bar "STEP 6 · Affordance map and explanation  (pipeline took $((T1 - T0)) s)"
[ -n "$NO_OPEN" ] || open "$RUN/affordance_map.png" 2>/dev/null || true
echo "  $RUN/affordance_map.png"
echo "  $RUN/explanations.txt   (one written justification per kept action)"
awk '/^### /{n++} n==1' "$RUN/explanations.txt" | sed -n '1,200p'   # the first kept action, in full
