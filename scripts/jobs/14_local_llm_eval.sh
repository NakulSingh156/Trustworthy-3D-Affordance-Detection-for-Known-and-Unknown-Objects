#!/bin/bash
# Unknown-object module with LOCAL open-source vision LLMs (Ollama) — no API quota.
# Pilot on 8 objects (19 Nov, render v1): Gemma 3 4B best and fastest; Qwen2.5-VL 7B
# for comparison. Gemini's free tier (20 requests/model/day) could not cover ~220 requests.
#   1. demo: 7 ModelNet40 objects of types 3D AffordanceNet never had (Gemma)
#   2. evaluation on the 109 held-out objects: two models x two prompts x two views
# Render v2 (dense points + 3/4 view). Answers cached per model and prompt; re-runs resume.
cd "$(dirname "$0")/../.."
PY=${PY:-python}
L=outputs/logs
caffeinate -i -w $$ &
echo "[job-14] demo on ModelNet40 objects at $(date)"
for f in data/raw/modelnet40/demo/*.off; do
    $PY scripts/18_unknown_affordance.py "$f" --up z --llm ollama:gemma3:4b >> $L/unknown_demo_modelnet.log 2>&1
done
for spec in "gemma3:4b vocab full_3d" "gemma3:4b vocab single_view" "gemma3:4b free full_3d" \
            "qwen2.5vl:7b vocab full_3d" "qwen2.5vl:7b free full_3d" "qwen2.5vl:7b vocab single_view"; do
    set -- $spec
    echo "[job-14] $1 prompt=$2 view=$3 at $(date)"
    $PY scripts/19_unknown_eval.py --llm "ollama:$1" --prompt $2 --view $3 --device cpu \
        --out $L/unknown_eval_${3}_${1//[:.]/_}_$2.json > $L/unknown_eval_${3}_${1//[:.]/_}_$2.log 2>&1
done
echo "[job-14] done at $(date)"
