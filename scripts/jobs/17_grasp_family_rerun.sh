#!/bin/bash
# 23 Nov 2026: re-run the six unknown-object evaluations with the grasp-family rule
# (src/decision/discovery.py ACTION_FAMILIES). LLM answers are cached, so no LLM calls are
# expected. The v1 results (grasp maps only to grasp) are kept in outputs/logs/v1_grasp_only/.
cd "$(dirname "$0")/../.."
PY=${PY:-python}
L=outputs/logs
caffeinate -i -w $$ &
for spec in "gemma3:4b vocab full_3d" "qwen2.5vl:7b vocab full_3d" "gemma3:4b free full_3d" \
            "qwen2.5vl:7b free full_3d" "gemma3:4b vocab single_view" "qwen2.5vl:7b vocab single_view"; do
    set -- $spec
    out=$L/unknown_eval_${3}_${1//[:.]/_}_$2.json
    echo "[job-17] $1 prompt=$2 view=$3 at $(date)"
    $PY scripts/19_unknown_eval.py --llm "ollama:$1" --prompt $2 --view $3 --device cpu \
        --out $out > $L/unknown_eval_${3}_${1//[:.]/_}_$2.log 2>&1 || echo "[job-17] FAILED $spec"
done
echo "[job-17] done at $(date)"
