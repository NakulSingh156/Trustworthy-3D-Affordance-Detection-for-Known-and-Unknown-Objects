#!/bin/bash
# After jobs 14 and 15: any evaluation whose JSON lists LLM failures is re-run.
# Answers are cached, so only the failed objects are asked again (with the seed-varying retry).
cd "$(dirname "$0")/../.."
PY=${PY:-python}
L=outputs/logs
while pgrep -f "14_local_llm_eval.sh|15_rerun_missing_evals.sh" > /dev/null; do sleep 60; done
caffeinate -i -w $$ &
for spec in "gemma3:4b vocab full_3d" "gemma3:4b vocab single_view" "gemma3:4b free full_3d" \
            "qwen2.5vl:7b vocab full_3d" "qwen2.5vl:7b free full_3d" "qwen2.5vl:7b vocab single_view"; do
    set -- $spec
    out=$L/unknown_eval_${3}_${1//[:.]/_}_$2.json
    n=$($PY -c "import json,sys; print(len(json.load(open('$out'))['report']['setup'].get('llm_failures', [])))" 2>/dev/null || echo missing)
    [ "$n" = "0" ] && continue
    echo "[job-16] $1 prompt=$2 view=$3 (failures: $n) at $(date)"
    $PY scripts/19_unknown_eval.py --llm "ollama:$1" --prompt $2 --view $3 --device cpu \
        --out $out > $L/unknown_eval_${3}_${1//[:.]/_}_$2.log 2>&1
done
echo "[job-16] done at $(date)"
