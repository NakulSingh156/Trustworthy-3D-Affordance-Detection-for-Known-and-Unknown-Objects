#!/bin/bash
# Waits for job 14, then re-runs any evaluation of job 14 that has no result JSON
# (gemma vocab full_3d crashed on an Ollama HTTP 500 at object 31 on 19 Nov; the LLM
# call now retries with back-off and a persistent failure is counted, not fatal).
# Answers are cached, so a re-run only asks the LLM about objects not yet answered.
cd "$(dirname "$0")/../.."
PY=${PY:-python}
L=outputs/logs
while pgrep -f 14_local_llm_eval.sh > /dev/null; do sleep 60; done
caffeinate -i -w $$ &
for spec in "gemma3:4b vocab full_3d" "gemma3:4b vocab single_view" "gemma3:4b free full_3d" \
            "qwen2.5vl:7b vocab full_3d" "qwen2.5vl:7b free full_3d" "qwen2.5vl:7b vocab single_view"; do
    set -- $spec
    out=$L/unknown_eval_${3}_${1//[:.]/_}_$2.json
    [ -f "$out" ] && continue
    echo "[job-15] $1 prompt=$2 view=$3 at $(date)"
    $PY scripts/19_unknown_eval.py --llm "ollama:$1" --prompt $2 --view $3 --device cpu \
        --out $out > $L/unknown_eval_${3}_${1//[:.]/_}_$2.log 2>&1
done
echo "[job-15] done at $(date)"
