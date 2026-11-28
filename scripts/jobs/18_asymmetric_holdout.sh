#!/bin/bash
# Asymmetric unknown objects (final-review point 2).
# The first hold-out set (Knife, Mug, Bowl, Bottle) is mostly symmetric. This job
# trains a second pair of base models with six ASYMMETRIC types held out
# (Mug, Scissors, Faucet, Laptop, Display, Microwave): every one of the 18 actions
# is still learned from the other 17 types (cut/stab from Knife, openable from
# cabinets, press from Keyboard, displaY from Clock, grasp and pour from Bottle/Vase). Same recipe as
# job 09 (25 epochs, 1024 points, AUC selection). Then the unknown-object
# evaluation with both local LLMs. One GPU job at a time.
cd "$(dirname "$0")/../.."
PY=${PY:-python}
L=outputs/logs
HELD="Mug Scissors Faucet Laptop Display Microwave"

for spec in baseline:baseline_asym language:language_asym; do
    kind=${spec%%:*}; tag=${spec##*:}
    if grep -q '"epoch": 25' $L/${tag}_history.json 2>/dev/null; then
        echo "[job-18] $tag exists, skipping training"; continue
    fi
    echo "[job-18] training $tag (held out: $HELD) at $(date)"
    $PY scripts/03_train.py --model $kind --epochs 25 --num-points 1024 --select auc \
        --exclude-categories $HELD --tag $tag > $L/train_$tag.log 2>&1 || { echo "[job-18] training $tag FAILED"; exit 1; }
done

for llm in ollama:gemma3:4b ollama:qwen2.5vl:7b; do
    slug=$(echo ${llm#ollama:} | tr ':.' '__')
    echo "[job-18] unknown-object eval, asymmetric hold-out, $llm at $(date)"
    $PY scripts/19_unknown_eval.py --model-tag language_asym --reference-tag baseline_asym \
        --held $HELD --llm $llm --prompt vocab \
        --out $L/unknown_eval_asym_full_3d_${slug}_vocab.json > $L/unknown_eval_asym_${slug}.log 2>&1 \
        || echo "[job-18] eval with $llm FAILED (see log)"
done
echo "[job-18] done at $(date)"
