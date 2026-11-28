#!/bin/bash
# Fair comparison: baseline, language and vision-language all trained for 25
# epochs, checkpoint selected by AUC on a strided val subset (the earlier runs
# selected on mIoU@0.5 over the first 320 val shapes — mostly chairs — which
# picked the language model at a lucky epoch 8). Analyses run after each model
# so results arrive in order of importance. Waits for 05_vision_language_and_2p5d.sh.
cd "$(dirname "$0")/../.."
PY=${PY:-python}   # override: PY=python bash <this script>
L=outputs/logs
while pgrep -f 05_vision_language_and_2p5d > /dev/null; do sleep 60; done

train_and_analyse () {   # $1 = kind, $2 = tag, $3.. = extra train args
    kind=$1; tag=$2; shift 2
    echo "[queue-v6] training $tag at $(date)"
    $PY scripts/03_train.py --model $kind --epochs 25 --num-points 1024 --select auc \
        --tag $tag "$@" > $L/train_$tag.log 2>&1
    echo "[queue-v6] analysing $tag at $(date)"
    $PY scripts/09_posthoc_calibration.py --tag $tag --model $kind --device mps > $L/calibration_$tag.log 2>&1
}

train_and_analyse language language_e25
train_and_analyse baseline baseline_e25
$PY scripts/11_eval_partial_views.py --device mps \
    --models baseline_e25:baseline language_e25:language > $L/partial_views_e25_early.log 2>&1
train_and_analyse vl vl_e25 --views 4

echo "[queue-v6] final comparisons at $(date)"
$PY scripts/11_eval_partial_views.py --device mps \
    --models baseline_e25:baseline language_e25:language vl_e25:vl > $L/partial_views_e25.log 2>&1
$PY scripts/08_uncertainty_control.py --limit 800 \
    --models baseline_e25:baseline language_e25:language vl_e25:vl > $L/control_e25.log 2>&1
echo "[queue-v6] done at $(date)"
