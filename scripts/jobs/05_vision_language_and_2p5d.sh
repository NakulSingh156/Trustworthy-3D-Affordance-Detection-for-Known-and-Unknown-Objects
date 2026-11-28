#!/bin/bash
# VLM track, step 2: vision-language model (CLIP text + CLIP image features from
# rendered views). Waits for 04_language_model.sh (language model + its analyses).
# Early results (2.5-D + zero-shot CLIP) run BEFORE the long training so they
# are available within ~30 min of v4 finishing.
cd "$(dirname "$0")/../.."
PY=${PY:-python}   # override: PY=python bash <this script>
L=outputs/logs
while pgrep -f 04_language_model > /dev/null; do sleep 60; done

echo "[queue-v5] 2.5-D eval (baseline, language) + zero-shot CLIP at $(date)"
$PY scripts/11_eval_partial_views.py --device mps \
    --models baseline_1024:baseline language_1024:language > $L/partial_views_early.log 2>&1
$PY scripts/12_zero_shot_clip.py --device mps --views 4 --limit 600 > $L/zero_shot_clip.log 2>&1

echo "[queue-v5] training vl_1024 at $(date)"
$PY scripts/03_train.py --model vl --views 4 --epochs 25 --num-points 1024 \
    --tag vl_1024 > $L/train_vl_1024.log 2>&1

echo "[queue-v5] vl analyses at $(date)"
$PY scripts/07_threshold_sweep.py --tag vl_1024 --model vl --device mps > $L/sweep_vl_1024.log 2>&1
$PY scripts/09_posthoc_calibration.py --tag vl_1024 --model vl --device mps > $L/calibration_vl.log 2>&1
$PY scripts/08_uncertainty_control.py --limit 800 \
    --models baseline_1024:baseline language_1024:language vl_1024:vl > $L/control_vl.log 2>&1
$PY scripts/11_eval_partial_views.py --device mps \
    --models baseline_1024:baseline language_1024:language vl_1024:vl > $L/partial_views.log 2>&1
echo "[queue-v5] done at $(date)"
