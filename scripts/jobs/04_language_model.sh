#!/bin/bash
# Step 1 of the VLM track: train the language-grounded model, then run the
# same analyses the baseline got, so every number is directly comparable.
cd "$(dirname "$0")/../.."
PY=${PY:-python}   # override: PY=python bash <this script>
L=outputs/logs
echo "[queue-v4] training language_1024 at $(date)"
$PY scripts/03_train.py --model language --epochs 25 --num-points 1024 \
    --tag language_1024 > $L/train_language_1024.log 2>&1
echo "[queue-v4] analyses at $(date)"
$PY scripts/07_threshold_sweep.py --tag language_1024 --model language > $L/sweep_language_1024.log 2>&1
$PY scripts/09_posthoc_calibration.py --tag language_1024 --model language > $L/calibration_language.log 2>&1
$PY scripts/08_uncertainty_control.py --limit 800 \
    --models baseline_1024:baseline language_1024:language > $L/control_language.log 2>&1
echo "[queue-v4] done at $(date)"
