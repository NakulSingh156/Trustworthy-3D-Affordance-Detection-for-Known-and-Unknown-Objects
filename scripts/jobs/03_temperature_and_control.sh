#!/bin/bash
# After v2 and its sweeps, run temperature scaling on both models (CPU).
set -u
PY=${PY:-python}   # override: PY=python bash <this script>
cd "$(dirname "$0")/../.."
echo "[queue-v3] waiting for v2 + sweeps ..."
while pgrep -f "06_train_twopath|07_threshold_sweep" > /dev/null; do sleep 60; done
echo "[queue-v3] starting temperature scaling at $(date)"
$PY scripts/09_posthoc_calibration.py --tag baseline_1024 --model baseline \
    > outputs/logs/temp_baseline.log 2>&1
$PY scripts/09_posthoc_calibration.py --tag twopath_v2_1024 --model twopath \
    > outputs/logs/temp_twopath_v2.log 2>&1
$PY scripts/08_uncertainty_control.py --limit 800 \
    --models baseline_1024:baseline twopath_v2_1024:twopath \
    > outputs/logs/control_v2.log 2>&1
echo "[queue-v3] done at $(date)"
