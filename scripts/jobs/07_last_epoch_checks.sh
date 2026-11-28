#!/bin/bash
# Selection-free comparison: evaluate the FINAL epoch (25) of each fair re-run,
# so no result depends on which epoch a noisy per-epoch check happened to pick.
# Waits for 06_fair_reruns_25ep.sh.
cd "$(dirname "$0")/../.."
PY=${PY:-python}   # override: PY=python bash <this script>
L=outputs/logs
while pgrep -f 06_fair_reruns_25ep > /dev/null; do sleep 60; done
echo "[queue-v7] last-epoch analyses at $(date)"
$PY scripts/09_posthoc_calibration.py --tag "baseline_e25@last" --model baseline --device mps > $L/calibration_baseline_e25_last.log 2>&1
$PY scripts/09_posthoc_calibration.py --tag "vl_e25@last" --model vl --device mps > $L/calibration_vl_e25_last.log 2>&1
$PY scripts/11_eval_partial_views.py --device mps --models "baseline_e25@last:baseline" \
    "language_e25@last:language" "vl_e25@last:vl" > $L/partial_views_e25_last.log 2>&1
echo "[queue-v7] done at $(date)"
