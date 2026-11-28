#!/bin/bash
# Re-runs with the augmentation bug fixed (rotate about the vertical y axis,
# not the horizontal z axis). Same recipe as the fair e25 runs otherwise, so
# the difference measures the bug's effect directly.
cd "$(dirname "$0")/../.."
PY=${PY:-python}   # override: PY=python bash <this script>
L=outputs/logs
for spec in baseline:baseline_fix language:language_fix; do
    kind=${spec%%:*}; tag=${spec##*:}
    echo "[queue-v8] training $tag at $(date)"
    $PY scripts/03_train.py --model $kind --epochs 25 --num-points 1024 --select auc \
        --tag $tag > $L/train_$tag.log 2>&1
    $PY scripts/09_posthoc_calibration.py --tag $tag --model $kind --device mps > $L/calibration_$tag.log 2>&1
done
$PY scripts/11_eval_partial_views.py --device mps --models baseline_fix:baseline language_fix:language \
    "baseline_fix@last:baseline" "language_fix@last:language" > $L/partial_views_fix.log 2>&1
echo "[queue-v8] done at $(date)"
