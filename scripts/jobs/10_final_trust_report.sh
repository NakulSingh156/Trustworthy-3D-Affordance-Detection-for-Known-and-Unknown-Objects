#!/bin/bash
# The main results table. Waits for job 09 (few-shot).
#   1. vision-language model re-trained with the augmentation fix (the shape-only
#      and language models were re-trained in job 08)
#   2. 14_trust_report.py on all three bug-fixed models — chosen and final epoch —
#      full trust suite on full 3D and real 2.5-D views, four calibration variants
#   3. 08: how well each model's own score catches its mistakes
cd "$(dirname "$0")/../.."
PY=${PY:-python}   # override: PY=python bash <this script>
L=outputs/logs
while pgrep -f "09_few_shot" > /dev/null; do sleep 60; done

echo "[job-10] training vl_fix at $(date)"
$PY scripts/03_train.py --model vl --views 4 --epochs 25 --num-points 1024 --select auc \
    --tag vl_fix > $L/train_vl_fix.log 2>&1

echo "[job-10] trust report at $(date)"
$PY scripts/14_trust_report.py --out trust_report \
    --models baseline_fix:baseline language_fix:language vl_fix:vl > $L/trust_report.log 2>&1
$PY scripts/14_trust_report.py --out trust_report_last \
    --models "baseline_fix@last:baseline" "language_fix@last:language" "vl_fix@last:vl" > $L/trust_report_last.log 2>&1
$PY scripts/08_uncertainty_control.py --limit 800 \
    --models baseline_fix:baseline language_fix:language vl_fix:vl > $L/control_fix.log 2>&1
echo "[job-10] done at $(date)"
