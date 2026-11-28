#!/bin/bash
# 14 Oct. Two experiments on trust under shift, one after the other.
#   1. Label-shift corrections (EM, frequency matching) — recorded at full scale.
#      Smoke tests say they fail: on new objects and single views the model's
#      scores are wrong, not merely its action frequencies.
#   2. Single-view training: shape-only and language models re-trained with half
#      of all training clouds cut to one random camera's view (--view-aug 0.5),
#      then the main trust table on them — does seeing one-sided objects during
#      training repair accuracy AND trust on real single-camera views?
# `caffeinate -i` keeps the Mac from idle-sleeping while this runs. A closed lid
# still sleeps; the job then pauses and resumes when the lid opens.
cd "$(dirname "$0")/../.."
PY=${PY:-python}   # override: PY=python bash <this script>
L=outputs/logs
caffeinate -i -w $$ &

echo "[job-11] label-shift tests at $(date)"
$PY scripts/15_label_shift_tests.py > $L/label_shift_tests.log 2>&1
$PY scripts/14_trust_report.py --out trust_report_labelshift \
    --models baseline_fix:baseline language_fix:language vl_fix:vl > $L/trust_report_labelshift.log 2>&1

for spec in language:language_view baseline:baseline_view; do
    kind=${spec%%:*}; tag=${spec##*:}
    echo "[job-11] training $tag (single-view augmentation) at $(date)"
    $PY scripts/03_train.py --model $kind --epochs 25 --num-points 1024 --select auc --view-aug 0.5 \
        --tag $tag > $L/train_$tag.log 2>&1
done

echo "[job-11] trust report: single-view-trained vs normal at $(date)"
$PY scripts/14_trust_report.py --out trust_report_view \
    --models baseline_fix:baseline baseline_view:baseline language_fix:language language_view:language \
    > $L/trust_report_view.log 2>&1
$PY scripts/14_trust_report.py --out trust_report_view_last \
    --models "baseline_view@last:baseline" "language_view@last:language" > $L/trust_report_view_last.log 2>&1
echo "[job-11] done at $(date)"
