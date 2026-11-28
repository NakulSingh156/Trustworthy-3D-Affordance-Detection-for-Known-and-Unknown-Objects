#!/bin/bash
# Re-run of the training half of job 11, which was cut off when the Mac shut down
# on 14 Oct 18:45 (job 11's label-shift tests had finished). Shape-only and
# language models trained with half of all training clouds cut to one random
# camera's view (--view-aug 0.5), then the trust table against normal training.
cd "$(dirname "$0")/../.."
PY=${PY:-python}   # override: PY=python bash <this script>
L=outputs/logs
caffeinate -i -w $$ &

for spec in language:language_view baseline:baseline_view; do
    kind=${spec%%:*}; tag=${spec##*:}
    echo "[job-12] training $tag (single-view augmentation) at $(date)"
    $PY scripts/03_train.py --model $kind --epochs 25 --num-points 1024 --select auc --view-aug 0.5 \
        --tag $tag > $L/train_$tag.log 2>&1
done

echo "[job-12] trust report: single-view-trained vs normal at $(date)"
$PY scripts/14_trust_report.py --out trust_report_view \
    --models baseline_fix:baseline baseline_view:baseline language_fix:language language_view:language \
    > $L/trust_report_view.log 2>&1
$PY scripts/14_trust_report.py --out trust_report_view_last \
    --models "baseline_view@last:baseline" "language_view@last:language" > $L/trust_report_view_last.log 2>&1
echo "[job-12] done at $(date)"
