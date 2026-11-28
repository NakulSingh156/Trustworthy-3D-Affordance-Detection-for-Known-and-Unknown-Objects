#!/bin/bash
# Few-shot study (the "nth unknown object" question). Waits for job 08.
#   1. base models trained with Knife, Mug, Bowl, Bottle held out entirely
#      (all 18 actions are still learned from the other 19 object types)
#   2. 13_few_shot.py adds them back with k = 0, 1, 2, 5, 10, 20, 50 examples
# Baseline first so its results arrive early. Also finishes the 13 Oct rename:
# removes the two compatibility links job 08 needed and fixes job 08's paths.
cd "$(dirname "$0")/../.."
PY=${PY:-python}   # override: PY=python bash <this script>
L=outputs/logs
HELD="Knife Mug Bowl Bottle"
while pgrep -f "run_queue_v8|08_bugfix_reruns" > /dev/null; do sleep 60; done

rm -f scripts/03_train_baseline.py scripts/12_eval_partial_views.py
sed -i '' -e 's#cd "$(dirname "$0")/.."$#cd "$(dirname "$0")/../.."#' \
          -e 's#scripts/03_train_baseline.py#scripts/03_train.py#g' \
          -e 's#scripts/12_eval_partial_views.py#scripts/11_eval_partial_views.py#g' scripts/jobs/08_bugfix_reruns.sh

for spec in baseline:baseline_base language:language_base; do
    kind=${spec%%:*}; tag=${spec##*:}
    echo "[job-09] training $tag (held out: $HELD) at $(date)"
    $PY scripts/03_train.py --model $kind --epochs 25 --num-points 1024 --select auc \
        --exclude-categories $HELD --tag $tag > $L/train_$tag.log 2>&1
    echo "[job-09] few-shot on $tag at $(date)"
    $PY scripts/13_few_shot.py --base-tag $tag --model $kind > $L/few_shot_$tag.log 2>&1
done
echo "[job-09] done at $(date)"
