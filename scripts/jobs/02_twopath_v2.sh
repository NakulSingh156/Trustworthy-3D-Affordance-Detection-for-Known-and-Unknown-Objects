#!/bin/bash
# Queue the Path-A-v2 ablation behind the running v1 two-path job.
# Identical config except the three Path A flags, so v1 vs v2 is clean.
set -u
PY=${PY:-python}   # override: PY=python bash <this script>
cd "$(dirname "$0")/../.."

echo "[queue-v2] waiting for twopath v1 to finish ..."
while pgrep -f "06_train_twopath.*twopath_1024" > /dev/null; do sleep 60; done
echo "[queue-v2] v1 done at $(date). starting v2 ..."

$PY scripts/06_train_twopath.py \
    --epochs 40 --batch-size 8 --num-points 1024 --w-decorr 1.0 \
    --wide-path-a --anchor-rank 32 --per-channel-temp \
    --tag twopath_v2_1024 \
    > outputs/logs/train_twopath_v2.log 2>&1

echo "[queue-v2] v2 done at $(date)"

# Both models through the same action-set evaluation, on CPU.
for t in twopath_1024 twopath_v2_1024; do
  $PY scripts/07_threshold_sweep.py --tag "$t" --model twopath --limit 800 --device cpu \
      > "outputs/logs/sweep_${t}.log" 2>&1
done
echo "[queue-v2] sweeps done at $(date)"
