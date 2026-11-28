#!/bin/bash
# Run the two-path training as soon as the baseline finishes.
# Two MPS jobs at once would contend for the same 16 GB, so we serialise.
set -u
PY=${PY:-python}   # override: PY=python bash <this script>
cd "$(dirname "$0")/../.."

echo "[queue] waiting for baseline to finish ..."
while pgrep -f "03_train" > /dev/null; do sleep 60; done
echo "[queue] baseline done at $(date). starting two-path ..."

$PY scripts/06_train_twopath.py \
    --epochs 40 --batch-size 8 --num-points 1024 \
    --w-decorr 1.0 --tag twopath_1024 \
    > outputs/logs/train_twopath_1024.log 2>&1

echo "[queue] two-path done at $(date)"
