#!/bin/bash
# Runs after job 18 (one GPU job at a time): harder ModelNet40 objects with the
# *_asym models, then the threshold / failure / symmetry analysis on the asymmetric hold-out.
cd "$(dirname "$0")/../.."
PY=${PY:-python}
L=outputs/logs
while pgrep -f "18_asymmetric_holdout.sh" > /dev/null; do sleep 60; done
echo "[job-19] ModelNet40 hard objects at $(date)"
$PY scripts/22_modelnet_hard.py --per-class 4 > $L/modelnet_hard.log 2>&1 || echo "[job-19] modelnet_hard FAILED"
echo "[job-19] threshold / failure / symmetry analysis, asymmetric set at $(date)"
$PY scripts/21_agreement_threshold.py --set asym > $L/agreement_threshold_asym.log 2>&1 || echo "[job-19] analysis FAILED"
echo "[job-19] done at $(date)"
