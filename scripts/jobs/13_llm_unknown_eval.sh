#!/bin/bash
# Unknown-object module evaluation (Review 3 promise): Gemini identifies held-out
# objects (Knife/Mug/Bowl/Bottle, never seen by the *_base models) and proposes
# affordances; open-vocabulary scoring; unchanged trust layer. Full shapes first,
# then one real camera view per object. Gemini answers are cached, so a re-run
# after an interruption resumes where it stopped. Needs GEMINI_API_KEY.
cd "$(dirname "$0")/../.."
source ~/.zshrc 2>/dev/null
PY=${PY:-python}
L=outputs/logs
caffeinate -i -w $$ &
for view in full_3d single_view; do
    echo "[job-13] unknown-object evaluation ($view) at $(date)"
    $PY scripts/19_unknown_eval.py --view $view --gemini-model gemini-3.8-flash --device cpu \
        > $L/unknown_eval_$view.log 2>&1
done
echo "[job-13] done at $(date)"
