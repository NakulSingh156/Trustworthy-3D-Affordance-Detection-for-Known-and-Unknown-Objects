# Job chains — the exact runs behind every reported number

The laptop (M1 Pro, 16 GB) can train one model at a time, so runs were chained
in these scripts and left overnight. Each waits for the previous one. Run from
anywhere: `bash scripts/jobs/04_language_model.sh`.

| Job | Ran | What it did | Main outputs (`outputs/logs/`) |
|---|---|---|---|
| `01_twopath_v1.sh` | 11 Oct | Two-path model v1 (Path A language + Path B shape), after the baseline | `train_twopath_1024.log` |
| `02_twopath_v2.sh` | 11 Oct | Two-path v2: wider Path A, trainable anchor adapter | `train_twopath_v2.log` |
| `03_temperature_and_control.sh` | 12 Oct | First temperature-scaling run (flawed split — see `outputs/superseded/`) + disagreement control on v2 | `control_v2.log` |
| `04_language_model.sh` | 12 Oct | Language-grounded model (CLIP text) + its analyses | `train_language_1024.log`, `calibration_language.log` |
| `05_vision_language_and_2p5d.sh` | 12 Oct | 2.5-D eval, zero-shot CLIP, vision-language model + analyses | `partial_views.log`, `zero_shot_clip.log`, `calibration_vl.log` |
| `06_fair_reruns_25ep.sh` | 12–13 Oct | **Fair re-runs**: all three models, 25 epochs, AUC checkpoint selection | `calibration_*_e25.log`, `partial_views_e25.log`, `control_e25.log` |
| `07_last_epoch_checks.sh` | 13 Oct | Same analyses on the final epoch (no checkpoint picking) | `calibration_*_e25_last.log`, `partial_views_e25_last.log` |
| `08_bugfix_reruns.sh` | 13 Oct | Re-runs with the rotation-augmentation bug fixed | `calibration_*_fix.log`, `partial_views_fix.log` |
| `09_few_shot.sh` | 13–14 Oct | Base models with Knife/Mug/Bowl/Bottle held out, then few-shot k = 0…50 | `few_shot_*_base.log/.json` |
| `10_final_trust_report.sh` | 14 Oct | Vision-language re-trained with the fix; **main trust table** (14) for all three fixed models, chosen + final epoch; mistake-catching (08) | `trust_report*.log/.json`, `control_fix.log` |
| `11_label_shift_and_view_training.sh` | 14–15 Oct | Label-shift corrections at full scale (expected to fail); shape-only + language re-trained with synthetic single views (`--view-aug 0.5`); trust table vs normal training | `label_shift_tests.log`, `trust_report_labelshift.log`, `trust_report_view*.log` |

Headline numbers in the review deck come from jobs 06 and 07.
Jobs 01–05 used the earlier checkpoint rule (mIoU@0.5 on the first 320 val shapes);
all jobs before 08 used the buggy augmentation (see the project README).
