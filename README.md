# Trustworthy 3D Affordance Detection for Known and Unknown Objects

**Can a robot trust a model that tells it where to grasp, cut and pour, and what should it do with an object it has never seen?**

This repository contains the code, trained checkpoints, cached LLM answers, logs, report, paper and slides of our Senior Design Project at the **Center for Visual Intelligence (CEV), KLE Technological University, Hubballi**.

| | |
|---|---|
| **Team** | Nakul Singh (01FE23BCI074), Surabhi Petkar (01FE23BCI109), Rohit Yandigeri (01FE23BCI001) |
| **Guides** | Dr. Ramesh Tabib, Dr. Uma Mudenagudi |
| **Report** | [`report/Trustworthy_3D_Affordance_Final_Report.pdf`](report/Trustworthy_3D_Affordance_Final_Report.pdf) |
| **Paper (IEEE format)** | [`paper/Know_When_Not_to_Act_IEEE_paper.pdf`](paper/Know_When_Not_to_Act_IEEE_paper.pdf) |
| **Slides** | [`presentation/Trustworthy-3D-Affordance-Final-Review.pptx`](presentation/Trustworthy-3D-Affordance-Final-Review.pptx) |

![An unseen cup, end to end](paper/figures/fig1_teaser.png)

*A ModelNet40 cup that none of the 3D models saw in training. A local vision LLM names it and proposes six actions. The 3D model finds calibrated support for only two of them, and the unchanged trust layer keeps those two (Conditionally Trusted, act after confirmation). The other four are reported as Insufficient Evidence, so no region is invented for them.*

---

## Contents

1. [What the system does](#what-the-system-does)
2. [Main results](#main-results)
3. [Repository layout](#repository-layout)
4. [Setup](#setup)
5. [Data](#data)
6. [Quick start (no training needed)](#quick-start-no-training-needed)
7. [Training](#training)
8. [Evaluation: reproducing every result](#evaluation-reproducing-every-result)
9. [Inference on your own object](#inference-on-your-own-object)
10. [Reproducibility](#reproducibility)
11. [Tests](#tests)
12. [Rebuilding the report, paper and figures](#rebuilding-the-report-paper-and-figures)
13. [Hardware and run times](#hardware-and-run-times)
14. [Citation and acknowledgements](#citation-and-acknowledgements)

---

## What the system does

1. **Three 3D affordance models** on [3D AffordanceNet](https://github.com/Gorilla-Lab-SCUT/AffordanceNet) (22,949 shapes, 23 object types, 18 actions). They share a DGCNN encoder and differ in the scoring head:
   - **shape-only**: one learned detector per action;
   - **language-grounded**: point features compared with frozen CLIP text vectors, so any new word can be scored;
   - **vision-language**: the language head plus CLIP image features from depth renders.
2. **Offset calibration.** The models are over-confident by an amount set by the class weighting used in training. Subtracting that known offset, `p = σ(z − log w_a)`, removes about 91% of the calibration error with no data and no fitting. Temperature scaling, the usual fix, makes it worse.
3. **An explainable decision layer.** For a request (object, action) it:
   - finds candidate regions;
   - computes four factors and a 0–100 trust score;
   - applies mandatory checks C1–C3 (valid input, enough evidence, no hand contact on a blade) and advisory checks C4–C6;
   - returns one of four verdicts (Trusted / Conditionally Trusted / Not Trusted / Insufficient Evidence) with a written explanation.
4. **Unknown objects.** A free, local vision LLM (Gemma 3 4B or Qwen2.5-VL 7B through [Ollama](https://ollama.com)) looks at four depth renders, names the object and proposes up to six actions. An action is kept only if the 3D model supports it with a calibrated region. The trust configuration (hash `954bbcf91900`) is unchanged from known objects.

![Network architecture](report/source/figures/fig3_0_network.png)

More diagrams (overall architecture, use case, data flow, class, sequence, activity and deployment) are in Chapters 2–3 of the report and in [`report/source/figures/`](report/source/figures).

## Main results

All numbers are on the held-out half of the official validation split unless stated otherwise. Each one is produced by a script from the logs in [`outputs/logs/`](outputs/logs).

| Result | Shape-only | Language-grounded | Vision-language |
|---|---|---|---|
| mIoU@best, complete objects | 0.185 | 0.185 | 0.178 |
| mIoU@best, single camera view | 0.121 | 0.102 | 0.093 |
| AUC, complete / single view | 0.976 / 0.938 | 0.974 / 0.927 | 0.972 / 0.926 |
| ECE as trained → temperature → **offset fix** | 0.0811 → 0.0875 → **0.0074** | 0.0877 → 0.0972 → **0.0080** | 0.0895 → 0.0991 → **0.0077** |

| Decision layer and unknown objects | Result |
|---|---|
| Requests for actions an object does not afford | refused 98–99.9% of the time |
| Single-view training, language model promise gap | 0.32 → 0.14 |
| 109 held-out objects (Knife, Mug, Bowl, Bottle unseen): object identified | 81% (Gemma 3 4B), 89% (Qwen2.5-VL 7B) |
| Same set: kept actions that are correct | 85% (Gemma), 86% (Qwen) |
| Six held-out asymmetric types: 3D model alone right | 21% of what it marks |
| Same set: wrong actions removed by requiring LLM agreement | 65–72% (173 → 60 / 48) |
| Regions on an unseen object rated Trusted | 0 (capped at Conditionally Trusted by design) |
| LLM re-asked with the same render, prompt and seed | byte-identical: Gemma 29/29, Qwen 20/20 |

Visual results on known objects (ground truth; each model; raw vs calibrated scores; one camera view):

![Visual results on known objects](report/source/figures/fig6_known_gallery.png)

Eight objects from outside the dataset (what the LLM saw, its answer, and the actions kept):

![Unknown-object gallery](report/source/figures/fig6_unknown_gallery.png)

**Where it fails, and why.** These are six types that the 3D models never saw: Mug, Laptop, Display, Faucet, Microwave and Scissors, all asymmetric. Each column is one object, and the rows show:
1. the ground truth;
2. what the 3D model marks on its own;
3. what remains after LLM agreement.

What the examples show:
- **The laptop** gets *sit on*, because its silhouette looks like a chair. The LLM removes it, but *move* and *support* remain.
- **The monitor** gets a wrong *contain*, which the LLM removes.
- **The scissors** get nothing: the parts are too small, so the system defers.

Across the whole set, small parts and misleading shapes (not symmetry) cause most failures. See report §6.7 and `scripts/21_agreement_threshold.py`.

![Asymmetric hold-out: failures and the LLM filter](report/source/figures/fig6_asym_gallery.png)

## Repository layout

```
.
├── configs/trust_config.json      fitted trust-score weights and thresholds (hash 954bbcf91900)
├── src/
│   ├── data/                      dataset loader, 18-action vocabulary, single-view simulation
│   ├── models/                    DGCNN encoder; shape-only, language-grounded, vision-language heads;
│   │                              CLIP image featuriser; open-vocabulary word encoder; checkpoint loader
│   ├── decision/                  trust score, checks C1–C6, verdicts, explanations, LLM interface,
│   │                              unknown-object discovery, config hashing
│   └── utils/                     metrics, calibration (offset fix, ECE, promise curves), losses
├── scripts/                       numbered pipeline 00–23 (see below)
│   └── jobs/                      the exact job chains behind every reported number (with README)
├── tests/                         32 automated tests (30 unit, 2 integration)
├── demo/                          live end-to-end demo for an unknown object (run_demo.sh, DEMO.md)
├── outputs/
│   ├── checkpoints/               all trained models (*_best.pt = AUC-selected, *_last.pt = final epoch)
│   ├── text/                      frozen CLIP text vectors of the 18 actions
│   ├── logs/                      every training / evaluation log and JSON result
│   ├── unknown_eval/llm_cache/    cached LLM answers + renders for every held-out object (reproducibility)
│   ├── unknown_affordance/        the 13 ModelNet40 demo runs (maps, explanations, summaries)
│   ├── modelnet_hard/             72 harder ModelNet40 meshes, end to end
│   ├── explanations/, figures/    worked decision examples and analysis plots
│   └── live_demo/                 example runs of demo/run_demo.sh
├── report/
│   ├── Trustworthy_3D_Affordance_Final_Report.pdf
│   ├── source/                    report text + all figure scripts (build_report.py, make_*.py) and figures
│   └── latex/                     LaTeX build (KLE Tech template) → build_latex.py
├── paper/                         IEEE-format paper (paper.tex, figures, figure scripts, PDF)
├── presentation/                  final-review slides
└── docs/                          LLM module notes; history/ holds earlier design notes (pre-pivot)
```

| Script | What it does |
|---|---|
| `00_preprocess.py` | raw 3D AffordanceNet `.pkl` → memory-mapped `.npy` (full shapes and real single-camera views) |
| `01_dataset_stats.py`, `02_visualise.py` | dataset statistics, label imbalance, sanity renders |
| `03_train.py` | **trains any model**: `--model baseline \| language \| vl` |
| `04_plot_training.py` | training curves |
| `05_clip_text_embeddings.py` | frozen CLIP text vectors for the 18 actions (5 templates, mean-centred) |
| `06_train_twopath.py`, `08_uncertainty_control.py`, `10_anchor_diagnostic.py` | the two-path model and its controls (tested and rejected) |
| `07_threshold_sweep.py` | per-action best threshold (mIoU@best) |
| `09_posthoc_calibration.py` | temperature vs offset fix vs Platt scaling |
| `11_eval_partial_views.py` | complete objects vs real single-camera views |
| `12_zero_shot_clip.py` | what CLIP's image encoder knows without training |
| `13_few_shot.py` | learning a new object type from k = 0–50 examples; accuracy, trust, forgetting |
| `14_trust_report.py` | the full trust suite (ECE, per-action ECE, log-loss, Brier, promise curves) |
| `15_label_shift_tests.py` | label-shift corrections (diagnostic) |
| `16_fit_trust_score.py` | fits trust-score weights and verdict thresholds → `configs/trust_config.json` |
| `17_explain_action.py` | one complete decision with its written explanation |
| `18_unknown_affordance.py` | **unknown object end to end**: mesh → renders → LLM → 3D grounding → verdicts |
| `19_unknown_eval.py` | held-out evaluation of the unknown-object module |
| `20_llm_model_pilot.py` | pilot comparison of LLMs (8 objects) |
| `21_agreement_threshold.py` | agreement-threshold sweep, miss reasons, symmetry analysis |
| `22_modelnet_hard.py` | 72 harder ModelNet40 meshes |
| `23_llm_repeatability.py` | re-asks the LLM with the same render, prompt and seed |
| `get_modelnet_demo.py` | downloads ModelNet40 and extracts the 13 demo meshes |

## Setup

Tested with Python 3.12 on macOS (Apple M1 Pro, PyTorch MPS backend). CUDA or CPU also work; inference runs on CPU.

```bash
git clone https://github.com/NakulSingh156/Trustworthy-3D-Affordance-Detection-for-Known-and-Unknown-Objects.git
cd Trustworthy-3D-Affordance-Detection-for-Known-and-Unknown-Objects
python -m venv .venv && source .venv/bin/activate      # or: conda create -n affordance python=3.12
pip install -r requirements.txt
```

The CLIP ViT-B/32 weights (LAION-2B) download automatically on first use through `open_clip`.

For the unknown-object module, install [Ollama](https://ollama.com) and pull the two local models (free, run offline, no API key):

```bash
ollama pull gemma3:4b        # 3.4 GB, used in the demo
ollama pull qwen2.5vl:7b     # 6.0 GB
```

All evaluations except the repeatability check also run **without Ollama**. They read the cached answers from `outputs/unknown_eval/llm_cache/` and `outputs/*/<object>/llm/`.

All commands below are run from the repository root. The job scripts in `scripts/jobs/` use `python` by default; set `PY=/path/to/python` to override.

## Data

**3D AffordanceNet** (about 5 GB) from the authors' Google Drive folder:

```bash
mkdir -p data/raw && cd data/raw
python -m gdown --folder "https://drive.google.com/drive/folders/1s5W0Nfz9NEN8gP14tge8GuouUDXs2Ssq" --remaining-ok
cd ../..
python scripts/00_preprocess.py --split all                      # data/processed/{train,val}/
cd data/raw/AffordanceNet && unzip -o partial.zip partial_val_data.pkl && cd -
python scripts/00_preprocess.py --split val --partial            # data/processed/partial_val/ (real single views)
```

| Split | Clouds | Notes |
|---|---|---|
| train | 16,082 | complete shapes, 2,048 points, 18 soft labels per point |
| val | 2,285 | split into alternating fit / test halves for all trust results |
| partial_val | 9,140 | 4 real single-camera views per val shape |

**ModelNet40** meshes used as unknown objects (the archive is about 2 GB; only 13 meshes are extracted):

```bash
python scripts/get_modelnet_demo.py
```

`scripts/22_modelnet_hard.py` reads its 72 meshes directly from the same archive.

## Quick start (no training needed)

All checkpoints are included, so you can run the following straight after setup.

```bash
# 1. Run the test suite. The 2 integration tests need data/processed and the demo meshes, and skip without them.
python -m pytest tests/ -v

# 2. Unknown object, end to end, using the saved LLM answer (no Ollama needed)
python scripts/get_modelnet_demo.py
OFFLINE=1 bash demo/run_demo.sh cup_0091

# 3. The same, asking the local LLM live
bash demo/run_demo.sh bottle_0340                       # Gemma 3 4B
bash demo/run_demo.sh bottle_0340 ollama:qwen2.5vl:7b   # Qwen2.5-VL 7B

# 4. One complete decision with its written explanation (needs data/processed)
python scripts/17_explain_action.py --category Chair --action sittable --model language
```

Each demo run writes `views.png` (what the LLM saw), `affordance_map.png`, `explanations.txt` and `summary.json` to `outputs/live_demo/<timestamp>/`. See [`demo/DEMO.md`](demo/DEMO.md) for a guided walkthrough.

## Training

Each model trains for 25 epochs on 1,024 points. The checkpoint with the best validation AUC is kept as `*_best.pt`, and the final epoch as `*_last.pt`. The exact commands behind every checkpoint are in `scripts/jobs/` (see [`scripts/jobs/README.md`](scripts/jobs/README.md)).

```bash
python scripts/05_clip_text_embeddings.py          # frozen CLIP vectors for the 18 actions (outputs/text/)

# main models (all 23 object types)
python scripts/03_train.py --model baseline --epochs 25 --num-points 1024 --select auc --tag baseline_fix
python scripts/03_train.py --model language --epochs 25 --num-points 1024 --select auc --tag language_fix
python scripts/03_train.py --model vl --views 4 --epochs 25 --num-points 1024 --select auc --tag vl_fix

# unknown-object models: Knife, Mug, Bowl and Bottle held out entirely
python scripts/03_train.py --model language --epochs 25 --num-points 1024 --select auc \
    --exclude-categories Knife Mug Bowl Bottle --tag language_base          # (same for baseline_base)

# asymmetric hold-out: six asymmetric types held out
python scripts/03_train.py --model language --epochs 25 --num-points 1024 --select auc \
    --exclude-categories Mug Scissors Faucet Laptop Display Microwave --tag language_asym   # (same for baseline_asym)

# single-view training (simulated one-camera views, half the time)
python scripts/03_train.py --model language --epochs 25 --num-points 1024 --select auc --view-aug 0.5 --tag language_view
```

| Checkpoint tag | Used for |
|---|---|
| `baseline_fix`, `language_fix`, `vl_fix` | main results: accuracy, calibration, trust, decision layer |
| `baseline_view`, `language_view` | single-view training |
| `baseline_base`, `language_base` | few-shot study, 109 held-out objects, ModelNet40 demo |
| `baseline_asym`, `language_asym` | asymmetric hold-out, 72 harder ModelNet40 meshes |
| `*_1024`, `*_e25`, `twopath*` | earlier runs kept for the history in `outputs/logs/` (before the augmentation fix, two-path model) |

## Evaluation: reproducing every result

| Result in the report | Command | Output |
|---|---|---|
| Accuracy (Table 6.1) | written at the end of `03_train.py` | `outputs/logs/*_fix_final.json` |
| Calibration methods (Table 6.2, Fig. 6.1) | `python scripts/09_posthoc_calibration.py --tag language_fix --model language` (per model) | `outputs/logs/*_fix_calibration.json` |
| Trust suite, promise curves (Table 6.3, Fig. 6.3) | `python scripts/14_trust_report.py --models baseline_fix:baseline language_fix:language vl_fix:vl` | `trust_report.json` |
| Single views (Table 6.4, Fig. 6.4) | `python scripts/11_eval_partial_views.py --models baseline_fix:baseline language_fix:language` | `partial_views*.log`, `trust_report_view*.json` |
| Few-shot (Table 6.5, Fig. 6.5) | `python scripts/13_few_shot.py --base-tag language_base --model language` | `few_shot_*_base.json` |
| Trust-score fit, verdict bands (Fig. 6.6) | `python scripts/16_fit_trust_score.py` | `trust_score_fit.json`, `configs/trust_config.json` |
| Worked decision (Fig. 6.7) | `python scripts/17_explain_action.py --demo` | `outputs/explanations/` |
| 109 held-out objects | `python scripts/19_unknown_eval.py --llm ollama:gemma3:4b --prompt vocab --view full_3d` | `unknown_eval_full_3d_*.json` |
| ModelNet40 demo (Figs. 6.8–6.10) | `python scripts/18_unknown_affordance.py data/raw/modelnet40/demo/cup_0091.off --up z` | `outputs/unknown_affordance/` |
| Agreement-threshold sweep (Fig. 6.11) | `python scripts/21_agreement_threshold.py --known` | `agreement_threshold_base.json` |
| Asymmetric hold-out (Tables 6.16–6.17, Fig. 6.12) | `bash scripts/jobs/18_asymmetric_holdout.sh`, then `python scripts/21_agreement_threshold.py --set asym`; figure: `python report/source/make_visual_results.py asym` | `unknown_eval_asym_*.json`, `agreement_threshold_asym.json` |
| 72 harder ModelNet40 meshes | `python scripts/22_modelnet_hard.py --per-class 4` | `modelnet_hard.json`, `outputs/modelnet_hard/` |
| LLM repeatability | `python scripts/23_llm_repeatability.py --llm ollama:gemma3:4b --n 30` | `llm_repeatability_*.json` |

The unknown-object scripts reuse cached LLM answers whenever they exist. To re-ask the LLM, delete the matching cache folder.

## Inference on your own object

```bash
python scripts/18_unknown_affordance.py path/to/object.obj                 # .off / .obj / .ply / .npy, y axis up
python scripts/18_unknown_affordance.py path/to/object.off --up z          # z-up meshes (e.g. ModelNet40)
python scripts/18_unknown_affordance.py object.off --llm ollama:qwen2.5vl:7b --view single_view
```

The mesh is sampled to 1,024 points and rendered from four views for the LLM. Every proposed action gets either a region with a trust score, verdict and explanation, or the verdict Insufficient Evidence. To use the decision layer from Python:

```python
from src.decision.config import load_config
from src.decision.evidence import Observation
from src.decision.trust_score import evaluate_request

cfg = load_config()                                        # configs/trust_config.json
obs = Observation(xyz=xyz, prob=p, model="language", view="full_3d",
                  prob_ref=p_ref, ref_model="baseline", object_type="mug",
                  object_type_seen_in_training=False)      # p: [N, 18] calibrated probabilities
record = evaluate_request(obs, "grasp", cfg)               # verdict, reasons, factors, alternatives, hashes
```

## Reproducibility

- **Fixed seeds** for training, sampling and the alternating fit/test split of the validation set.
- **One hashed trust configuration.** Every decision record carries `config_hash = 954bbcf91900` and an input hash, and the decision layer is deterministic.
- **Cached LLM answers.** Every LLM answer is stored with its render and prompt in `outputs/unknown_eval/llm_cache/`. Re-scanning the cached answers reproduces the evaluations on 109/109 and 235/235 objects.
- **LLM repeatability.** Re-asking with the same render, prompt and seed (`scripts/23_llm_repeatability.py`) gave byte-identical answers for Gemma 3 4B (29/29) and Qwen2.5-VL 7B (20/20) sampled objects. This holds on the same hardware and software; it is not guaranteed across machines or model versions, which is why the answers themselves are released.
- **Every number traces to a log.** The report and paper tables are generated from `outputs/logs/` by `report/source/build_report.py` and `paper/gen_repeatability.py`.
- **End-to-end check.** Integration test IT-02 reruns a complete unknown object and requires output identical to the saved run.

## Tests

```bash
python -m pytest tests/ -v
```

There are 32 tests: 30 unit tests and 2 integration tests.
- **Data:** normalisation, rotation, single-view simulation.
- **Calibration and metrics:** offset fix, ECE, IoU, AUC on hand-computed values.
- **Model:** region proposal, DGCNN output shapes.
- **LLM interface:** action mapping, answer parsing, cache.
- **Configuration:** config hash.
- **Trust and decision layer (13 tests):** verdict rules, mandatory checks overriding a high score, Insufficient Evidence, ranking, the documented score formula, determinism, and explanations that match the decision.
- **Integration:** trained models rank true points first (AUC > 0.9), and the end-to-end rerun of the cup equals the saved result.

## Rebuilding the report, paper and figures

```bash
pip install -r requirements-docs.txt              # plus tectonic for LaTeX
python report/source/make_figures.py              # design and result figures
python report/source/make_visual_results.py       # network architecture + visual result galleries
python report/source/make_uml_figures.py          # use case, data flow, class, sequence, activity, deployment
python report/latex/build_latex.py                # → report/latex/main.pdf
cd paper && python gen_repeatability.py && python make_paper_figures.py && tectonic paper.tex
```

## Hardware and run times

| | |
|---|---|
| Machine | Apple M1 Pro laptop, 16 GB unified memory (PyTorch MPS) |
| Training | about 3.6–4 h per model (25 epochs, 1,024 points) |
| Unknown object, end to end | about 10 s (LLM 7–10 s with Gemma 3 4B; 3D scoring and 18-action scan under 2 s on CPU) |
| Disk | data about 6 GB after preprocessing; checkpoints 157 MB; LLM weights 9.4 GB |

## Citation and acknowledgements

```bibtex
@misc{singh2026trustworthy3daffordance,
  title  = {Trustworthy 3D Affordance Detection for Known and Unknown Objects},
  author = {Singh, Nakul and Petkar, Surabhi and Yandigeri, Rohit and Tabib, Ramesh Ashok and Mudenagudi, Uma},
  year   = {2026},
  note   = {Senior Design Project, Center for Visual Intelligence (CEV), KLE Technological University, Hubballi},
  howpublished = {\url{https://github.com/NakulSingh156/Trustworthy-3D-Affordance-Detection-for-Known-and-Unknown-Objects}}
}
```

We thank our guides **Dr. Ramesh Tabib** and **Dr. Uma Mudenagudi** and the **Center for Visual Intelligence (CEV)**, KLE Technological University, for their guidance and review sessions.

This work builds on:
- **Data:** [3D AffordanceNet](https://github.com/Gorilla-Lab-SCUT/AffordanceNet) (Deng et al., CVPR 2021) and [ModelNet40](https://modelnet.cs.princeton.edu) (Wu et al., CVPR 2015).
- **Models and tools:** [DGCNN](https://github.com/WangYueFt/dgcnn), [OpenCLIP](https://github.com/mlfoundations/open_clip), Gemma 3, Qwen2.5-VL and [Ollama](https://ollama.com).

## License

The code, our trained checkpoints, logs and documents in this repository are released under the [MIT License](LICENSE). The third-party datasets (3D AffordanceNet, ModelNet40) and pretrained weights (CLIP, Gemma 3, Qwen2.5-VL) are subject to their own licences and are not redistributed here; the commands above download them.
