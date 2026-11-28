# Second Opinion — Architecture & Methodology

**Project:** Calibrated 3D Affordance Segmentation via Semantic–Geometric Disagreement
**Dataset:** 3D AffordanceNet (CVPR 2021) — 22,949 shapes · 23 object categories · 18 affordances · 56,307 annotations
**Setting:** strictly VLM-based (frozen CLIP text encoder + 3D point encoder). No LLM agent, no reasoning loop.

---

## 1. The one-line thesis

> Affordance models are **confidently wrong**, and nobody measures it. We build a VLM-grounded
> affordance model with **two deliberately different paths that fail in different ways** — and use
> their **disagreement** as a calibrated reliability signal.

**Contrast with the closest prior work:** GEAL (CVPR 2025) forces its branches to *agree*
(cross-modal consistency) to push accuracy. **We deliberately preserve disagreement**, because that
is where the information about reliability lives. Same machinery, opposite philosophy.

---

## 2. The analogy (use this in the presentation)

Two experts look at the same object; you ask both the same question.

- **Expert A — the linguist.** Knows what words mean. Knows "grasp" relates to holding, handles,
  grips. Has never physically handled a tool.
- **Expert B — the craftsman.** Has handled thousands of objects. Knows a grip when he sees the
  shape. Doesn't know the words.

They point to the same spot → **trust it.**
They point to different spots → **don't close the gripper.**

---

## 3. Why this gap is real

From the field's own curated list (`hq-King/Awesome-Affordance-Learning`), two categories come
back **empty**:

1. Uncertainty / failure detection in affordance
2. Incremental / continual affordance learning

Calibration is well studied for 3D **semantic** segmentation — Calib3D (WACV 2025) benchmarks
exactly this. It has **never been done for affordance.**

The failure mode is already documented in the literature: open-vocabulary affordance methods suffer
**"false-positive predictions of affordances."** A confident false positive on affordance is not a
metric problem — it is a knife blade.

> ⚠️ Before claiming novelty in writing, run one Google Scholar sweep on
> *"calibration affordance segmentation"* and *"uncertainty affordance 3D"*.

---

## 4. Architecture

```
        affordance word: "grasp"              point cloud (full 3D or 2.5D partial)
                 │                                          │
        ┌────────▼─────────┐                      ┌─────────▼──────────┐
        │  CLIP text enc.  │                      │  3D point encoder   │
        │     (FROZEN)     │                      │  (PointNet++ / DGCNN│
        │                  │                      │   or Point-BERT)    │
        └────────┬─────────┘                      └─────┬──────────┬────┘
                 │                                      │          │
                 └──────────────┐          ┌────────────┘          │
                                ▼          ▼                       ▼
                     ╔═══════════════════════╗        ╔════════════════════════╗
                     ║  PATH A — SEMANTIC    ║        ║  PATH B — GEOMETRIC    ║
                     ║  text ↔ point align   ║        ║  shape only, NO text   ║
                     ║  "does this match     ║        ║  "does this look like  ║
                     ║   the word grasp?"    ║        ║   grasp regions I know?"║
                     ╚═══════════┬═══════════╝        ╚═══════════┬════════════╝
                                 │  per-point score Pa            │  Pb
                                 └──────────┬─────────────────────┘
                                            ▼
                              ╔═══════════════════════════╗
                              ║   AGREEMENT HEAD          ║
                              ║   pred = blend(Pa, Pb)    ║
                              ║   conf = g(|Pa−Pb|,       ║
                              ║            view-variance) ║
                              ╚═══════════┬═══════════════╝
                                          ▼
                        affordance map  +  calibrated confidence  +  ABSTAIN
```

**Why the two paths fail differently — this is the whole design:**

| Path | Fails when… |
|---|---|
| **A (semantic)** | the geometry is novel — it knows the *word*, not the *shape* |
| **B (geometric)** | the semantics are novel — it knows the *shape*, not what to *call* it |

### Tensor shapes

| Stage | Shape |
|---|---|
| input point cloud | `[B, 2048, 3]` |
| per-point features `F` | `[B, 2048, D]` (D = 512) |
| text embedding `t` | `[512]` per affordance, `[18, 512]` for all |
| `Pa` semantic score | `[B, 2048, 18]` |
| `Pb` geometric score | `[B, 2048, 18]` |
| prediction / confidence | `[B, 2048, 18]` each |

### What is trained vs frozen

| Component | Status |
|---|---|
| CLIP text encoder | **frozen** — never touched |
| 3D point encoder | trained **once** on all 18 affordances, then frozen |
| Path A head | trained once |
| Path B prototypes | built by **averaging** — the only thing that grows later |

Adding a new object category = compute a new prototype from k examples and append.
**No gradients, no retraining.**

---

## 5. The four innovations

### I1 · Disagreement as the uncertainty signal
Two paths trained to be *deliberately non-redundant* (decorrelation penalty on their features).
The gap between them is the confidence. Not done for affordance; GEAL does the opposite.

### I2 · Multi-view consistency — second signal, and 2.5D for free
Render N partial views, infer on each, measure prediction variance across viewpoints.
Fixes a documented hole: LASO explicitly *"overlooks challenges posed by incomplete point clouds
and object rotations."* GLANCE (ICCV 2025) uses cross-view consistency, but only to generate
keypoint **priors** — not as a calibrated confidence.

### I3 · The first calibration study of 3D affordance
Report **ECE, reliability diagrams, risk–coverage curves** — standard in calibration, never
reported for affordance. Plus a **safety-weighted metric** where predicting *grasp* on a blade
costs far more than missing a handle.

### I4 · Self-assessed sample sufficiency
When adding a new object with k examples, the **disagreement signal tells you whether k was
enough**. Not just "plot accuracy vs k" — the model itself says *"I need more examples of this."*
A principled stopping rule for few-shot affordance.

---

## 6. The critical implementation detail

If you train both paths normally they **learn the same thing**, always agree, and the confidence
signal is dead.

Mitigations, in order of importance:
1. **Path B never sees text.** Architecturally enforced, not a loss term.
2. **Decorrelation penalty** between Path A and Path B features (e.g. soft HSIC / cross-correlation
   off-diagonal penalty, Barlow-Twins style).
3. Monitor the mean `|Pa − Pb|` during training — if it collapses toward 0, the idea is dead and
   the penalty weight must go up.

**This is the one thing that makes or breaks the project.** Log it from day one.

---

## 7. Worked example (presentation-ready)

### Mug — seen during training, question "grasp"
```
Path A:  handle 0.85   body 0.15
Path B:  handle 0.80   body 0.20     (thin curved cylinder = a grip)
gap at handle: 0.05  →  confidence 0.95  →  grasp the handle ✓
```

### Garlic press — never seen
```
Path A:  arms 0.60   hinge 0.50      (fuzzy — unfamiliar shape, no sharp peak)
Path B:  arms 0.75   hinge 0.20      (arms ≈ handles it knows; hinge matches nothing)

gap at arms:  0.15  →  moderate   →  predict grasp
gap at hinge: 0.30  →  LARGE      →  ABSTAIN
```
Show it 5 garlic presses → update Path B prototype only → hinge gap 0.30 → 0.08.
**Confidence rises, so we know 5 examples were enough.** ← this is I4.

### Knife — the safety case
```
            Path A   Path B   gap
blade        0.45     0.10    0.35   →  ABSTAIN
handle       0.80     0.85    0.05   →  grasp ✓
```
A single-path model outputs 0.45 on the blade and the robot closes on the blade.

---

## 8. Experimental setup (matches the supervisor's constraints)

- **All 18 affordances**, the official 3D AffordanceNet train/val/test split
- Both **full-shape** and **partial-view (2.5D)** tasks
- Novel **object categories** held out for the few-shot stage — affordance vocabulary stays complete
- Baselines: **PointRefer** (LASO), **OpenAD**, and **GEAL** if the code runs

### Metrics
| Metric | Why |
|---|---|
| mIoU, AUC, aIOU, SIM | standard affordance metrics, comparability |
| **ECE + reliability diagram** | first calibration numbers for affordance |
| **Risk–coverage curve** | accuracy as a function of how much we abstain on |
| **Safety-weighted error** | asymmetric cost: false *grasp* ≫ missed *grasp* |
| mean `\|Pa − Pb\|` | sanity check that the paths have not collapsed |

---

## 9. Supervisor's three points → how the architecture answers them

| Point | Answer |
|---|---|
| **Add a class without huge learning space** | New object → update **Path B prototypes only**. Encoders and Path A stay frozen. One vector per entry, no gradients. |
| **Optimisation of the algorithm** | Ablate each path's contribution, the decorrelation weight, and compare prototype-update vs adapter vs full retrain on cost / accuracy / forgetting. |
| **Minimum examples for a new class** | Budget curve (k = 1, 2, 5, 10, 20, 50) **plus I4** — the model's own disagreement signals when k is sufficient, per object. |

---

## 10. Build order

| Step | Work | Weeks |
|---|---|---|
| 0 | Env, dataset, loader, stats, visualisation | 1 |
| 1 | Reproduce PointRefer / baseline on all 18, official split | 2–3 |
| 2 | Add Path B + decorrelation; verify each path alone | 4–5 |
| 3 | **Agreement head + calibration metrics** ← first publishable result | 6–7 |
| 4 | Multi-view / 2.5D | 8–9 |
| 5 | Few-shot + sufficiency rule | 10–11 |
| 6 | Ablations, safety-weighted eval, writeup | 12–13 |

**Step 3 is the floor.** Even if everything after fails, that is a contribution.

---

## 11. Key references

| # | Paper | Venue | Role |
|---|---|---|---|
| 1 | 3D AffordanceNet | CVPR 2021 | the dataset |
| 2 | OpenAD — Open-Vocabulary Affordance Detection in 3D Point Clouds | IROS 2023 | text↔point alignment, baseline |
| 3 | LASO / PointRefer | CVPR 2024 | the task + main baseline |
| 4 | GEAL — Generalizable 3D Affordance Learning with Cross-Modal Consistency | CVPR 2025 | closest prior; opposite philosophy |
| 5 | GLANCE — Intermediate Connectors and Geometric Priors | ICCV 2025 | unseen categories, multi-view priors |
| 6 | 3D-AffordanceLLM | 2025 | LLM-based OV affordance |
| 7 | Part-Aware OV 3D Affordance Grounding (Prototypical Semantic & Geometric Alignment) | 2026 | closest prior for Path B prototypes — **cite, don't claim** |
| 8 | OOAL — One-Shot Open Affordance Learning with Foundation Models | CVPR 2024 | 2D one-shot; DINOv2+CLIP recipe |
| 9 | Calib3D — Calibrating Model Preferences for Reliable 3D Scene Understanding | WACV 2025 | calibration for semantic seg — the method we port |

---

*Last updated: 11 Oct 2026*
