# Project Review — How Trustworthy Are Vision-Language 3D Affordance Models?
*Status as of 13 Oct 2026, 12:00 — all runs complete. Every number comes from a file in `outputs/logs/`.*

---

## 1. Objective (one line)

> A robot must know **which part of an object supports which action** (grasp the
> handle, cut with the blade) **and how sure it should be.** We build
> vision-language 3D affordance models and measure whether their confidence can
> be trusted — on full objects, on single-camera (2.5-D) views, and next, on
> objects they have never seen.

Dataset: 3D AffordanceNet — 18 actions, 23 object types, official split
(16,082 train / 2,285 val shapes) + 9,140 real single-camera partial views.

---

## 2. Methodology

**Three models, identical training recipe** (25 epochs, same data, same loss,
same checkpoint rule):

| Model | What it uses | VLM part |
|---|---|---|
| Shape-only (baseline) | DGCNN point network, 18 learned outputs | none |
| Language-grounded | points matched against **frozen CLIP text** of the 18 action names; one shared offset; **no per-action weights** → any new action word can be scored | CLIP text encoder |
| Vision-language | + **CLIP image** features: object rendered from 4 cameras, CLIP reads each view, features mapped back onto the points | CLIP text + image encoders |

**Two things measured for every model:**
- *Accuracy* — overlap with the true region (mIoU), ranking quality (AUC)
- *Trust* — calibration error (ECE: when it says 80%, is it right 80%?), and
  precision when it decides to act

**Two test conditions so far:** full shapes, and real single-camera 2.5-D views.

---

## 3. Findings

### F1. Every model is over-confident — and we know exactly why and by how much
Rare labels (~1% of points) force training to weight a missed "yes" up to 50×.
That shifts every score up by a predictable amount, log(50) ≈ 3.9.

### F2. The standard fix makes it worse; our one-line fix removes it
Temperature scaling (the field's default) *stretches* scores; our error is a
constant *offset*. Subtracting the predicted offset needs no data and no training.

| Model (fair re-run, 25 epochs) | As trained | Temperature (standard) | **Offset fix (ours)** |
|---|---|---|---|
| Shape-only | 0.088 | 0.096 ✗ | **0.0076** |
| Language-grounded | 0.094 | 0.104 ✗ | **0.0080** |
| Vision-language | 0.096 | 0.106 ✗ | **0.0082** |
| Same three, last epoch (no checkpoint picking) | 0.090–0.092 | all worse | 0.0077–0.0083 |
| Four earlier runs (incl. two-path) | 0.092–0.102 | all worse | 0.007–0.009 |

**Ten evaluations, four architectures, same result: −91 to −93%.**

### F3. On real 2.5-D views, accuracy drops 42–51% — but trust survives the fix
Full val set (2,285 shapes) vs all 9,140 real single-camera views. Two
checkpoint rules shown (fair pick / last epoch) so nothing hinges on the choice.

| | Full shape | Single-camera view | Drop | ECE after fix (2.5-D) |
|---|---|---|---|---|
| Shape-only | 0.176 / 0.174 | **0.102 / 0.100** | −42% | 0.005–0.006 |
| Language-grounded | 0.165 / 0.176 | 0.084 / 0.086 | −49% | 0.007 |
| Vision-language | 0.165 / 0.173 | 0.084 / 0.088 | −49% | 0.007–0.008 |

### F4. VLM models: equal on full objects, ~15% behind on single views; CLIP's image side adds nothing yet
- **Full objects:** no reliable gap. The ordering flips with the checkpoint rule
  (language 0.165 vs 0.176 fair-pick; 0.176 vs 0.174 last epoch). Grounding in
  frozen language — with no per-action weights — is essentially free here.
- **Single views:** both VLM models trail shape-only by 12–18% on either rule.
- **Vision-language vs language-only:** identical within noise (2.5-D 0.084 vs
  0.084; 0.088 vs 0.086). Adding CLIP's image features from grey depth renders
  did not help — consistent with CLIP scoring coin-flip on them zero-shot (F6).
- **Catching its own mistakes:** all three equal (AUROC 0.848–0.851).

### F5. Two ideas we tested and rejected (kept as evidence)
- **"Two experts disagree → model is unsure."** The model's own score caught its
  mistakes better (0.862 vs 0.661); disagreement added nothing on top.
- **"Keeping word meanings must cost accuracy."** Our old language path was 2.7×
  behind — traced to a design flaw (it had no way to say "no affordance": the
  centred CLIP vectors cancel out). Fixed with one shared offset; gap now 3–6%.

### F6. Zero-shot, CLIP's image encoder knows nothing about affordances on depth renders
Mean AUC 0.47–0.51 (coin flip). The image side has to be learned, not borrowed.

---

## 4. Pivots, and why

| From | To | Why |
|---|---|---|
| Agentic / LLM pipeline | Strictly vision-language model | Not every problem needs an agent |
| Two-expert disagreement | Calibration | Our own control test beat the idea |
| Calibration of a generic model | Calibration of **VLM** affordance models, on seen and unseen objects | Puts the VLM at the centre; tests what VLMs claim to be good at |

---

## 5. What the final runs settled (13 Oct)

- Calibration result confirmed on the vision-language model and on the
  last-epoch checkpoints of all three: 10 evaluations, no exception.
- CLIP's image side, as we use it (small ViT-B/32, grey depth renders from 4
  cameras), adds nothing over language alone — on full shapes or 2.5-D.
- Language grounding is free on full objects; its cost appears on single views.

---

## 6. Next steps

| # | Work | Answers |
|---|---|---|
| 1 | **Unseen objects:** hold out Knife / Mug / Bowl / Bottle; give each model k = 1…50 examples; accuracy **and** trust | Professor: new class with minimum examples |
| 2 | Robot operating curve: precision gained by skipping low-confidence points | Real-world use |
| 3 | Make the image side earn its place: larger CLIP (ViT-B/16 or L/14), surface-shaded renders instead of grey depth, more cameras — targeted at the 2.5-D gap | VLM strength |
| 4 | 2,048 points for comparison with the paper; Scholar novelty check; write-up | Publishability |

### The professor's original points
| Point | Where |
|---|---|
| Add a class without a huge learning space | Language model has no per-action weights; few-shot stage (step 1) |
| Minimum examples for a new class | k = 1…50 curve (step 1) |
| Optimisation | The trust fix costs zero training |
| 2.5-D + 3D | F3, measured on real single-camera views |
| Real-world use case | Kitchen robot: act only where confident |

---

## 7. Honest caveats
- Novelty: the offset trick itself is known (King & Zeng 2001; Menon et al. ICLR
  2021). New is measuring it for 3D affordance and showing the default fix fails.
  Scholar check pending.
- 1,024 points per shape (paper uses 2,048) — not yet directly comparable.
- Unseen-object (few-shot) experiments have not started.
