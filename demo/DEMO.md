# Live demo: an unknown object, end to end (about 5 minutes)

## Setup
1. Open the Ollama app and check that `ollama list` shows `gemma3:4b`.
2. Run one object to warm the model up, so the first live call isn't slow:
   `bash demo/run_demo.sh cup_0099`
3. Get the demo meshes once: `python scripts/get_modelnet_demo.py`. Without Ollama, add `OFFLINE=1` to reuse the saved answers.

## Walkthrough (from the repository root)
| # | Say | Do |
|---|-----|----|
| 1 | "This is a mesh from ModelNet40. It's not from our dataset, and our 3D models never trained on it." | `bash demo/run_demo.sh bottle_0340` (or pick any object from the list below) |
| 2 | "This is all the LLM sees: four depth renderings." | `views.png` opens by itself |
| 3 | "A local Gemma 3 model names the object and lists actions with reasons. No API and no internet." | Read out the "What the LLM answered" block |
| 4 | "Each word is grounded on the 3D points and passes through the same trust layer, unchanged. The configuration hash is the same." | Read out the ✔ and ✘ lines |
| 5 | "Kept actions get a region, a trust score and a verdict. The others are Insufficient Evidence. The system doesn't make up a region." | `affordance_map.png` opens by itself |
| 6 | "Every kept action comes with a written justification." | Scroll through the printed explanation |

Objects to choose from:
- **report set** (`data/raw/modelnet40/demo`): `cup_0091`, `stool_0099`, `guitar_0176`, `guitar_0224`, `lamp_0139`, `toilet_0420`, `bench_0175`
- **fresh** (`demo_extra`): `bottle_0340`, `bottle_0360`, `bowl_0074`, `cup_0099`, `vase_0480`, `laptop_0168`

Good order:
1. `bottle_0340`. The LLM says "bottle", and the map shows wrap grasp on the body and pour at the mouth. The models have never seen a bottle.
2. `cup_0091`: pour at the rim, contain inside.
3. `guitar_0176`: the name is correct, but there's no 3D evidence, so the system defers on everything.

## Likely questions
- **Why no lift or lay on?** 3D AffordanceNet never labels these on bottles, cups or bowls. The LLM over-proposes, and not drawing them is correct.
- **Why does "grasp" become "wrap grasp"?** The dataset has two grasp types: grasp (handles, thin parts) and wrap grasp (hand around the body). The LLM just says "grasp", so the 3D model picks the one it actually supports. This was added after the first evaluation, and the report shows both versions.
- **Why no grasp on the cup handle?** The handle is a thin part, only about 3% of the points, and the model has never seen a mug. Its grasp probability on the handle is at most 0.004, so not a single point reaches the 0.3 support level. The 20-point rule never comes into play. The system defers instead of guessing. Across all objects, parts with fewer than 20 true points are found only 9% of the time, while parts with 100–199 points are found 52% of the time (`scripts/21_agreement_threshold.py`).
- **Why never "Trusted"?** "Trusted" needs a score band that was right at least 80% of the time on validation. None reached that, so the layer always asks for confirmation, on any object. Unknown objects are also flagged by C5.
- **Is the trust layer changed?** No. The config hash is 954bbcf91900 in every run, and all 32 automated tests pass (`python -m pytest tests/ -v`; report Chapter 5).

## If something fails
- **Ollama not running or no network:** `OFFLINE=1 bash demo/run_demo.sh cup_0091` reuses the saved LLM answer, and everything after it runs live.
- **Use the other LLM:** `bash demo/run_demo.sh cup_0091 ollama:qwen2.5vl:7b` (about 19 s).
- **Fall back to slides:** the cup example and the ModelNet40 object table are in the deck.

Old workflow, for contrast (one action that the user picks): `python scripts/17_explain_action.py --demo`
