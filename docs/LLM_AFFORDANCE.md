# LLM-assisted affordances for unknown 3D objects

`scripts/18_unknown_affordance.py` adds an LLM front end to the existing calibrated affordance and decision pipeline.

## Flow

1. Read a point cloud and sample it to 1,024 points, normalized to a unit sphere.
2. Render front, side, and top orthographic depth views into one PNG.
3. Ask Gemini to identify the object and suggest plausible physical actions.
4. Map each suggestion to one of the 18 affordances the model was trained on. Suggestions with no unambiguous mapping are kept in the report but are not sent to the model.
5. Run the language model and its independent shape-only reference model. Apply the existing offset calibration, then pass each suggested action to the existing safety and trust decision layer.
6. Save a JSON summary, per-action decision JSON and explanation text, and a colored point-cloud figure under `outputs/unknown_affordance/<input-name>/`.

The object type is treated as unseen by default. The existing decision rules therefore cap the verdict at *Conditionally Trusted* for novel objects. A trust score is an evidence ranking, not a probability that the action is correct.

## Input and setup

The built-in reader accepts:

- `.npy` arrays shaped `[N, 3]` or `[N, >=3]` (extra columns are ignored)
- `.obj` vertex records (`v x y z`)
- `.off` meshes (ModelNet40 format; vertices are sampled, faces are ignored)
- ASCII `.ply` files with vertex `x`, `y`, and `z` properties

Binary PLY is not supported by the built-in reader; convert it to ASCII PLY or NPY first. ModelNet40 OFF meshes can be passed directly; the script uses their vertices and ignores face connectivity. The project environment must have its trained checkpoints, `outputs/pos_fraction_train.npy`, the trust config, and the usual dependencies installed. No additional Python package is required for the Gemini request; it uses Python's standard library.

Set an API key in the environment, then run from the repository root:

```bash
export GEMINI_API_KEY="…"
python scripts/18_unknown_affordance.py /path/to/hammer.ply
```

Choose the source condition explicitly for partial scans:

```bash
python scripts/18_unknown_affordance.py /path/to/scan.npy --view single_view
```

The API model can be selected with `--gemini-model`; checkpoint tags, device, and output folder can also be overridden. For a run that should not make an API request, provide a saved response shaped like `{"object_type":"hammer","summary":"...","affordances":[{"action":"grasp","rationale":"..."}]}`:

```bash
python scripts/18_unknown_affordance.py /path/to/hammer.npy --llm-json response.json
```

The offline option bypasses only the LLM call; trained checkpoints are still required for affordance scoring and trust decisions.

## Current scope

This is the mapped-label first version. It evaluates LLM suggestions that map to the fixed 18-action vocabulary. It does not yet score arbitrary new action text with CLIP, and the LLM's object/action description is recorded as supporting context rather than treated as calibrated model evidence. Unknown object categories are outside the models' validated distribution, so trust scores and verdicts must be interpreted with that limitation in mind.
