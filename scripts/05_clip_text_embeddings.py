"""Precompute frozen CLIP text embeddings for the 18 affordances.

Path A needs a text vector per affordance. The text encoder is frozen and the
vocabulary is fixed at 18 entries, so there is no reason to carry CLIP through
training — we embed once, cache an [18, 512] array, and the training loop just
loads it. Keeps the training step light and makes "frozen" structurally true
rather than a promise.

Prompt ensembling: CLIP text embeddings are sensitive to phrasing, so we embed
several templates per affordance and average the normalised vectors. Standard
practice from the CLIP zero-shot literature.

Usage:
    python scripts/05_clip_text_embeddings.py
    python scripts/05_clip_text_embeddings.py --model openai/clip-vit-large-patch14
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.constants import AFFORDANCES, AFFORDANCE_DISPLAY  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "text"

# Several phrasings per affordance; averaged after normalising.
TEMPLATES = [
    "a region of an object where you can {}",
    "the part of the object you {}",
    "a {} region",
    "the {}able part of a 3D object",
    "point cloud region affording {}",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ViT-B-32")
    ap.add_argument("--pretrained", default="laion2b_s34b_b79k")
    args = ap.parse_args()

    # open_clip rather than HF transformers: the installed protobuf breaks
    # transformers' CLIP import chain, and open_clip ships its own BPE
    # tokenizer so it never touches protobuf.
    import open_clip

    print(f"loading {args.model} / {args.pretrained} (text tower only) ...")
    clip, _, _ = open_clip.create_model_and_transforms(args.model, pretrained=args.pretrained)
    tok = open_clip.get_tokenizer(args.model)
    clip.eval()

    embs = []
    for aff in AFFORDANCES:
        word = AFFORDANCE_DISPLAY[aff]
        prompts = [t.format(word) for t in TEMPLATES]
        with torch.no_grad():
            e = clip.encode_text(tok(prompts))               # [T, 512]
        e = torch.nn.functional.normalize(e, dim=-1)         # normalise, then average
        e = torch.nn.functional.normalize(e.mean(0), dim=-1)  # re-normalise the mean
        embs.append(e.numpy())

    T = np.stack(embs).astype(np.float32)                    # [18, 512]

    # --- isotropy fix -----------------------------------------------------
    # Raw CLIP text embeddings sit in a narrow cone: all 18 affordances come
    # out ~0.89 cosine-similar to each other, so a cosine head against them
    # cannot discriminate between channels. Removing the shared mean direction
    # and renormalising spreads them out. This is standard embedding
    # post-processing; we keep BOTH versions so "centred vs raw" is a cheap
    # ablation for Path A.
    Tc = T - T.mean(axis=0, keepdims=True)
    Tc = Tc / np.maximum(np.linalg.norm(Tc, axis=1, keepdims=True), 1e-8)
    Tc = Tc.astype(np.float32)

    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "affordance_text_raw.npy", T)
    np.save(OUT / "affordance_text.npy", Tc)   # centred is the default for Path A
    (OUT / "affordance_text_meta.json").write_text(json.dumps({
        "model": f"{args.model}/{args.pretrained}",
        "dim": int(T.shape[1]),
        "affordances": AFFORDANCES,
        "templates": TEMPLATES,
    }, indent=2))

    print(f"[saved] {OUT/'affordance_text.npy'} (centred) and "
          f"{OUT/'affordance_text_raw.npy'}  shape {T.shape}")

    # Sanity: if this matrix is uniformly ~1.0 the anchors are not
    # discriminative and Path A is useless before it starts.
    def stats(M, name):
        S = M @ M.T
        off = S[~np.eye(len(M), dtype=bool)]
        print(f"  {name:10s} mean {off.mean():+.3f}  min {off.min():+.3f}  max {off.max():+.3f}")
        return S
    print("\ncosine similarity between affordance anchors:")
    stats(T, "raw")
    S = stats(Tc, "centred")
    print("\nnearest neighbour of each affordance (a sanity check, not a metric):")
    for i, a in enumerate(AFFORDANCES):
        j = int(np.argsort(-S[i])[1])
        print(f"  {AFFORDANCE_DISPLAY[a]:12s} -> {AFFORDANCE_DISPLAY[AFFORDANCES[j]]:12s} "
              f"({S[i, j]:.3f})")


if __name__ == "__main__":
    main()
