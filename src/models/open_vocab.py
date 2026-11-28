"""Open-vocabulary affordance scoring with the language-grounded model.

The language model never learned a detector per action: it maps every point
into CLIP's text space and compares it with a text vector. So ANY action word
can be scored, as long as its text vector is built exactly like the 18 training
vectors (scripts/05_clip_text_embeddings.py):

    1. embed the word in the same 5 sentence templates with frozen CLIP ViT-B/32
    2. L2-normalise each, average, re-normalise
    3. subtract the mean of the 18 *raw* training vectors, re-normalise

`check_reproduces_training_vectors()` verifies step 1-3 reproduces the stored
vectors for the 18 trained words before any new word is trusted.

Calibration of a new word: the offset fix subtracts log(pos_weight) of the
action. A new word has no training frequency, so we use log(50), the cap that
applies to 14 of the 18 trained actions (every rare action). This is an
assumption, reported with every result.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
TEXT = ROOT / "outputs" / "text"
NEW_WORD_POS_WEIGHT = 50.0


class OpenVocabEncoder:
    def __init__(self) -> None:
        import json
        import open_clip
        meta = json.loads((TEXT / "affordance_text_meta.json").read_text())
        name, pretrained = meta["model"].split("/")
        self.templates = meta["templates"]
        self.clip, _, _ = open_clip.create_model_and_transforms(name, pretrained=pretrained)
        self.clip.eval()
        self.tok = open_clip.get_tokenizer(name)
        self.raw_mean = np.load(TEXT / "affordance_text_raw.npy").mean(axis=0, keepdims=True)

    @torch.no_grad()
    def raw(self, words: list[str]) -> np.ndarray:
        out = []
        for w in words:
            e = self.clip.encode_text(self.tok([t.format(w) for t in self.templates]))
            e = F.normalize(e, dim=-1)
            out.append(F.normalize(e.mean(0), dim=-1).numpy())
        return np.stack(out).astype(np.float32)

    def encode(self, words: list[str]) -> np.ndarray:
        """[K, 512] centred, unit-norm text vectors — the same space as the trained anchors."""
        c = self.raw(words) - self.raw_mean
        return (c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-8)).astype(np.float32)

    def check_reproduces_training_vectors(self) -> float:
        """Minimum cosine between re-encoded and stored vectors of the 18 trained words."""
        from src.data.constants import AFFORDANCES, AFFORDANCE_DISPLAY
        stored = np.load(TEXT / "affordance_text.npy")
        again = self.encode([AFFORDANCE_DISPLAY[a] for a in AFFORDANCES])
        return float((again * stored).sum(axis=1).min())


@torch.no_grad()
def score_words(model, xyz: np.ndarray, text: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Raw logits [N, K] of the language(-grounded) model for K text vectors."""
    model.to(device).eval()
    emb = model.point_embeddings(torch.from_numpy(xyz[None]).float().to(device))
    return model.score(emb, torch.from_numpy(text).to(device))[0].float().cpu().numpy()
