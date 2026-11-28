"""Affordance discovery for an unknown object: LLM feedback -> 3D regions -> trust.

Professor's direction (7 Nov 2026): identify an unknown 3D object with an LLM,
derive its affordances from the same feedback, and keep the trust scores as is.

For one object this module produces a full affordance map from three sources,
all judged by the SAME, unchanged decision layer (src/decision/trust_score.py):

  llm_mapped      LLM action words mapped onto the 18 trained actions (alias table)
  llm_open_vocab  the LLM's raw words, CLIP-encoded and scored directly by the
                  language-grounded model (src/models/open_vocab.py)
  scan            every one of the 18 trained actions, no LLM at all — the
                  baseline the LLM is compared against

Only the way candidate actions are chosen changes; how trust is computed does not.
New words are treated as hand-contact actions (the blade safety rule applies to
them) because we cannot know otherwise — a conservative choice.
"""
from __future__ import annotations

import re

import numpy as np

from src.data.constants import AFFORDANCES
from src.decision.evidence import Observation
from src.decision.trust_score import evaluate_request
from src.models.open_vocab import NEW_WORD_POS_WEIGHT
from src.utils.trust import sigmoid

# Action families (added 23 Nov 2026, after the first held-out evaluation — results with and without
# are both reported). An LLM says "grasp" for any hand grasp; 3D AffordanceNet splits it into
# `grasp` (handles, thin parts) and `wrap_grasp` (hand around a body). For a word in a family, the
# 3D model decides which member applies: the mapped action if it is supported, else a supported
# family member. The trust layer itself is untouched.
ACTION_FAMILIES = {"grasp": ("grasp", "wrap_grasp"), "wrap_grasp": ("wrap_grasp", "grasp")}

ALIASES = {
    "grasp": ("grasp", "grab", "hold", "pick up", "pickup", "grip", "carry", "hold by handle", "hold handle"),
    "contain": ("contain", "store", "hold liquid", "hold items", "keep inside", "fill", "hold contents"),
    "lift": ("lift", "raise", "elevate"),
    "openable": ("open", "close", "opening", "shut", "unlatch", "unscrew", "uncap", "remove cap", "twist open"),
    "layable": ("lay on", "lie on", "rest on", "lie down", "sleep on"),
    "sittable": ("sit", "sit on", "seat", "sit upon"),
    "support": ("support", "hold up", "prop up", "bear weight", "place on", "put things on"),
    "wrap_grasp": ("wrap grasp", "wrap around", "wrap hand around", "enclose hand", "hand around", "hold body"),
    "pourable": ("pour", "dispense", "pour out", "pour from", "drink from", "serve"),
    "move": ("move", "transport", "relocate", "slide", "drag along"),
    "displaY": ("display", "show", "present", "view screen"),
    "pushable": ("push", "press against", "pushable"),
    "pull": ("pull", "tug", "pull open"),
    "listen": ("listen", "hear", "play sound", "audio"),
    "wear": ("wear", "put on", "dress", "wearable"),
    "press": ("press", "press down", "squeeze", "depress", "operate button", "push button"),
    "cut": ("cut", "slice", "chop", "sever", "carve"),
    "stab": ("stab", "pierce", "puncture", "thrust", "poke"),
}


def normalize_phrase(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def map_action(value: str) -> str | None:
    """Map an LLM action phrase to one trained action, or None if unclear.
    Exact alias matches win; otherwise a unique containment match."""
    phrase = normalize_phrase(value)
    if not phrase:
        return None
    hits = set()
    for canonical, aliases in ALIASES.items():
        for alias in aliases:
            a = normalize_phrase(alias)
            if phrase == a:
                return canonical
            if len(a) >= 4 and re.search(rf"\b{re.escape(a)}\b", phrase):
                hits.add(canonical)
    return hits.pop() if len(hits) == 1 else None


def parse_llm(llm: dict) -> list[dict]:
    rows, seen = [], set()
    for item in llm.get("affordances", []):
        if isinstance(item, str):
            word, why = item, ""
        elif isinstance(item, dict):
            word = str(item.get("action", item.get("name", "")))
            why = str(item.get("rationale", item.get("reason", "")))
        else:
            continue
        key = normalize_phrase(word)
        if key and key not in seen:
            seen.add(key)
            rows.append({"llm_action": word, "rationale": why, "mapped_to": map_action(word)})
    return rows


def _summary(rec: dict) -> dict:
    sel = next((c for c in rec["candidates"] if c["id"] == rec["selected"]), None)
    best = sel or (max(rec["candidates"], key=lambda c: c["trust_score"]) if rec["candidates"] else None)
    return {"verdict": rec["decision"]["verdict"], "decision": rec["decision"]["decision"],
            "trust_score": sel["trust_score"] if sel else None,
            "best_candidate_score": best["trust_score"] if best else None,
            "region_points": sel["points"] if sel else [],
            "n_candidates": len(rec["candidates"]),
            "supported": sel is not None}


def discover(xyz: np.ndarray, prob18: np.ndarray, prob_ref18: np.ndarray, logits_words: np.ndarray | None,
             llm: dict | None, cfg: dict, *, model: str, ref_model: str, view: str, object_type: str | None,
             seen_in_training: bool | None, meta: dict | None = None, keep_records: bool = False,
             grasp_family: bool = True) -> dict:
    """Full affordance map for one object.

    prob18 / prob_ref18: calibrated [N, 18] probabilities (primary / reference model).
    logits_words: raw logits [N, K] of the primary (language) model for the LLM's
    K raw words, in the order of parse_llm(llm); None skips open-vocabulary scoring.
    """
    rows = parse_llm(llm) if llm else []
    words = [r["llm_action"] for r in rows]
    vocab = list(AFFORDANCES)
    prob, prob_ref = prob18, prob_ref18
    word_cols = {}
    if logits_words is not None and words:
        pw = sigmoid(logits_words - np.log(NEW_WORD_POS_WEIGHT)).astype(np.float32)
        names = [f"llm:{normalize_phrase(w)}" for w in words]
        word_cols = dict(zip(words, names))
        vocab += names
        prob = np.concatenate([prob18, pw], axis=1)
        prob_ref = np.concatenate([prob_ref18, np.full_like(pw, np.nan)], axis=1)
    obs = Observation(xyz=xyz, prob=prob, model=model, view=view, prob_ref=prob_ref, ref_model=ref_model,
                      object_type=object_type, object_type_seen_in_training=seen_in_training,
                      meta=meta or {}, vocab=vocab, extra_contact_actions=tuple(word_cols.values()))

    def run(action):
        rec = evaluate_request(obs, action, cfg)
        out = _summary(rec)
        if keep_records:
            out["record"] = rec
        return out

    scan = {a: run(a) for a in AFFORDANCES}
    llm_rows = []
    def resolve(action):
        """The family member the 3D model supports (the mapped action itself if it is supported)."""
        fam = ACTION_FAMILIES.get(action, (action,)) if grasp_family else (action,)
        return next((m for m in fam if scan[m]["supported"]), action)

    for r in rows:
        row = dict(r)
        if r["mapped_to"]:
            row["resolved_to"] = resolve(r["mapped_to"])
            row["mapped_result"] = scan[row["resolved_to"]] if not keep_records else run(row["resolved_to"])
        if r["llm_action"] in word_cols:
            row["open_vocab_result"] = run(word_cols[r["llm_action"]])
        llm_rows.append(row)
    mapped = sorted({r["mapped_to"] for r in rows if r["mapped_to"]})
    resolved = {}
    for r in llm_rows:
        if r.get("mapped_to"):
            resolved.setdefault(r["resolved_to"], r["mapped_to"])
    return {
        "object_type_llm": (llm or {}).get("object_type"),
        "llm_summary": (llm or {}).get("summary"),
        "llm_actions": llm_rows,
        "llm_mapped_actions": mapped,
        "llm_unmapped_words": [r["llm_action"] for r in rows if not r["mapped_to"]],
        "scan_supported": [a for a in AFFORDANCES if scan[a]["supported"]],
        "final_map": [{"action": a, "source": "llm_mapped" if src == a else f"llm_mapped ({src} → {a}, grasp family)",
                       **{k: v for k, v in scan[a].items() if k != "record"}}
                      for a, src in sorted(resolved.items()) if scan[a]["supported"]],
        "grasp_family": grasp_family,
        "scan": {a: {k: v for k, v in s.items() if k != "record"} for a, s in scan.items()},
        "open_vocab_note": f"new words calibrated with the capped offset log({NEW_WORD_POS_WEIGHT:.0f})",
    }
