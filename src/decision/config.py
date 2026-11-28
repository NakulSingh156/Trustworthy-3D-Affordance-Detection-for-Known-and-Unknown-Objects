"""The trust configuration: weights, thresholds and rules, all in one auditable file.

`configs/trust_config.json` is written by `scripts/16_fit_trust_score.py`, which
fits the factor weights and verdict thresholds on held-out validation data and
records where every number came from. Nothing in the scoring code hardcodes a
weight or threshold; it all comes from this file, and every decision record
carries the file's hash so a result can be traced to the exact configuration.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "configs" / "trust_config.json"

REQUIRED_KEYS = ("proposal", "factors", "reliability_table", "rules", "verdict")


def load_config(path: str | Path = DEFAULT_PATH) -> dict:
    cfg = json.loads(Path(path).read_text())
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    """Fail loudly on a malformed configuration rather than score with it."""
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"trust config is missing {missing}")
    weights = [f["weight"] for f in cfg["factors"].values()]
    if any(w < 0 for w in weights):
        raise ValueError("factor weights must be non-negative")
    if abs(sum(weights) - 1.0) > 1e-6:
        raise ValueError(f"factor weights must sum to 1, got {sum(weights):.6f}")
    v = cfg["verdict"]
    if not 0 <= v["not_trusted_below"] <= v["trusted_at_least"] <= 100:
        raise ValueError("need 0 <= not_trusted_below <= trusted_at_least <= 100")


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
