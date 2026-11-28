"""Tests for the explainable trust decision (src/decision/).

All inputs are synthetic and built by hand, so every expected value can be
worked out on paper: a 'knife' whose points run along x, handle at x < 0 and
blade at x > 0. No trained model or dataset is needed.

Run:  python -m pytest tests/ -v     (or: python -m unittest discover tests)
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.constants import AFFORDANCES  # noqa: E402
from src.decision.config import config_hash, validate_config  # noqa: E402
from src.decision.evidence import Observation  # noqa: E402
from src.decision.explain import to_text  # noqa: E402
from src.decision.trust_score import (CONDITIONAL, FACTORS, INSUFFICIENT, NOT_TRUSTED, TRUSTED,  # noqa: E402
                                      evaluate_request)

G, CUT, STAB, POUR = (AFFORDANCES.index(a) for a in ("grasp", "cut", "stab", "pourable"))


def make_config(**over) -> dict:
    cfg = {
        "proposal": {"support_threshold": 0.3, "knn": 10, "min_region_points": 20},
        "factors": {"support": {"weight": 0.4}, "coherence": {"weight": 0.2},
                    "corroboration": {"weight": 0.2}, "condition_reliability": {"weight": 0.2}},
        "reliability_table": {"language|full_3d": {"value": 0.9, "source": "test"},
                              "language|single_view": {"value": 0.6, "source": "test"}},
        "rules": {"min_points_in_cloud": 256,
                  "contact_actions": ["grasp", "wrap_grasp", "lift", "move", "pushable", "pull", "press", "openable"],
                  "hazard_actions": ["cut", "stab"], "hazard_threshold": 0.3, "max_hazard_overlap": 0.05,
                  "min_condition_reliability": 0.75, "cap_if_object_type_unknown": True,
                  "cap_if_factor_missing": True},
        "verdict": {"not_trusted_below": 30.0, "trusted_at_least": 60.0},
    }
    for k, v in over.items():
        cfg[k] = v
    validate_config(cfg)
    return cfg


def knife(n=1024, seed=0):
    """Points along a thin bar: x in [-1, 1]; handle = x < 0, blade = x >= 0."""
    rng = np.random.default_rng(seed)
    xyz = np.c_[rng.uniform(-1, 1, n), rng.normal(0, 0.03, n), rng.normal(0, 0.03, n)].astype(np.float32)
    return xyz, xyz[:, 0] < 0, xyz[:, 0] >= 0


def obs(xyz, prob, prob_ref="same", **kw):
    ref = prob.copy() if isinstance(prob_ref, str) else prob_ref
    return Observation(xyz=xyz, prob=prob, model=kw.get("model", "language"), view=kw.get("view", "full_3d"),
                       prob_ref=ref, ref_model=None if ref is None else "baseline",
                       object_type=kw.get("object_type", "Knife"),
                       object_type_seen_in_training=kw.get("seen", True))


def selected(rec):
    return next((c for c in rec["candidates"] if c["id"] == rec["selected"]), None)


class TestScenarios(unittest.TestCase):
    def setUp(self):
        self.cfg = make_config()
        self.xyz, self.handle, self.blade = knife()

    # 1. strong evidence, every mandatory check passes
    def test_strong_safe_action_is_trusted(self):
        p = np.zeros((len(self.xyz), 18), np.float32)
        p[self.handle, G] = 0.9
        p[self.blade, CUT] = 0.9
        rec = evaluate_request(obs(self.xyz, p), "grasp", self.cfg)
        s = selected(rec)
        self.assertEqual(rec["decision"]["verdict"], TRUSTED)
        self.assertTrue(all(c["result"] != "fail" for c in rec["request_checks"] + s["checks"]))
        self.assertTrue(set(s["points"]) <= set(np.flatnonzero(self.handle)))   # region is the handle
        self.assertGreaterEqual(s["trust_score"], 60)

    # 2. a mandatory rule violation is never hidden by a high score
    def test_mandatory_violation_overrides_high_score(self):
        p = np.zeros((len(self.xyz), 18), np.float32)
        p[self.blade, G] = 0.95            # 'grasp' predicted on the blade...
        p[self.blade, CUT] = 0.95          # ...which is a cutting edge
        rec = evaluate_request(obs(self.xyz, p), "grasp", self.cfg)
        cand = rec["candidates"][0]
        self.assertGreaterEqual(cand["trust_score"], self.cfg["verdict"]["trusted_at_least"])
        self.assertEqual(cand["verdict"], NOT_TRUSTED)
        self.assertEqual(rec["decision"]["verdict"], NOT_TRUSTED)
        self.assertIsNone(rec["selected"])
        c3 = next(c for c in cand["checks"] if c["id"] == "C3")
        self.assertEqual(c3["result"], "fail")
        self.assertIn("C3", " ".join(rec["decision"]["reasons"]))

    # 3. weak, contradicted evidence
    def test_weak_contradictory_evidence_is_not_trusted(self):
        p = np.zeros((len(self.xyz), 18), np.float32)
        p[self.handle, G] = 0.32                     # barely above the support threshold
        ref = np.zeros_like(p)                       # the second model sees nothing there
        rng = np.random.default_rng(1)
        speckle = self.handle & (rng.random(len(p)) < 0.5)
        p[~speckle, G] = 0.0                         # scattered support: low coherence
        rec = evaluate_request(obs(self.xyz, p, ref), "grasp", self.cfg)
        self.assertNotEqual(rec["decision"]["verdict"], TRUSTED)
        for c in rec["candidates"]:
            self.assertEqual(c["factors"]["corroboration"]["value"], 0.0)
            self.assertLess(c["trust_score"], self.cfg["verdict"]["trusted_at_least"])

    # 4a. incomplete information: no reference model, unknown object type
    def test_missing_evidence_is_not_treated_as_valid(self):
        p = np.zeros((len(self.xyz), 18), np.float32)
        p[self.handle, G] = 0.9
        rec = evaluate_request(obs(self.xyz, p, None, seen=None), "grasp", self.cfg)
        s = selected(rec)
        corr = s["factors"]["corroboration"]
        self.assertIsNone(corr["value"])
        self.assertEqual(corr["contribution"], 0.0)               # contributes nothing...
        self.assertIn("not measured", corr["deduction"])          # ...and says so
        self.assertEqual(rec["decision"]["verdict"], CONDITIONAL)   # capped, not Trusted
        self.assertTrue(any("C6" in u for u in rec["uncertainties"]))
        self.assertTrue(any("C5" in u for u in rec["uncertainties"]))

    # 4b. no supporting evidence at all
    def test_no_support_is_insufficient_evidence(self):
        p = np.zeros((len(self.xyz), 18), np.float32)
        p[self.handle, POUR] = 0.9                               # supports something else
        rec = evaluate_request(obs(self.xyz, p), "grasp", self.cfg)
        self.assertEqual(rec["decision"]["verdict"], INSUFFICIENT)
        self.assertEqual(rec["candidates"], [])
        self.assertEqual(rec["request_checks"][1]["result"], "fail")

    # 4c. invalid input
    def test_invalid_input_is_rejected_explicitly(self):
        p = np.zeros((len(self.xyz), 18), np.float32)
        xyz = self.xyz.copy()
        xyz[0, 0] = np.nan
        rec = evaluate_request(obs(xyz, p), "grasp", self.cfg)
        self.assertEqual(rec["decision"]["verdict"], INSUFFICIENT)
        self.assertEqual(rec["request_checks"][0]["result"], "fail")
        rec = evaluate_request(obs(self.xyz, p), "fly", self.cfg)
        self.assertIn("unknown action", rec["request_checks"][0]["evidence"])

    # 5a. two candidates: the safe handle is preferred, and the blade's rejection is explained
    def test_prefers_safe_candidate_and_explains(self):
        p = np.zeros((len(self.xyz), 18), np.float32)
        p[self.handle, G] = 0.6
        p[self.blade, G] = 0.95                   # stronger support, but on the blade
        p[self.blade, STAB] = 0.9
        rec = evaluate_request(obs(self.xyz, p), "grasp", self.cfg)
        self.assertEqual(len(rec["candidates"]), 2)
        s = selected(rec)
        self.assertTrue(set(s["points"]) <= set(np.flatnonzero(self.handle)))
        other = next(c for c in rec["candidates"] if not c["selected"])
        self.assertIn("C3", other["why_not_selected"])

    # 5b. two safe candidates: the higher score wins, and the gap is named
    def test_prefers_higher_score_and_names_the_gap(self):
        p = np.zeros((len(self.xyz), 18), np.float32)
        left = self.xyz[:, 0] < -0.5
        right = self.xyz[:, 0] > 0.5
        p[left, G] = 0.9
        p[right, G] = 0.4
        rec = evaluate_request(obs(self.xyz, p), "grasp", self.cfg)
        s = selected(rec)
        self.assertTrue(set(s["points"]) <= set(np.flatnonzero(left)))
        other = next(c for c in rec["candidates"] if not c["selected"])
        self.assertLess(other["trust_score"], s["trust_score"])
        self.assertIn("support", other["why_not_selected"])

    # 6. the score responds to its inputs, by exactly the documented amount
    def test_score_changes_with_inputs(self):
        p = np.zeros((len(self.xyz), 18), np.float32)
        p[self.handle, G] = 0.9
        full = selected(evaluate_request(obs(self.xyz, p), "grasp", self.cfg))
        single = evaluate_request(obs(self.xyz, p, view="single_view"), "grasp", self.cfg)
        s = selected(single)
        w = self.cfg["factors"]["condition_reliability"]["weight"]
        self.assertAlmostEqual(full["trust_score"] - s["trust_score"], 100 * w * (0.9 - 0.6), places=1)
        self.assertEqual(single["decision"]["verdict"], CONDITIONAL)       # C4 caps the verdict
        p[self.handle, CUT] = 0.9                                          # now the handle is a hazard
        self.assertEqual(evaluate_request(obs(self.xyz, p), "grasp", self.cfg)["decision"]["verdict"], NOT_TRUSTED)

    # 7. reproducible
    def test_deterministic(self):
        p = np.zeros((len(self.xyz), 18), np.float32)
        p[self.handle, G] = 0.9
        a = evaluate_request(obs(self.xyz, p), "grasp", self.cfg)
        b = evaluate_request(obs(self.xyz, p), "grasp", self.cfg)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        self.assertEqual(a["reproducibility"]["config_hash"], config_hash(self.cfg))


class TestScoreArithmetic(unittest.TestCase):
    def setUp(self):
        self.cfg = make_config()
        self.xyz, self.handle, _ = knife()

    def test_score_equals_documented_formula(self):
        p = np.zeros((len(self.xyz), 18), np.float32)
        p[self.handle, G] = 0.7
        s = selected(evaluate_request(obs(self.xyz, p), "grasp", self.cfg))
        manual = 100 * sum(self.cfg["factors"][f]["weight"] * s["factors"][f]["value"] for f in FACTORS)
        self.assertAlmostEqual(s["trust_score"], manual, places=2)
        self.assertAlmostEqual(s["trust_score"], sum(s["factors"][f]["contribution"] for f in FACTORS), places=2)
        self.assertAlmostEqual(s["factors"]["support"]["value"], 0.7, places=5)
        for f in FACTORS:
            self.assertGreaterEqual(s["factors"][f]["value"], 0.0)
            self.assertLessEqual(s["factors"][f]["value"], 1.0)

    def test_config_rejects_bad_weights(self):
        bad = make_config()
        bad["factors"]["support"]["weight"] = 0.5            # weights now sum to 1.1
        with self.assertRaises(ValueError):
            validate_config(bad)
        bad["factors"]["support"]["weight"] = -0.2
        with self.assertRaises(ValueError):
            validate_config(bad)

    def test_explanation_matches_decision_and_claims_nothing_extra(self):
        p = np.zeros((len(self.xyz), 18), np.float32)
        p[self.handle, G] = 0.9
        rec = evaluate_request(obs(self.xyz, p), "grasp", self.cfg)
        text = to_text(rec)
        self.assertIn(f"VERDICT: {rec['decision']['verdict']}", text)
        self.assertIn(f"region #{rec['selected']}", text)
        self.assertIn(f"{selected(rec)['trust_score']:.1f}", text)
        self.assertIn("not proof that the action is correct", text)
        self.assertNotIn("guaranteed", text.lower())
        self.assertNotIn("historical evidence", text)          # no bands configured -> none claimed


if __name__ == "__main__":
    unittest.main()
