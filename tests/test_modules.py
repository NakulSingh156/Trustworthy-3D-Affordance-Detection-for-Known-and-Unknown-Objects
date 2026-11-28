"""Unit and integration tests for the modules outside the decision layer.

Unit tests use small hand-made inputs whose expected values can be worked out on
paper. Integration tests use the trained checkpoints and the processed dataset and
are skipped automatically if those files are missing (for example on a fresh clone
before `scripts/00_preprocess.py` and training).

Run:  python -m pytest tests/ -v
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.constants import AFFORDANCES  # noqa: E402
from src.data.dataset import normalise_unit_sphere, random_rotate_up, simulate_single_view  # noqa: E402
from src.decision.config import config_hash, load_config, validate_config  # noqa: E402
from src.decision.discovery import map_action, parse_llm  # noqa: E402
from src.decision.evidence import knn_indices, propose_regions  # noqa: E402
from src.decision.llm import LLM, _parse, cached_ask  # noqa: E402
from src.utils.metrics import auc_per_channel, iou_per_channel  # noqa: E402
from src.utils.trust import ece, offset_fix, sigmoid  # noqa: E402

CKPT = ROOT / "outputs" / "checkpoints"
PROC = ROOT / "data" / "processed"
SHIPPED_HASH = "954bbcf91900"


# ------------------------------------------------------------------ data
class TestData(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.xyz = (self.rng.normal(size=(1024, 3)) * [3.0, 1.0, 0.5] + [5.0, -2.0, 1.0]).astype(np.float32)

    def test_normalise_centres_and_scales_to_unit_sphere(self):
        n = normalise_unit_sphere(self.xyz)
        np.testing.assert_allclose(n.mean(0), 0.0, atol=1e-5)
        self.assertAlmostEqual(float(np.linalg.norm(n, axis=1).max()), 1.0, places=5)

    def test_rotation_keeps_the_up_axis_and_distances(self):
        n = normalise_unit_sphere(self.xyz)
        r = random_rotate_up(n, self.rng)
        np.testing.assert_allclose(r[:, 1], n[:, 1], atol=1e-6)                      # y (up) unchanged
        np.testing.assert_allclose(np.linalg.norm(r, axis=1), np.linalg.norm(n, axis=1), atol=1e-5)

    def test_single_view_returns_a_visible_subset(self):
        sphere = self.rng.normal(size=(4096, 3))
        sphere /= np.linalg.norm(sphere, axis=1, keepdims=True)
        idx = simulate_single_view(sphere, self.rng)
        self.assertEqual(len(idx), len(np.unique(idx)))
        self.assertTrue(((idx >= 0) & (idx < len(sphere))).all())
        frac = len(idx) / len(sphere)
        self.assertGreater(frac, 0.1)          # a camera sees part of a sphere ...
        self.assertLess(frac, 0.7)             # ... but never all of it


# ------------------------------------------------------------------ calibration and metrics
class TestCalibrationAndMetrics(unittest.TestCase):
    def test_offset_fix_equals_sigmoid_of_shifted_logit(self):
        z = np.array([[np.log(4.0), 0.0]], dtype=np.float64)
        w = np.array([4.0, 4.0])
        p = offset_fix(z, w)
        self.assertAlmostEqual(float(p[0, 0]), 0.5, places=6)              # σ(log 4 − log 4) = 0.5
        self.assertAlmostEqual(float(p[0, 1]), 0.2, places=6)              # σ(−log 4) = 1/5

    def test_offset_fix_removes_the_weighting_bias(self):
        rng = np.random.default_rng(1)
        true_p = rng.uniform(0.01, 0.6, 200_000)
        y = rng.random(true_p.size) < true_p
        w = np.array([20.0])
        z = (np.log(true_p / (1 - true_p)) + np.log(w))[:, None]           # what weighted training produces
        before = ece(sigmoid(z).ravel(), y)
        after = ece(offset_fix(z, w).ravel(), y)
        self.assertGreater(before, 0.2)
        self.assertLess(after, 0.01)

    def test_ece_hand_values(self):
        self.assertAlmostEqual(ece(np.ones(10), np.array([1, 0] * 5, bool)), 0.5, places=6)
        self.assertAlmostEqual(ece(np.full(10, 0.5), np.array([1, 0] * 5, bool)), 0.0, places=6)

    def test_iou_hand_example_and_empty_channel(self):
        pred = np.array([[1, 0], [1, 0], [0, 0], [0, 0]], float)
        gt = np.array([[1, 0], [0, 0], [1, 0], [0, 0]], float)
        iou = iou_per_channel(pred, gt)
        self.assertAlmostEqual(iou[0], 1 / 3, places=6)
        self.assertTrue(np.isnan(iou[1]))                                   # no positives: excluded, not zero

    def test_auc_perfect_and_reversed_ranking(self):
        gt = np.array([[0], [0], [1], [1]], float)
        self.assertEqual(auc_per_channel(np.array([[0.1], [0.2], [0.8], [0.9]]), gt)[0], 1.0)
        self.assertEqual(auc_per_channel(np.array([[0.9], [0.8], [0.2], [0.1]]), gt)[0], 0.0)


# ------------------------------------------------------------------ region proposal (agreement rule)
class TestRegionProposal(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.a = rng.normal([0, 0, 0], 0.02, (30, 3))        # 30-point cluster
        self.b = rng.normal([1, 0, 0], 0.02, (12, 3))        # 12-point cluster, far away
        self.rest = rng.normal([0, 1, 0], 0.02, (60, 3))     # unsupported points
        self.xyz = np.vstack([self.a, self.b, self.rest])
        self.knn = knn_indices(self.xyz, 10)

    def test_small_fragment_is_set_aside(self):
        p = np.zeros(len(self.xyz)); p[:42] = 0.9
        regions, fragments = propose_regions(p, self.knn, threshold=0.3, min_points=20)
        self.assertEqual([len(r) for r in regions], [30])
        self.assertEqual(fragments, [12])

    def test_support_threshold_is_inclusive(self):
        p = np.zeros(len(self.xyz)); p[:30] = 0.3
        self.assertEqual(len(propose_regions(p, self.knn, 0.3, 20)[0]), 1)
        p[:30] = 0.299
        self.assertEqual(propose_regions(p, self.knn, 0.3, 20), ([], []))


# ------------------------------------------------------------------ LLM interface
class TestLLMInterface(unittest.TestCase):
    def test_action_words_map_to_trained_actions(self):
        cases = {"pick up": "grasp", "Pour out": "pourable", "slice": "cut", "sit on": "sittable",
                 "wrap hand around": "wrap_grasp", "fly": None, "": None}
        for word, want in cases.items():
            self.assertEqual(map_action(word), want, word)

    def test_parse_llm_accepts_strings_and_dicts_and_removes_duplicates(self):
        rows = parse_llm({"affordances": ["grasp", {"action": "Grasp"}, {"name": "pour", "reason": "spout"}, 3]})
        self.assertEqual([r["llm_action"] for r in rows], ["grasp", "pour"])
        self.assertEqual(rows[1]["mapped_to"], "pourable")
        self.assertEqual(rows[1]["rationale"], "spout")

    def test_json_answer_is_extracted_or_rejected(self):
        got = _parse('Sure! ```json\n{"object_type": "mug", "affordances": ["grasp"]}\n```')
        self.assertEqual(got["object_type"], "mug")
        with self.assertRaises(RuntimeError):
            _parse('{"object_type": "mug"}')                                  # no affordances list
        with self.assertRaises(RuntimeError):
            _parse("I cannot answer")

    def test_bad_llm_spec_is_rejected(self):
        for spec in ("foo:bar", "ollama:", "gemma3"):
            with self.assertRaises(ValueError):
                LLM(spec)

    def test_cached_answer_is_reused_without_asking(self):
        class NeverAsk:
            slug, name, prompt_name, prompt = "fake_model", "fake", "vocab", ""

            def ask(self, *_):
                raise AssertionError("the LLM must not be called when an answer is cached")

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "fake_model"; p.mkdir()
            (p / "obj_1.json").write_text(json.dumps({"response": {"affordances": ["grasp"]}}))
            rec = cached_ask(np.zeros((8, 3)), Path(d), "obj_1", NeverAsk())
            self.assertEqual(rec["response"]["affordances"], ["grasp"])
            self.assertIsNone(cached_ask(np.zeros((8, 3)), Path(d), "obj_1", None))


# ------------------------------------------------------------------ configuration and model
class TestConfigAndModel(unittest.TestCase):
    def test_shipped_trust_configuration_is_valid_and_unchanged(self):
        cfg = load_config()
        validate_config(cfg)
        self.assertAlmostEqual(sum(f["weight"] for f in cfg["factors"].values()), 1.0, places=5)
        self.assertEqual(cfg["proposal"]["support_threshold"], 0.3)
        self.assertEqual(cfg["proposal"]["min_region_points"], 20)
        self.assertEqual(config_hash(cfg), SHIPPED_HASH)

    def test_dgcnn_forward_shape(self):
        import torch
        from src.models.dgcnn import BaselineAffordanceNet
        torch.manual_seed(0)
        m = BaselineAffordanceNet(num_affordances=len(AFFORDANCES)).eval()
        with torch.no_grad():
            out = m(torch.randn(2, 256, 3))
        self.assertEqual(tuple(out.shape), (2, 256, 18))
        self.assertTrue(torch.isfinite(out).all())


# ------------------------------------------------------------------ integration (trained models + data)
@unittest.skipUnless((CKPT / "language_fix_best.pt").exists() and (PROC / "val" / "labels.npy").exists(),
                     "checkpoints or processed data not present")
class TestIntegration(unittest.TestCase):
    def test_trained_models_rank_true_points_first(self):
        import torch
        from src.data.dataset import AffordanceDataset
        from src.models.load import load_model
        ds = AffordanceDataset("val", num_points=1024)
        first = {}
        for i, c in enumerate(ds.categories):
            first.setdefault(c, i)
        rows = sorted(first.values())                                  # one object of every type
        pf = np.load(ROOT / "outputs" / "pos_fraction_train.npy")
        w = np.clip((1 - pf) / np.maximum(pf, 1e-6), 1.0, 50.0)
        for tag, kind in (("language_fix", "language"), ("baseline_fix", "baseline")):
            m, _ = load_model(tag, kind)
            preds, gts = [], []
            with torch.no_grad():
                for i in rows:
                    it = ds[i]
                    preds.append(offset_fix(m(it["xyz"][None]).numpy(), w)[0]); gts.append(it["label"].numpy())
            p, g = np.stack(preds), np.stack(gts)
            self.assertTrue(((p >= 0) & (p <= 1)).all())
            self.assertGreater(float(np.nanmean(auc_per_channel(p, g))), 0.9, tag)

    @unittest.skipUnless((ROOT / "data/raw/modelnet40/demo/cup_0091.off").exists(), "demo mesh not present")
    def test_unknown_object_pipeline_reproduces_the_saved_run(self):
        saved = ROOT / "outputs/unknown_affordance/cup_0091"
        ans = saved / "llm/gemma3_4b/answer.json"
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, str(ROOT / "scripts/18_unknown_affordance.py"),
                                str(ROOT / "data/raw/modelnet40/demo/cup_0091.off"), "--up", "z",
                                "--llm-json", str(ans), "--out-dir", d], capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(r.returncode, 0, r.stderr[-500:])
            new = json.loads((Path(d) / "cup_0091" / "summary.json").read_text())
        old = json.loads((saved / "summary.json").read_text())
        self.assertEqual(new["trust_config_hash"], SHIPPED_HASH)
        key = lambda s: [(i["label"], i["n_points"], round(i["trust"], 1), i["verdict"]) for i in s["supported"]]
        self.assertEqual(key(new), key(old))
        self.assertEqual(new["deferred"], old["deferred"])
        self.assertTrue(all(i["verdict"] != "Trusted" for i in new["supported"]))   # unknown object: never Trusted


if __name__ == "__main__":
    unittest.main()
