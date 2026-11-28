"""Trust evaluation of a proposed action, with a full audit trail.

Pipeline (one call to `evaluate_request`):
  1. validate the input                                   (mandatory check C1)
  2. extract evidence: candidate regions for the action   (evidence.propose_regions)
  3. require enough supporting evidence                   (mandatory check C2)
  4. per candidate region:
       - four factor scores in [0, 1], each with its evidence
       - trust score = 100 * sum_i weight_i * factor_i     (weights from config)
       - mandatory safety check                           (C3, never overridden)
       - advisory checks that cap the verdict             (C4-C6)
       - verdict from documented rules
  5. select the best candidate that passes every mandatory check
  6. return one record: decision, scores, evidence, checks, alternatives

Four quantities are kept apart on purpose and never substituted for each other:
  model confidence   the calibrated probability the model gives the region's points
  trust score        weighted aggregate of four evidence factors (0-100)
  rule status        pass / fail / unknown / not applicable per check
  decision           what the robot should do, from the verdict

The trust score is a weighted evidence score, NOT a probability that the action
is correct. Its weights are fitted so it ranks regions by how often they turned
out correct on held-out validation data, and the empirical success rate of each
score band is reported next to it, labelled as such.
"""
from __future__ import annotations

import hashlib

import numpy as np

from src.data.constants import AFFORDANCES, AFFORDANCE_DISPLAY
from src.decision.config import config_hash
from src.decision.evidence import Observation, knn_indices, propose_regions

FACTORS = ("support", "coherence", "corroboration", "condition_reliability")
TRUSTED, CONDITIONAL, NOT_TRUSTED, INSUFFICIENT = (
    "Trusted", "Conditionally Trusted", "Not Trusted", "Insufficient Evidence")
DECISIONS = {
    TRUSTED: "ACT on the selected region",
    CONDITIONAL: "ACT ONLY AFTER CONFIRMATION (another view or a human check)",
    NOT_TRUSTED: "DO NOT ACT",
    INSUFFICIENT: "DEFER: not enough evidence to act; gather more (e.g. another view)",
}
VERDICT_CRITERIA = {
    TRUSTED: "every mandatory check passes, no advisory check caps the verdict, and the trust score is at "
             "or above the trusted threshold",
    CONDITIONAL: "no mandatory check fails, but either the trust score lies between the two thresholds or an "
                 "advisory check (unreliable viewing condition, unfamiliar object, unmeasured factor) caps it",
    NOT_TRUSTED: "a mandatory check fails (whatever the score), or the trust score is below the rejection "
                 "threshold",
    INSUFFICIENT: "the input is invalid, or no part of the object has enough supporting evidence",
}
DEFINITIONS = {
    "model_confidence": "Mean calibrated probability (offset fix) the model assigns to the region's points "
                        "for the requested action. The model's own belief; one input to the trust score.",
    "trust_score": "100 x weighted sum of four evidence factors (support, coherence, corroboration, "
                   "condition reliability). A ranking score, not a probability of being correct.",
    "rule_status": "Result of each validation check. A failed mandatory check makes the action Not Trusted "
                   "whatever the trust score.",
    "decision": "What the robot should do, derived from the verdict.",
    "empirical_success": "How often regions in the same score band were correct (>= 50% of their points "
                         "truly afford the action) on held-out validation data. Historical evidence, "
                         "not a guarantee for this object.",
}


def _vocab(obs: Observation) -> list:
    """Names of the probability columns: the 18 trained actions, plus any
    open-vocabulary words appended by the unknown-object module."""
    return list(obs.vocab) if obs.vocab else list(AFFORDANCES)


def _name(obs: Observation, a: int) -> str:
    v = _vocab(obs)[a]
    return AFFORDANCE_DISPLAY.get(v, v)


def _is_contact(obs: Observation, action: str, cfg: dict) -> bool:
    return action in cfg["rules"]["contact_actions"] or action in obs.extra_contact_actions


def _input_hash(obs: Observation) -> str:
    h = hashlib.sha256()
    for arr in (obs.xyz, obs.prob, obs.prob_ref):
        if arr is not None:
            h.update(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
    return h.hexdigest()[:12]


# ------------------------------------------------------------------ checks
def check_input(obs: Observation, action: str, cfg: dict) -> dict:
    problems = []
    vocab = _vocab(obs)
    if vocab[:len(AFFORDANCES)] != list(AFFORDANCES):
        problems.append("the first 18 probability columns must be the trained actions")
    if action not in vocab:
        problems.append(f"unknown action '{action}'")
    if obs.xyz.ndim != 2 or obs.xyz.shape[1] != 3:
        problems.append(f"points have shape {obs.xyz.shape}, expected [N, 3]")
    elif obs.xyz.shape[0] < cfg["rules"]["min_points_in_cloud"]:
        problems.append(f"only {obs.xyz.shape[0]} points (need >= {cfg['rules']['min_points_in_cloud']})")
    if not np.isfinite(obs.xyz).all():
        problems.append("non-finite coordinates")
    if obs.prob.shape != (obs.xyz.shape[0], len(vocab)):
        problems.append(f"probabilities have shape {obs.prob.shape}, expected [{obs.xyz.shape[0]}, {len(vocab)}]")
    elif not (np.isfinite(obs.prob).all() and obs.prob.min() >= 0 and obs.prob.max() <= 1):
        problems.append("probabilities outside [0, 1] or non-finite")
    return {
        "id": "C1", "name": "Input validity", "mandatory": True,
        "what": "The object is a usable point cloud, the scores are valid probabilities, the action is known (one of the 18, or an LLM word being scored).",
        "evidence": "; ".join(problems) if problems else
        f"{obs.xyz.shape[0]} finite points, {len(vocab)} probabilities per point in [0, 1]"
        + (f" (18 trained actions + {len(vocab) - 18} LLM words)" if len(vocab) > 18 else "")
        + f", action '{action}' known",
        "result": "fail" if problems else "pass",
        "why": "Nothing downstream is meaningful on malformed input.",
        "impact": "Evaluation stops: Insufficient Evidence." if problems else "Evaluation continues.",
    }


def check_evidence(name: str, regions: list, fragments: list, cfg: dict) -> dict:
    pr = cfg["proposal"]
    ok = len(regions) > 0
    ev = (f"{len(regions)} candidate region(s) with >= {pr['min_region_points']} points scoring "
          f">= {pr['support_threshold']} for '{name}'")
    if fragments:
        ev += f"; {len(fragments)} smaller fragment(s) set aside (sizes {fragments[:5]})"
    return {
        "id": "C2", "name": "Sufficient supporting evidence", "mandatory": True,
        "what": f"At least one connected part of the object is supported for '{name}' by enough points.",
        "evidence": ev, "result": "pass" if ok else "fail",
        "why": "Acting on a handful of scattered points is guessing, not evidence.",
        "impact": "Candidates are scored." if ok else "No candidate to act on: Insufficient Evidence.",
    }


def check_hazard(obs: Observation, a: int, region: np.ndarray, cfg: dict) -> dict:
    r = cfg["rules"]
    action = _vocab(obs)[a]
    base = {"id": "C3", "name": "Hazard exclusion (safety)", "mandatory": True,
            "why": "A hand-contact action on a cutting edge or point can injure or damage; "
                   "this is a hard constraint, not a trade-off.",
            "what": f"For hand-contact actions, at most {r['max_hazard_overlap']:.0%} of the region may be "
                    f"scored >= {r['hazard_threshold']} for {', '.join(r['hazard_actions'])}."}
    if not _is_contact(obs, action, cfg):
        return {**base, "result": "not applicable",
                "evidence": f"'{_name(obs, a)}' is not a hand-contact action", "impact": "None."}
    hz = [AFFORDANCES.index(h) for h in r["hazard_actions"]]
    hazard_p = obs.prob[np.ix_(region, hz)].max(axis=1)
    frac = float((hazard_p >= r["hazard_threshold"]).mean())
    ok = frac <= r["max_hazard_overlap"]
    return {**base, "result": "pass" if ok else "fail",
            "evidence": f"{frac:.1%} of the region's {len(region)} points are scored >= {r['hazard_threshold']} "
                        f"for a hazard action (max hazard probability in region {hazard_p.max():.2f})",
            "impact": "None." if ok else "Mandatory failure: Not Trusted, whatever the trust score."}


def advisory_checks(obs: Observation, factors: dict, cfg: dict) -> list:
    r = cfg["rules"]
    out = []
    rel = factors["condition_reliability"]["value"]
    if rel is None:
        res, ev = "unknown", f"no measured reliability for model '{obs.model}' on '{obs.view}'"
    else:
        res = "pass" if rel >= r["min_condition_reliability"] else "fail"
        ev = (f"measured reliability {rel:.2f} for this model and view "
              f"(threshold {r['min_condition_reliability']})")
    out.append({"id": "C4", "name": "Operating condition is one where this model's confidence has held up",
                "mandatory": False, "what": "Measured honesty of this model in this viewing condition.",
                "evidence": ev, "result": res,
                "why": "Our validation shows some models' confidence breaks on single camera views.",
                "impact": "None." if res == "pass" else "Verdict capped at Conditionally Trusted."})
    seen = obs.object_type_seen_in_training
    if seen is True:
        res, ev = "pass", f"object type '{obs.object_type}' was in the training data"
    elif seen is False:
        res, ev = "fail", f"object type '{obs.object_type}' was never seen in training"
    else:
        res, ev = "unknown", "object type unknown"
    capped = res == "fail" or (res == "unknown" and r["cap_if_object_type_unknown"])
    out.append({"id": "C5", "name": "Familiar object type", "mandatory": False,
                "what": "The model has been trained on this kind of object.", "evidence": ev, "result": res,
                "why": "On unseen object types our models over-promise by ~0.4 even after calibration "
                       "(few-shot study).",
                "impact": "Verdict capped at Conditionally Trusted." if capped else "None."})
    missing = [f for f in FACTORS if factors[f]["value"] is None]
    out.append({"id": "C6", "name": "Evidence completeness", "mandatory": False,
                "what": "Every trust factor could be measured.",
                "evidence": "all factors measured" if not missing else f"not measurable: {', '.join(missing)}",
                "result": "pass" if not missing else "unknown",
                "why": "A missing factor contributes 0 to the score and must not be mistaken for good evidence.",
                "impact": "None." if not missing or not r["cap_if_factor_missing"]
                else "Verdict capped at Conditionally Trusted."})
    return out


# ------------------------------------------------------------------ factors
def factor_values(obs: Observation, a: int, region: np.ndarray, knn: np.ndarray, cfg: dict) -> dict:
    thr = cfg["proposal"]["support_threshold"]
    p = obs.prob[:, a]
    out = {}
    v = float(p[region].mean())
    out["support"] = {"value": v, "evidence": f"mean calibrated probability {v:.3f} over {len(region)} points "
                                              f"(min {p[region].min():.2f}, max {p[region].max():.2f})"}
    inside = np.zeros(len(p), dtype=bool)
    inside[region] = True
    v = float(inside[knn[region]].mean())
    out["coherence"] = {"value": v, "evidence": f"{v:.0%} of the region's nearest-neighbour links stay inside "
                                                f"the region (1.0 = one solid part)"}
    if obs.prob_ref is None:
        out["corroboration"] = {"value": None, "evidence": "no reference model available"}
    elif np.isnan(obs.prob_ref[:, a]).all():
        out["corroboration"] = {"value": None, "evidence": f"the reference model '{obs.ref_model}' cannot "
                                                           f"score '{_name(obs, a)}' (not in its 18 trained actions)"}
    else:
        v = float((obs.prob_ref[region, a] >= thr).mean())
        out["corroboration"] = {"value": v, "evidence": f"the independently trained '{obs.ref_model}' model also "
                                                        f"scores {v:.0%} of these points >= {thr}"}
    entry = cfg["reliability_table"].get(f"{obs.model}|{obs.view}")
    if entry is None:
        out["condition_reliability"] = {"value": None,
                                        "evidence": f"no validation measurement for {obs.model} on {obs.view}"}
    else:
        out["condition_reliability"] = {"value": float(entry["value"]), "evidence": entry["source"]}
    return out


def aggregate(factors: dict, cfg: dict) -> tuple[float, dict]:
    """Trust score = 100 * sum_i w_i * f_i. A factor that could not be measured
    contributes 0 (it is never assumed to be good)."""
    rows, total = {}, 0.0
    for f in FACTORS:
        w = cfg["factors"][f]["weight"]
        v = factors[f]["value"]
        contrib = 100.0 * w * (v if v is not None else 0.0)
        lost = 100.0 * w - contrib
        total += contrib
        rows[f] = {**factors[f], "weight": w, "contribution": contrib,
                   "deduction": None if lost < 0.05 else
                   (f"-{lost:.1f} points: not measured" if v is None else
                    f"-{lost:.1f} points: value {v:.2f} of a possible 1.00")}
    return total, rows


def empirical_band(score: float, cfg: dict) -> dict | None:
    for b in cfg.get("empirical_success_by_band", []):
        if b["low"] <= score < b["high"] or (score == 100 and b["high"] == 100):
            return b
    return None


def classify(score: float, checks: list, cfg: dict) -> tuple[str, list]:
    """Documented verdict rules. Mandatory failures are applied first and cannot
    be outweighed by the score."""
    v = cfg["verdict"]
    reasons = [f"failed mandatory check {c['id']} ({c['name']})" for c in checks
               if c["mandatory"] and c["result"] == "fail"]
    if reasons:
        return NOT_TRUSTED, reasons
    if score < v["not_trusted_below"]:
        return NOT_TRUSTED, [f"trust score {score:.1f} is below the rejection threshold {v['not_trusted_below']}"]
    caps = [f"{c['id']} {c['name']}: {c['result']}" for c in checks
            if not c["mandatory"] and c["impact"].startswith("Verdict capped")]
    if caps:
        return CONDITIONAL, ["verdict capped by " + "; ".join(caps)]
    if score >= v["trusted_at_least"]:
        return TRUSTED, [f"all mandatory checks pass and trust score {score:.1f} >= {v['trusted_at_least']}"]
    return CONDITIONAL, [f"all mandatory checks pass but trust score {score:.1f} is below the trusted "
                         f"threshold {v['trusted_at_least']}"]


# ------------------------------------------------------------------ pipeline
def evaluate_candidate(obs: Observation, a: int, region: np.ndarray, knn: np.ndarray, cfg: dict,
                       cid: int) -> dict:
    factors = factor_values(obs, a, region, knn, cfg)
    score, rows = aggregate(factors, cfg)
    checks = [check_hazard(obs, a, region, cfg)] + advisory_checks(obs, factors, cfg)
    verdict, reasons = classify(score, checks, cfg)
    p = obs.prob[region, a]
    return {
        "id": cid, "n_points": int(len(region)), "share_of_object": float(len(region) / len(obs.xyz)),
        "centroid": [round(float(c), 3) for c in obs.xyz[region].mean(0)],
        "points": region.tolist(),
        "model_confidence": {"mean": float(p.mean()), "max": float(p.max())},
        "factors": rows, "trust_score": round(score, 2), "checks": checks,
        "passes_mandatory": all(c["result"] != "fail" for c in checks if c["mandatory"]),
        "verdict": verdict, "verdict_reasons": reasons, "empirical_success": empirical_band(score, cfg),
    }


def candidate_regions(obs: Observation, a: int, knn: np.ndarray, cfg: dict) -> tuple[list, list]:
    """Candidate regions for action `a`, each with how it was formed.

    1. Connected regions of supported points.
    2. For hand-contact actions only: the same, after removing points scored as a
       hazard (cut / stab). When a handle and a blade are both supported they touch
       and form one region, which the safety check must reject; this second pass
       offers the handle on its own. Duplicates of (1) are dropped.
    Returns ([(region, origin), ...], fragment sizes)."""
    pr, r = cfg["proposal"], cfg["rules"]
    p = obs.prob[:, a]
    regions, fragments = propose_regions(p, knn, pr["support_threshold"], pr["min_region_points"])
    out = [(reg, "supported points") for reg in regions]
    if _is_contact(obs, _vocab(obs)[a], cfg):
        hz = [AFFORDANCES.index(h) for h in r["hazard_actions"]]
        hazard = obs.prob[:, hz].max(axis=1) >= r["hazard_threshold"]
        if hazard[p >= pr["support_threshold"]].any():
            safe, _ = propose_regions(np.where(hazard, 0.0, p), knn, pr["support_threshold"], pr["min_region_points"])
            seen = {frozenset(reg.tolist()) for reg in regions}
            out += [(reg, "supported points with hazard points removed") for reg in safe
                    if frozenset(reg.tolist()) not in seen]
    return out, fragments


def _why_not(alt: dict, best: dict) -> str:
    failed = [f"{c['id']} {c['name']}" for c in alt["checks"] if c["mandatory"] and c["result"] == "fail"]
    if failed:
        return f"fails mandatory check {', '.join(failed)}"
    gaps = {f: best["factors"][f]["contribution"] - alt["factors"][f]["contribution"] for f in FACTORS}
    worst = max(gaps, key=gaps.get)
    return (f"lower trust score ({alt['trust_score']:.1f} vs {best['trust_score']:.1f}); the largest gap is "
            f"{worst} ({alt['factors'][worst]['contribution']:.1f} vs {best['factors'][worst]['contribution']:.1f} points)")


def evaluate_request(obs: Observation, action: str, cfg: dict) -> dict:
    """Evaluate 'perform `action` on this object': the full decision record."""
    record = {
        "request": {"action": action, "model": obs.model, "reference_model": obs.ref_model, "view": obs.view,
                    "object_type": obs.object_type,
                    "object_type_seen_in_training": obs.object_type_seen_in_training,
                    "n_points": int(obs.xyz.shape[0]) if obs.xyz.ndim == 2 else None, "meta": obs.meta},
        "method": {
            "formula": "trust_score = 100 * (" + " + ".join(
                f"{cfg['factors'][f]['weight']:.3f}*{f}" for f in FACTORS) + ")",
            "weights": {f: cfg["factors"][f]["weight"] for f in FACTORS},
            "provenance": cfg.get("provenance"),
            "thresholds": cfg["verdict"], "proposal": cfg["proposal"],
            "calibration": cfg.get("calibration"),
        },
        "definitions": DEFINITIONS,
        "reproducibility": {"config_hash": config_hash(cfg), "input_hash": _input_hash(obs), "deterministic": True},
    }
    c1 = check_input(obs, action, cfg)
    if c1["result"] == "fail":
        record.update(request_checks=[c1], candidates=[], fragments_set_aside=[], selected=None,
                      decision={"verdict": INSUFFICIENT, "decision": DECISIONS[INSUFFICIENT],
                                "reasons": ["input failed validation: " + c1["evidence"]]},
                      uncertainties=["the input could not be evaluated"])
        return record

    a = _vocab(obs).index(action)
    knn = knn_indices(obs.xyz, cfg["proposal"]["knn"])
    regions, fragments = candidate_regions(obs, a, knn, cfg)
    c2 = check_evidence(_name(obs, a), regions, fragments, cfg)
    record.update(request_checks=[c1, c2], fragments_set_aside=fragments)
    if c2["result"] == "fail":
        record.update(candidates=[], selected=None,
                      decision={"verdict": INSUFFICIENT, "decision": DECISIONS[INSUFFICIENT],
                                "reasons": ["no part of the object is supported for this action: " + c2["evidence"]]},
                      uncertainties=["the model does not find this action on the visible object; "
                                     "either the object does not afford it or the relevant part is not visible"])
        return record

    cands = [{**evaluate_candidate(obs, a, r, knn, cfg, i), "origin": origin}
             for i, (r, origin) in enumerate(regions)]
    # rank: candidates that pass every mandatory check first, then by trust score
    order = sorted(cands, key=lambda c: (not c["passes_mandatory"], -c["trust_score"], c["id"]))
    best = order[0]
    selected = best if best["passes_mandatory"] else None
    for c in cands:
        c["selected"] = selected is not None and c["id"] == selected["id"]
        c["why_not_selected"] = None if c["selected"] else (
            _why_not(c, best) if c is not best else "every candidate fails a mandatory check")
    verdict = best["verdict"] if selected else NOT_TRUSTED
    reasons = best["verdict_reasons"] if selected else (
        ["every candidate region fails a mandatory check"] + best["verdict_reasons"])
    uncertainties = [f"{c['id']} {c['name']}: {c['evidence']}" for c in (selected or best)["checks"]
                     if c["result"] in ("unknown", "fail") and not c["mandatory"]]
    record.update(candidates=cands, selected=selected["id"] if selected else None,
                  decision={"verdict": verdict, "decision": DECISIONS[verdict], "reasons": reasons},
                  uncertainties=uncertainties)
    return record
