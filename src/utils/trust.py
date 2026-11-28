"""Trust metrics — is a model's confidence honest, where it matters?

Pooled ECE alone is a weak trust metric for affordance segmentation: ~99% of
(point, action) pairs are easy negatives with low scores, so it can look good
while the points a robot would act on are badly calibrated. Every result in
this project is therefore reported with a suite:

    ece            pooled expected calibration error (the standard number)
    ece_classwise  ECE per action, averaged — rare actions count equally
    nll            log-loss (unweighted BCE) — a proper scoring rule
    brier          mean squared error of the probability — a proper scoring rule
    promise curve  for each confidence level t the robot might act at: of the
                   points scoring >= t, what the model claims (mean score) vs
                   how often it is right (precision), and how many points
    promise_gap    mean |claimed - delivered| over the levels t where the model
                   still makes enough claims — the robot-facing number
    over_promise   claimed - delivered at the default rule "act if >= 0.5"

A perfectly honest model has claimed == delivered at every level, whatever its
accuracy. That is the property a robot needs to choose its own risk level.
"""
from __future__ import annotations

import numpy as np

LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _flat(p: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    C = p.shape[-1]
    return p.reshape(-1, C).astype(np.float64), (gt.reshape(-1, C) > 0.5)


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    p, y = p.ravel(), y.ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    out = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(out)


def promise_curve(p: np.ndarray, y: np.ndarray, levels=LEVELS) -> list[dict]:
    rows = []
    for t in levels:
        m = p >= t
        n = int(m.sum())
        rows.append({"level": t, "n": n, "coverage": float(m.mean()),
                     "claimed": float(p[m].mean()) if n else None,
                     "delivered": float(y[m].mean()) if n else None})
    return rows


def trust_report(prob: np.ndarray, gt: np.ndarray, min_claims: int = 200) -> dict:
    """prob, gt: [..., C] probabilities and soft labels (binarised at 0.5)."""
    p, y = _flat(prob, gt)
    eps = 1e-7
    curve = promise_curve(p.ravel(), y.ravel())
    usable = [r for r in curve if r["n"] >= min_claims]
    half = next(r for r in curve if r["level"] == 0.5)
    return {
        "ece": ece(p, y),
        "ece_classwise": float(np.mean([ece(p[:, c], y[:, c]) for c in range(p.shape[1]) if y[:, c].any()])),
        "nll": float(-np.mean(y * np.log(p + eps) + (~y) * np.log(1 - p + eps))),
        "brier": float(np.mean((p - y) ** 2)),
        "promise_gap": float(np.mean([abs(r["claimed"] - r["delivered"]) for r in usable])) if usable else None,
        "promise_levels_used": len(usable),
        "over_promise_at_0.5": (half["claimed"] - half["delivered"]) if half["n"] >= min_claims else None,
        "coverage_at_0.5": half["coverage"],
        "promise_curve": curve,
    }


# ---------------------------------------------------------------- calibrators
def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def offset_fix(logits: np.ndarray, pos_weight: np.ndarray) -> np.ndarray:
    """The closed-form correction: training with pos_weight w shifts every logit
    up by log(w); subtract it. No data, no fitting."""
    shift = np.log(pos_weight).astype(logits.dtype).reshape(*([1] * (logits.ndim - 1)), -1)
    return sigmoid(logits - shift)


def fit_affine(logits: np.ndarray, gt: np.ndarray, per_channel_scale: bool, shift: bool,
               iters: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """Fit z -> a*z + b by log-loss on binarised labels (a > 0). Temperature
    scaling = one global a, no b; Platt scaling = per-channel a and b."""
    import torch
    import torch.nn.functional as F
    C = logits.shape[-1]
    x = torch.from_numpy(logits.reshape(-1, C)).float()
    y = (torch.from_numpy(gt.reshape(-1, C)) > 0.5).float()
    s = torch.zeros(C if per_channel_scale else 1, requires_grad=True)
    b = torch.zeros(C if shift else 1, requires_grad=shift)
    opt = torch.optim.LBFGS([s, b] if shift else [s], lr=0.1, max_iter=iters)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x * s.exp() + b, y)
        loss.backward()
        return loss

    opt.step(closure)
    a = np.broadcast_to(s.exp().detach().numpy(), (C,)).copy()
    bb = np.broadcast_to(b.detach().numpy(), (C,)).copy()
    return a, bb


def apply_affine(logits: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    shape = [1] * (logits.ndim - 1) + [-1]
    return sigmoid(logits * a.astype(logits.dtype).reshape(shape) + b.astype(logits.dtype).reshape(shape))


def summary_line(name: str, r: dict) -> str:
    g = "  n/a " if r["promise_gap"] is None else f"{r['promise_gap']:.3f}"
    o = "  n/a " if r["over_promise_at_0.5"] is None else f"{r['over_promise_at_0.5']:+.3f}"
    return (f"{name:14s} ECE {r['ece']:.4f}  per-action {r['ece_classwise']:.4f}  NLL {r['nll']:.4f}  "
            f"Brier {r['brier']:.4f}  promise-gap {g}  over-promise@0.5 {o}  (acts on {r['coverage_at_0.5']*100:.2f}%)")


# ---------------------------------------------------------------- label shift
# The offset fix makes scores honest *for the action frequencies seen in
# training*. A new object type (knives: mostly blade and handle) or a single
# camera view (the handle may be out of sight) changes how often each action
# occurs. Bayes' rule says how to move a calibrated probability from the
# training frequency pi0 to a target frequency pi1, assuming what an action
# region looks like has not changed (label shift):
#     p' = (pi1/pi0) p / [ (pi1/pi0) p + ((1-pi1)/(1-pi0)) (1-p) ]
# pi1 can come from k labelled examples (few-shot) or, with no labels at all,
# from EM on the model's own predictions (Saerens, Latinne & Decaestecker,
# Neural Computation 2002; Alexandari et al., ICML 2020 show EM on top of
# bias-corrected calibration is hard to beat).

def _clip01(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(x, eps, 1 - eps)


def prior_shift(prob: np.ndarray, pi0: np.ndarray, pi1: np.ndarray) -> np.ndarray:
    """Move calibrated probabilities from training frequency pi0 to target pi1.
    pi0: [C]; pi1: broadcastable to prob ([C], or [N, 1, C] per cloud)."""
    pi0, pi1 = _clip01(np.asarray(pi0, dtype=np.float64)), _clip01(np.asarray(pi1, dtype=np.float64))
    up = (pi1 / pi0).astype(prob.dtype)
    down = ((1 - pi1) / (1 - pi0)).astype(prob.dtype)
    a = up * prob
    return a / (a + down * (1 - prob))


def em_label_shift(prob: np.ndarray, pi0: np.ndarray, per_cloud: bool,
                   iters: int = 100, tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the target action frequencies from unlabelled predictions (EM)
    and return (adjusted probabilities, estimated frequencies).
    prob: [N, P, C]. per_cloud=True estimates one frequency per cloud and action
    (each object / camera view gets its own); False pools the whole test set."""
    axes = (1,) if per_cloud else (0, 1)
    pi = np.broadcast_to(_clip01(np.asarray(pi0, dtype=np.float64)), prob.shape[:1] + (1, prob.shape[-1])
                         if per_cloud else (1, 1, prob.shape[-1])).copy()
    for _ in range(iters):
        adj = prior_shift(prob, pi0, pi)
        new = _clip01(adj.mean(axis=axes, keepdims=True))
        if np.max(np.abs(new - pi)) < tol:
            pi = new
            break
        pi = new
    return prior_shift(prob, pi0, pi), pi


def frequencies_from_examples(gt: np.ndarray, smoothing: float = 1.0) -> np.ndarray:
    """Per-action positive frequency from labelled example clouds [N, P, C],
    with add-one smoothing so an action absent from the examples is unlikely,
    not impossible."""
    y = gt.reshape(-1, gt.shape[-1]) > 0.5
    return (y.sum(0) + smoothing) / (y.shape[0] + 2 * smoothing)
