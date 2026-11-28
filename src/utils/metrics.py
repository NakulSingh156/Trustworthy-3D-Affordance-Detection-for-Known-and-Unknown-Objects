"""Metrics for 3D affordance segmentation.

We report the standard set from the 3D AffordanceNet paper (mIoU, AUC, SIM,
MAE) so our numbers sit on the same axis as the literature, plus the
calibration metrics (ECE) that are the point of this project and that nobody
in the affordance literature reports.

Everything is computed per affordance channel and then averaged, because the
channel imbalance is 128x — a micro-average would be dominated by `support`
and `move` and would hide total failure on `lift` or `pull`.
"""
from __future__ import annotations

import numpy as np


def _flat(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return pred.reshape(-1, pred.shape[-1]), gt.reshape(-1, gt.shape[-1])


def iou_per_channel(pred: np.ndarray, gt: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """Binarised IoU per affordance. NaN where a channel has no positives at all
    (so it is excluded from the mean rather than counted as a zero)."""
    p, g = _flat(pred, gt)
    pb, gb = p > thr, g > thr
    inter = (pb & gb).sum(axis=0)
    union = (pb | gb).sum(axis=0)
    out = np.full(p.shape[1], np.nan, dtype=np.float64)
    nz = union > 0
    out[nz] = inter[nz] / union[nz]
    return out


def auc_per_channel(pred: np.ndarray, gt: np.ndarray, thr: float = 0.5,
                    max_points: int = 400_000, seed: int = 0) -> np.ndarray:
    """ROC-AUC per channel via rank statistics (no sklearn dependency).

    Subsampled: the full val set is 2285 x 2048 = 4.7M points per channel and
    we only need a stable estimate.
    """
    p, g = _flat(pred, gt)
    rng = np.random.default_rng(seed)
    if p.shape[0] > max_points:
        sel = rng.choice(p.shape[0], max_points, replace=False)
        p, g = p[sel], g[sel]

    out = np.full(p.shape[1], np.nan, dtype=np.float64)
    for c in range(p.shape[1]):
        y = g[:, c] > thr
        npos, nneg = int(y.sum()), int((~y).sum())
        if npos == 0 or nneg == 0:
            continue
        order = np.argsort(p[:, c], kind="mergesort")
        ranks = np.empty(len(order), dtype=np.float64)
        ranks[order] = np.arange(1, len(order) + 1)
        out[c] = (ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)
    return out


def sim_per_channel(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Similarity between the predicted and ground-truth soft maps, per shape,
    averaged. Both are normalised to sum 1 first, then we sum the elementwise
    minimum. 1.0 = identical distribution."""
    B, N, C = pred.shape
    out = np.full(C, np.nan, dtype=np.float64)
    for c in range(C):
        vals = []
        for b in range(B):
            g = gt[b, :, c]
            if g.sum() <= 0:
                continue
            p = pred[b, :, c]
            ps = p.sum()
            if ps <= 0:
                vals.append(0.0)
                continue
            vals.append(float(np.minimum(p / ps, g / g.sum()).sum()))
        if vals:
            out[c] = float(np.mean(vals))
    return out


def mae_per_channel(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    p, g = _flat(pred, gt)
    return np.abs(p - g).mean(axis=0)


def expected_calibration_error(pred: np.ndarray, gt: np.ndarray, thr: float = 0.5,
                               n_bins: int = 15) -> tuple[float, dict]:
    """ECE over all (point, channel) pairs, plus the reliability curve.

    This is the headline number for the project. A well-calibrated model that
    says 0.8 should be right 80% of the time.
    """
    p, g = _flat(pred, gt)
    conf = p.reshape(-1)
    correct = (g.reshape(-1) > thr).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
    ece = 0.0
    curve = {"bin_centre": [], "accuracy": [], "confidence": [], "count": []}
    total = len(conf)
    for b in range(n_bins):
        m = idx == b
        cnt = int(m.sum())
        if cnt == 0:
            continue
        acc, cf = float(correct[m].mean()), float(conf[m].mean())
        ece += (cnt / total) * abs(acc - cf)
        curve["bin_centre"].append(float((edges[b] + edges[b + 1]) / 2))
        curve["accuracy"].append(acc)
        curve["confidence"].append(cf)
        curve["count"].append(cnt)
    return float(ece), curve


def best_threshold_iou(pred: np.ndarray, gt: np.ndarray,
                       thresholds: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel IoU at its OWN best threshold, plus that threshold.

    Needed because a fixed 0.5 cut is meaningless for a model trained with
    pos_weight up to 50: every prediction is inflated, so IoU@0.5 collapses
    even when the ranking (AUC) is near perfect. The published affordance
    numbers tune this; comparing our IoU@0.5 against them would be wrong.

    The gap between IoU@0.5 and IoU@best IS the miscalibration, so we report
    both rather than quietly swapping one for the other.
    """
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)
    p, g = _flat(pred, gt)
    gb = g > 0.5
    C = p.shape[1]
    best = np.full(C, np.nan)
    best_t = np.full(C, np.nan)
    for c in range(C):
        gc = gb[:, c]
        if not gc.any():
            continue
        pc = p[:, c]
        for t in thresholds:
            pb = pc > t
            union = (pb | gc).sum()
            if union == 0:
                continue
            v = (pb & gc).sum() / union
            if np.isnan(best[c]) or v > best[c]:
                best[c], best_t[c] = v, t
    return best, best_t


def _rank_auc(score: np.ndarray, positive: np.ndarray) -> float:
    """AUROC of `score` as a ranker for the boolean `positive`, via ranks."""
    npos, nneg = int(positive.sum()), int((~positive).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(order), dtype=np.float64)
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[positive].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def disagreement_error_auroc(pred: np.ndarray, gt: np.ndarray, disagree: np.ndarray,
                             thr: np.ndarray | float | None = None,
                             max_points: int = 600_000, seed: int = 0) -> float:
    """Does disagreement actually predict error? THE metric for this project.

    Mean disagreement only tells us the two paths have not collapsed. It says
    nothing about whether the signal is informative. This does:

        0.50  -> disagreement is noise; the thesis is dead
        0.70+ -> disagreement genuinely flags the model's own mistakes

    `thr` MUST default to the per-channel best threshold, not 0.5. This model
    is systematically over-confident (optimal cuts are 0.70-0.95), so at 0.5 it
    predicts positive almost everywhere; "error" then collapses into "is a true
    negative" and the AUROC inverts. Getting this wrong makes a working signal
    look anti-correlated.
    """
    p, g = _flat(pred, gt)
    d = disagree.reshape(-1, disagree.shape[-1])
    if thr is None:
        thr, _ = best_threshold_iou(pred, gt)
        thr = np.where(np.isnan(thr), 0.5, thr)
    t = np.broadcast_to(np.asarray(thr, dtype=np.float64).reshape(1, -1), p.shape)
    err = ((p > t) != (g > 0.5)).reshape(-1)
    dv = d.reshape(-1)

    rng = np.random.default_rng(seed)
    if len(dv) > max_points:
        sel = rng.choice(len(dv), max_points, replace=False)
        dv, err = dv[sel], err[sel]
    return _rank_auc(dv, err)


def disagreement_auroc_on_actions(pred: np.ndarray, gt: np.ndarray, disagree: np.ndarray,
                                  thr: np.ndarray | float | None = None,
                                  max_points: int = 600_000, seed: int = 0) -> dict:
    """Disagreement vs error RESTRICTED to the points the model acts on.

    The global AUROC is confounded: 99.8% of (point, affordance) pairs are
    negative, and where the model predicts positive both paths saturate near
    1.0 so disagreement collapses to ~0. The global number then just tracks
    "did it predict positive", which inverts the AUROC and tells us nothing.

    The decision-relevant question is narrower and is the one a robot actually
    faces: among the points the model claims afford an action, which claims are
    false? That is the only set where abstaining changes behaviour.
    """
    p, g = _flat(pred, gt)
    d = disagree.reshape(-1, disagree.shape[-1])
    if thr is None:
        thr, _ = best_threshold_iou(pred, gt)
        thr = np.where(np.isnan(thr), 0.5, thr)
    t = np.broadcast_to(np.asarray(thr, dtype=np.float64).reshape(1, -1), p.shape)

    acted = (p > t).reshape(-1)                 # the model proposes an action here
    wrong = ((p > t) & (g <= 0.5)).reshape(-1)  # ... and it is a false positive
    dv = d.reshape(-1)

    dv_a, wrong_a = dv[acted], wrong[acted]
    n = int(acted.sum())
    if n == 0 or wrong_a.all() or not wrong_a.any():
        return {"auroc": float("nan"), "n_actions": n,
                "precision": float("nan")}

    rng = np.random.default_rng(seed)
    if len(dv_a) > max_points:
        sel = rng.choice(len(dv_a), max_points, replace=False)
        dv_a, wrong_a = dv_a[sel], wrong_a[sel]
    return {
        "auroc": _rank_auc(dv_a, wrong_a),
        "n_actions": n,
        "precision": float(1.0 - wrong.sum() / max(n, 1)),
    }


def risk_coverage(pred: np.ndarray, gt: np.ndarray, confidence: np.ndarray,
                  thr: np.ndarray | float | None = None, n_steps: int = 20) -> dict:
    """Error rate as a function of how much we abstain on.

    Sort by confidence, keep the most confident X%, measure error on that
    subset. A useful confidence signal makes error fall monotonically as
    coverage drops. This is the practical form of the whole project: a robot
    that skips the 20% it is least sure about should be markedly safer.
    """
    p, g = _flat(pred, gt)
    c = confidence.reshape(-1)
    if thr is None:
        thr, _ = best_threshold_iou(pred, gt)
        thr = np.where(np.isnan(thr), 0.5, thr)
    t = np.broadcast_to(np.asarray(thr, dtype=np.float64).reshape(1, -1), p.shape)
    err = ((p > t) != (g > 0.5)).reshape(-1)

    order = np.argsort(-c)                      # most confident first
    err_sorted = err[order]
    out = {"coverage": [], "error": []}
    n = len(err_sorted)
    for i in range(1, n_steps + 1):
        k = max(1, int(n * i / n_steps))
        out["coverage"].append(i / n_steps)
        out["error"].append(float(err_sorted[:k].mean()))
    return out


def summarise(pred: np.ndarray, gt: np.ndarray, names: list[str]) -> dict:
    """pred / gt: [B, N, C] with pred already passed through sigmoid."""
    iou = iou_per_channel(pred, gt)
    auc = auc_per_channel(pred, gt)
    sim = sim_per_channel(pred, gt)
    mae = mae_per_channel(pred, gt)
    ece, curve = expected_calibration_error(pred, gt)
    biou, bthr = best_threshold_iou(pred, gt)
    return {
        "mIoU": float(np.nanmean(iou)),
        "mIoU_best_thr": float(np.nanmean(biou)),
        "best_thresholds": {names[c]: (None if np.isnan(bthr[c]) else float(bthr[c]))
                            for c in range(len(names))},
        "AUC": float(np.nanmean(auc)),
        "SIM": float(np.nanmean(sim)),
        "MAE": float(np.nanmean(mae)),
        "ECE": ece,
        "per_channel": {
            names[c]: {
                "IoU": None if np.isnan(iou[c]) else float(iou[c]),
                "AUC": None if np.isnan(auc[c]) else float(auc[c]),
                "SIM": None if np.isnan(sim[c]) else float(sim[c]),
                "IoU_best": None if np.isnan(biou[c]) else float(biou[c]),
            }
            for c in range(len(names))
        },
        "reliability": curve,
    }
