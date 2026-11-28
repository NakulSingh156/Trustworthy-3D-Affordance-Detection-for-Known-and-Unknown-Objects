"""Evidence extraction: from calibrated per-point probabilities to candidate regions.

No scoring happens here. Given an object (points) and the calibrated
probabilities a model assigns to every point for every action, this module
finds the candidate regions for a requested action: the connected parts of the
object whose points the model supports at or above a configured probability.

Probabilities must already be calibrated (`src/utils/trust.offset_fix`), so the
support threshold means what it says: "the model gives this point at least a
30% honest chance of affording the action".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass
class Observation:
    """Everything the decision layer knows about one object."""
    xyz: np.ndarray                      # [N, 3] points
    prob: np.ndarray                     # [N, C] calibrated probabilities, primary model
    model: str                           # "baseline" | "language" | "vl"
    view: str                            # "full_3d" | "single_view"
    prob_ref: np.ndarray | None = None   # [N, C] calibrated, independently trained reference model
    ref_model: str | None = None
    object_type: str | None = None
    object_type_seen_in_training: bool | None = None   # None = not known
    meta: dict = field(default_factory=dict)            # free-form provenance (dataset index, etc.)
    # Open vocabulary (unknown-object module): the columns of `prob` / `prob_ref`
    # beyond the 18 trained actions are scores for new action words. `vocab`
    # names every column (the first 18 must be AFFORDANCES). A reference column
    # that is all-NaN means the reference model cannot score that word.
    vocab: list | None = None
    extra_contact_actions: tuple = ()                   # new words treated as hand-contact actions


def knn_indices(xyz: np.ndarray, k: int) -> np.ndarray:
    """[N, k] indices of each point's k nearest neighbours (excluding itself)."""
    d = ((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    k = min(k, len(xyz) - 1)
    return np.argpartition(d, k, axis=1)[:, :k]


def propose_regions(p_action: np.ndarray, knn: np.ndarray, threshold: float,
                    min_points: int) -> tuple[list[np.ndarray], list[int]]:
    """Connected regions of supported points (p >= threshold), joined along the
    k-nearest-neighbour graph. Returns (regions with >= min_points points, sorted
    largest first; sizes of the smaller fragments that were set aside)."""
    support = np.flatnonzero(p_action >= threshold)
    if len(support) == 0:
        return [], []
    in_support = np.zeros(len(p_action), dtype=bool)
    in_support[support] = True
    rows = np.repeat(np.arange(len(p_action)), knn.shape[1])
    cols = knn.ravel()
    keep = in_support[rows] & in_support[cols]
    n = len(p_action)
    graph = coo_matrix((np.ones(int(keep.sum())), (rows[keep], cols[keep])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    regions, fragments = [], []
    for lab in np.unique(labels[support]):
        idx = support[labels[support] == lab]
        (regions if len(idx) >= min_points else fragments).append(idx)
    regions.sort(key=len, reverse=True)
    return regions, sorted((len(f) for f in fragments), reverse=True)
