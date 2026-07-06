"""Properties of the neighbor-selection heuristic (Algorithm 4)."""

import numpy as np

from vectordb.config import HNSWConfig
from vectordb.distance import Metric
from vectordb.hnsw import HNSW


def _fresh_index(vectors, **kw):
    dim = vectors.shape[1]
    index = HNSW(HNSWConfig(dim=dim, metric=Metric.L2, seed=0, **kw))
    # Register vectors as nodes so the heuristic can read their rows.
    index._ensure_capacity(len(vectors))
    for i, v in enumerate(vectors):
        index._matrix[i] = v
        index._levels.append(0)
        index._links.append([[]])
    index._size = len(vectors)
    return index


def test_selects_at_most_M():
    rng = np.random.default_rng(0)
    vecs = rng.standard_normal((30, 8)).astype(np.float32)
    index = _fresh_index(vecs)
    base = rng.standard_normal(8).astype(np.float32)
    cands = [(float(np.sum((vecs[i] - base) ** 2)), i) for i in range(1, 30)]
    chosen = index._select_neighbors_heuristic(base, cands, M=10, layer=0)
    assert len(chosen) <= 10
    assert len(set(chosen)) == len(chosen)  # no duplicates


def test_diversity_property():
    """With the heuristic, a far but 'new direction' point can beat a near point
    that duplicates an existing direction. We construct a case where a clustered
    near point is dropped in favor of one covering a new region."""
    # base at origin; three tightly clustered points to the right, one to the left.
    pts = np.array(
        [
            [1.0, 0.0],
            [1.05, 0.02],
            [1.1, -0.03],
            [-1.5, 0.0],  # farther, but a new direction
        ],
        dtype=np.float32,
    )
    index = _fresh_index(pts)
    base = np.array([0.0, 0.0], dtype=np.float32)
    cands = [(float(np.sum((pts[i]) ** 2)), i) for i in range(4)]
    chosen = index._select_neighbors_heuristic(base, cands, M=2, layer=0)
    # nearest (0) always kept; second pick should be the left point (3), not a
    # near-duplicate of 0.
    assert chosen[0] == 0
    assert 3 in chosen


def test_keep_pruned_backfills():
    """With clustered candidates the diversity filter keeps few; keep_pruned
    should backfill up to M, while turning it off returns fewer."""
    pts = np.array([[1.0 + 0.01 * i, 0.0] for i in range(8)], dtype=np.float32)
    base = np.array([0.0, 0.0], dtype=np.float32)
    cands = [(float(np.sum(pts[i] ** 2)), i) for i in range(8)]

    keep = _fresh_index(pts, keep_pruned_connections=True)
    no_keep = _fresh_index(pts, keep_pruned_connections=False)

    chosen_keep = keep._select_neighbors_heuristic(base, cands, M=5, layer=0)
    chosen_no = no_keep._select_neighbors_heuristic(base, list(cands), M=5, layer=0)

    assert len(chosen_keep) == 5  # backfilled to M
    assert len(chosen_no) < len(chosen_keep)  # diversity filter alone keeps fewer
