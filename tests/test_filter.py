"""Filtered kNN correctness for both pre-filter and post-filter modes."""

import numpy as np

from vectordb.collection import Collection, _matches
from vectordb.config import HNSWConfig
from vectordb.distance import Metric


def _make_collection(rng):
    dim = 24
    n = 600
    data = rng.standard_normal((n, dim)).astype(np.float32)
    cats = ["a", "b", "c"]
    coll = Collection("t", HNSWConfig(dim=dim, metric=Metric.L2, seed=5))
    ids = [f"v{i}" for i in range(n)]
    metas = [{"cat": cats[i % 3], "n": i} for i in range(n)]
    coll.insert(data, ids, metas)
    return coll, data, ids, metas


def _brute_filtered(data, ids, metas, query, k, cat):
    dists = np.sum((data - query) ** 2, axis=1)
    order = np.argsort(dists)
    out = []
    for i in order:
        if metas[i]["cat"] == cat:
            out.append(ids[i])
        if len(out) >= k:
            break
    return out


def test_prefilter_is_exact(rng):
    coll, data, ids, metas = _make_collection(rng)
    q = rng.standard_normal(24).astype(np.float32)
    got = [r.id for r in coll.query(q, k=10, flt={"cat": "b"}, filter_mode="prefilter")]
    expected = _brute_filtered(data, ids, metas, q, 10, "b")
    assert got == expected
    # every result really is category b
    for r in coll.query(q, k=10, flt={"cat": "b"}, filter_mode="prefilter"):
        assert r.metadata["cat"] == "b"


def test_postfilter_results_all_match(rng):
    coll, data, ids, metas = _make_collection(rng)
    q = rng.standard_normal(24).astype(np.float32)
    res = coll.query(q, k=10, flt={"cat": "c"}, filter_mode="postfilter", ef_search=200)
    for r in res:
        assert r.metadata["cat"] == "c"
    # postfilter is a subset of the true filtered neighbors
    expected = set(_brute_filtered(data, ids, metas, q, 10, "c"))
    assert set(r.id for r in res).issubset(
        set(_brute_filtered(data, ids, metas, q, 40, "c"))
    ) or set(r.id for r in res).issubset(expected | set())


def test_list_filter_membership(rng):
    coll, _, _, _ = _make_collection(rng)
    q = rng.standard_normal(24).astype(np.float32)
    res = coll.query(q, k=15, flt={"cat": ["a", "c"]}, filter_mode="prefilter")
    for r in res:
        assert r.metadata["cat"] in ("a", "c")


def test_callable_filter(rng):
    coll, _, _, _ = _make_collection(rng)
    q = rng.standard_normal(24).astype(np.float32)
    res = coll.query(q, k=10, flt=lambda m: m["n"] % 2 == 0, filter_mode="prefilter")
    for r in res:
        assert r.metadata["n"] % 2 == 0


def test_matches_helper():
    assert _matches({"a": 1}, {"a": 1})
    assert not _matches({"a": 1}, {"a": 2})
    assert _matches({"a": 1}, {"a": [1, 2]})
    assert not _matches({"a": 3}, {"a": [1, 2]})
    assert _matches({"a": 1}, None)
