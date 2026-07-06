"""Snapshot round-trip: save then load must preserve vectors, graph and search."""

import numpy as np

from vectordb.collection import Collection
from vectordb.config import HNSWConfig
from vectordb.distance import Metric
from vectordb.hnsw import HNSW
from vectordb.storage import load_hnsw, save_hnsw


def test_hnsw_snapshot_roundtrip(tmp_path, rng):
    dim = 24
    data = rng.standard_normal((400, dim)).astype(np.float32)
    index = HNSW(HNSWConfig(dim=dim, metric=Metric.L2, seed=9))
    for row in data:
        index.add(row)

    path = str(tmp_path / "graph.bin")
    save_hnsw(index, path)
    loaded = load_hnsw(path)

    q = rng.standard_normal(dim).astype(np.float32)
    a = index.search(q, 10, ef_search=100)
    b = loaded.search(q, 10, ef_search=100)
    assert a == b
    assert loaded.num_nodes == index.num_nodes
    assert loaded.level_histogram() == index.level_histogram()


def test_collection_save_load(tmp_path, rng):
    dim = 24
    data = rng.standard_normal((300, dim)).astype(np.float32)
    d = str(tmp_path / "coll")
    coll = Collection.open(d, HNSWConfig(dim=dim, metric=Metric.L2, seed=4))
    ids = [f"id{i}" for i in range(len(data))]
    metas = [{"g": i % 4} for i in range(len(data))]
    coll.insert(data, ids, metas)
    coll.save(d)
    coll.close()

    reopened = Collection.load(d)
    q = data[10]
    res = reopened.query(q, k=5)
    assert res[0].id == "id10"  # its own vector is the nearest
    assert res[0].metadata == {"g": 10 % 4}
    assert len(reopened) == len(data)


def test_deletes_survive_save(tmp_path, rng):
    dim = 16
    data = rng.standard_normal((200, dim)).astype(np.float32)
    d = str(tmp_path / "coll")
    coll = Collection.open(d, HNSWConfig(dim=dim, seed=2))
    ids = [f"id{i}" for i in range(len(data))]
    coll.insert(data, ids)
    coll.delete("id5")
    coll.delete("id7")
    coll.save(d)
    coll.close()

    reopened = Collection.load(d)
    assert len(reopened) == len(data) - 2
    res_ids = {r.id for r in reopened.query(data[5], k=20)}
    assert "id5" not in res_ids and "id7" not in res_ids
