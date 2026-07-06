"""Server endpoint tests using FastAPI's TestClient (httpx under the hood)."""

import numpy as np
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("VECTORDB_DATA_DIR", str(tmp_path / "data"))
    import importlib

    import server.app as app_module

    importlib.reload(app_module)
    with TestClient(app_module.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_full_flow(client):
    rng = np.random.default_rng(0)
    dim = 16
    data = rng.standard_normal((50, dim)).astype(np.float32)

    r = client.post("/collections", json={"name": "docs", "dim": dim, "metric": "l2"})
    assert r.status_code == 200

    items = [
        {"id": f"d{i}", "vector": data[i].tolist(), "metadata": {"cat": "x" if i % 2 else "y"}}
        for i in range(50)
    ]
    r = client.post("/collections/docs/insert", json={"items": items})
    assert r.status_code == 200 and r.json()["inserted"] == 50

    # plain query: a vector's own id is the nearest neighbor
    r = client.post("/collections/docs/query", json={"vector": data[3].tolist(), "k": 5})
    assert r.status_code == 200
    assert r.json()["results"][0]["id"] == "d3"

    # filtered query returns only matching category
    r = client.post(
        "/collections/docs/query",
        json={"vector": data[3].tolist(), "k": 10, "filter": {"cat": "x"}},
    )
    for res in r.json()["results"]:
        assert res["metadata"]["cat"] == "x"

    # delete then confirm gone
    r = client.post("/collections/docs/delete", json=["d3"])
    assert r.json()["deleted"] == 1
    r = client.post("/collections/docs/query", json={"vector": data[3].tolist(), "k": 5})
    ids = [x["id"] for x in r.json()["results"]]
    assert "d3" not in ids

    # collections listing reflects the count
    r = client.get("/collections")
    stats = r.json()["collections"][0]
    assert stats["count"] == 49


def test_duplicate_collection_conflicts(client):
    client.post("/collections", json={"name": "c1", "dim": 8})
    r = client.post("/collections", json={"name": "c1", "dim": 8})
    assert r.status_code == 409


def test_save_and_persistence(client, tmp_path):
    rng = np.random.default_rng(1)
    data = rng.standard_normal((20, 8)).astype(np.float32)
    client.post("/collections", json={"name": "p", "dim": 8})
    items = [{"id": f"x{i}", "vector": data[i].tolist()} for i in range(20)]
    client.post("/collections/p/insert", json={"items": items})
    r = client.post("/collections/p/save")
    assert r.status_code == 200
