"""FastAPI server exposing the vector database over HTTP.

Collections are persisted under ``VECTORDB_DATA_DIR`` (default ./data). Each
collection is a subdirectory with its own WAL, so the server survives restarts
and crashes. Vectors are supplied by the client directly; there is no embedding
model in the server.
"""

from __future__ import annotations

import os
import threading

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from vectordb.collection import Collection
from vectordb.config import HNSWConfig
from vectordb.distance import Metric

DATA_DIR = os.environ.get("VECTORDB_DATA_DIR", "./data")

app = FastAPI(title="vectordb", version="0.1.0")

_collections: dict[str, Collection] = {}
_lock = threading.Lock()


def _dir_for(name: str) -> str:
    return os.path.join(DATA_DIR, name)


def _load_existing() -> None:
    if not os.path.isdir(DATA_DIR):
        return
    for name in os.listdir(DATA_DIR):
        path = _dir_for(name)
        if os.path.exists(os.path.join(path, "config.json")):
            try:
                _collections[name] = Collection.load(path)
            except Exception:  # pragma: no cover - defensive
                pass


@app.on_event("startup")
def _startup() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    _load_existing()


# ------------------------------------------------------------------- schemas
class CreateCollection(BaseModel):
    name: str
    dim: int
    metric: str = "l2"
    M: int = 16
    ef_construction: int = 200
    ef_search: int = 50


class InsertItem(BaseModel):
    id: str
    vector: list[float]
    metadata: dict = Field(default_factory=dict)


class InsertRequest(BaseModel):
    items: list[InsertItem]


class QueryRequest(BaseModel):
    vector: list[float]
    k: int = 10
    filter: dict | None = None
    ef_search: int | None = None
    filter_mode: str = "prefilter"


# ------------------------------------------------------------------- routes
@app.get("/health")
def health() -> dict:
    return {"status": "ok", "collections": list(_collections.keys())}


@app.get("/collections")
def list_collections() -> dict:
    return {"collections": [c.stats() for c in _collections.values()]}


@app.post("/collections")
def create_collection(req: CreateCollection) -> dict:
    with _lock:
        if req.name in _collections:
            raise HTTPException(409, f"collection {req.name!r} exists")
        config = HNSWConfig(
            dim=req.dim,
            metric=Metric(req.metric),
            M=req.M,
            ef_construction=req.ef_construction,
            ef_search=req.ef_search,
        )
        coll = Collection.open(_dir_for(req.name), config)
        _collections[req.name] = coll
    return coll.stats()


@app.delete("/collections/{name}")
def drop_collection(name: str) -> dict:
    with _lock:
        coll = _collections.pop(name, None)
        if coll is None:
            raise HTTPException(404, f"no collection {name!r}")
        coll.close()
    return {"dropped": name}


def _get(name: str) -> Collection:
    coll = _collections.get(name)
    if coll is None:
        raise HTTPException(404, f"no collection {name!r}")
    return coll


@app.post("/collections/{name}/insert")
def insert(name: str, req: InsertRequest) -> dict:
    coll = _get(name)
    with _lock:
        coll.insert(
            [it.vector for it in req.items],
            [it.id for it in req.items],
            [it.metadata for it in req.items],
        )
    return {"inserted": len(req.items), "count": len(coll)}


@app.post("/collections/{name}/query")
def query(name: str, req: QueryRequest) -> dict:
    coll = _get(name)
    results = coll.query(
        req.vector,
        k=req.k,
        flt=req.filter,
        ef_search=req.ef_search,
        filter_mode=req.filter_mode,
    )
    return {
        "results": [
            {"id": r.id, "distance": r.distance, "metadata": r.metadata} for r in results
        ]
    }


@app.post("/collections/{name}/delete")
def delete(name: str, ids: list[str]) -> dict:
    coll = _get(name)
    with _lock:
        removed = sum(1 for i in ids if coll.delete(i))
    return {"deleted": removed, "count": len(coll)}


@app.post("/collections/{name}/save")
def save(name: str) -> dict:
    coll = _get(name)
    with _lock:
        coll.save(_dir_for(name))
    return {"saved": name}
