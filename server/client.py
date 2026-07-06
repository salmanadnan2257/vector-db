"""A small synchronous Python client for the vectordb HTTP server."""

from __future__ import annotations

from typing import Any

import httpx


class VectorDBClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "VectorDBClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def health(self) -> dict:
        return self._client.get("/health").raise_for_status().json()

    def list_collections(self) -> dict:
        return self._client.get("/collections").raise_for_status().json()

    def create_collection(
        self,
        name: str,
        dim: int,
        metric: str = "l2",
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
    ) -> dict:
        body = {
            "name": name,
            "dim": dim,
            "metric": metric,
            "M": M,
            "ef_construction": ef_construction,
            "ef_search": ef_search,
        }
        return self._client.post("/collections", json=body).raise_for_status().json()

    def drop_collection(self, name: str) -> dict:
        return self._client.delete(f"/collections/{name}").raise_for_status().json()

    def insert(self, name: str, items: list[dict]) -> dict:
        return (
            self._client.post(f"/collections/{name}/insert", json={"items": items})
            .raise_for_status()
            .json()
        )

    def query(
        self,
        name: str,
        vector: list[float],
        k: int = 10,
        filter: dict | None = None,
        ef_search: int | None = None,
        filter_mode: str = "prefilter",
    ) -> dict:
        body = {
            "vector": vector,
            "k": k,
            "filter": filter,
            "ef_search": ef_search,
            "filter_mode": filter_mode,
        }
        return (
            self._client.post(f"/collections/{name}/query", json=body)
            .raise_for_status()
            .json()
        )

    def delete(self, name: str, ids: list[str]) -> dict:
        return (
            self._client.post(f"/collections/{name}/delete", json=ids)
            .raise_for_status()
            .json()
        )

    def save(self, name: str) -> dict:
        return self._client.post(f"/collections/{name}/save").raise_for_status().json()
