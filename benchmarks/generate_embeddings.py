"""Generate real text embeddings for the benchmark and cache them to disk.

Corpus: the 20 Newsgroups dataset (~19k documents across 20 categories). The
category label is kept as per-document metadata so the same data drives the
filtered-search benchmark.

Embeddings: Google Vertex AI ``text-embedding-005`` (768-dim). The service
account credential is read from GOOGLE_APPLICATION_CREDENTIALS and never stored
in the repo. Results are cached to ``benchmarks/data/embeddings.npz`` so the
benchmark is repeatable without re-calling the API.

Usage:
    export GOOGLE_APPLICATION_CREDENTIALS=/path/to/sa.json
    python benchmarks/generate_embeddings.py --limit 20000

If you cannot run this (no credential), the benchmark falls back to a cached
file if present, otherwise it errors with instructions.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np

PROJECT = os.environ.get("VERTEX_PROJECT_ID", "")
LOCATION = "us-central1"
MODEL = "text-embedding-005"
# The model caps a request at 20000 input tokens across all instances, so we
# batch by an estimated token budget rather than a fixed instance count.
MAX_CHARS = 1000          # per document (~250 tokens)
TOKEN_BUDGET = 16000      # leave headroom under the 20000 hard limit
CHARS_PER_TOKEN = 4


def _get_token():
    import google.auth
    import google.auth.transport.requests

    creds, _ = google.auth.load_credentials_from_file(
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"],
        scopes=["https://www.googleapis.com/auth/cloud-platform"],
    )
    creds.refresh(google.auth.transport.requests.Request())
    return creds


def _embed_batch(texts: list[str], creds, project: str) -> np.ndarray:
    import requests

    url = (
        f"https://{LOCATION}-aiplatform.googleapis.com/v1/projects/{project}"
        f"/locations/{LOCATION}/publishers/google/models/{MODEL}:predict"
    )
    body = {
        "instances": [{"content": t, "task_type": "RETRIEVAL_DOCUMENT"} for t in texts]
    }
    for attempt in range(5):
        r = requests.post(
            url,
            headers={"Authorization": f"Bearer {creds.token}"},
            json=body,
            timeout=120,
        )
        if r.status_code == 200:
            preds = r.json()["predictions"]
            return np.asarray(
                [p["embeddings"]["values"] for p in preds], dtype=np.float32
            )
        if r.status_code in (429, 503):
            time.sleep(2 ** attempt)
            continue
        raise RuntimeError(f"Vertex error {r.status_code}: {r.text[:300]}")
    raise RuntimeError("Vertex retries exhausted")


def load_corpus(limit: int) -> tuple[list[str], list[str]]:
    from sklearn.datasets import fetch_20newsgroups

    ds = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
    texts, cats = [], []
    for text, target in zip(ds.data, ds.target):
        t = text.strip().replace("\n", " ")
        if len(t) < 20:  # drop near-empty docs
            continue
        texts.append(t[:MAX_CHARS])
        cats.append(ds.target_names[target])
        if len(texts) >= limit:
            break
    return texts, cats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=20000)
    ap.add_argument(
        "--out",
        default=os.path.join(os.path.dirname(__file__), "data", "embeddings.npz"),
    )
    ap.add_argument("--project", default=PROJECT)
    args = ap.parse_args()

    project = args.project
    if not project:
        raise SystemExit(
            "Set VERTEX_PROJECT_ID (or pass --project) to your GCP project id."
        )
    if "GOOGLE_APPLICATION_CREDENTIALS" not in os.environ:
        raise SystemExit("Set GOOGLE_APPLICATION_CREDENTIALS to your service-account JSON.")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    print(f"loading corpus (limit={args.limit}) ...")
    texts, cats = load_corpus(args.limit)
    print(f"got {len(texts)} documents; embedding via {MODEL} ...")

    creds = _get_token()
    vecs: list[np.ndarray] = []
    start = time.time()
    done = 0
    batches = 0
    i = 0
    n = len(texts)
    while i < n:
        # grow a batch until the estimated token budget is hit
        budget = 0
        j = i
        while j < n and budget < TOKEN_BUDGET:
            budget += len(texts[j]) // CHARS_PER_TOKEN + 4
            j += 1
        chunk = texts[i:j]
        vecs.append(_embed_batch(chunk, creds, project))
        done += len(chunk)
        i = j
        batches += 1
        if batches % 10 == 0:
            rate = done / max(time.time() - start, 1e-6)
            print(f"  {done}/{n}  ({rate:.0f} docs/s)")
        if batches % 50 == 49:  # refresh token on long runs
            creds = _get_token()

    embeddings = np.vstack(vecs).astype(np.float32)
    categories = np.asarray(cats)
    np.savez_compressed(args.out, embeddings=embeddings, categories=categories)
    print(f"saved {embeddings.shape} to {args.out} in {time.time()-start:.0f}s")


if __name__ == "__main__":
    main()
