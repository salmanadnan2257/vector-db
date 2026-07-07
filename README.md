# vectordb

A vector database engine written from scratch in Python, built around an HNSW
index implemented directly from the paper (Malkov & Yashunin, 2018) rather than
wrapping an existing library. It does approximate nearest-neighbor search with
configurable recall/latency, exact brute-force search for ground truth, metadata
and filtered kNN, crash-safe persistence with a write-ahead log, and a small
HTTP server with a Python client.

The point of this project is understanding, not beating C. The graph
construction, the greedy search, the neighbor-selection heuristic and the level
generation are all my own code. numpy is used only for vectorized distance math.
FAISS is used in one place, the benchmark, purely as a reference to compare
against.

## Why it exists

I wanted to actually understand how systems like FAISS, hnswlib, Pinecone and
Qdrant find nearest neighbors in high-dimensional space, so I built the core of
one. HNSW is the interesting part: a layered "small world" graph that you can
navigate greedily in roughly O(log n) hops. Reading the paper is one thing;
getting recall above 0.95 on real embeddings, making deletes and persistence
correct, and measuring honestly against a C library is where the understanding
actually lands.

## Features

- **HNSW index from scratch** (`vectordb/hnsw.py`): multi-layer graph,
  probabilistic level assignment with `mL = 1/ln(M)`, greedy search per layer,
  the Algorithm-4 neighbor-selection heuristic including the
  `keep_pruned_connections` option, configurable `M`, `efConstruction`,
  `efSearch`. Distance metrics: L2, cosine (via normalization), inner product.
- **Flat/brute-force index** (`vectordb/flat.py`): exact kNN, used as the recall
  ground truth.
- **Soft delete + rebuild**: tombstones for O(1) deletes, `compact()` to rebuild
  a clean graph.
- **Crash-safe persistence** (`vectordb/storage.py`): documented binary snapshot
  plus an fsync'd write-ahead log, so acknowledged inserts survive a process
  kill. Verified by a test that kills a real subprocess mid-batch.
- **Metadata + filtered kNN** (`vectordb/collection.py`): per-vector metadata
  dicts, filtered search with both pre-filter (exact) and post-filter
  (approximate) strategies, tradeoff documented and both tested.
- **HTTP server** (`server/app.py`): FastAPI with `/collections`, `/insert`,
  `/query`, `/delete`, `/health`, `/save`, plus a `VectorDBClient`.
- **Honest benchmark** (`benchmarks/`): recall@10 vs latency/QPS on real text
  embeddings, our HNSW vs brute force vs FAISS at matched parameters.

## Architecture

```
vectordb/   distance.py  config.py  hnsw.py  flat.py  storage.py  collection.py
server/     app.py (FastAPI)   client.py (httpx)
benchmarks/ generate_embeddings.py   run_benchmark.py   results/
tests/      pytest suite (HNSW, heuristic, filter, persistence, crash, server)
docs/       ARCHITECTURE.md   BENCHMARKS.md
```

A `Collection` maps user ids to internal node ids, holds metadata, and owns an
HNSW index plus a WAL. The HNSW index stores all vectors in one growing float32
matrix (node id = row index) and the graph as per-node, per-layer neighbor
lists. See `docs/ARCHITECTURE.md` for the algorithms, the layer diagram, and why
the heuristic works.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e .            # core engine + server
pip install -e ".[bench]"   # + faiss-cpu, to run the benchmark comparison
pip install -e ".[dev]"     # + pytest
```

## Usage

Library:

```python
import numpy as np
from vectordb import Collection, HNSWConfig, Metric

coll = Collection.open("data/docs", HNSWConfig(dim=768, metric=Metric.COSINE))
coll.insert(vectors, ids=["a", "b", ...], metadatas=[{"cat": "news"}, ...])

hits = coll.query(query_vec, k=10)                              # plain kNN
hits = coll.query(query_vec, k=10, flt={"cat": "news"})        # filtered kNN
coll.delete("a")
coll.save("data/docs")                                          # snapshot + clear WAL
```

Run the demo end to end:

```bash
python scripts/demo.py
```

Server:

```bash
uvicorn server.app:app --port 8000
```

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/collections \
  -H 'content-type: application/json' \
  -d '{"name":"docs","dim":3,"metric":"l2"}'
curl -s -X POST localhost:8000/collections/docs/insert \
  -H 'content-type: application/json' \
  -d '{"items":[{"id":"a","vector":[1,0,0],"metadata":{"cat":"x"}},
                {"id":"b","vector":[0,1,0],"metadata":{"cat":"y"}}]}'
curl -s -X POST localhost:8000/collections/docs/query \
  -H 'content-type: application/json' \
  -d '{"vector":[1,0,0],"k":2}'
```

## Benchmarks

Real embeddings: 18,000 documents from the 20 Newsgroups corpus, embedded with
Google Vertex AI `text-embedding-005` (768-dim). 17,000 vectors are indexed and
1,000 held out as queries. Vectors are L2-normalized so L2 distance ranks
identically to cosine. Ground truth comes from the exact brute-force index.
Machine: Intel Core i7-1185G7 (8 threads), single process, CPython 3.12.

Parameters: `M = 16`, `efConstruction = 200`, `k = 10`. `efSearch` swept.

Build (17,000 vectors, 768-dim): ours 1,173 s, index 54.6 MB on disk; FAISS
HNSW 4.6 s. Exact brute force: our FlatIndex 65.7 ms p50 (15 QPS), FAISS
IndexFlatL2 22.0 ms p50 (44 QPS).

| efSearch | ours recall@10 | ours p50 ms | ours p95 ms | ours QPS | FAISS recall@10 | FAISS p50 ms | FAISS QPS |
|---------:|---------------:|------------:|------------:|---------:|----------------:|-------------:|----------:|
| 10       | 0.9473         | 1.67        | 2.86        | 538      | 0.9038          | 0.13         | 7256      |
| 20       | 0.9802         | 2.32        | 3.34        | 418      | 0.9648          | 0.18         | 5240      |
| 40       | 0.9938         | 3.73        | 4.84        | 268      | 0.9886          | 0.28         | 3256      |
| 80       | 0.9980         | 5.38        | 7.60        | 184      | 0.9970          | 0.46         | 2129      |
| 160      | 0.9994         | 10.73       | 14.56       | 93       | 0.9987          | 0.79         | 1192      |
| 320      | 0.9997         | 17.97       | 24.53       | 55       | 0.9991          | 1.34         | 724       |

At every matched `efSearch` our recall is at least as high as FAISS (the small
edge comes from our search using `ef = max(efSearch, k)`), which confirms the
graph and search are implemented correctly. FAISS is roughly 10-13x faster per
query and builds the index in seconds rather than ~20 minutes: it is optimized C
with SIMD, ours is CPython with per-node numpy calls.

Reading the numbers honestly: our recall curve tracks FAISS closely at matched
parameters, which is the thing that proves the algorithm is implemented
correctly. FAISS is far faster per query and builds the index in a fraction of
the time, because it is optimized C with SIMD and our engine is Python with
per-node numpy calls. That gap is expected and is the whole reason libraries like
FAISS exist. Full discussion and raw numbers: `docs/BENCHMARKS.md` and
`benchmarks/results/results.json`.

To reproduce:

```bash
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/sa.json
export VERTEX_PROJECT_ID=your-project
python benchmarks/generate_embeddings.py --limit 18000   # ~13 min, caches to disk
python benchmarks/run_benchmark.py --queries 1000
```

The cached `benchmarks/data/embeddings.npz` (~51 MB) is kept so the benchmark
runs without re-calling the API.

## Tests

```bash
pytest
```

All 25 tests pass on this machine (Python 3.12, CPU).

Coverage: HNSW recall against brute force on a fixed seed (all three metrics),
recall monotonicity in `efSearch`, layer-distribution sanity against the `1/M`
prediction, neighbor-heuristic properties (bounded degree, diversity,
keep-pruned backfill), filtered-search correctness for pre- and post-filter,
snapshot round-trip, WAL crash recovery (a real subprocess is killed mid-batch),
torn-WAL-tail handling, and all server endpoints.

## Credentials

The runtime database needs no credentials. Only `benchmarks/generate_embeddings.py`
calls Vertex AI, and it reads the service-account path from
`GOOGLE_APPLICATION_CREDENTIALS` and the project id from `VERTEX_PROJECT_ID`
(never hard-coded). See `.env.example`. The embeddings are cached, so a reviewer
without Vertex access can still run the benchmark from the committed cache.

## Challenges

- **Neighbor heuristic vs plain top-M.** My first graph used "keep the M nearest
  candidates" and recall stalled around 0.7 because links clustered in one
  direction and greedy search got stuck. Implementing Algorithm 4 properly, keep
  a candidate only if it is closer to the base than to any already-selected
  neighbor, pushed recall past 0.95. The diversity property is not a nice-to-have,
  it is the thing that makes the graph navigable.
- **Level-generation and the histogram test.** I initially asserted that layer 0
  should contain every node in `level_histogram()`, then the test failed at 754
  of 800. The histogram buckets nodes by their *top* level, and only ~1/M of
  nodes have a top level above 0. Working through this forced me to actually
  understand the geometric level distribution and its `1 - exp(-1/mL)` tail
  rather than hand-wave it.
- **Crash recovery needed config separate from the snapshot.** The crash test
  killed a process before any `save()`, so there was a WAL but no snapshot, and
  reload could not reconstruct the index because the config (dim, metric, M) only
  lived in the snapshot manifest. The fix was to persist `config.json` durably at
  collection creation, independent of snapshots, so a WAL-only directory is fully
  recoverable.
- **Vertex token limits on real text.** Batching 200 documents per embedding
  request worked with short test strings but blew the model's 20,000-input-token
  cap on real newsgroup posts (one batch hit 36,610 tokens). I switched to
  token-budgeted batching, growing a batch until an estimated token budget is
  reached, and truncating each document, which kept every request under the cap.
- **Python insert speed.** Building the graph is dominated by many tiny numpy
  calls inside the per-layer search. Batching distance computation over each
  node's neighbors at once, and dropping a per-candidate `np.stack` in the
  heuristic, helped, but a from-scratch Python HNSW is still ~orders of magnitude
  slower to build than FAISS. I chose to report that honestly rather than hide it.
- **Writing the exhaustive project documentation honestly.** The first documentation attempt stalled mid-task. Getting the diagrams to compile surfaced three separate LaTeX bugs (an invalid forest key, a malformed tikz option, a misaligned path label) plus a stray non-Latin character, none of which were visible until an actual compile attempt failed.

## What I learned

- Why HNSW works: the layer stack is a skip-list for geometry. Sparse top layers
  give long-range hops that cross the space in O(log n), the dense bottom layer
  does the fine local search, and greedy routing only works because the
  neighbor heuristic keeps links pointing in diverse directions.
- Squared L2 and normalized-vector cosine let three "metrics" share one distance
  code path; you never need the actual Euclidean norm or the cosine denominator
  for ranking, which removes a sqrt and a division from the hot loop.
- `efSearch` is a pure recall/latency dial you can turn *after* the index is
  built, which is why benchmarks sweep it while keeping `M` and `efConstruction`
  fixed. `efConstruction` is a build-time quality dial that you cannot change
  later without rebuilding.
- Durability is about ordering, not just writing: fsync the WAL record *before*
  applying the operation in memory, and frame each record with a length and a
  CRC so a torn tail from a crash fails its check and is discarded at exactly the
  right boundary.
- Pre-filter and post-filter are genuinely different tools: pre-filter is exact
  and cheap when the predicate is selective; post-filter is cheap when the
  predicate passes most vectors but can silently return fewer than k because the
  graph traversal is filter-blind. Shipping both, as a per-query choice, is
  better than pretending one is universally right.

## What I'd do differently

- **The insert path is the real weakness.** It is Python with many small numpy
  calls; a serious version would batch inserts, drop into a compiled extension
  (Cython/Rust/C) for the inner search loop, or at least use contiguous adjacency
  arrays instead of Python lists of lists. That single change would close most of
  the build-time gap with FAISS.
- **Filtered search should be filter-aware inside the graph walk.** The current
  pre-filter falls back to brute force over the matching set, which is O(matches);
  for large selective filters a proper approach threads the predicate into
  `search_layer` (like Qdrant's filterable HNSW) so traversal skips non-matching
  nodes without losing connectivity.
- **No vector quantization.** Everything is stored as raw float32, so the index
  is memory-heavy. Product quantization or scalar quantization would cut memory
  several-fold at a small recall cost, and it is table stakes for a real engine.
- **Single node, single process.** There is no sharding, no replication, and the
  server holds collections in memory behind a global lock. It is a correct
  single-machine engine, not a distributed one.
- **Recovery replays the WAL by re-inserting.** That rebuilds a correct but not
  bit-identical graph and is O(records log records). A production system would
  checkpoint more aggressively and possibly log graph mutations, not just the
  logical inserts.
