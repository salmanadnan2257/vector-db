# Benchmarks

Honest recall/latency measurements on this machine. The goal is to show the
from-scratch HNSW returns correct results (recall tracks a C reference at matched
parameters), and to report the speed gap plainly rather than hide it.

## Setup

- **Data**: 18,000 documents from the 20 Newsgroups corpus, embedded with Google
  Vertex AI `text-embedding-005` (768-dim). 17,000 vectors indexed, 1,000 held
  out as queries. Vectors are L2-normalized, so L2 distance ranks identically to
  cosine similarity; this keeps our engine and FAISS on the exact same metric.
- **Ground truth**: the exact brute-force index (`vectordb/flat.py`). Recall@10
  is (overlap with the true 10 nearest) / 10, averaged over the 1,000 queries.
- **Machine**: Intel Core i7-1185G7, 8 threads, 31 GB RAM, CPython 3.12, single
  process.
- **Parameters**: `M = 16`, `efConstruction = 200`, `k = 10`. `efSearch` swept
  over 10, 20, 40, 80, 160, 320.
- **Comparison**: FAISS `IndexHNSWFlat` at the same `M` and `efConstruction`, and
  FAISS `IndexFlatL2` as an exact baseline. FAISS is used only here.

Reproduce:

```bash
python benchmarks/generate_embeddings.py --limit 18000
python benchmarks/run_benchmark.py --queries 1000 --M 16 --ef-construction 200 \
    --ef-values 10,20,40,80,160,320
```

Raw numbers land in `benchmarks/results/results.json`.

## Build time and index size

| Engine       | Build time | Index size |
|--------------|-----------:|-----------:|
| Ours (HNSW)  | 1,173 s    | 54.6 MB    |
| FAISS (HNSW) | 4.6 s      | n/a        |

Our build ran single-process in CPython; the dominant cost is the per-layer
search during each insert doing many small numpy distance calls. 54.6 MB is the
on-disk snapshot (graph + raw float32 vectors); 17,000 x 768 x 4 bytes is ~52 MB
of that, so the graph structure itself is only ~2-3 MB.

## Recall@10 vs latency

Our HNSW:

| efSearch | recall@10 | p50 ms | p95 ms | QPS |
|---------:|----------:|-------:|-------:|----:|
| 10       | 0.9473    | 1.67   | 2.86   | 538 |
| 20       | 0.9802    | 2.32   | 3.34   | 418 |
| 40       | 0.9938    | 3.73   | 4.84   | 268 |
| 80       | 0.9980    | 5.38   | 7.60   | 184 |
| 160      | 0.9994    | 10.73  | 14.56  | 93  |
| 320      | 0.9997    | 17.97  | 24.53  | 55  |

FAISS HNSW (reference, same M and efConstruction):

| efSearch | recall@10 | p50 ms | p95 ms | QPS  |
|---------:|----------:|-------:|-------:|-----:|
| 10       | 0.9038    | 0.13   | 0.20   | 7256 |
| 20       | 0.9648    | 0.18   | 0.26   | 5240 |
| 40       | 0.9886    | 0.28   | 0.38   | 3256 |
| 80       | 0.9970    | 0.46   | 0.62   | 2129 |
| 160      | 0.9987    | 0.79   | 1.13   | 1192 |
| 320      | 0.9991    | 1.34   | 1.79   | 724  |

Exact baselines (recall@10 = 1.000 by definition):

| Engine                | p50 ms | p95 ms | QPS |
|-----------------------|-------:|-------:|----:|
| Ours (FlatIndex)      | 65.69  | 88.23  | 15  |
| FAISS (IndexFlatL2)   | 22.03  | n/a    | 44  |

## Interpretation

- **Correctness.** At every matched `efSearch`, our recall@10 is at least as high
  as FAISS. That is the headline result: the from-scratch graph, greedy search
  and neighbor heuristic produce the same quality of results as the C reference.
  Our slightly higher recall at low `efSearch` comes from our search enforcing
  `ef = max(efSearch, k)`, so it never explores with fewer than `k` candidates.
- **Recall/latency curve.** Both engines show the expected shape: raising
  `efSearch` buys recall at the cost of latency. Ours goes from 0.947 recall at
  1.67 ms to 0.9997 recall at 18 ms. For most uses `efSearch` 40-80 (recall
  ~0.994-0.998, 3.7-5.4 ms) is the sweet spot.
- **Speed gap.** FAISS is ~10-13x faster per query and ~250x faster to build.
  This is expected and is the entire reason optimized C ANN libraries exist:
  SIMD distance kernels, contiguous memory, no Python interpreter in the hot
  loop. This project trades that speed for a codebase you can read and modify.
- **ANN vs exact.** Even our Python HNSW at `efSearch=40` (268 QPS) is ~18x the
  throughput of our exact brute force (15 QPS) at 0.994 recall, which is the
  whole point of an ANN index: near-exact answers at a fraction of the work.

