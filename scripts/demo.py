"""End-to-end demo: build a collection, query it, filter, delete, persist.

Run: python scripts/demo.py
"""

import tempfile

import numpy as np

from vectordb import Collection, HNSWConfig, Metric


def main() -> None:
    rng = np.random.default_rng(0)
    dim = 64
    data = rng.standard_normal((2000, dim)).astype(np.float32)
    cats = ["news", "sports", "tech"]

    with tempfile.TemporaryDirectory() as d:
        coll = Collection.open(d, HNSWConfig(dim=dim, metric=Metric.COSINE))
        ids = [f"doc{i}" for i in range(len(data))]
        metas = [{"cat": cats[i % 3]} for i in range(len(data))]
        coll.insert(data, ids, metas)
        print("inserted", len(coll), "vectors")
        print("stats:", coll.stats())

        q = data[42]
        print("\nnearest to doc42:")
        for r in coll.query(q, k=5):
            print(f"  {r.id:8s} dist={r.distance:.4f} {r.metadata}")

        print("\nnearest to doc42 filtered to cat=tech:")
        for r in coll.query(q, k=5, flt={"cat": "tech"}):
            print(f"  {r.id:8s} dist={r.distance:.4f} {r.metadata}")

        coll.delete("doc42")
        top = coll.query(q, k=1)[0]
        print(f"\nafter deleting doc42, nearest is now {top.id}")

        coll.save(d)
        coll.close()
        reopened = Collection.load(d)
        print("reloaded from disk:", len(reopened), "vectors")


if __name__ == "__main__":
    main()
