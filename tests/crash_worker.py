"""Helper for the crash-recovery test.

Opens a WAL-backed collection, inserts vectors one by one (each fsync'd to the
WAL), and then hard-exits with os._exit in the MIDDLE of the batch, without
calling save(). That simulates a process killed mid-batch: no clean shutdown, no
snapshot, only the WAL on disk. The parent test reopens the directory and checks
that every acknowledged insert is recovered and searchable.

Run as: python crash_worker.py <dir> <dim> <total> <crash_after> <seed>
"""

import sys

import numpy as np

from vectordb.collection import Collection
from vectordb.config import HNSWConfig
from vectordb.distance import Metric


def main() -> None:
    directory, dim, total, crash_after, seed = (
        sys.argv[1],
        int(sys.argv[2]),
        int(sys.argv[3]),
        int(sys.argv[4]),
        int(sys.argv[5]),
    )
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((total, dim)).astype(np.float32)

    coll = Collection.open(directory, HNSWConfig(dim=dim, metric=Metric.L2, seed=seed))
    for i in range(total):
        coll.insert(data[i : i + 1], [f"id{i}"], [{"n": i}])
        if i + 1 == crash_after:
            # Kill the process immediately: no save, no clean close, no flush of
            # anything beyond what the WAL already fsync'd per record.
            sys.stdout.flush()
            import os

            os._exit(137)


if __name__ == "__main__":
    main()
