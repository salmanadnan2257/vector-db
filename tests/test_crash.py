"""Crash recovery: kill a process mid-insert-batch, reload, verify durability."""

import os
import subprocess
import sys

import numpy as np

from vectordb.collection import Collection
from vectordb.config import HNSWConfig
from vectordb.distance import Metric

HERE = os.path.dirname(__file__)


def test_crash_mid_batch_recovers_committed(tmp_path):
    directory = str(tmp_path / "crashcoll")
    dim, total, crash_after, seed = 16, 100, 60, 21

    # Child inserts 60 of 100 records, then hard-exits (os._exit) with no save.
    proc = subprocess.run(
        [sys.executable, os.path.join(HERE, "crash_worker.py"),
         directory, str(dim), str(total), str(crash_after), str(seed)],
        capture_output=True,
    )
    # os._exit(137) => the process did not shut down cleanly.
    assert proc.returncode == 137

    # No snapshot was written; recovery must come entirely from the WAL.
    assert not os.path.exists(os.path.join(directory, "manifest.json"))
    assert os.path.exists(os.path.join(directory, "wal.log"))

    # Reopen: WAL replay should rebuild the index from the committed inserts.
    coll = Collection.load(directory)
    assert len(coll) == crash_after, f"expected {crash_after}, got {len(coll)}"

    # Every committed vector is present and searchable (its own vector is nearest).
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((total, dim)).astype(np.float32)
    for i in range(crash_after):
        res = coll.query(data[i], k=1, ef_search=64)
        assert res and res[0].id == f"id{i}"
    coll.close()


def test_wal_recovers_after_reopen_without_crash(tmp_path):
    """Inserts without an explicit save must still survive a plain reopen."""
    directory = str(tmp_path / "coll")
    dim = 12
    rng = np.random.default_rng(3)
    data = rng.standard_normal((40, dim)).astype(np.float32)

    coll = Collection.open(directory, HNSWConfig(dim=dim, seed=1))
    coll.insert(data, [f"id{i}" for i in range(40)])
    coll.close()  # note: no save() call, only the WAL exists

    assert not os.path.exists(os.path.join(directory, "manifest.json"))
    reopened = Collection.open(directory)
    assert len(reopened) == 40
    res = reopened.query(data[0], k=1)
    assert res[0].id == "id0"
    reopened.close()


def test_torn_wal_tail_is_discarded(tmp_path):
    """A partial record written at the tail (torn write) must be ignored, and the
    intact records before it must still load."""
    directory = str(tmp_path / "coll")
    dim = 8
    rng = np.random.default_rng(7)
    data = rng.standard_normal((10, dim)).astype(np.float32)
    coll = Collection.open(directory, HNSWConfig(dim=dim, seed=1))
    coll.insert(data, [f"id{i}" for i in range(10)])
    coll.close()

    wal_path = os.path.join(directory, "wal.log")
    with open(wal_path, "ab") as f:
        f.write(b"Wrec\x40\x00\x00\x00partialtruncated")  # claims 64 bytes, writes fewer

    reopened = Collection.open(directory)
    assert len(reopened) == 10  # torn tail ignored, 10 good records recovered
    reopened.close()
