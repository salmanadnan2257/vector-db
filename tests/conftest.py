import numpy as np
import pytest


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(1234)


@pytest.fixture(scope="session")
def dataset(rng):
    n, dim = 800, 24
    data = rng.standard_normal((n, dim)).astype(np.float32)
    queries = rng.standard_normal((60, dim)).astype(np.float32)
    return data, queries
