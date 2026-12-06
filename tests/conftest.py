"""Golden-test fixtures.

The api resolver imports from the post-refactor layout (poly/) when it
exists and falls back to the pre-refactor layout (src/), so the SAME tests
gate the refactor from both sides. Golden numbers come from
results/cubic/RESULTS.md and must never be edited to make a test pass — a moved
number means the refactor broke something.

GPU note: tests run on GPU $POLY_TEST_GPU (default 0); CUDA_VISIBLE_DEVICES is pinned here
before any torch import.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("POLY_TEST_GPU", "0"))

TESTS_DIR = Path(__file__).resolve().parent
PKG_ROOT = TESTS_DIR.parent  # repo root
sys.path.insert(0, str(PKG_ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

RESULTS_DIR = PKG_ROOT / "results" / "cubic"
CHECKPOINTS_DIR = PKG_ROOT / "checkpoints" / "cubic"


def resolve_api() -> types.SimpleNamespace:
    """Import the code under test from whichever layout is present."""
    api = types.SimpleNamespace()
    if (PKG_ROOT / "poly").is_dir():
        from poly import data as dataio
        from poly import diagnostics, metrics
        from poly import features
        from poly.models.mpnn import MPNN

        api.train_module = "poly.train"
        api.evaluate_module = "poly.evaluate"
        api.features = features
    else:
        raise RuntimeError(f"poly/ package not found under {PKG_ROOT}")

    api.dataio = dataio
    api.metrics = metrics
    api.diagnostics = diagnostics
    api.MPNN = MPNN
    return api


@pytest.fixture(scope="session")
def api():
    return resolve_api()


@pytest.fixture(scope="session")
def cache(api):
    cache_dir = Path(api.dataio.DEFAULT_CACHE)
    if not cache_dir.is_dir():
        pytest.skip(f"data cache not found at {cache_dir}")
    return api.dataio.load_cache(cache_dir)


@pytest.fixture(scope="session")
def split(api, cache):
    train, val, test = api.dataio.make_split(cache.Nr)
    return types.SimpleNamespace(train=train, val=val, test=test)


@pytest.fixture(scope="session")
def masks(api, cache, split):
    return types.SimpleNamespace(
        fit_grains=api.dataio.grain_mask(cache, split.train | split.val),
        test_grains=api.dataio.grain_mask(cache, split.test),
        test_sizes=api.dataio.subset_sizes(cache, split.test),
    )


def pytest_addoption(parser):
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="run the slow full golden tests (checkpoint re-evaluation, OLS floors)",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: opt-in full golden tests (--runslow)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip_slow = pytest.mark.skip(reason="needs --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)
