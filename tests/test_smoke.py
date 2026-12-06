"""Smoke tier: the pipeline runs end to end (minutes, no wandb, no golden
numbers beyond loose sanity bounds).

- imports of every library module resolve;
- `--smoke` training path for both targets (subprocess, exactly the
  documented CLI, run under a scratch run-name so real checkpoints are
  never touched);
- a stage-1 mini-run: row-3 dissipation OLS fit on a small subset of
  realizations, evaluated on a small test subset.
"""

from __future__ import annotations

import importlib
import subprocess
import os
import sys

import numpy as np
import pytest
import yaml

from conftest import PKG_ROOT, CHECKPOINTS_DIR

# every run config, so a new architecture or feature flag cannot land without
# its training path being exercised
CONFIGS = sorted((PKG_ROOT / "configs" / "cubic").glob("*.yaml"))


def test_imports(api):
    """Every library module (old or new layout) must import cleanly."""
    for mod in (api.dataio, api.metrics, api.diagnostics):
        importlib.reload(mod)
    assert api.MPNN is not None
    # the training/eval entry modules must be importable by dotted name
    for name in (api.train_module, api.evaluate_module):
        assert importlib.import_module(name) is not None


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: c.stem)
def test_smoke_training(api, cache, config):
    """`--smoke` path: 300 train / 50 val realizations, 2 epochs, no wandb.

    Runs EVERY config in configs/, so each feature set (lab-frame, canonical)
    and each registered trunk (plain, edge, parity) is exercised end to end.
    In --smoke mode train.py prefixes the run name with `smoke-`, so the
    real checkpoints in checkpoints/ are never overwritten; the scratch
    smoke checkpoint is removed afterwards.
    """
    cfg = yaml.safe_load(config.read_text())
    run_name = cfg.get("run_name")
    assert run_name, f"{config.name}: a run config must set run_name"
    scratch_ckpt = CHECKPOINTS_DIR / f"smoke-{run_name}.pt"
    cmd = [
        sys.executable,
        "-m",
        api.train_module,
        "--config",
        str(config),
        "--gpu",
        os.environ.get("POLY_TEST_GPU", "0"),
        "--smoke",
        "--no-wandb",
    ]
    real_ckpt = CHECKPOINTS_DIR / f"{run_name}.pt"
    real_mtime = real_ckpt.stat().st_mtime if real_ckpt.exists() else None
    try:
        proc = subprocess.run(
            cmd,
            cwd=PKG_ROOT,
            capture_output=True,
            text=True,
            timeout=1800,
        )
        assert proc.returncode == 0, f"smoke run failed:\n{proc.stdout}\n{proc.stderr}"
        assert "smoke test done" in proc.stdout
        if real_mtime is not None:
            assert real_ckpt.stat().st_mtime == real_mtime, (
                f"smoke run modified the real checkpoint {real_ckpt}!"
            )
    finally:
        scratch_ckpt.unlink(missing_ok=True)


def test_stage1_mini_ols(api, cache, split, masks):
    """Mini stage-1: fit the row-3 dissipation OLS on ~500 train
    realizations, evaluate on ~500 test realizations. Sanity bounds only."""
    d = api.dataio
    n_fit_real, n_test_real = 500, 500

    fit_ids = np.where(split.train)[0][:n_fit_real]
    test_ids = np.where(split.test)[0][:n_test_real]
    fit_real = np.zeros(cache.Nr, dtype=bool)
    fit_real[fit_ids] = True
    test_real = np.zeros(cache.Nr, dtype=bool)
    test_real[test_ids] = True

    X, names = api.features.dissip_features(cache, 3)
    assert names == ["logA", "log|g|^2", "log n_grains", "degree", "misorientation", "relA"]

    y = np.log(np.asarray(cache.dissip))
    fit_g = d.grain_mask(cache, fit_real)
    test_g = d.grain_mask(cache, test_real)
    sizes = d.subset_sizes(cache, test_real)

    ols = api.features.StandardizedOLS().fit(X[fit_g], y[fit_g], np.ones(int(fit_g.sum()), bool))
    pred = ols.predict(X[test_g])
    m = api.metrics.full_metrics(y[test_g], pred, sizes)

    assert np.isfinite(list(m.values())).all()
    assert m["r2_pooled"] > 0.85  # full-data row 3 reaches 0.9286
    assert m["r2_within"] > 0.6
