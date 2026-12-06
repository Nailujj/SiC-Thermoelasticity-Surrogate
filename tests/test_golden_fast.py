"""Fast golden tier (default): cheap exact reproductions of results/cubic/RESULTS.md.

Covers:
- the frozen split (exact realization and grain counts, protocol re-derived
  independently of the library implementation);
- dissipation OLS ladder rows 0-3 (MSE to 1e-3 absolute, R-squared to 1e-3);
- energy mean-field OLS (within-R-squared 0.9836, MSE 1.4244e-19 to 1e-3
  relative) and the thermal-expansion slope ratio 1.0103 +/- 0.005;
- residual diagnostics recomputed from the existing results/cubic/preds_*.npy
  against the RESULTS.md edge-vs-random and decomposition values +/- 0.02.

Golden numbers are transcribed from results/cubic/RESULTS.md. NEVER loosen a
tolerance to make a test pass — a moved number means broken code.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import RESULTS_DIR

# --- RESULTS.md golden values ---------------------------------------------
SPLIT_REAL = (39_532, 9_886)  # train+val / test realizations
SPLIT_GRAINS = (6_107_965, 1_525_201)  # train+val / test grains

# dissip ladder rows 0-3: (r2_pooled, r2_within, mse)
DISSIP_ROWS = {
    0: (0.0, 0.0, 2.4333),
    1: (0.9143, 0.7587, 0.2085),
    2: (0.9180, 0.7630, 0.1996),
    3: (0.9286, 0.7942, 0.1736),
}
ENERGY_MEANFIELD = {"r2_pooled": 0.9953, "r2_within": 0.9836, "mse": 1.4244e-19}
SLOPE_RATIO = 1.0103  # plane-strain (C11+2·C12)·α normalisation

# interface ladder rows (per-edge target; RESULTS.md): (r2_pooled, r2_within, mse)
INTERFACE_ROWS = {
    "test-mean": (0.0, 0.0, 5.3514),
    "theory-pinned": (0.6245, 0.5251, 2.0096),
    "mean-field": (0.6741, 0.5926, 1.7440),
}
IFACE_OFFSET = -10.4544  # vs ln(½κ²/C) = −8.4935 (the Kapitza mean-field law (poly/features/extended.py))

TOL_R2 = 1e-3
TOL_MSE_ABS = 1e-3  # dissip ladder MSEs (quoted to 4 decimals)
TOL_MSE_REL = 1e-3  # energy MSE (quoted in scientific notation)
TOL_SLOPE = 0.005
TOL_DIAG = 0.02

# diagnostics: file, space of the saved (actual, predicted) pairs,
# golden (corr_adjacent, corr_random), optional golden (between, within) MSE
DIAG_CASES = [
    ("preds_dissip_floor.npy", "as-saved", (0.197, 0.000), None),
    ("preds_dissip-mpnn-h128-l5.npy", "as-saved", (0.382, 0.040), (2.92e-5, 6.24e-4)),
    ("preds_energy_mean-field.npy", "as-saved", (0.232, 0.059), None),  # density space
    ("preds_energy_floor_+edge-mis.npy", "as-saved", (0.190, 0.002), None),  # density space
    ("preds_energy-mpnn-h128-l5.npy", "raw-J-to-density", (0.444, 0.030), None),
]


def test_split_exact(api, cache, split):
    """Protocol re-derived independently: rng(0)<0.20 test, rng(1)<0.10 val."""
    Nr = cache.Nr
    test_ref = np.random.default_rng(0).random(Nr) < 0.20
    train_ids = np.where(~test_ref)[0]
    val_pick = np.random.default_rng(1).random(train_ids.size) < 0.10
    val_ref = np.zeros(Nr, dtype=bool)
    val_ref[train_ids[val_pick]] = True
    train_ref = ~test_ref & ~val_ref

    assert np.array_equal(split.test, test_ref)
    assert np.array_equal(split.val, val_ref)
    assert np.array_equal(split.train, train_ref)

    ng = np.asarray(cache.ngrains, dtype=np.int64)
    assert (int((split.train | split.val).sum()), int(split.test.sum())) == SPLIT_REAL
    assert (
        int(ng[split.train | split.val].sum()),
        int(ng[split.test].sum()),
    ) == SPLIT_GRAINS


def test_dissip_ladder_rows_0_to_3(api, cache, masks):
    y = np.log(np.asarray(cache.dissip))
    y_test = y[masks.test_grains]

    # row 0: predict the test mean
    m0 = api.metrics.full_metrics(
        y_test, np.full_like(y_test, y_test.mean()), masks.test_sizes
    )
    _assert_row("row0", m0, DISSIP_ROWS[0])

    for row in (1, 2, 3):
        X, _ = api.features.dissip_features(cache, row)
        ols = api.features.StandardizedOLS().fit(X, y, masks.fit_grains)
        pred = ols.predict(X, masks.test_grains)
        m = api.metrics.full_metrics(y_test, pred, masks.test_sizes)
        _assert_row(f"row{row}", m, DISSIP_ROWS[row])


def _assert_row(tag, m, ref):
    r2, wr2, mse = ref
    assert abs(m["r2_pooled"] - r2) < TOL_R2, f"{tag} r2_pooled {m['r2_pooled']:.6f} vs {r2}"
    assert abs(m["r2_within"] - wr2) < TOL_R2, f"{tag} r2_within {m['r2_within']:.6f} vs {wr2}"
    assert abs(m["mse"] - mse) < TOL_MSE_ABS, f"{tag} mse {m['mse']:.6f} vs {mse}"


def test_interface_baselines_and_offset(api, cache, split):
    """Interface rows 0-2 + the parameter-free Kapitza offset (the Kapitza mean-field law (poly/features/extended.py))."""
    c = cache
    De = np.asarray(c.edge_dissip)
    pos = De > 0
    assert int((~pos).sum()) == 4
    y = np.log(np.where(pos, De, 1.0))
    erep = c.edge_rep_idx()
    fit_e = (split.train | split.val)[erep] & pos
    test_e = split.test[erep] & pos
    assert int((split.test[erep] & ~pos).sum()) == 0  # no zeros in test
    sizes = np.asarray(c.nedges)[split.test].astype(np.int64)
    y_test = y[test_e]

    m0 = api.metrics.full_metrics(y_test, np.full_like(y_test, y_test.mean()), sizes)
    _assert_row("iface-row0", m0, INTERFACE_ROWS["test-mean"])

    theory = api.features.interface_theory_col(c)
    offset = float(np.mean(y[fit_e] - theory[fit_e]))
    assert abs(offset - IFACE_OFFSET) < 0.005, f"offset {offset:.4f}"
    m1 = api.metrics.full_metrics(y_test, theory[test_e] + offset, sizes)
    _assert_row("iface-row1", m1, INTERFACE_ROWS["theory-pinned"])

    Xi = api.features.interface_base_features(c, api.features.Geometry(c))[0][:, :3]
    ols = api.features.StandardizedOLS().fit(Xi, y, fit_e)
    m2 = api.metrics.full_metrics(y_test, ols.predict(Xi, test_e), sizes)
    _assert_row("iface-row2", m2, INTERFACE_ROWS["mean-field"])


def test_energy_meanfield_and_slope(api, cache, masks):
    ye = np.asarray(cache.energy, dtype=np.float64)
    X, _ = api.features.energy_features_meanfield(cache)
    ols = api.features.StandardizedOLS().fit(X, ye, masks.fit_grains)
    pred = ols.predict(X, masks.test_grains)
    m = api.metrics.full_metrics(ye[masks.test_grains], pred, masks.test_sizes)

    assert abs(m["r2_pooled"] - ENERGY_MEANFIELD["r2_pooled"]) < TOL_R2
    assert abs(m["r2_within"] - ENERGY_MEANFIELD["r2_within"]) < TOL_R2
    rel = abs(m["mse"] - ENERGY_MEANFIELD["mse"]) / ENERGY_MEANFIELD["mse"]
    assert rel < TOL_MSE_REL, f"energy mean-field MSE {m['mse']:.6e} rel dev {rel:.2e}"

    ratio = api.features.thermal_expansion_slope_check(cache, masks.fit_grains)
    assert abs(ratio - SLOPE_RATIO) < TOL_SLOPE, f"slope ratio {ratio:.4f}"


@pytest.mark.parametrize("fname,space,corr_ref,decomp_ref", DIAG_CASES)
def test_diagnostics_from_saved_preds(api, cache, split, masks, fname, space, corr_ref, decomp_ref):
    """Re-run the diagnostic block on the archived held-out predictions."""
    path = RESULTS_DIR / fname
    if not path.exists():
        pytest.fail(f"archived predictions missing: {path}")
    arr = np.load(path)
    assert arr.shape == (SPLIT_GRAINS[1], 2), f"{fname} shape {arr.shape}"
    actual, pred = arr[:, 0], arr[:, 1]
    resid = actual - pred
    if space == "raw-J-to-density":
        area_test = np.asarray(cache.area, dtype=np.float64)[masks.test_grains]
        resid = resid / area_test

    evr = api.diagnostics.edge_vs_random_corr(cache, resid, split.test)
    adj_ref, rnd_ref = corr_ref
    assert abs(evr["corr_adjacent"] - adj_ref) < TOL_DIAG, (
        f"{fname} corr_adjacent {evr['corr_adjacent']:+.4f} vs {adj_ref:+.3f}"
    )
    assert abs(evr["corr_random"] - rnd_ref) < TOL_DIAG, (
        f"{fname} corr_random {evr['corr_random']:+.4f} vs {rnd_ref:+.3f}"
    )

    if decomp_ref is not None:
        dec = api.metrics.residual_decomposition(resid, masks.test_sizes)
        between_ref, within_ref = decomp_ref
        assert abs(dec["mse_between"] - between_ref) / between_ref < 0.05
        assert abs(dec["mse_within"] - within_ref) / within_ref < 0.05


# --- Stage-5 structural guarantee ------------------------------------------
# The "0 / 0" equivariance column of the parity rungs in RESULTS.md is
# architectural, so it is checkable without the cache, without a checkpoint and
# without training: negation is exact in floating point, so an exactly
# mirror-even model must return BITWISE identical predictions when every
# reflection-odd input column flips sign. Both branches of the encoder are
# covered: the canonical energy set has odd node columns, the thermal set has
# none (its only odd column is on the edges).
PARITY_CASES = [
    # (id, model, node_sign, glob_sign, edge_sign)
    ("energy-canonical", "parity_mpnn",
     [1, 1, 1, 1, -1, 1, 1], [1, 1, 1], [1, 1, -1, 1, 1, -1, 1, 1, -1]),
    ("thermal-node", "parity_mpnn",
     [1] * 6, [1], [1, -1, 1, 1, 1, 1, 1]),
    ("thermal-edge", "parity_edge_mpnn",
     [1] * 6, [1], [1, -1, 1, 1, 1, 1, 1]),
]


@pytest.mark.parametrize("case", PARITY_CASES, ids=lambda c: c[0])
def test_parity_trunks_are_exactly_mirror_even(case):
    """Untrained parity trunks are mirror-even to the last bit."""
    torch = pytest.importorskip("torch")
    from poly.models import build_model

    _, model_name, node_sign, glob_sign, edge_sign = case
    sign = {"node": np.array(node_sign, dtype=np.float32),
            "glob": np.array(glob_sign, dtype=np.float32),
            "edge": np.array(edge_sign, dtype=np.float32)}
    torch.manual_seed(0)
    model = build_model(model_name, node_in=len(node_sign), edge_in=len(edge_sign),
                        glob_in=len(glob_sign), mirror_sign=sign,
                        hidden=64, layers=3).double().eval()

    n, e = 40, 120
    x = torch.randn(n, len(node_sign), dtype=torch.float64)
    g = torch.randn(n, len(glob_sign), dtype=torch.float64)
    src, dst = torch.randint(0, n, (e,)), torch.randint(0, n, (e,))
    # the two-direction edge batch the trainer builds (forward ‖ reversed)
    src2, dst2 = torch.cat([src, dst]), torch.cat([dst, src])
    ef = torch.randn(e, len(edge_sign), dtype=torch.float64).repeat(2, 1)
    deg = torch.zeros(n, dtype=torch.float64).index_add_(
        0, dst2, torch.ones(2 * e, dtype=torch.float64)).clamp(min=1)
    inv_deg = (1.0 / deg)[:, None]

    flip = {k: torch.tensor(v, dtype=torch.float64) for k, v in sign.items()}
    with torch.no_grad():
        y = model(x, g, ef, src2, dst2, inv_deg)
        y_mirror = model(x * flip["node"], g * flip["glob"], ef * flip["edge"],
                         src2, dst2, inv_deg)
    assert torch.equal(y, y_mirror), (
        f"mirror moved the prediction by {(y_mirror - y).abs().max():.3e}"
    )
