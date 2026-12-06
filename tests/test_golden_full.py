"""Full golden tier (opt-in: pytest --runslow). GPU + ~half an hour.

- loads every trained checkpoint and re-evaluates it on the held-out test
  set (all nine of CKPTS below) to +/-0.5%: the three published models, the
  two ablations, and the four Stage-5 symmetry arms (canonical features and
  the parity-graded trunks); the orientation-ablated run must additionally
  sit at the feature-floor level;
- rebuilds the full OLS floors: dissipation 60-column floor (MSE 0.05002)
  and the 88-column energy floor (MSE 1.3151e-19).

Golden numbers are transcribed from results/cubic/RESULTS.md. NEVER loosen a
tolerance to make a test pass.
"""

from __future__ import annotations

import gc
import importlib

import numpy as np
import pytest

from conftest import CHECKPOINTS_DIR

pytestmark = pytest.mark.slow

# --- RESULTS.md golden values ----------------------------------------------
# checkpoint: (params, best_epoch, golden test MSE).
# The ablation MSEs are quoted in the development notes; every
# other value is a ladder row of results/cubic/RESULTS.md.
CKPTS = {
    "dissip-mpnn-h128-l5": (628_993, 1944, 0.000653),
    "dissip-mpnn-h128-l5-parity": (539_969, 1917, 0.000446),
    "energy-mpnn-h128-l5": (630_017, 1244, 5.1060e-21),
    "energy-mpnn-h128-l5-noorient": (629_505, 10, 1.3191e-19),
    "energy-mpnn-h128-l5-nobnd": (629_377, 680, 8.2677e-21),
    "energy-mpnn-h128-l5-canon-so2": (629_633, 1470, 3.9308e-21),
    "energy-mpnn-h128-l5-canon-parity": (540_577, 787, 3.5179e-21),
    "interface-mpnn-h128-l5": (661_761, 660, 0.05876),
    "interface-mpnn-h128-l5-parity": (567_617, 465, 0.05064),
}
INTERFACE_FLOOR_MSE = 1.1993  # 14 base features + squares = 28-column floor
TOL_MPNN_REL = 0.005  # +/-0.5%
DISSIP_FLOOR_MSE = 0.05002  # 30 base features + squares = 60-column floor
ENERGY_FLOOR_MSE = 1.3151e-19
TOL_OLS_REL = 1e-3


@pytest.fixture(scope="module")
def torch_device():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("full golden tier needs CUDA (GPU 2)")
    torch.set_num_threads(8)
    return torch, torch.device("cuda:0")


@pytest.mark.parametrize("name", list(CKPTS))
def test_checkpoint_reevaluation(api, cache, masks, torch_device, name):
    if cache.blen is None:
        pytest.skip("mesh-derived cache arrays not built (polydata.py mesh-features)")
    torch, device = torch_device
    params_ref, best_epoch_ref, mse_ref = CKPTS[name]

    ckpt_path = CHECKPOINTS_DIR / f"{name}.pt"
    assert ckpt_path.exists(), f"checkpoint missing: {ckpt_path}"
    ckpt = torch.load(ckpt_path, map_location=device)
    targs = ckpt["args"]
    assert not targs.get("smoke"), f"{name}: checkpoint is a smoke-run artifact"
    assert ckpt["epoch"] == best_epoch_ref, (
        f"{name}: checkpoint best epoch {ckpt['epoch']} != {best_epoch_ref}"
    )

    train_mod = importlib.import_module(api.train_module)
    eval_mod = importlib.import_module(api.evaluate_module)
    from poly.models import build_model

    # forward EVERY feature flag, exactly as poly/evaluate.py does: each one
    # changes the feature set, and rebuilding the wrong one gives a shape
    # error at best and a wrong number at worst
    data = train_mod.prepare_graph_data(
        cache, targs["target"],
        targs.get("ablate_orientation", False),
        targs.get("ablate_boundary", False),
        targs.get("canonical", False),
        targs.get("parity", False),
    )
    model = build_model(
        targs.get("model", "mpnn"),
        node_in=data["node_x"].shape[1],
        edge_in=data["edge_f"].shape[1],
        glob_in=data["glob_x"].shape[1],
        mirror_sign=data["mirror_sign"] if targs.get("parity") else None,
        hidden=targs["hidden"],
        layers=targs["layers"],
    ).to(device)
    model.load_state_dict(ckpt["model"])  # must load across the refactor
    assert model.num_params() == params_ref, (
        f"{name}: {model.num_params():,} params != {params_ref:,}"
    )

    y_pred = eval_mod.predict_test(model, cache, data, device, torch)
    if data.get("level", "node") == "edge":
        _, _, test = data["splits"]
        emask = test[cache.edge_rep_idx()]
        y_test = data["y"][emask]
        sizes = np.asarray(cache.nedges)[test].astype(np.int64)
    else:
        y_test = data["y"][masks.test_grains]
        sizes = masks.test_sizes
    m = api.metrics.full_metrics(y_test, y_pred, sizes)

    rel = abs(m["mse"] - mse_ref) / mse_ref
    assert rel < TOL_MPNN_REL, f"{name}: test MSE {m['mse']:.6e} vs {mse_ref:.6e} (rel {rel:.2%})"

    if name == "energy-mpnn-h128-l5-noorient":
        # the ablation must collapse to the per-grain feature level:
        # essentially zero within-realization density skill (RESULTS.md: 0.00003)
        area_test = np.asarray(cache.area, dtype=np.float64)[masks.test_grains]
        md = api.metrics.full_metrics(
            y_test / area_test, y_pred / area_test, masks.test_sizes
        )
        assert md["r2_within"] < 0.01, f"noorient density within-R2 {md['r2_within']:.5f}"

    del data, model, y_pred
    gc.collect()
    torch.cuda.empty_cache()


def test_dissip_ols_floor(api, cache, masks):
    if cache.blen is None:
        pytest.skip("mesh-derived cache arrays not built (polydata.py mesh-features)")
    y = np.log(np.asarray(cache.dissip))
    geo = api.features.Geometry(cache)
    Xbase, names = api.features.dissip_base_features(cache, geo)
    Xsq, _ = api.features.with_squares(Xbase, names)
    assert Xsq.shape[1] == 60

    ols = api.features.StandardizedOLS().fit(Xsq, y, masks.fit_grains)
    pred = ols.predict(Xsq, masks.test_grains)
    m = api.metrics.full_metrics(y[masks.test_grains], pred, masks.test_sizes)

    rel = abs(m["mse"] - DISSIP_FLOOR_MSE) / DISSIP_FLOOR_MSE
    assert rel < TOL_OLS_REL, f"dissip floor MSE {m['mse']:.6f} vs {DISSIP_FLOOR_MSE}"
    del Xbase, Xsq, geo
    gc.collect()


def test_interface_ols_floor(api, cache, masks):
    if cache.blen is None:
        pytest.skip("mesh-derived cache arrays not built (polydata.py mesh-features)")
    f = api.features
    De = np.asarray(cache.edge_dissip)
    pos = De > 0
    y = np.log(np.where(pos, De, 1.0))
    from poly.data import make_split
    train, val, test = make_split(cache.Nr)
    erep = cache.edge_rep_idx()
    fit_e = (train | val)[erep] & pos
    test_e = test[erep] & pos
    sizes = np.asarray(cache.nedges)[test].astype(np.int64)

    Xi, names = f.interface_base_features(cache, f.Geometry(cache))
    Xsq, _ = f.with_squares(Xi, names)
    assert Xsq.shape[1] == 28
    ols = f.StandardizedOLS().fit(Xsq, y, fit_e)
    m = api.metrics.full_metrics(y[test_e], ols.predict(Xsq, test_e), sizes)
    rel = abs(m["mse"] - INTERFACE_FLOOR_MSE) / INTERFACE_FLOOR_MSE
    assert rel < TOL_OLS_REL, f"interface floor MSE {m['mse']:.4f} vs {INTERFACE_FLOOR_MSE}"
    del Xi, Xsq
    gc.collect()


def test_energy_ols_floor(api, cache, masks):
    if cache.blen is None:
        pytest.skip("mesh-derived cache arrays not built (polydata.py mesh-features)")
    f = api.features
    ye = np.asarray(cache.energy, dtype=np.float64)
    area = np.asarray(cache.area, dtype=np.float64)
    geo = f.Geometry(cache)

    Xmf, _ = f.energy_features_meanfield(cache)
    Xq, _ = f.energy_features_quadratic(cache)
    Xan, _ = f.energy_aniso_cols(cache)
    Gg, g_names = f.energy_geometric_gfeats(cache, geo)
    channels = {"A": area, "A·T·tr": Xmf[:, 0], "A·|ε|²": Xmf[:, 1]}
    Xgi, _ = f.interact(Gg, g_names, channels)
    Gb, gb_names = f.energy_boundary_gfeats(cache, geo)
    Xbi, _ = f.interact(Gb, gb_names, channels)
    Mm, m_names = f.energy_mis_aggregates(cache, geo)
    Xmi, _ = f.interact(Mm, m_names, channels)
    Xfloor = np.concatenate([Xq, Xan, Xgi, Xbi, Xmi], axis=1)
    assert Xfloor.shape[1] == 88

    ols = f.StandardizedOLS().fit(Xfloor, ye, masks.fit_grains)
    pred = ols.predict(Xfloor, masks.test_grains)
    m = api.metrics.full_metrics(ye[masks.test_grains], pred, masks.test_sizes)

    rel = abs(m["mse"] - ENERGY_FLOOR_MSE) / ENERGY_FLOOR_MSE
    assert rel < TOL_OLS_REL, f"energy floor MSE {m['mse']:.6e} vs {ENERGY_FLOOR_MSE:.6e}"
