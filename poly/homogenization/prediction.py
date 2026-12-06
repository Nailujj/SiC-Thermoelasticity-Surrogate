"""Checkpoint loading, feature preparation and batched prediction of probe responses."""

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass
class Batching:
    feature_graphs: int = 256
    network_nodes: int = 50_000

    def __post_init__(self):
        if not isinstance(self.feature_graphs, int) or self.feature_graphs < 1:
            raise ValueError("feature_graphs must be a positive integer")
        if not isinstance(self.network_nodes, int) or self.network_nodes < 1:
            raise ValueError("network_nodes must be a positive integer")


@dataclass
class PreparedModel:
    target: str
    configuration: dict
    network: Any
    feature_statistics: dict
    residual_scale: float
    baseline: Any
    baseline_features: Callable


def mechanical_loads(strains, dimension):
    """Engineering strains -> predictor inputs; temperature/gradient stay zero."""
    loads = np.zeros((len(strains), 6 if dimension == 2 else 10))
    if dimension == 2:
        # Fitter [exx,eyy,gamma12] -> cache [exx,exy_tensor,eyy,T,gx,gy].
        loads[:, :3] = strains[:, [0, 2, 1]]
        loads[:, 1] /= 2
    else:
        loads[:, :6] = strains
        loads[:, 3:6] /= 2
    return loads


def thermal_loads(gradients, dimension):
    loads = np.zeros((len(gradients), 6 if dimension == 2 else 10))
    loads[:, -dimension:] = gradients
    return loads


def predict_probe_totals(full_cache, specimen_ids, loads, *, subset_cache,
                         predict_items, item_kind, batching):
    """Predict the specimen x probe grid without building it all in memory.

    predict_items(batch_cache, node_budget) returns physical grain/interface
    responses. This function only constructs graph chunks and sums responses.
    Its output has shape (n_specimens, n_probes), in caller-supplied ID order.
    """
    probe_count = len(loads)
    if not probe_count or item_kind not in {"grains", "interfaces"}:
        raise ValueError("Supply probe rows and item_kind='grains' or 'interfaces'")
    graph_count = len(specimen_ids) * probe_count
    totals = np.empty(graph_count)

    for start in range(0, graph_count, batching.feature_graphs):
        stop = min(start + batching.feature_graphs, graph_count)
        graph_positions = np.arange(start, stop)
        # Specimen-major order: all probes for ID 0, then all for ID 1, etc.
        batch_ids = specimen_ids[graph_positions // probe_count]
        batch_loads = loads[graph_positions % probe_count]

        batch_cache = subset_cache(full_cache, batch_ids)
        batch_cache.inputs = batch_loads.copy()  # Only the copied cache changes.
        item_responses = predict_items(batch_cache, batching.network_nodes)
        if item_kind == "interfaces":
            expected_items = batch_cache.E
            specimen_for_item = batch_cache.edge_rep_idx()
        else:
            expected_items = batch_cache.G
            specimen_for_item = batch_cache.rep_idx()
        if item_responses.shape != (expected_items,) or not np.isfinite(item_responses).all():
            raise ValueError("Incomplete or nonfinite model responses")

        # Responses are already integrated: sum once, with no extra weighting.
        totals[start:stop] = np.bincount(
            specimen_for_item, weights=item_responses, minlength=batch_cache.Nr
        )

    return totals.reshape(len(specimen_ids), probe_count)


class CheckpointPredictor:
    """One original cache, with fixed preprocessing for each loaded model."""

    def __init__(self, cache_path, *, energy_checkpoint=None, bulk_checkpoint=None,
                 interface_checkpoint=None, device="cpu", preparation_chunk=64):
        if (bulk_checkpoint is None) != (interface_checkpoint is None):
            raise ValueError("Conductivity needs both bulk and interface checkpoints")

        import torch
        from poly.train import CONFIG_DEFAULTS, load_cache_for
        from poly.train import apply_feature_stats
        from poly.evaluate import predict_test

        self.torch = torch
        self.device = torch.device(device)
        self.apply_feature_stats = apply_feature_stats
        self.predict_test = predict_test

        paths = {"energy": energy_checkpoint, "dissip": bulk_checkpoint,
                 "edge_dissip": interface_checkpoint}
        checkpoints = {}
        for expected_target, path in paths.items():
            if path is None:
                continue
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            configuration = dict(CONFIG_DEFAULTS) | checkpoint["args"]
            if configuration["target"] != expected_target:
                raise ValueError(f"Expected a {expected_target} checkpoint: {path}")
            checkpoints[expected_target] = (configuration, checkpoint["model"])
        if not checkpoints:
            raise ValueError("Supply an energy model and/or the conductivity model pair")

        datasets = {configuration["dataset"] for configuration, _ in checkpoints.values()}
        if len(datasets) != 1 or not datasets.issubset({"cubic", "3d"}):
            raise ValueError("Checkpoints must use the same supported dataset/cache")
        self.dataset = datasets.pop()
        self.dimension = 3 if self.dataset == "3d" else 2
        self.full_cache = load_cache_for(self.dataset, cache_path)
        self.specimen_count = self.full_cache.Nr

        if self.dimension == 2:
            from equivariance.equiv_action import subset_cache
        else:
            from equivariance.equiv_action3d import subset_cache_3d as subset_cache
        self.subset_cache = subset_cache

        self.models = {}
        self.splits = None
        for target, (configuration, weights) in checkpoints.items():
            self.models[target] = self._prepare_model(configuration, weights, preparation_chunk)

    @property
    def has_energy_model(self):
        return "energy" in self.models

    @property
    def has_conductivity_models(self):
        return "dissip" in self.models and "edge_dissip" in self.models

    @property
    def canonical_2d_energy(self):
        if self.dimension != 2 or not self.has_energy_model:
            return False
        configuration = self.models["energy"].configuration
        return configuration["canonical"] or configuration["parity"]

    def _prepare_model(self, configuration, weights, preparation_chunk):
        from poly.train import build_model_for

        if self.dimension == 2:
            allowed = {"mpnn", "edge_mpnn", "parity_mpnn", "parity_edge_mpnn"}
        else:
            allowed = {"mpnn", "edge_mpnn", "e3nn_v3", "edge_e3nn_v3"}
        if configuration["model"] not in allowed:
            raise ValueError("Unsupported architecture; e3nn must be v3")

        # Feature statistics and the OLS anchor are refit on the original train+validation split.
        if self.dimension == 2:
            data, baseline, baseline_features = self._prepare_2d(configuration, preparation_chunk)
        else:
            data, baseline, baseline_features = self._prepare_3d(configuration)
        if self.splits is None:
            self.splits = data["splits"]

        # Build before discarding data: e3nn needs its original layout/avg_deg.
        network = build_model_for(configuration, data, self.torch).to(self.device)
        network.load_state_dict(weights, strict=True)
        network.eval()
        return PreparedModel(
            target=configuration["target"], configuration=configuration,
            network=network, feature_statistics=data["stats"],
            residual_scale=data["resid_std"], baseline=baseline,
            baseline_features=baseline_features,
        )

    def _prepare_2d(self, configuration, chunk_size):
        from .preparation import prepare_2d_bounded

        return prepare_2d_bounded(
            self.full_cache, configuration["target"], dataset=self.dataset,
            ablate_orientation=configuration["ablate_orientation"],
            ablate_boundary=configuration["ablate_boundary"],
            canonical=configuration["canonical"], parity=configuration["parity"],
            labframe=configuration["labframe"], chunk_realizations=chunk_size,
        )

    def _prepare_3d(self, configuration):
        from poly import data3d
        from poly.predict import fit_anchor
        from poly.train import prepare_graph_data

        data = prepare_graph_data(
            self.full_cache, configuration["target"],
            ablate_orientation=configuration["ablate_orientation"],
            ablate_boundary=configuration["ablate_boundary"],
            canonical=configuration["canonical"], odd_scaled=configuration["parity"],
            labframe=configuration["labframe"], dataset="3d",
            e3nn=configuration["model"] in {"e3nn_v3", "edge_e3nn_v3"},
        )
        train, validation, _ = data["splits"]
        fitting_specimens = train | validation
        baseline, baseline_features = fit_anchor(
            self.full_cache, configuration["target"],
            data3d.grain_mask(self.full_cache, fitting_specimens),
            fitting_specimens[self.full_cache.edge_rep_idx()],
        )
        reconstructed = baseline.predict(baseline_features(self.full_cache))
        if not np.allclose(reconstructed, data["baseline"], rtol=1e-8, atol=0):
            raise ValueError("Reconstructed baseline differs from the original pipeline")
        return data, baseline, baseline_features

    def predict_energy(self, specimen_ids, strains, batching):
        loads = mechanical_loads(strains, self.dimension)
        return self._predict_totals(self.models["energy"], specimen_ids, loads, batching)

    def predict_bulk_dissipation(self, specimen_ids, gradients, batching):
        loads = thermal_loads(gradients, self.dimension)
        return self._predict_totals(self.models["dissip"], specimen_ids, loads, batching)

    def predict_interface_dissipation(self, specimen_ids, gradients, batching):
        loads = thermal_loads(gradients, self.dimension)
        return self._predict_totals(self.models["edge_dissip"], specimen_ids, loads, batching)

    def _predict_totals(self, model, specimen_ids, loads, batching):
        def predict_items(batch_cache, node_budget):
            return self._predict_items(model, batch_cache, node_budget)

        item_kind = "interfaces" if model.target == "edge_dissip" else "grains"
        return predict_probe_totals(
            self.full_cache, specimen_ids, loads, subset_cache=self.subset_cache,
            predict_items=predict_items, item_kind=item_kind, batching=batching,
        )

    def _predict_items(self, model, batch_cache, node_budget):
        features = self._build_features(batch_cache, model.configuration)
        inputs = self._prediction_inputs(model, batch_cache, features)
        values = self.predict_test(
            model.network, batch_cache, inputs, self.device, self.torch,
            batch_nodes=node_budget,
        )
        # predict_test restores baseline + scaled residual. Thermal targets
        # are still logarithms at that point; exponentiate BEFORE summing.
        if model.target != "energy":
            values = np.exp(values)
        return values

    def _build_features(self, cache, configuration):
        target = configuration["target"]
        if self.dimension == 2:
            from poly.train import build_graph_features
            return build_graph_features(
                cache, target, configuration["ablate_orientation"],
                configuration["ablate_boundary"], configuration["canonical"],
                configuration["labframe"], dataset=self.dataset,
            )
        from poly.features.threed import build_graph_features_3d, build_e3nn_features_3d
        if configuration["model"] in {"e3nn_v3", "edge_e3nn_v3"}:
            return build_e3nn_features_3d(cache, target)
        return build_graph_features_3d(
            cache, target, canonical=configuration["canonical"],
            labframe=configuration["labframe"], ablate_orientation=configuration["ablate_orientation"],
        )

    def _prediction_inputs(self, model, cache, features):
        """Assemble the input dict expected by poly.train.Batcher."""
        normalized = self.apply_feature_stats(
            features, model.feature_statistics, odd_scaled=model.configuration["parity"]
        )
        is_interface_model = model.target == "edge_dissip"
        item_count = cache.E if is_interface_model else cache.G
        baseline = model.baseline.predict(model.baseline_features(cache))
        if model.target == "energy":
            scale = cache.area if self.dimension == 2 else cache.vol
            scale = np.asarray(scale, dtype=float)
        else:
            scale = np.ones(item_count)

        return dict(
            normalized,
            level="edge" if is_interface_model else "node",
            edge_sign=features["edge_sign"], deg=features["deg"],
            baseline=baseline, scale=scale, resid_std=model.residual_scale,
            # Batcher bookkeeping only: no target labels enter inference.
            target_z=np.zeros(item_count, np.float32), loss_mask=np.ones(item_count, np.float32),
            splits=(np.zeros(cache.Nr, bool), np.zeros(cache.Nr, bool), np.ones(cache.Nr, bool)),
        )
