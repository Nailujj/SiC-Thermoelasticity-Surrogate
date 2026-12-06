"""Public workflow: select specimens -> predict probe responses -> fit tensors."""

from dataclasses import dataclass
import warnings

import numpy as np

from .fitting import (
    fit_stiffness, fit_conductivity,
    validate_stiffness_probes, validate_conductivity_probes,
)
from .prediction import Batching, CheckpointPredictor
from .probes import ProbeSet, default_probes


@dataclass
class ProbeResponses:
    total_energy: np.ndarray | None = None
    bulk_dissipation: np.ndarray | None = None
    interface_dissipation: np.ndarray | None = None


@dataclass
class TensorResult:
    cache_indices: np.ndarray
    reference_measures: np.ndarray
    probes: ProbeSet
    stiffness_gpa: np.ndarray | None
    conductivity: np.ndarray | None
    diagnostics: dict | None = None
    responses: ProbeResponses | None = None


class TensorEvaluator:
    """Use load() once, then evaluate one specimen or a set as often as needed."""

    def __init__(self, predictor: CheckpointPredictor):
        self.predictor = predictor

    @classmethod
    def load(cls, cache_path, *, energy_checkpoint=None, bulk_checkpoint=None,
             interface_checkpoint=None, device="cpu", preparation_chunk=64):
        predictor = CheckpointPredictor(
            cache_path, energy_checkpoint=energy_checkpoint,
            bulk_checkpoint=bulk_checkpoint, interface_checkpoint=interface_checkpoint,
            device=device, preparation_chunk=preparation_chunk,
        )
        return cls(predictor)

    def evaluate(self, specimens, *, reference_measures, probes="plots",
                 feature_chunk=256, batch_nodes=50_000,
                 diagnostics=False, return_responses=False) -> TensorResult:
        """Return tensors in selected-ID order, keeping the specimen axis.

        specimens: one cache ID, an ordered ID list, or train/validation/test/all.
        reference_measures: specimen areas (2D) or volumes (3D), supplied as a
        scalar, an ID -> measure mapping, or a vector in selected-ID order.
        """
        # 1. Resolve the requested specimens, normalization, and probe set.
        specimen_ids = resolve_specimen_ids(specimens, self.predictor)
        measures = resolve_reference_measures(reference_measures, specimen_ids)
        if isinstance(probes, str):
            probes = default_probes(self.predictor.dimension, preset=probes)
        batching = Batching(feature_graphs=feature_chunk, network_nodes=batch_nodes)

        # 2. Catch invalid probe designs before running the networks.
        self._validate_request(probes)
        self._warn_about_equal_biaxial_probes(probes)

        # 3. Predict integrated energy and/or bulk + interface dissipation.
        responses = self._predict_responses(specimen_ids, probes, batching)

        # 4. Fit each specimen's tensors and return named results.
        return self._fit_responses(
            specimen_ids, measures, probes, responses,
            diagnostics=diagnostics, return_responses=return_responses,
        )

    def _validate_request(self, probes):
        if not isinstance(probes, ProbeSet):
            raise TypeError("probes must be 'plots', 'dns', or a ProbeSet")
        stiffness_requested = self.predictor.has_energy_model and probes.strains is not None
        conductivity_requested = self.predictor.has_conductivity_models and probes.gradients is not None
        if not stiffness_requested and not conductivity_requested:
            raise ValueError("No supplied probes match the loaded checkpoint targets")
        dimension = self.predictor.dimension
        if stiffness_requested:
            expected_components = 3 if dimension == 2 else 6
            if probes.strains.shape[1] != expected_components:
                raise ValueError(f"Strain probes require {expected_components} components")
            validate_stiffness_probes(probes.strains, probes.strain_fit)
        if conductivity_requested:
            if probes.gradients.shape[1] != dimension:
                raise ValueError(f"Gradient probes require {dimension} components")
            validate_conductivity_probes(probes.gradients, probes.gradient_fit)

    def _warn_about_equal_biaxial_probes(self, probes):
        if not self.predictor.canonical_2d_energy or probes.strains is None:
            return
        normal_11, normal_22, shear_12 = probes.strains.T
        equal_biaxial = (normal_11 == normal_22) & (normal_11 != 0) & (shear_12 == 0)
        if equal_biaxial.any():
            warnings.warn(
                "Equal-biaxial 2D probes are present. Their deviatoric strain is zero, which "
                "leaves the strain-frame features of canonical/parity models undefined "
                "and makes the fitted stiffness sensitive to the probe set. No probes are removed.",
                UserWarning, stacklevel=3,
            )

    def _predict_responses(self, specimen_ids, probes, batching):
        responses = ProbeResponses()
        if self.predictor.has_energy_model and probes.strains is not None:
            responses.total_energy = self.predictor.predict_energy(
                specimen_ids, probes.strains, batching
            )
        if self.predictor.has_conductivity_models and probes.gradients is not None:
            responses.bulk_dissipation = self.predictor.predict_bulk_dissipation(
                specimen_ids, probes.gradients, batching
            )
            responses.interface_dissipation = self.predictor.predict_interface_dissipation(
                specimen_ids, probes.gradients, batching
            )
        return responses

    def _fit_responses(self, specimen_ids, measures, probes, responses,
                       *, diagnostics, return_responses):
        stiffness, conductivity = None, None
        fit_details = {}
        if responses.total_energy is not None:
            stiffness_fit = fit_stiffness(
                probes.strains, responses.total_energy, measures, probes.strain_fit,
                diagnostics=diagnostics,
            )
            stiffness = stiffness_fit.tensors
            fit_details["stiffness"] = stiffness_fit.diagnostics
        if responses.bulk_dissipation is not None:
            conductivity_fit = fit_conductivity(
                probes.gradients, responses.bulk_dissipation,
                responses.interface_dissipation, measures, probes.gradient_fit,
                diagnostics=diagnostics,
            )
            conductivity = conductivity_fit.tensors
            fit_details["conductivity"] = conductivity_fit.diagnostics
        return TensorResult(
            cache_indices=specimen_ids, reference_measures=measures, probes=probes,
            stiffness_gpa=stiffness, conductivity=conductivity,
            diagnostics=fit_details if diagnostics else None,
            responses=responses if return_responses else None,
        )


def resolve_specimen_ids(specimens, predictor):
    if isinstance(specimens, str):
        split_names = {"train": 0, "validation": 1, "test": 2}
        if specimens == "all":
            ids = np.arange(predictor.specimen_count)
        elif specimens in split_names:
            ids = np.flatnonzero(predictor.splits[split_names[specimens]])
        else:
            raise ValueError("Choose train, validation, test, all, or explicit cache IDs")
    else:
        ids = np.atleast_1d(np.asarray(specimens))
        if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("Specimens must be integer cache IDs")
    if not len(ids) or np.any(ids < 0) or np.any(ids >= predictor.specimen_count):
        raise ValueError("Selected cache IDs must be nonempty and valid")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Selected cache IDs must be unique")
    return ids.astype(np.int64, copy=True)


def resolve_reference_measures(reference_measures, specimen_ids):
    if hasattr(reference_measures, "keys"):
        reference_measures = [reference_measures[int(i)] for i in specimen_ids]
    measures = np.asarray(reference_measures, dtype=float)
    if measures.ndim == 0:
        measures = np.full(len(specimen_ids), measures.item())
    if measures.shape != (len(specimen_ids),) or not np.isfinite(measures).all() or np.any(measures <= 0):
        raise ValueError("Supply one positive finite reference area/volume per selected specimen")
    return measures.copy()
