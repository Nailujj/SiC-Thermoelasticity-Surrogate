"""Least-squares fitting of apparent stiffness and conductivity tensors.

Total energy is fitted as a quadratic in the engineering-strain probe
(intercept, linear and quadratic terms); total dissipation as a pure
quadratic in the gradient probe. Design columns are scaled before solving
and the coefficients are rescaled afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np


@dataclass
class QuadraticDesign:
    """Scaled least-squares plan for one shared probe set.

    The quadratic columns are half-squared components followed by pairwise
    products in combinations order. Stiffness designs prepend an intercept
    and one linear column per strain component.
    """

    matrix: np.ndarray
    fitting_mask: np.ndarray
    column_scales: np.ndarray
    scaled_fit_matrix: np.ndarray
    condition_number: float


@dataclass
class TensorFit:
    """Fitted tensors and optional residual/eigenvalue diagnostics."""

    tensors: np.ndarray
    diagnostics: dict[str, Any] | None


def _validated_rows_and_mask(rows: np.ndarray, fit_mask: np.ndarray,
                             *, kind: str) -> tuple[np.ndarray, np.ndarray]:
    row_array = np.asarray(rows, dtype=float)
    mask_array = np.asarray(fit_mask, dtype=bool)
    if row_array.ndim != 2 or row_array.shape[0] == 0 or row_array.shape[1] == 0:
        raise ValueError(f"{kind} probes must be a nonempty matrix")
    if not np.isfinite(row_array).all():
        raise ValueError(f"{kind} probes must contain only finite values")
    if mask_array.shape != (row_array.shape[0],) or not mask_array.any():
        raise ValueError("fit_mask must select at least one probe row")
    return row_array, mask_array


def _make_quadratic_design(rows: np.ndarray, fit_mask: np.ndarray,
                           *, include_affine_terms: bool) -> QuadraticDesign:
    width = rows.shape[1]
    columns = [0.5 * rows[:, i] ** 2 for i in range(width)]
    columns.extend(rows[:, i] * rows[:, j] for i, j in combinations(range(width), 2))
    if include_affine_terms:
        columns = [np.ones(len(rows)), *rows.T, *columns]

    matrix = np.column_stack(columns)
    column_scales = np.max(np.abs(matrix[fit_mask]), axis=0)
    column_scales[column_scales == 0] = 1.0
    scaled_fit_matrix = matrix[fit_mask] / column_scales
    if np.linalg.matrix_rank(scaled_fit_matrix) != matrix.shape[1]:
        raise ValueError("Probe fitting rows do not determine the full tensor")

    condition_number = float(np.linalg.cond(scaled_fit_matrix))
    return QuadraticDesign(
        matrix=matrix,
        fitting_mask=fit_mask,
        column_scales=column_scales,
        scaled_fit_matrix=scaled_fit_matrix,
        condition_number=condition_number,
    )


def validate_stiffness_probes(strains: np.ndarray,
                              fit_mask: np.ndarray) -> QuadraticDesign:
    """Validate 2D or 3D stiffness probes and prepare their fit design."""
    rows, mask = _validated_rows_and_mask(strains, fit_mask, kind="Strain")
    if rows.shape[1] not in (3, 6):
        raise ValueError("Stiffness probes require 3 components in 2D or 6 in 3D")
    return _make_quadratic_design(rows, mask, include_affine_terms=True)


def validate_conductivity_probes(gradients: np.ndarray,
                                 fit_mask: np.ndarray) -> QuadraticDesign:
    """Validate 2D or 3D thermal probes and prepare their fit design."""
    rows, mask = _validated_rows_and_mask(gradients, fit_mask, kind="Thermal")
    if rows.shape[1] not in (2, 3):
        raise ValueError("Conductivity probes require 2 components in 2D or 3 in 3D")
    if np.any(np.linalg.norm(rows, axis=1) == 0):
        raise ValueError("Thermal probes must have nonzero gradients")
    return _make_quadratic_design(rows, mask, include_affine_terms=False)


def _validated_measures(specimen_measures: np.ndarray, n_specimens: int) -> np.ndarray:
    measures = np.asarray(specimen_measures, dtype=float)
    if (measures.shape != (n_specimens,) or not np.isfinite(measures).all()
            or np.any(measures <= 0)):
        raise ValueError("Provide one positive finite reference area/volume per specimen")
    return measures


def _validated_responses(responses: np.ndarray, n_specimens: int,
                         n_probes: int, *, name: str) -> np.ndarray:
    values = np.asarray(responses, dtype=float)
    if values.shape != (n_specimens, n_probes):
        raise ValueError(f"{name} must have shape (n_specimens, n_probes)")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values")
    return values


def _fit_tensor(rows: np.ndarray, responses: np.ndarray, measures: np.ndarray,
                plan: QuadraticDesign, *, stiffness: bool,
                diagnostics: bool) -> TensorFit:
    # Solve the column-scaled least-squares problem, then undo the column scaling.
    scaled_coefficients = np.linalg.lstsq(
        plan.scaled_fit_matrix, responses[:, plan.fitting_mask].T, rcond=None
    )[0]
    coefficients = (scaled_coefficients / plan.column_scales[:, None]).T

    width = rows.shape[1]
    quadratic_start = 1 + width if stiffness else 0
    quadratic = coefficients[:, quadratic_start:] / measures[:, None]
    tensors = np.zeros((len(measures), width, width), dtype=float)
    for component in range(width):
        tensors[:, component, component] = quadratic[:, component]
    for coefficient_index, (i, j) in enumerate(combinations(range(width), 2), start=width):
        tensors[:, i, j] = quadratic[:, coefficient_index]
        tensors[:, j, i] = quadratic[:, coefficient_index]
    if stiffness:
        tensors /= 1e9  # Energy-derived stiffness is in Pa; expose GPa.

    if not diagnostics:
        return TensorFit(tensors=tensors, diagnostics=None)

    predicted = coefficients @ plan.matrix.T

    def relative_residual(mask: np.ndarray) -> np.ndarray | None:
        if not mask.any():
            return None
        denominator = np.maximum(
            np.linalg.norm(responses[:, mask], axis=1), np.finfo(float).tiny
        )
        return np.linalg.norm((predicted - responses)[:, mask], axis=1) / denominator

    details: dict[str, Any] = {
        "n_fit": int(plan.fitting_mask.sum()),
        "n_heldout": int((~plan.fitting_mask).sum()),
        "condition_number": plan.condition_number,
        "fit_residual_relative": relative_residual(plan.fitting_mask),
        "heldout_residual_relative": relative_residual(~plan.fitting_mask),
        "min_eigenvalue": np.linalg.eigvalsh(tensors)[:, 0],
    }
    if stiffness:
        details["energy_intercept"] = coefficients[:, 0]
        details["energy_linear"] = coefficients[:, 1:quadratic_start]
    return TensorFit(tensors=tensors, diagnostics=details)


def fit_stiffness(strains: np.ndarray, total_energies: np.ndarray,
                  specimen_measures: np.ndarray, fit_mask: np.ndarray,
                  *, diagnostics: bool = False) -> TensorFit:
    """Fit apparent stiffness tensors in GPa from total energy responses.

    ``strains`` contains 3 engineering components in 2D or 6 in 3D;
    responses have shape ``(n_specimens, n_probes)``.
    """
    plan = validate_stiffness_probes(strains, fit_mask)
    rows = np.asarray(strains, dtype=float)
    energies = np.asarray(total_energies, dtype=float)
    if energies.ndim != 2 or energies.shape[1] != len(rows) or energies.shape[0] == 0:
        raise ValueError("total_energies must have shape (n_specimens, n_probes)")
    energies = _validated_responses(energies, energies.shape[0], len(rows), name="total_energies")
    measures = _validated_measures(specimen_measures, energies.shape[0])
    return _fit_tensor(rows, energies, measures, plan, stiffness=True, diagnostics=diagnostics)


def fit_conductivity(gradients: np.ndarray, bulk_totals: np.ndarray,
                     interface_totals: np.ndarray, specimen_measures: np.ndarray,
                     fit_mask: np.ndarray, *, diagnostics: bool = False) -> TensorFit:
    """Fit apparent conductivity tensors from bulk plus interface totals."""
    plan = validate_conductivity_probes(gradients, fit_mask)
    rows = np.asarray(gradients, dtype=float)
    bulk = np.asarray(bulk_totals, dtype=float)
    interface = np.asarray(interface_totals, dtype=float)
    if bulk.ndim != 2 or bulk.shape[1] != len(rows) or bulk.shape[0] == 0:
        raise ValueError("bulk_totals must have shape (n_specimens, n_probes)")
    bulk = _validated_responses(bulk, bulk.shape[0], len(rows), name="bulk_totals")
    interface = _validated_responses(
        interface, bulk.shape[0], len(rows), name="interface_totals"
    )
    measures = _validated_measures(specimen_measures, bulk.shape[0])
    return _fit_tensor(rows, bulk + interface, measures, plan,
                       stiffness=False, diagnostics=diagnostics)
