"""Error metrics between predicted and reference tensors."""

import numpy as np



def _matrix_batches(predicted, reference):
    """Return validated float arrays shaped (specimen, row, column)."""
    predicted = np.asarray(predicted, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if predicted.ndim == 2:
        predicted = predicted[None, ...]
    if reference.ndim == 2:
        reference = reference[None, ...]
    if predicted.ndim != 3 or reference.ndim != 3:
        raise ValueError("predicted and reference must be rank-2 or rank-3 matrix arrays")
    if predicted.shape != reference.shape:
        raise ValueError("predicted and reference must have matching shapes")
    if predicted.shape[1] != predicted.shape[2]:
        raise ValueError("tensor matrices must be square")
    if predicted.shape[0] == 0:
        raise ValueError("at least one specimen is required")
    if not np.isfinite(predicted).all() or not np.isfinite(reference).all():
        raise ValueError("predicted and reference values must be finite")
    return predicted, reference


def relative_frobenius_errors(predicted, reference):
    """Return dimensionless specimen-relative full-matrix Frobenius errors.

    A zero reference Frobenius norm is rejected because the relative error is
    undefined. Every displayed matrix entry, including symmetric mirrors,
    contributes to each norm.
    """
    predicted, reference = _matrix_batches(predicted, reference)
    error = predicted - reference
    error_squared = np.square(error).sum(axis=(1, 2))
    reference_squared = np.square(reference).sum(axis=(1, 2))
    if np.any(reference_squared == 0):
        raise ValueError("reference matrices must have nonzero Frobenius norm")
    return np.sqrt(error_squared / reference_squared)


def mean_relative_frobenius_error(predicted, reference):
    """Return the arithmetic mean specimen-relative Frobenius error, percent."""
    return float(100.0 * relative_frobenius_errors(predicted, reference).mean())


def tensor_subgroups(dimension: int, symbol: str):
    """Build full-matrix subgroup masks keyed by group ID.

    Stiffness matrices use engineering-Voigt ordering: ``dimension`` normal
    axes followed by ``n-dimension`` shear axes (one in 2D, three in 3D).
    Conductivity matrices use Cartesian axes. The masks partition the complete
    displayed matrix and assign mirrored entries to the same subgroup.
    """
    if dimension not in (2, 3):
        raise ValueError("dimension must be 2 or 3")
    if symbol not in ("C", "K"):
        raise ValueError("symbol must be 'C' or 'K'")

    size = dimension if symbol == "K" else (3 if dimension == 2 else 6)
    row, column = np.indices((size, size))
    if symbol == "K":
        return {
            5: row == column,
            6: row != column,
        }

    normal_count = dimension
    normal_row = row < normal_count
    normal_column = column < normal_count
    shear_row = ~normal_row
    shear_column = ~normal_column
    return {
        0: normal_row & normal_column & (row == column),
        1: normal_row & normal_column & (row != column),
        2: shear_row & shear_column & (row == column),
        3: normal_row & shear_column | shear_row & normal_column,
        **({4: shear_row & shear_column & (row != column)} if dimension == 3 else {}),
    }


def _validated_groups(groups, matrix_size):
    """Validate and normalize a complete, nonoverlapping subgroup partition."""
    if not groups:
        raise ValueError("at least one subgroup mask is required")
    normalized = {}
    coverage = np.zeros((matrix_size, matrix_size), dtype=np.int8)
    for group_id, mask in groups.items():
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (matrix_size, matrix_size):
            raise ValueError(f"group {group_id} mask has shape {mask.shape}, expected {(matrix_size, matrix_size)}")
        normalized[int(group_id)] = mask
        coverage += mask
    if not np.all(coverage == 1):
        raise ValueError("subgroup masks must partition every matrix entry exactly once")
    return normalized


def subgroup_component_mae(predicted, reference, groups):
    """Return mean absolute component error by group in physical units.

    MAEs average over specimens and independent matrix components only; for a
    symmetric matrix, only the upper triangle is counted. Group masks should
    assign each mirrored pair to the same group.
    """
    predicted, reference = _matrix_batches(predicted, reference)
    group_masks = _validated_groups(groups, predicted.shape[1])
    upper_triangle = np.triu(np.ones(predicted.shape[1:], dtype=bool))
    absolute_error = np.abs(predicted - reference)
    result = {}
    for group_id, mask in group_masks.items():
        independent_mask = mask & upper_triangle
        if not independent_mask.any():
            raise ValueError(f"group {group_id} has no independent upper-triangle components")
        result[group_id] = float(absolute_error[:, independent_mask].mean())
    return result


def subgroup_error_contributions(predicted, reference, groups):
    """Return each subgroup's share of, and contribution to, the mean relative Frobenius error.

    For specimen ``i``, ``r_i`` is its relative Frobenius error and ``f_ig``
    is the group's fraction of that specimen's total squared error. The share
    is ``100 * sum_i(r_i*f_ig) / sum_i(r_i)``. The allocation is
    ``100 * mean_i(r_i*f_ig)`` percentage points of mean relative error.
    A zero-error specimen receives zero allocation. If every specimen has
    zero error, all subgroup shares and allocations are zero.
    """
    predicted, reference = _matrix_batches(predicted, reference)
    group_masks = _validated_groups(groups, predicted.shape[1])
    error_squared = np.square(predicted - reference)
    total_error_squared = error_squared.sum(axis=(1, 2))
    reference_squared = np.square(reference).sum(axis=(1, 2))
    if np.any(reference_squared == 0):
        raise ValueError("reference matrices must have nonzero Frobenius norm")

    relative_error = np.sqrt(total_error_squared / reference_squared)
    mean_relative_error = float(relative_error.mean())
    total_relative_error = float(relative_error.sum())
    records = []
    for group_id, mask in group_masks.items():
        subgroup_error_squared = error_squared[:, mask].sum(axis=1)
        fraction = np.divide(
            subgroup_error_squared,
            total_error_squared,
            out=np.zeros_like(subgroup_error_squared),
            where=total_error_squared > 0,
        )
        weighted_fraction = relative_error * fraction
        allocation_pct = float(100.0 * weighted_fraction.mean())
        share_pct = (
            float(100.0 * weighted_fraction.sum() / total_relative_error)
            if total_relative_error > 0
            else 0.0
        )
        records.append({
            "group_id": group_id,
            "mean_relative_error_share_pct": share_pct,
            "mean_relative_error_allocation_pct": allocation_pct,
        })

    # The partition property makes these identities hold up to roundoff.
    expected_share_sum = 100.0 if total_relative_error > 0 else 0.0
    expected_allocation_sum = 100.0 * mean_relative_error
    if not np.isclose(sum(row["mean_relative_error_share_pct"] for row in records),
                      expected_share_sum, rtol=1e-12, atol=1e-12):
        raise ArithmeticError("subgroup shares do not sum to the total share")
    if not np.isclose(sum(row["mean_relative_error_allocation_pct"] for row in records),
                      expected_allocation_sum, rtol=1e-12, atol=1e-12):
        raise ArithmeticError("subgroup allocations do not sum to mean relative error")
    return records
