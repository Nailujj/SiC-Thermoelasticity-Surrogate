"""Feature builders for both targets.

`baselines`: chunked standardized OLS + the mean-field baseline feature
sets. `extended`: the shared Geometry helper and the extended feature groups
(60-column dissipation set = 30 base + squares, energy feature groups,
per-edge interface features). See each function's docstring for the exact
formula.
"""

from .baselines import (
    StandardizedOLS,
    dissip_features,
    energy_features_meanfield,
    energy_features_quadratic,
    mean_neighbor_misorientation,
    misorientation_fold,
    thermal_expansion_slope_check,
)
from .extended import (
    ALIGN_EPS,
    DISSIP_GROUPS,
    EPS,
    INTERFACE_GROUPS,
    Geometry,
    dissip_base_features,
    energy_aniso_cols,
    energy_boundary_gfeats,
    energy_geometric_gfeats,
    energy_loading_cols,
    energy_mis_aggregates,
    interact,
    interface_base_features,
    interface_theory_col,
    with_squares,
)

__all__ = [
    "StandardizedOLS",
    "dissip_features",
    "energy_features_meanfield",
    "energy_features_quadratic",
    "mean_neighbor_misorientation",
    "misorientation_fold",
    "thermal_expansion_slope_check",
    "ALIGN_EPS",
    "DISSIP_GROUPS",
    "EPS",
    "INTERFACE_GROUPS",
    "Geometry",
    "dissip_base_features",
    "energy_aniso_cols",
    "energy_boundary_gfeats",
    "energy_geometric_gfeats",
    "energy_loading_cols",
    "energy_mis_aggregates",
    "interact",
    "interface_base_features",
    "interface_theory_col",
    "with_squares",
]
