"""Model registry: name → constructor.

Adding an architecture = one module in poly/models/ + one entry here
+ one config in configs/. Constructors take (node_in, edge_in, glob_in,
**arch_kwargs) and return an nn.Module with a `num_params()` method.
"""

from __future__ import annotations

from .mpnn import MPNN, EdgeMPNN, ParityEdgeMPNN, ParityMPNN


def _e3nn(name):
    # lazy: e3nn imports torch-heavy machinery; only the e3nn arms pay
    def make(**kw):
        from .e3nn_v3 import E3NN3Dv3, EdgeE3NN3Dv3

        return {"e3nn_v3": E3NN3Dv3, "edge_e3nn_v3": EdgeE3NN3Dv3}[name](**kw)
    return make


MODELS = {
    "mpnn": MPNN,
    "edge_mpnn": EdgeMPNN,
    # parity-graded trunks: exactly mirror-even in a single forward pass. They
    # take the mirror_sign dict as a constructor argument (it routes input columns
    # into the even/odd streams).
    "parity_mpnn": ParityMPNN,
    "parity_edge_mpnn": ParityEdgeMPNN,
    # O(3)-equivariant trunks (poly/models/e3nn_v3.py): take the `layout`
    # dict from build_e3nn_features_3d plus the architecture flags
    # (irreps_hidden, self_tp,
    # receiver_msgs, readout_tp, edge_inv, residual, norm, n_mis, k_inv,
    # radial_hidden).
    "e3nn_v3": _e3nn("e3nn_v3"),
    "edge_e3nn_v3": _e3nn("edge_e3nn_v3"),
}
PARITY_MODELS = {"parity_mpnn", "parity_edge_mpnn"}
E3NN_MODELS = {"e3nn_v3", "edge_e3nn_v3"}
E3NN_V3_MODELS = {"e3nn_v3", "edge_e3nn_v3"}
E3NN_V3_KEYS = ("irreps_hidden", "self_tp", "receiver_msgs", "readout_tp",
                "edge_inv", "residual", "norm", "n_mis", "k_inv")


def build_model(name: str, node_in: int, edge_in: int, glob_in: int,
                mirror_sign: dict | None = None, **kwargs):
    """Construct a registered model.

    `mirror_sign` (the per-column ±1 reflection parities from
    build_graph_features) routes input columns into the even/odd streams of the
    parity models. Ignored by the plain models.
    """
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; registered: {sorted(MODELS)}")
    if name in PARITY_MODELS:
        return MODELS[name](node_in=node_in, edge_in=edge_in, glob_in=glob_in,
                            mirror_sign=mirror_sign, **kwargs)
    return MODELS[name](node_in=node_in, edge_in=edge_in, glob_in=glob_in, **kwargs)
