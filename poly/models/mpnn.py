"""Pure-PyTorch residual MPNN shared by both targets.

No PyTorch Geometric: aggregation is a plain `index_add_` scatter-mean.
Architecture: per-layer message MLP on [h_i, h_j, e_ij] →
mean-aggregate at the receiver → update MLP, with residual connections,
LayerNorm and SiLU. Zero network output reproduces the OLS baseline because
the target is the baseline's residual (delta learning).
"""

from __future__ import annotations

import torch
from torch import nn


def mlp(sizes: list[int], final_act: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or final_act:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class MPNNLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.msg = mlp([3 * hidden, hidden, hidden])
        self.upd = mlp([2 * hidden, hidden, hidden])
        self.norm = nn.LayerNorm(hidden)

    def forward(
        self,
        h: torch.Tensor,        # (N, H)
        e: torch.Tensor,        # (Ed, H) encoded directed-edge features
        src: torch.Tensor,      # (Ed,) int64
        dst: torch.Tensor,      # (Ed,) int64
        inv_deg: torch.Tensor,  # (N, 1) 1/max(degree,1)
    ) -> torch.Tensor:
        m = self.msg(torch.cat([h[src], h[dst], e], dim=-1))
        agg = torch.zeros_like(h).index_add_(0, dst, m) * inv_deg
        return self.norm(h + self.upd(torch.cat([h, agg], dim=-1)))


class MPNN(nn.Module):
    """Node-level scalar regressor on packed graph batches."""

    def __init__(
        self,
        node_in: int,
        edge_in: int,
        glob_in: int,
        hidden: int = 128,
        layers: int = 5,
    ):
        super().__init__()
        self.node_enc = mlp([node_in + glob_in, hidden, hidden])
        self.edge_enc = mlp([edge_in, hidden, hidden])
        self.layers = nn.ModuleList(MPNNLayer(hidden) for _ in range(layers))
        self.dec = mlp([hidden, hidden, 1])

    def forward(
        self,
        x: torch.Tensor,        # (N, node_in)
        g: torch.Tensor,        # (N, glob_in) globals already broadcast to nodes
        e: torch.Tensor,        # (Ed, edge_in)
        src: torch.Tensor,
        dst: torch.Tensor,
        inv_deg: torch.Tensor,  # (N, 1)
    ) -> torch.Tensor:
        h = self.node_enc(torch.cat([x, g], dim=-1))
        he = self.edge_enc(e)
        for layer in self.layers:
            h = layer(h, he, src, dst, inv_deg)
        return self.dec(h).squeeze(-1)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class EdgeMPNN(nn.Module):
    """Edge-level scalar regressor: the same trunk as MPNN, with a per-edge
    readout instead of the node decoder.

    The batch carries every undirected edge twice (forward i<j, then the
    reversed direction with sign-flipped antisymmetric features). The readout
    is evaluated for BOTH directions and averaged, so the prediction is
    exactly symmetric under i↔j by construction. Output: one value per
    undirected edge, in forward-edge order."""

    def __init__(
        self,
        node_in: int,
        edge_in: int,
        glob_in: int,
        hidden: int = 128,
        layers: int = 5,
    ):
        super().__init__()
        self.node_enc = mlp([node_in + glob_in, hidden, hidden])
        self.edge_enc = mlp([edge_in, hidden, hidden])
        self.layers = nn.ModuleList(MPNNLayer(hidden) for _ in range(layers))
        self.dec_edge = mlp([3 * hidden, hidden, 1])

    def forward(
        self,
        x: torch.Tensor,
        g: torch.Tensor,
        e: torch.Tensor,        # (2E, edge_in) forward edges then reversed
        src: torch.Tensor,
        dst: torch.Tensor,
        inv_deg: torch.Tensor,
    ) -> torch.Tensor:
        h = self.node_enc(torch.cat([x, g], dim=-1))
        he = self.edge_enc(e)
        for layer in self.layers:
            h = layer(h, he, src, dst, inv_deg)
        r = self.dec_edge(torch.cat([h[src], h[dst], he], dim=-1)).squeeze(-1)
        E = r.shape[0] // 2
        return 0.5 * (r[:E] + r[E:])

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Parity-graded trunk: exact mirror-evenness in a single forward pass
# ---------------------------------------------------------------------------
#
# Every input column is even or odd under a reflection (the mirror_sign
# vectors from build_graph_features; the reflection acts as a per-column
# sign flip). The hidden state is split the same way and the Z2 algebra is
# enforced per operation:
#
#   even*even -> even     odd*odd -> even     even*odd -> odd
#
# so the readout, which sees even channels only, is exactly even -- one
# forward pass, no Reynolds averaging. Rules enforced below:
# no bias and no mean-subtraction anywhere on the odd path (both are even
# constants and would break f(-o) = -f(o)); odd outputs are always LINEAR in
# odd quantities with even-dependent gate coefficients; plain nonlinearities
# live on the even path only. Odd channels are normalized with weight-only
# RMSNorm (commutes with the sign flip); even channels keep LayerNorm.


def _split_idx(sign) -> tuple[torch.Tensor, torch.Tensor]:
    s = torch.as_tensor(sign, dtype=torch.float32)
    return torch.where(s > 0)[0], torch.where(s < 0)[0]


class _ParityEncoder(nn.Module):
    """(features) -> (h_even, h_odd) respecting parity.

    Even: plain MLP on the even columns. Odd: bias-free linear on the odd
    columns, gated by an even function of the even columns. With zero odd
    input columns the odd state starts at exactly zero (odd, trivially) and
    is populated downstream by message passing."""

    def __init__(self, sign, h_even: int, h_odd: int):
        super().__init__()
        idx_e, idx_o = _split_idx(sign)
        self.register_buffer("idx_e", idx_e)
        self.register_buffer("idx_o", idx_o)
        self.enc_e = mlp([len(idx_e), h_even, h_even])
        self.h_odd = h_odd
        if len(idx_o):
            self.lin_o = nn.Linear(len(idx_o), h_odd, bias=False)
            self.gate_o = nn.Linear(len(idx_e), h_odd)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xe = x[:, self.idx_e]
        he = self.enc_e(xe)
        if len(self.idx_o):
            ho = self.lin_o(x[:, self.idx_o]) * torch.sigmoid(self.gate_o(xe))
        else:
            ho = x.new_zeros(x.shape[0], self.h_odd)
        return he, ho


class ParityMPNNLayer(nn.Module):
    """Kernel-fused: each half-step is two GEMMs on the even path and one
    bias-free GEMM on the odd path. The gate pre-activation is produced by the
    same first GEMM as the even hidden (its input — even columns plus odd·odd
    bilinears — is entirely even, so the gate stays an even function and the
    gated odd output stays odd)."""

    def __init__(self, h_even: int, h_odd: int):
        super().__init__()
        # message: fused first GEMM -> (even hidden ‖ gate), then even out
        self.msg1 = nn.Linear(3 * h_even + 3 * h_odd, h_even + h_odd)
        self.msg2 = nn.Linear(h_even, h_even)
        self.msg_o = nn.Linear(3 * h_odd, h_odd, bias=False)
        # update: same shape
        self.upd1 = nn.Linear(2 * h_even + h_odd, h_even + h_odd)
        self.upd2 = nn.Linear(h_even, h_even)
        self.upd_o = nn.Linear(2 * h_odd, h_odd, bias=False)
        self.norm_e = nn.LayerNorm(h_even)
        self.norm_o = nn.RMSNorm(h_odd)   # weight-only: commutes with o -> -o
        self.h_even = h_even

    def forward(self, he, ho, ee, eo, src, dst, inv_deg):
        hes, hed = he[src], he[dst]
        hos, hod = ho[src], ho[dst]
        z = self.msg1(torch.cat(
            [hes, hed, ee, hos * hod, hos * eo, hod * eo], dim=-1))
        a, gate = z[:, :self.h_even], z[:, self.h_even:]
        m_e = self.msg2(nn.functional.silu(a))
        m_o = self.msg_o(torch.cat([hos, hod, eo], dim=-1)) * torch.sigmoid(gate)
        # one fused scatter for both parities (the split preserves them)
        m = torch.cat([m_e, m_o], dim=-1)
        agg = m.new_zeros(he.shape[0], m.shape[1]).index_add_(0, dst, m) * inv_deg
        agg_e, agg_o = agg[:, :self.h_even], agg[:, self.h_even:]
        z = self.upd1(torch.cat([he, agg_e, ho * agg_o], dim=-1))
        a, gate = z[:, :self.h_even], z[:, self.h_even:]
        he = self.norm_e(he + self.upd2(nn.functional.silu(a)))
        ho = self.norm_o(ho + self.upd_o(torch.cat([ho, agg_o], dim=-1))
                         * torch.sigmoid(gate))
        return he, ho


class _ParityTrunk(nn.Module):
    """Shared encoders + layer stack for both parity readout variants."""

    def __init__(self, node_in, edge_in, glob_in, mirror_sign,
                 hidden: int = 128, layers: int = 5, odd_frac: float = 0.25):
        super().__init__()
        import numpy as np

        self.h_odd = max(8, int(round(hidden * odd_frac)))
        self.h_even = hidden - self.h_odd
        node_glob_sign = np.concatenate([np.asarray(mirror_sign["node"]),
                                         np.asarray(mirror_sign["glob"])])
        self.node_enc = _ParityEncoder(node_glob_sign, self.h_even, self.h_odd)
        self.edge_enc = _ParityEncoder(np.asarray(mirror_sign["edge"]),
                                       self.h_even, self.h_odd)
        self.layers = nn.ModuleList(
            ParityMPNNLayer(self.h_even, self.h_odd) for _ in range(layers))

    def forward(self, x, g, e, src, dst, inv_deg):
        he, ho = self.node_enc(torch.cat([x, g], dim=-1))
        ee, eo = self.edge_enc(e)
        for layer in self.layers:
            he, ho = layer(he, ho, ee, eo, src, dst, inv_deg)
        return he, ho, ee, eo


class ParityMPNN(nn.Module):
    """Node-level scalar regressor, exactly even under the mirror."""

    def __init__(self, node_in, edge_in, glob_in, mirror_sign,
                 hidden: int = 128, layers: int = 5):
        super().__init__()
        self.trunk = _ParityTrunk(node_in, edge_in, glob_in, mirror_sign,
                                  hidden, layers)
        self.dec = mlp([self.trunk.h_even, self.trunk.h_even, 1])

    def forward(self, x, g, e, src, dst, inv_deg):
        he, _, _, _ = self.trunk(x, g, e, src, dst, inv_deg)
        return self.dec(he).squeeze(-1)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class ParityEdgeMPNN(nn.Module):
    """Edge-level scalar regressor: parity trunk + the EdgeMPNN two-direction
    average, so the prediction is even under the mirror AND symmetric under
    i<->j, both by construction."""

    def __init__(self, node_in, edge_in, glob_in, mirror_sign,
                 hidden: int = 128, layers: int = 5):
        super().__init__()
        self.trunk = _ParityTrunk(node_in, edge_in, glob_in, mirror_sign,
                                  hidden, layers)
        He, Ho = self.trunk.h_even, self.trunk.h_odd
        self.dec_edge = mlp([3 * He + 3 * Ho, He, 1])

    def forward(self, x, g, e, src, dst, inv_deg):
        he, ho, ee, eo = self.trunk(x, g, e, src, dst, inv_deg)
        hos, hod = ho[src], ho[dst]
        r = self.dec_edge(torch.cat(
            [he[src], he[dst], ee, hos * hod, hos * eo, hod * eo], dim=-1
        )).squeeze(-1)
        E = r.shape[0] // 2
        return 0.5 * (r[:E] + r[E:])

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
