"""O(3)-equivariant message-passing trunk (e3nn) for the 3D dataset.

Inputs are the typed feature blocks from build_e3nn_features_3d (block-RMS
scaled, never centred). Per node, attr = 1x0e ⊕ Y2(c) ⊕ Y4(c) ⊕ loading
(1o ĝ / 2e dev Ē); per directed edge, sh = 1x0e ⊕ spherical harmonics of
the edge direction. Each layer: uvu message tensor product of lin1(h_i)
with sh_ij, filtered to the hidden irrep set, weighted by a radial MLP;
sum aggregation over both directions divided by √(avg deg); a
self-connection; a Gate nonlinearity (SiLU on 0e, tanh on 0o, sigmoid
gates); a scalar MLP readout; two-direction average for the edge target.
Per-layer gradient checkpointing is used in training.

Constructor flags (defaults = all on):

  self_tp        self-connection as a NequIP-style tensor product of the
                 LAYER INPUT with the per-node attributes,
                 sc(h_in, attr) = FCTP(h_in, attr). This is the h⊗h product
                 path (c·Ē·c, ĝ·M·ĝ, Ē:C(c):Ē form here). Off →
                 plain o3.Linear(h_in).
  receiver_msgs  radial MLP input = [edge scalars ‖ mis_ij ‖ h0e_i ‖ h0e_j]
                 (sender AND receiver scalars). Off → [edge scalars ‖
                 mis_ij ‖ h0e_i] (sender only).
  edge_inv       per directed edge, once per forward: mis_ij =
                 FCTP(attr_i, attr_j) → n_mis x 0e (c_i·c_j couplings),
                 fed to every radial MLP and to the edge readout; the edge
                 readout additionally gets FCTP(h_i, sh_ij),
                 FCTP(h_j, sh_ij) → k x 0e each.
  readout_tp     readout sees [h0e ‖ FCTP(h, attr) → k x 0e] (edge model:
                 both endpoints).
  residual       h = h + Gate(lin2(agg) + sc(h, attr)) wherever
                 irreps_in == irreps_out (layers 2..L; layer 1 maps the
                 typed inputs into the hidden irreps and has no residual).
  norm           "rms": per-node, per-irrep RMS norm (no batch statistics);
                 "batch": e3nn.nn.BatchNorm; "none". PRE-NORM placement:
                 each residual layer normalizes ITS INPUT (lin1, the radial
                 scalars and sc all read the normalized state), the
                 residual stream itself stays unnormalized, and one final
                 norm precedes the readout. Layer 1 is not normalized: its
                 input is the standardized feature block, and a per-node
                 norm of a single-channel 2e block (dev Ē) would erase the
                 loading magnitude.
  irreps_hidden  free string; e.g. "128x0e+32x1o+16x2e" (natural parity)
                 or "128x0e+32x0o+32x1o+32x1e+16x2e+16x2o" (both parities:
                 cross products and pseudoscalars).

Equivariance is architectural. The e3nn constants (Clebsch-Gordan
coefficients, Wigner matrices) must be generated under a float64 default
dtype (poly/train.py sets this); constants generated in float32 carry
rounding errors that break exact equivariance.
"""

from __future__ import annotations

import torch
from torch import nn

from e3nn import o3
from e3nn.nn import BatchNorm, Gate

from .mpnn import mlp


def _scalar_act(irreps):
    return [torch.nn.functional.silu if ir.p == 1 else torch.tanh
            for _, ir in irreps]


def canon_hidden(irreps) -> o3.Irreps:
    """Hidden irreps in the layout the trunk relies on: 0e first (so the
    scalar readout is a prefix slice), then 0o, then l>0 — which is also
    the Gate's output layout, so the identity residual is a plain add."""
    irr = o3.Irreps(irreps).simplify()
    e0 = [(m, ir) for m, ir in irr if ir.l == 0 and ir.p == 1]
    o0 = [(m, ir) for m, ir in irr if ir.l == 0 and ir.p == -1]
    hi = [(m, ir) for m, ir in irr if ir.l > 0]
    return o3.Irreps(e0 + o0 + hi)


def _n0e(irreps) -> int:
    return sum(m for m, ir in o3.Irreps(irreps) if ir.l == 0 and ir.p == 1)


class IrrepsRMSNorm(nn.Module):
    """Per-node, per-irrep RMS norm. For every (mul, ir) block the mul
    channel vectors are divided by their per-component RMS over the block,
    sqrt(mean_{u,m} x_{um}²); l=0 blocks with mul > 1 are centred over
    channels first (the channel mean of an irrep block is covariant, so this
    stays exact for 0o too). Learnable per-channel scale (init 1) and a bias
    on 0e channels only (a constant on any other irrep would break
    equivariance). No batch statistics: train and eval are identical and the
    result does not depend on how realizations are packed."""

    def __init__(self, irreps, eps: float = 1e-6):
        super().__init__()
        self.irreps = o3.Irreps(irreps)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(self.irreps.num_irreps))
        self.bias = nn.Parameter(torch.zeros(_n0e(self.irreps)))

    def forward(self, x):
        out, i, iw, ib = [], 0, 0, 0
        for mul, ir in self.irreps:
            d = ir.dim
            blk = x[:, i:i + mul * d].reshape(-1, mul, d)
            if ir.l == 0 and mul > 1:
                blk = blk - blk.mean(dim=1, keepdim=True)
            rms = blk.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
            blk = blk / (rms + self.eps) * self.weight[iw:iw + mul].view(1, mul, 1)
            if ir.l == 0 and ir.p == 1:
                blk = blk + self.bias[ib:ib + mul].view(1, mul, 1)
                ib += mul
            out.append(blk.reshape(-1, mul * d))
            i += mul * d
            iw += mul
        return torch.cat(out, dim=-1)


def make_norm(kind: str, irreps):
    if kind == "rms":
        return IrrepsRMSNorm(irreps)
    if kind == "batch":
        return BatchNorm(o3.Irreps(irreps))
    if kind in ("none", None, False):
        return None
    raise ValueError(f"norm must be rms|batch|none, got {kind!r}")


class E3ConvV3(nn.Module):
    def __init__(self, irreps_in, irreps_sh, irreps_attr, irreps_hidden,
                 n_edge_scalars: int, radial_hidden: int, avg_deg: float,
                 self_tp: bool, receiver_msgs: bool, residual: bool,
                 norm: str | None):
        super().__init__()
        self.avg_deg = avg_deg
        irreps_in = o3.Irreps(irreps_in).simplify()
        irreps_hidden = canon_hidden(irreps_hidden)
        self.n0e_in = _n0e(irreps_in)
        self.receiver_msgs = receiver_msgs
        self.self_tp = self_tp

        self.norm = make_norm(norm, irreps_in) if norm else None
        self.lin1 = o3.Linear(irreps_in, irreps_in)

        out_set = {ir for _, ir in irreps_hidden}
        irreps_mid, instructions = [], []
        for a, (mul, ir_in) in enumerate(irreps_in):
            for b, (_, ir_sh) in enumerate(irreps_sh):
                for ir in ir_in * ir_sh:
                    if ir in out_set:
                        k = len(irreps_mid)
                        irreps_mid.append((mul, ir))
                        instructions.append((a, b, k, "uvu", True))
        irreps_mid = o3.Irreps(irreps_mid)
        self.tp = o3.TensorProduct(irreps_in, irreps_sh, irreps_mid,
                                   instructions, shared_weights=False,
                                   internal_weights=False)
        n_rad = n_edge_scalars + (2 if receiver_msgs else 1) * self.n0e_in
        self.radial = mlp([n_rad, radial_hidden, radial_hidden,
                           self.tp.weight_numel])

        irreps_scalars = o3.Irreps([(m, ir) for m, ir in irreps_hidden
                                    if ir.l == 0])
        irreps_gated = o3.Irreps([(m, ir) for m, ir in irreps_hidden
                                  if ir.l > 0])
        irreps_gates = o3.Irreps(f"{irreps_gated.num_irreps}x0e")
        self.gate = Gate(irreps_scalars, _scalar_act(irreps_scalars),
                         irreps_gates, [torch.sigmoid] * len(irreps_gates),
                         irreps_gated)
        self.lin2 = o3.Linear(irreps_mid.simplify(), self.gate.irreps_in)
        if self_tp:
            self.sc = o3.FullyConnectedTensorProduct(
                irreps_in, o3.Irreps(irreps_attr), self.gate.irreps_in)
        else:
            self.sc = o3.Linear(irreps_in, self.gate.irreps_in)
        self.irreps_out = o3.Irreps(self.gate.irreps_out).simplify()
        assert self.irreps_out == irreps_hidden, (self.irreps_out, irreps_hidden)
        self.residual = bool(residual) and irreps_in == self.irreps_out

    def forward(self, h, sh, es, src, dst, attr):
        hn = self.norm(h) if self.norm is not None else h
        h0 = hn[:, :self.n0e_in]
        parts = [es, h0[src]] + ([h0[dst]] if self.receiver_msgs else [])
        w = self.radial(torch.cat(parts, dim=-1))
        m = self.tp(self.lin1(hn)[src], sh, w)
        agg = torch.zeros(h.shape[0], m.shape[1], dtype=m.dtype,
                          device=m.device).index_add_(0, dst, m)
        agg = agg / (self.avg_deg ** 0.5)
        sc = self.sc(hn, attr) if self.self_tp else self.sc(hn)
        upd = self.gate(self.lin2(agg) + sc)
        return h + upd if self.residual else upd


class _E3TrunkV3(nn.Module):
    def __init__(self, layout: dict, hidden: int = 128, layers: int = 5,
                 irreps_hidden: str = "128x0e+32x1o+16x2e",
                 radial_hidden: int = 64, self_tp: bool = True,
                 receiver_msgs: bool = True, readout_tp: bool = True,
                 edge_inv: bool = True, residual: bool = True,
                 norm: str = "rms", n_mis: int = 16, k_inv: int = 32):
        super().__init__()
        self.nxs = layout["node_scalars"]
        self.ngs = layout["glob_scalars"]
        self.nes = layout["edge_scalars"]
        self.hidden = hidden
        self.edge_inv = edge_inv
        self.readout_tp = readout_tp
        self.k_inv = k_inv if readout_tp else 0
        irreps_node = o3.Irreps(
            f"{self.nxs + self.ngs}x0e+{layout['node_irreps']}"
            f"+{layout['glob_irreps']}")
        self.irreps_attr = o3.Irreps(
            f"1x0e+{layout['node_irreps']}+{layout['glob_irreps']}")
        self.irreps_sh = o3.Irreps(f"1x0e+{layout['edge_irreps']}")
        irreps_h = canon_hidden(irreps_hidden)

        self.mis = (o3.FullyConnectedTensorProduct(
            self.irreps_attr, self.irreps_attr, f"{n_mis}x0e")
            if edge_inv else None)
        n_es = self.nes + (n_mis if edge_inv else 0)

        self.convs = nn.ModuleList()
        ir_in = irreps_node
        for k in range(layers):
            conv = E3ConvV3(ir_in, self.irreps_sh, self.irreps_attr, irreps_h,
                            n_es, radial_hidden, layout["avg_deg"],
                            self_tp=self_tp, receiver_msgs=receiver_msgs,
                            residual=residual, norm=norm if k > 0 else None)
            self.convs.append(conv)
            ir_in = conv.irreps_out
        self.irreps_h = ir_in
        self.n0e = _n0e(ir_in)
        self.final_norm = make_norm(norm, ir_in)
        self.ro_tp = (o3.FullyConnectedTensorProduct(
            ir_in, self.irreps_attr, f"{k_inv}x0e") if readout_tp else None)

    def run(self, x, g, ef, src, dst):
        h = torch.cat([x[:, :self.nxs], g[:, :self.ngs],
                       x[:, self.nxs:], g[:, self.ngs:]], dim=-1)
        ones_n = torch.ones(x.shape[0], 1, dtype=x.dtype, device=x.device)
        attr = torch.cat([ones_n, x[:, self.nxs:], g[:, self.ngs:]], dim=-1)
        ones_e = torch.ones(ef.shape[0], 1, dtype=ef.dtype, device=ef.device)
        sh = torch.cat([ones_e, ef[:, self.nes:]], dim=-1)
        es = ef[:, :self.nes]
        if self.mis is not None:
            es = torch.cat([es, self.mis(attr[src], attr[dst])], dim=-1)
        for conv in self.convs:
            if self.training and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(
                    conv, h, sh, es, src, dst, attr, use_reentrant=False)
            else:
                h = conv(h, sh, es, src, dst, attr)
        if self.final_norm is not None:
            h = self.final_norm(h)
        return h, attr, sh, es

    def node_inv(self, h, attr):
        """[h0e ‖ FCTP(h, attr) → k x 0e] per node."""
        h0e = h[:, :self.n0e]
        if self.ro_tp is None:
            return h0e
        return torch.cat([h0e, self.ro_tp(h, attr)], dim=-1)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class E3NN3Dv3(_E3TrunkV3):
    """Node-level scalar regressor (targets: dissip, energy)."""

    def __init__(self, node_in: int, edge_in: int, glob_in: int, **kw):
        layout = kw.pop("layout")
        super().__init__(layout, **kw)
        assert node_in == self.nxs + 14 and glob_in >= self.ngs
        self.dec = mlp([self.n0e + self.k_inv, self.hidden, self.hidden, 1])

    def forward(self, x, g, ef, src, dst, inv_deg):
        h, attr, _, _ = self.run(x, g, ef, src, dst)
        return self.dec(self.node_inv(h, attr)).squeeze(-1)


class EdgeE3NN3Dv3(_E3TrunkV3):
    """Edge-level scalar regressor (target: edge_dissip): per-directed-edge
    readout on [inv_i ‖ inv_j ‖ edge scalars ‖ mis_ij ‖ FCTP(h_i, sh_ij) ‖
    FCTP(h_j, sh_ij)], two directions averaged (exactly i↔j-symmetric)."""

    def __init__(self, node_in: int, edge_in: int, glob_in: int, **kw):
        layout = kw.pop("layout")
        super().__init__(layout, **kw)
        k = kw.get("k_inv", 32)
        n_es = self.nes + (self.mis.irreps_out.dim if self.mis is not None else 0)
        if self.edge_inv:
            self.ext_src = o3.FullyConnectedTensorProduct(
                self.irreps_h, self.irreps_sh, f"{k}x0e")
            self.ext_dst = o3.FullyConnectedTensorProduct(
                self.irreps_h, self.irreps_sh, f"{k}x0e")
            n_ext = 2 * k
        else:
            self.ext_src = self.ext_dst = None
            n_ext = 0
        self.dec_edge = mlp([2 * (self.n0e + self.k_inv) + n_es + n_ext,
                             self.hidden, self.hidden, 1])

    def forward(self, x, g, ef, src, dst, inv_deg):
        h, attr, sh, es = self.run(x, g, ef, src, dst)
        inv = self.node_inv(h, attr)
        parts = [inv[src], inv[dst], es]
        if self.ext_src is not None:
            parts += [self.ext_src(h[src], sh), self.ext_dst(h[dst], sh)]
        r = self.dec_edge(torch.cat(parts, dim=-1)).squeeze(-1)
        E = r.shape[0] // 2
        return 0.5 * (r[:E] + r[E:])
