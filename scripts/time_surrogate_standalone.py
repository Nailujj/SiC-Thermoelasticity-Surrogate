#!/usr/bin/env python
"""Standalone CPU timing of the polycrystal GNN surrogates vs. number of grains.

One file, no project code, no data. Requires only `torch` and `numpy`
(and `e3nn` for the 3D "Exact model" rows; those are skipped if e3nn is
missing).

    pip install torch numpy          # e3nn optional:  pip install e3nn
    python time_surrogate_standalone.py                      # all rows, 1 thread
    python time_surrogate_standalone.py --dataset 3d --grains 50 100 200 400 1000
    python time_surrogate_standalone.py --repeats 20 --out cluster_x.json

Output: a table on stdout and ONE JSON file (--out, default
surrogate_cpu_times.json) with

    meta    : machine (hostname, CPU model, physical cores), torch/e3nn
              version, threads, repeats, grain list, date
    points  : one entry per (dataset, target, arm, grains):
              t_med_ms  median wall time of one forward call   = time per realization
              t_min_ms, t_max_ms, us_per_grain (= t_med_ms*1e3/grains),
              undirected_edges, params

What is timed
-------------
The forward pass of an UNTRAINED network with the same architecture and the
same input widths as the trained surrogates, on a RANDOM graph with the same
average degree as the real polycrystal graphs. The forward pass does not depend
on the weights, so random weights give the same timing as the trained ones;
random nearest-neighbour graphs have the same node and edge counts as real
grain graphs, which is all the cost depends on. Calibration against the
in-repo end-to-end pipeline (real checkpoints, real features, 1 CPU thread):
agreement within ~10 % at 300-400 grains (feature construction is a fixed
~1-2 ms and negligible on the CPU).

Rows (one per row of the paper's cost table, per target):
  2D cubic:      Lab frame / Invariant frame = MPNN h128 x 5 layers,
                 Exact model = parity-graded MPNN (O(2)-exact), same size.
  3D hexagonal:  Lab frame / Invariant frame = MPNN h128 x 5 layers,
                 Exact model = O(3)-equivariant e3nn trunk (v3).
  "Lab frame + augmentation" is the same network as "Lab frame" at inference
  and is not timed separately.
  Targets: Phi (per-grain thermal dissipation), Psi (per-grain elastic
  energy), Pi (per-boundary Kapitza dissipation; edge-level readout).

Protocol: one random graph per grain count (fixed seed), 1 warm-up call,
then --repeats timed calls; the MEDIAN is the reported time per realization.
Run on an otherwise idle node; pin to one core if the scheduler allows
(e.g. `taskset -c 0 python time_surrogate_standalone.py`).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import socket
import sys
import time

# ---- thread pinning must happen before torch is imported -------------------
_ap = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--threads", type=int, default=1, help="CPU threads (default 1)")
_ap.add_argument("--device", default="cpu",
                 help="'cpu' (default) or 'cuda:<i>'; on CUDA every timed call is synchronized")
_ap.add_argument("--dataset", choices=["2d", "3d", "both"], default="both")
_ap.add_argument("--targets", nargs="+", choices=["Phi", "Psi", "Pi"],
                 default=["Phi", "Psi", "Pi"])
_ap.add_argument("--arms", nargs="+", choices=["Lab frame", "Invariant frame", "Exact model"],
                 default=["Lab frame", "Invariant frame", "Exact model"])
_ap.add_argument("--grains", type=int, nargs="+",
                 default=[10, 20, 50, 100, 200, 300, 400, 1000, 2000, 5000, 10000],
                 help="grain counts to time")
_ap.add_argument("--repeats", type=int, default=10)
_ap.add_argument("--seed", type=int, default=0)
_ap.add_argument("--out", default="surrogate_cpu_times.json")
ARGS = _ap.parse_args()
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = str(ARGS.threads)
if ARGS.device == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
elif ARGS.device.startswith("cuda:"):
    os.environ["CUDA_VISIBLE_DEVICES"] = ARGS.device.split(":", 1)[1]
    ARGS.device = "cuda"

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

torch.set_num_threads(ARGS.threads)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

try:
    from e3nn import o3
    from e3nn.nn import Gate
    HAVE_E3NN = True
except Exception:  # pragma: no cover
    HAVE_E3NN = False


# ===========================================================================
# Models (verbatim copies of poly/models/mpnn.py and poly/models/e3nn_v3.py)
# ===========================================================================
def mlp(sizes, final_act=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or final_act:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class MPNNLayer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.msg = mlp([3 * hidden, hidden, hidden])
        self.upd = mlp([2 * hidden, hidden, hidden])
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h, e, src, dst, inv_deg):
        m = self.msg(torch.cat([h[src], h[dst], e], dim=-1))
        agg = torch.zeros_like(h).index_add_(0, dst, m) * inv_deg
        return self.norm(h + self.upd(torch.cat([h, agg], dim=-1)))


class MPNN(nn.Module):
    def __init__(self, node_in, edge_in, glob_in, hidden=128, layers=5):
        super().__init__()
        self.node_enc = mlp([node_in + glob_in, hidden, hidden])
        self.edge_enc = mlp([edge_in, hidden, hidden])
        self.layers = nn.ModuleList(MPNNLayer(hidden) for _ in range(layers))
        self.dec = mlp([hidden, hidden, 1])

    def forward(self, x, g, e, src, dst, inv_deg):
        h = self.node_enc(torch.cat([x, g], dim=-1))
        he = self.edge_enc(e)
        for layer in self.layers:
            h = layer(h, he, src, dst, inv_deg)
        return self.dec(h).squeeze(-1)


class EdgeMPNN(nn.Module):
    def __init__(self, node_in, edge_in, glob_in, hidden=128, layers=5):
        super().__init__()
        self.node_enc = mlp([node_in + glob_in, hidden, hidden])
        self.edge_enc = mlp([edge_in, hidden, hidden])
        self.layers = nn.ModuleList(MPNNLayer(hidden) for _ in range(layers))
        self.dec_edge = mlp([3 * hidden, hidden, 1])

    def forward(self, x, g, e, src, dst, inv_deg):
        h = self.node_enc(torch.cat([x, g], dim=-1))
        he = self.edge_enc(e)
        for layer in self.layers:
            h = layer(h, he, src, dst, inv_deg)
        r = self.dec_edge(torch.cat([h[src], h[dst], he], dim=-1)).squeeze(-1)
        E = r.shape[0] // 2
        return 0.5 * (r[:E] + r[E:])


def _split_idx(sign):
    s = torch.as_tensor(sign, dtype=torch.float32)
    return torch.where(s > 0)[0], torch.where(s < 0)[0]


class _ParityEncoder(nn.Module):
    def __init__(self, sign, h_even, h_odd):
        super().__init__()
        idx_e, idx_o = _split_idx(sign)
        self.register_buffer("idx_e", idx_e)
        self.register_buffer("idx_o", idx_o)
        self.enc_e = mlp([len(idx_e), h_even, h_even])
        self.h_odd = h_odd
        if len(idx_o):
            self.lin_o = nn.Linear(len(idx_o), h_odd, bias=False)
            self.gate_o = nn.Linear(len(idx_e), h_odd)

    def forward(self, x):
        xe = x[:, self.idx_e]
        he = self.enc_e(xe)
        if len(self.idx_o):
            ho = self.lin_o(x[:, self.idx_o]) * torch.sigmoid(self.gate_o(xe))
        else:
            ho = x.new_zeros(x.shape[0], self.h_odd)
        return he, ho


class ParityMPNNLayer(nn.Module):
    def __init__(self, h_even, h_odd):
        super().__init__()
        self.msg1 = nn.Linear(3 * h_even + 3 * h_odd, h_even + h_odd)
        self.msg2 = nn.Linear(h_even, h_even)
        self.msg_o = nn.Linear(3 * h_odd, h_odd, bias=False)
        self.upd1 = nn.Linear(2 * h_even + h_odd, h_even + h_odd)
        self.upd2 = nn.Linear(h_even, h_even)
        self.upd_o = nn.Linear(2 * h_odd, h_odd, bias=False)
        self.norm_e = nn.LayerNorm(h_even)
        self.norm_o = nn.RMSNorm(h_odd)
        self.h_even = h_even

    def forward(self, he, ho, ee, eo, src, dst, inv_deg):
        hes, hed = he[src], he[dst]
        hos, hod = ho[src], ho[dst]
        z = self.msg1(torch.cat([hes, hed, ee, hos * hod, hos * eo, hod * eo], dim=-1))
        a, gate = z[:, :self.h_even], z[:, self.h_even:]
        m_e = self.msg2(nn.functional.silu(a))
        m_o = self.msg_o(torch.cat([hos, hod, eo], dim=-1)) * torch.sigmoid(gate)
        m = torch.cat([m_e, m_o], dim=-1)
        agg = m.new_zeros(he.shape[0], m.shape[1]).index_add_(0, dst, m) * inv_deg
        agg_e, agg_o = agg[:, :self.h_even], agg[:, self.h_even:]
        z = self.upd1(torch.cat([he, agg_e, ho * agg_o], dim=-1))
        a, gate = z[:, :self.h_even], z[:, self.h_even:]
        he = self.norm_e(he + self.upd2(nn.functional.silu(a)))
        ho = self.norm_o(ho + self.upd_o(torch.cat([ho, agg_o], dim=-1)) * torch.sigmoid(gate))
        return he, ho


class _ParityTrunk(nn.Module):
    def __init__(self, node_sign, edge_sign, hidden=128, layers=5, odd_frac=0.25):
        super().__init__()
        self.h_odd = max(8, int(round(hidden * odd_frac)))
        self.h_even = hidden - self.h_odd
        self.node_enc = _ParityEncoder(node_sign, self.h_even, self.h_odd)
        self.edge_enc = _ParityEncoder(edge_sign, self.h_even, self.h_odd)
        self.layers = nn.ModuleList(ParityMPNNLayer(self.h_even, self.h_odd) for _ in range(layers))

    def forward(self, x, g, e, src, dst, inv_deg):
        he, ho = self.node_enc(torch.cat([x, g], dim=-1))
        ee, eo = self.edge_enc(e)
        for layer in self.layers:
            he, ho = layer(he, ho, ee, eo, src, dst, inv_deg)
        return he, ho, ee, eo


class ParityMPNN(nn.Module):
    def __init__(self, node_sign, edge_sign, hidden=128, layers=5):
        super().__init__()
        self.trunk = _ParityTrunk(node_sign, edge_sign, hidden, layers)
        self.dec = mlp([self.trunk.h_even, self.trunk.h_even, 1])

    def forward(self, x, g, e, src, dst, inv_deg):
        he, _, _, _ = self.trunk(x, g, e, src, dst, inv_deg)
        return self.dec(he).squeeze(-1)


class ParityEdgeMPNN(nn.Module):
    def __init__(self, node_sign, edge_sign, hidden=128, layers=5):
        super().__init__()
        self.trunk = _ParityTrunk(node_sign, edge_sign, hidden, layers)
        He, Ho = self.trunk.h_even, self.trunk.h_odd
        self.dec_edge = mlp([3 * He + 3 * Ho, He, 1])

    def forward(self, x, g, e, src, dst, inv_deg):
        he, ho, ee, eo = self.trunk(x, g, e, src, dst, inv_deg)
        hos, hod = ho[src], ho[dst]
        r = self.dec_edge(torch.cat([he[src], he[dst], ee, hos * hod, hos * eo, hod * eo], dim=-1)).squeeze(-1)
        E = r.shape[0] // 2
        return 0.5 * (r[:E] + r[E:])


if HAVE_E3NN:
    def _scalar_act(irreps):
        return [torch.nn.functional.silu if ir.p == 1 else torch.tanh for _, ir in irreps]

    def canon_hidden(irreps):
        irr = o3.Irreps(irreps).simplify()
        e0 = [(m, ir) for m, ir in irr if ir.l == 0 and ir.p == 1]
        o0 = [(m, ir) for m, ir in irr if ir.l == 0 and ir.p == -1]
        hi = [(m, ir) for m, ir in irr if ir.l > 0]
        return o3.Irreps(e0 + o0 + hi)

    def _n0e(irreps):
        return sum(m for m, ir in o3.Irreps(irreps) if ir.l == 0 and ir.p == 1)

    class IrrepsRMSNorm(nn.Module):
        def __init__(self, irreps, eps=1e-6):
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

    class E3ConvV3(nn.Module):
        def __init__(self, irreps_in, irreps_sh, irreps_attr, irreps_hidden, n_edge_scalars,
                     radial_hidden, avg_deg, self_tp, receiver_msgs, residual, norm):
            super().__init__()
            self.avg_deg = avg_deg
            irreps_in = o3.Irreps(irreps_in).simplify()
            irreps_hidden = canon_hidden(irreps_hidden)
            self.n0e_in = _n0e(irreps_in)
            self.receiver_msgs = receiver_msgs
            self.self_tp = self_tp
            self.norm = IrrepsRMSNorm(irreps_in) if norm else None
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
            self.tp = o3.TensorProduct(irreps_in, irreps_sh, irreps_mid, instructions,
                                       shared_weights=False, internal_weights=False)
            n_rad = n_edge_scalars + (2 if receiver_msgs else 1) * self.n0e_in
            self.radial = mlp([n_rad, radial_hidden, radial_hidden, self.tp.weight_numel])
            irreps_scalars = o3.Irreps([(m, ir) for m, ir in irreps_hidden if ir.l == 0])
            irreps_gated = o3.Irreps([(m, ir) for m, ir in irreps_hidden if ir.l > 0])
            irreps_gates = o3.Irreps(f"{irreps_gated.num_irreps}x0e")
            self.gate = Gate(irreps_scalars, _scalar_act(irreps_scalars), irreps_gates,
                             [torch.sigmoid] * len(irreps_gates), irreps_gated)
            self.lin2 = o3.Linear(irreps_mid.simplify(), self.gate.irreps_in)
            if self_tp:
                self.sc = o3.FullyConnectedTensorProduct(irreps_in, o3.Irreps(irreps_attr), self.gate.irreps_in)
            else:
                self.sc = o3.Linear(irreps_in, self.gate.irreps_in)
            self.irreps_out = o3.Irreps(self.gate.irreps_out).simplify()
            self.residual = bool(residual) and irreps_in == self.irreps_out

        def forward(self, h, sh, es, src, dst, attr):
            hn = self.norm(h) if self.norm is not None else h
            h0 = hn[:, :self.n0e_in]
            parts = [es, h0[src]] + ([h0[dst]] if self.receiver_msgs else [])
            w = self.radial(torch.cat(parts, dim=-1))
            m = self.tp(self.lin1(hn)[src], sh, w)
            agg = torch.zeros(h.shape[0], m.shape[1], dtype=m.dtype, device=m.device).index_add_(0, dst, m)
            agg = agg / (self.avg_deg ** 0.5)
            sc = self.sc(hn, attr) if self.self_tp else self.sc(hn)
            upd = self.gate(self.lin2(agg) + sc)
            return h + upd if self.residual else upd

    class _E3TrunkV3(nn.Module):
        def __init__(self, layout, hidden=128, layers=5, irreps_hidden="128x0e+32x1o+16x2e",
                     radial_hidden=64, n_mis=16, k_inv=32):
            super().__init__()
            self.nxs = layout["node_scalars"]
            self.ngs = layout["glob_scalars"]
            self.nes = layout["edge_scalars"]
            self.hidden = hidden
            self.k_inv = k_inv
            irreps_node = o3.Irreps(f"{self.nxs + self.ngs}x0e+{layout['node_irreps']}+{layout['glob_irreps']}")
            self.irreps_attr = o3.Irreps(f"1x0e+{layout['node_irreps']}+{layout['glob_irreps']}")
            self.irreps_sh = o3.Irreps(f"1x0e+{layout['edge_irreps']}")
            irreps_h = canon_hidden(irreps_hidden)
            self.mis = o3.FullyConnectedTensorProduct(self.irreps_attr, self.irreps_attr, f"{n_mis}x0e")
            n_es = self.nes + n_mis
            self.convs = nn.ModuleList()
            ir_in = irreps_node
            for k in range(layers):
                conv = E3ConvV3(ir_in, self.irreps_sh, self.irreps_attr, irreps_h, n_es, radial_hidden,
                                layout["avg_deg"], self_tp=True, receiver_msgs=True, residual=True,
                                norm=(k > 0))
                self.convs.append(conv)
                ir_in = conv.irreps_out
            self.irreps_h = ir_in
            self.n0e = _n0e(ir_in)
            self.final_norm = IrrepsRMSNorm(ir_in)
            self.ro_tp = o3.FullyConnectedTensorProduct(ir_in, self.irreps_attr, f"{k_inv}x0e")

        def run(self, x, g, ef, src, dst):
            h = torch.cat([x[:, :self.nxs], g[:, :self.ngs], x[:, self.nxs:], g[:, self.ngs:]], dim=-1)
            ones_n = torch.ones(x.shape[0], 1, dtype=x.dtype, device=x.device)
            attr = torch.cat([ones_n, x[:, self.nxs:], g[:, self.ngs:]], dim=-1)
            ones_e = torch.ones(ef.shape[0], 1, dtype=ef.dtype, device=ef.device)
            sh = torch.cat([ones_e, ef[:, self.nes:]], dim=-1)
            es = torch.cat([ef[:, :self.nes], self.mis(attr[src], attr[dst])], dim=-1)
            for conv in self.convs:
                h = conv(h, sh, es, src, dst, attr)
            h = self.final_norm(h)
            return h, attr, sh, es

        def node_inv(self, h, attr):
            return torch.cat([h[:, :self.n0e], self.ro_tp(h, attr)], dim=-1)

    class E3NN3Dv3(_E3TrunkV3):
        def __init__(self, layout, **kw):
            super().__init__(layout, **kw)
            self.dec = mlp([self.n0e + self.k_inv, self.hidden, self.hidden, 1])

        def forward(self, x, g, ef, src, dst, inv_deg):
            h, attr, _, _ = self.run(x, g, ef, src, dst)
            return self.dec(self.node_inv(h, attr)).squeeze(-1)

    class EdgeE3NN3Dv3(_E3TrunkV3):
        def __init__(self, layout, **kw):
            super().__init__(layout, **kw)
            k = self.k_inv
            n_es = self.nes + self.mis.irreps_out.dim
            self.ext_src = o3.FullyConnectedTensorProduct(self.irreps_h, self.irreps_sh, f"{k}x0e")
            self.ext_dst = o3.FullyConnectedTensorProduct(self.irreps_h, self.irreps_sh, f"{k}x0e")
            self.dec_edge = mlp([2 * (self.n0e + self.k_inv) + n_es + 2 * k, self.hidden, self.hidden, 1])

        def forward(self, x, g, ef, src, dst, inv_deg):
            h, attr, sh, es = self.run(x, g, ef, src, dst)
            inv = self.node_inv(h, attr)
            parts = [inv[src], inv[dst], es, self.ext_src(h[src], sh), self.ext_dst(h[dst], sh)]
            r = self.dec_edge(torch.cat(parts, dim=-1)).squeeze(-1)
            E = r.shape[0] // 2
            return 0.5 * (r[:E] + r[E:])


# ===========================================================================
# Rows: input widths read off the trained checkpoints
# ===========================================================================
# (dataset, target, arm): dict(kind, node_in, edge_in[, odd columns / layout])
# node_in already includes the per-realization global columns.
E3_LAYOUT_NODE = {"node_scalars": 6, "node_irreps": "1x2e+1x4e", "glob_scalars": 1,
                  "glob_irreps": "1x1o", "edge_scalars": 4, "edge_irreps": "2x1o+2x2e",
                  "avg_deg": 11.05}
E3_LAYOUT_ENERGY = {**E3_LAYOUT_NODE, "node_scalars": 5, "glob_scalars": 4, "glob_irreps": "1x2e"}
ROWS = {
    # 2D cubic ------------------------------------------------------------
    ("2d", "Phi", "Lab frame"):       dict(kind="mpnn", node_in=9, edge_in=8),
    ("2d", "Phi", "Invariant frame"): dict(kind="mpnn", node_in=7, edge_in=7),
    ("2d", "Phi", "Exact model"):     dict(kind="parity_mpnn", node_in=7, edge_in=7, node_odd=0, edge_odd=1),
    ("2d", "Psi", "Lab frame"):       dict(kind="mpnn", node_in=13, edge_in=9),
    ("2d", "Psi", "Invariant frame"): dict(kind="mpnn", node_in=10, edge_in=9),
    ("2d", "Psi", "Exact model"):     dict(kind="parity_mpnn", node_in=10, edge_in=9, node_odd=1, edge_odd=1),
    ("2d", "Pi", "Lab frame"):        dict(kind="edge_mpnn", node_in=9, edge_in=8),
    ("2d", "Pi", "Invariant frame"):  dict(kind="edge_mpnn", node_in=7, edge_in=7),
    ("2d", "Pi", "Exact model"):      dict(kind="parity_edge_mpnn", node_in=7, edge_in=7, node_odd=0, edge_odd=1),
    # 3D hexagonal --------------------------------------------------------
    ("3d", "Phi", "Lab frame"):       dict(kind="mpnn", node_in=16, edge_in=11),
    ("3d", "Phi", "Invariant frame"): dict(kind="mpnn", node_in=9, edge_in=21),
    ("3d", "Phi", "Exact model"):     dict(kind="e3nn", layout=E3_LAYOUT_NODE, node_in=20, glob_in=4, edge_in=20),
    ("3d", "Psi", "Lab frame"):       dict(kind="mpnn", node_in=20, edge_in=10),
    ("3d", "Psi", "Invariant frame"): dict(kind="mpnn", node_in=11, edge_in=23),
    ("3d", "Psi", "Exact model"):     dict(kind="e3nn", layout=E3_LAYOUT_ENERGY, node_in=19, glob_in=9, edge_in=20),
    ("3d", "Pi", "Lab frame"):        dict(kind="edge_mpnn", node_in=16, edge_in=11),
    ("3d", "Pi", "Invariant frame"):  dict(kind="edge_mpnn", node_in=9, edge_in=21),
    ("3d", "Pi", "Exact model"):      dict(kind="edge_e3nn", layout=E3_LAYOUT_NODE, node_in=20, glob_in=4, edge_in=20),
}
# average number of neighbours per grain in the real datasets (undirected)
AVG_DEG = {"2d": 5.45, "3d": 11.0}


def build_model(spec):
    k = spec["kind"]
    if k == "mpnn":
        return MPNN(spec["node_in"], spec["edge_in"], 0)
    if k == "edge_mpnn":
        return EdgeMPNN(spec["node_in"], spec["edge_in"], 0)
    if k in ("parity_mpnn", "parity_edge_mpnn"):
        ns = np.ones(spec["node_in"]); ns[:spec["node_odd"]] = -1
        es = np.ones(spec["edge_in"]); es[:spec["edge_odd"]] = -1
        cls = ParityMPNN if k == "parity_mpnn" else ParityEdgeMPNN
        return cls(ns, es)
    if k in ("e3nn", "edge_e3nn"):
        if not HAVE_E3NN:
            return None
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)  # e3nn constants are generated at the default dtype
        try:
            cls = E3NN3Dv3 if k == "e3nn" else EdgeE3NN3Dv3
            m = cls(spec["layout"])
        finally:
            torch.set_default_dtype(prev)
        return m.float()
    raise ValueError(k)


# ===========================================================================
# Random graph with the polycrystal's average degree
# ===========================================================================
def random_graph(n, dim, avg_deg, rng):
    """n points in the unit square/cube; each point linked to its k nearest
    neighbours, symmetrised. Returns directed edge lists [forward; reversed]
    (the layout the edge models expect), the undirected edge count, and
    1/degree per node."""
    k = max(1, int(round(avg_deg)))
    k = min(k, n - 1)
    pts = rng.random((n, dim))
    d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1) if n <= 4000 else None
    pairs = set()
    if d2 is not None:
        np.fill_diagonal(d2, np.inf)
        nn_idx = np.argpartition(d2, k, axis=1)[:, :k]
        for i in range(n):
            for j in nn_idx[i]:
                pairs.add((min(i, j), max(i, j)))
    else:  # chunked for large n
        for s in range(0, n, 1000):
            blk = pts[s:s + 1000]
            d2b = ((blk[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
            for r in range(d2b.shape[0]):
                d2b[r, s + r] = np.inf
            nn_idx = np.argpartition(d2b, k, axis=1)[:, :k]
            for r in range(d2b.shape[0]):
                i = s + r
                for j in nn_idx[r]:
                    pairs.add((min(i, int(j)), max(i, int(j))))
    und = np.array(sorted(pairs), dtype=np.int64)
    src = np.concatenate([und[:, 0], und[:, 1]])
    dst = np.concatenate([und[:, 1], und[:, 0]])
    deg = np.bincount(dst, minlength=n)
    inv_deg = 1.0 / np.maximum(deg, 1)
    return src, dst, len(und), inv_deg.astype(np.float32)


def timed(fn, repeats, sync=None):
    fn()
    if sync:
        sync()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), float(min(ts)), float(max(ts))


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main():
    rng = np.random.default_rng(ARGS.seed)
    torch.manual_seed(ARGS.seed)
    datasets = ["2d", "3d"] if ARGS.dataset == "both" else [ARGS.dataset]
    grains = sorted(set(ARGS.grains))
    dev = torch.device(ARGS.device)
    sync = torch.cuda.synchronize if dev.type == "cuda" else None
    meta = dict(
        date=_dt.datetime.now().isoformat(timespec="seconds"),
        hostname=socket.gethostname(),
        cpu=cpu_model(),
        device=(torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"),
        logical_cpus=os.cpu_count(),
        python=platform.python_version(),
        torch=torch.__version__,
        e3nn=(sys.modules["e3nn"].__version__ if HAVE_E3NN else None),
        threads=torch.get_num_threads(),
        repeats=ARGS.repeats,
        seed=ARGS.seed,
        grains=grains,
        avg_degree=AVG_DEG,
        definition=("t_med_ms = median wall time of one forward call of an untrained copy "
                    "of the network on one random graph with the given number of grains "
                    "(= inference time per realization). Feature construction from the mesh "
                    "is not included (fixed ~1-2 ms on the CPU)."),
    )
    print(f"{meta['hostname']} | {meta['cpu']} | {meta['device']} | torch {meta['torch']} | "
          f"threads {meta['threads']} | e3nn {meta['e3nn'] or 'NO (3D exact rows skipped)'}")
    print("grains: " + " ".join(map(str, grains)))
    points = []
    for ds in datasets:
        dim = 2 if ds == "2d" else 3
        graphs = {}
        for n in grains:
            src, dst, n_und, inv_deg = random_graph(n, dim, AVG_DEG[ds], rng)
            graphs[n] = (torch.as_tensor(src).to(dev), torch.as_tensor(dst).to(dev), n_und,
                         torch.as_tensor(inv_deg)[:, None].to(dev))
        for (d, target, arm), spec in ROWS.items():
            if d != ds or target not in ARGS.targets or arm not in ARGS.arms:
                continue
            model = build_model(spec)
            if model is None:
                print(f"  [{ds}] {target:4s} {arm:16s} skipped (e3nn not installed)")
                continue
            model.eval().to(dev)
            n_params = sum(p.numel() for p in model.parameters())
            line = []
            for n in grains:
                src, dst, n_und, inv_deg = graphs[n]
                ne = src.shape[0]
                x = torch.randn(n, spec["node_in"], device=dev)
                g = torch.randn(n, spec.get("glob_in", 0), device=dev)
                e = torch.randn(ne, spec["edge_in"], device=dev)
                with torch.no_grad():
                    med, lo, hi = timed(lambda: model(x, g, e, src, dst, inv_deg), ARGS.repeats, sync)
                points.append(dict(dataset=ds, target=target, arm=arm, kind=spec["kind"],
                                   params=n_params, grains=n, undirected_edges=n_und,
                                   t_med_ms=med * 1e3, t_min_ms=lo * 1e3, t_max_ms=hi * 1e3,
                                   us_per_grain=med * 1e6 / n))
                line.append(f"{n}:{med*1e3:.2f}")
            print(f"  [{ds}] {target:4s} {arm:16s} ms/realization  " + "  ".join(line), flush=True)
            with open(ARGS.out, "w") as f:  # write after every row so partial runs are kept
                json.dump(dict(meta=meta, points=points), f, indent=1)
    with open(ARGS.out, "w") as f:
        json.dump(dict(meta=meta, points=points), f, indent=1)
    print(f"wrote {ARGS.out} ({len(points)} points)")


if __name__ == "__main__":
    main()
