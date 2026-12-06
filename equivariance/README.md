# O(2) equivariance of the three ladders

Does each rung respect a symmetry the physics obeys exactly? All three targets
are scalars, so rotating a whole realization — microstructure, crystal
orientations and loading together — must leave the prediction unchanged. The
true target is exactly constant along a rotation orbit, so **any spread in a
model's predictions across that orbit is pure model error**, measurable with no
new FEM solves.

Findings and figures: [`EQUIVARIANCE.md`](EQUIVARIANCE.md).
Audit table and the equivariant ladder rungs: `results/cubic/RESULTS.md`, section
"EQUIVARIANCE" and the final rows of each ladder. Named facts: `the development notes`, "FINDINGS: θ handedness" and
"FINDINGS: thermal ladders are equivariant, the energy ladder is not".

## Reproduce

```bash
python equivariance/equiv_gates.py     # stage 0 + 1 gates          ~2 min
python equivariance/equiv_rungs.py     # frozen fits (one-time)     ~2 min
python equivariance/equiv_sweep.py     # the orbit sweep            ~90 min
python equivariance/equiv_plots.py     # 8 result figures            seconds
```

Needs the data cache (`data/README.md`) and the checkpoints in
`checkpoints/` (rungs whose checkpoint is absent are skipped automatically).
Everything runs on CPU. `equiv_rungs.py` writes its frozen-fit cache to
`results/frozen.pkl` (gitignored); `equiv_sweep.py` requires it.

## Files

| file | role |
|---|---|
| `equiv_action.py` | the O(2) action on a `Cache`, plus `subset_cache` |
| `equiv_gates.py` | stage 0 (θ convention, group closure) and stage 1 (feature-column parity) |
| `equiv_rungs.py` | the ladder rungs (21: 12 published + the Stage-5 arms + the lab-frame and augment arms) as pure functions of a cache; one-time frozen fits |
| `equiv_sweep.py` | the orbit sweep and all metrics → `results/sweep.json` |
| `equiv_plots.py` | the 8 result figures (01–08), from the JSON only |

Tracked outputs: `results/gates.json`, `results/sweep.json`, `figures/*.png`,
`EQUIVARIANCE.md` (the illustrated report; static) and the two method figures
09/10 (static). Gitignored because they are large and regenerable:
`results/frozen.pkl`, `results/sweep_arrays.npz` (~100 MB),

## Three rules the harness depends on

**Everything fitted is frozen.** OLS coefficients, feature standardization,
MPNN input stats and `resid_std` are all fit on the original cache and only
*applied* to rotated ones. Re-fitting on rotated data would absorb part of the
symmetry break and understate the error. `equiv_rungs.py::precompute` does the
fitting once; nothing downstream refits.

**CPU only.** `index_add_` on CUDA is nondeterministic, and that jitter would
masquerade as equivariance error. `equiv_gates.py` and `equiv_sweep.py` both
set `CUDA_VISIBLE_DEVICES=""` at import.

**The θ sign is derived, not assumed.** Under a rotation by α — geometry,
interface normals, strain and gradient all by `R(α)` — the stored orientation
transforms as **θ → θ − α**, not the textbook `θ + α`; under the mirror,
θ → −θ. `gate_convention` re-derives this every run against
`equiv_gates.py::cubic_inplane` (the FEM solver's stiffness law, inlined
there with its provenance) and fails loudly on the wrong
sign. See "FINDINGS: θ handedness".

## The group action

Rotating a stored realization touches exactly five arrays. Everything else —
`area`, `blen`, `perim`, `bnd_len`, `edges`, `ngrains`, and all three targets —
is invariant.

| array | transform |
|---|---|
| `xy` | `R·(xy − centre) + centre` |
| `nvec` | `R·nvec` |
| `inputs[:, 0:3]` (ε) | `R ε Rᵀ` |
| `inputs[:, 4:6]` (g) | `R·g` |
| `theta` | `θ − α`  (mod π) |

A general O(2) element is mirror-then-rotate. `equiv_gates.py` asserts closure,
`act(act(x, g₁), g₂) == act(x, g₁∘g₂)`, and that a full turn is the identity.

## Validation

Four checks, all run by `equiv_gates.py` except the last:

1. **θ convention** — 7e-16 relative energy change for the correct sign, 0.38
   for the alternative.
2. **Group closure** — 1.8e-15; full turn 1.7e-16.
3. **Negative control** — skipping one array's transform must move the feature
   sets that array feeds, and only those. The thermal sets are ε-free and
   θ-free by design, so breaking those two cannot move them, and the control
   expects exactly that.
4. **Identity arm** — the sweep's unrotated predictions reproduce the published
   within-R² of every rung (`results/cubic/RESULTS.md`): dissipation MPNN 0.9993 vs
   0.9993, energy MPNN 0.9994 vs 0.9994, EdgeMPNN 0.9870 vs 0.9856, dissipation
   floor 0.9406 vs 0.9405 — small gaps from the 1,500-realization subset.
   Nothing drifts before the group is applied.

Two of the three ladders returning *exact* zeros is itself the strongest check:
those are structural, so any harness bug would break them.

The three Stage-5 parity models (`*-parity` checkpoints) measure **exactly
zero in both columns** — rotation and mirror — closing every leak the audit
found. Results: the final rung of each ladder in `results/cubic/RESULTS.md`.
