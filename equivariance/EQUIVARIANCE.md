# O(2) equivariance error across the three ladders

All three ladders predict **scalars** — per-grain energy [J], per-grain
log dissipation, per-edge log interface dissipation. For a scalar,
equivariance is invariance: rotate the whole realization — microstructure,
crystal orientations and loading together — and the true target does not
move at all. **Any spread in a model's prediction across a rotation orbit
is therefore pure model error**, measurable without new ground truth.

Measured on 1,500 held-out test realizations (232,082 grains,
632,009 edges), over an orbit of 24 rotations × {identity, mirror}
= 48 group elements. CPU only — `index_add_` on CUDA is
nondeterministic and its jitter would masquerade as equivariance error.

## How the test works

One realization, five of the 48 group elements. The specimen turns as a
whole — grains, crystal axes and the applied loading together — so every
panel is the same physical experiment seen from a different angle and the
true per-grain answer is identical across the row. Whatever the model does
differently is error.

![One orbit, drawn](figures/09_orbit_2d.png)

The two bars below the panels are the same marked grain. The energy MPNN
returns four different numbers; the dissipation MPNN returns the *same*
number to the last bit under every rotation, and moves only under the
mirror. That contrast is the whole result, visible on a single grain.

Each element runs through the same five steps, and the middle two are
where the measurement is won or lost:

![The pipeline](figures/10_pipeline.png)

## The result in three sentences

1. **Both thermal ladders are exactly rotation-invariant** — every rung,
   every angle, at float-precision zero (8.98e-26 and
   2.71e-26 of their own MSE). This is structural, not
   learned: their features are built from relative angles only.
2. **The energy MPNN spends 84% of its own test MSE
   on symmetry noise.** Rotating the realization moves its prediction by
   almost as much as its entire distance to the truth (√EE = 6.61e-11 J against RMSE = 7.19e-11 J).
3. **The leak is the orientation channel.** Ablating the orientation
   harmonics drops the absolute orbit variance from 4.37e-21 to
   2.01e-23 — a factor of 217, landing
   on the OLS feature floor's own 2.37e-23.
   This is not generic frame sensitivity; it is specifically cos4θ/sin4θ
   read in the lab frame.

![EE sweep](figures/01_ee_sweep.png)

![Orbit fan](figures/02_orbit_fan.png)

## The group action, and why the θ sign had to be pinned first

Rotating a stored realization touches exactly five arrays. Everything
else — `area`, `blen`, `perim`, `bnd_len`, `edges`, and all three targets
— is invariant. For a rotation by α with `R = [[cos, −sin], [sin, cos]]`:

| array | transform |
|---|---|
| `xy` | `R·(xy − centre) + centre` |
| `nvec` | `R·nvec` |
| `inputs[:, 0:3]` (ε) | `R ε Rᵀ` |
| `inputs[:, 4:6]` (g) | `R·g` |
| `theta` | **θ − α**  (mod π) |

For the mirror about the x-axis, `M = diag(1, −1)`: fields by `M`, and
**θ → −θ**. A general O(2) element is mirror-then-rotate.

The θ sign is the one thing that could silently invalidate everything, so
it is derived rather than assumed — from
`equiv_gates.py::cubic_inplane`, the FEM solver's stiffness law whose
FEM re-solve reproduces the database to 1e-4 relative. Rotating a crystal
and a strain tensor together must leave the elastic energy unchanged:

| candidate | max relative energy change |
|---|---|
| `theta - alpha` | 7.44e-16  ← **correct** |
| `theta + alpha` | 0.38 |
| `mirror+theta - alpha` | 8.88e-16  ← **correct** |
| `mirror+theta + alpha` | 0.373 |

So the stored θ runs **opposite in handedness to the lab frame**. That is
the same flip `the development notes` records as the dataset's
"flipped-chirality channel cos4(θ+φ)" and flags as *unresolved upstream*;
it is now pinned to machine precision against the FEM stiffness law itself.

Supporting gates, all passing: group closure
(`act(act(x,g₁),g₂) == act(x, g₁∘g₂)`) to
1.78e-15; a full 2π turn returns
the original arrays to 1.69e-16;
and a negative control that skips one array's transform and confirms the
feature sets it feeds do move.

## What each model actually sees

![Feature parity](figures/03_feature_parity.png)

**Dissipation / Interface (shared θ-free set)** — 14 columns.  
Rotation moves: **nothing**.  
Mirror-odd: `sinψ`.  
Mirror-broken: 0.

**Energy** — 22 columns.  
Rotation moves: `cos4θ`, `sin4θ`, `exx`, `exy`, `eyy`, `ux`, `uy`, `nx`, `ny`.  
Mirror-odd: `sin4θ`, `exy`, `uy`, `sin4Δθ`, `ny`.  
Mirror-broken: 0.

Every moving column obeys its exact transformation law — `(cos4θ,sin4θ)` 1.55e-15, `(ux,uy)` 8.02e-15, `(nx,ny)` 0, `(exx,exy,eyy)` 0 — so the
group action is validated end to end at the feature level. Nothing is
broken; the energy feature set is simply written in the lab frame.

The thermal set has one mirror-odd column, `sinψ = û × ĝ`. It is a
pseudoscalar: rotation-safe, reflection-sensitive. The target is a true
scalar, so a correct model must be *even* in it — and that is not
structural, it has to be learned.

## The ladder table

`EE/MSE` is the SO(2) orbit variance of the prediction divided by the
rung's own held-out MSE — the share of its error budget that is symmetry
noise. `mirror/MSE` is the same for a single reflection. Both are
dimensionless, which is what makes the three ladders comparable.

| ladder | rung | test MSE | within-R² | EE (abs) | EE/MSE | mirror/MSE | D4-avg | O(2)-avg |
|---|---|---|---|---|---|---|---|---|
| Dissipation | mean-field OLS (row 1) | 0.207 | 0.7585 | 5.80e-29 | 2.80e-28 | 0 | +0.00% | -0.00% |
| Dissipation | extended OLS floor (row 10) | 0.0496 | 0.9406 | 9.81e-29 | 1.98e-27 | 7.79e-28 | +0.00% | +0.00% |
| Dissipation | MPNN h128/5L | 6.44e-4 | 0.9993 | 5.78e-29 | 8.98e-26 | 0.0149 | +0.47% | +0.47% |
| Energy | mean-field OLS | 1.50e-19 | 0.9826 | 3.65e-48 | 2.43e-29 | 0 | +0.00% | -0.00% |
| Energy | + cos4θ×dev | 1.40e-19 | 0.9828 | 2.39e-23 | 1.71e-4 | 1.94e-4 | +0.02% | +0.10% |
| Energy | feature floor (88) | 1.40e-19 | 0.9828 | 2.37e-23 | 1.69e-4 | 1.96e-4 | +0.03% | +0.10% |
| Energy | MPNN h128/5L | 5.17e-21 | 0.9994 | 4.37e-21 | 0.845 | 0.577 | +20.14% | -41.25% |
| Energy | MPNN, orientation ablated | 1.39e-19 | 0.9829 | 2.01e-23 | 1.44e-4 | 2.17e-4 | -0.04% | -0.03% |
| Interface | theory-pinned (row 1) | 1.98 | 0.5278 | 2.71e-27 | 1.37e-27 | 0 | +0.00% | +0.00% |
| Interface | mean-field OLS (row 2) | 1.72 | 0.5955 | 1.43e-27 | 8.31e-28 | 0 | +0.00% | +0.00% |
| Interface | OLS floor (row 6) | 1.18 | 0.7110 | 1.27e-26 | 1.08e-26 | 1.89e-30 | +0.00% | +0.00% |
| Interface | EdgeMPNN h128/5L | 0.0528 | 0.9870 | 1.43e-27 | 2.71e-26 | 0.0231 | +1.29% | +1.29% |
| Energy | MPNN, canonical (SO(2)) | 3.83e-21 | 0.9996 | 3.73e-48 | 9.74e-28 | 0.585 | +12.92% | +12.92% |
| Energy | MPNN, canonical + parity (O(2), 1×) | 3.43e-21 | 0.9996 | 3.84e-48 | 1.12e-27 | 0 | +0.00% | -0.00% |
| Dissipation | MPNN, parity trunk | 4.42e-4 | 0.9995 | 2.49e-20 | 5.63e-17 | 0 | +0.00% | +0.00% |
| Interface | EdgeMPNN, parity trunk | 0.0439 | 0.9892 | 1.43e-27 | 3.25e-26 | 0 | +0.00% | +0.00% |

![Error budget](figures/04_error_budget.png)

Reading the table:

- Every OLS rung of every ladder is invariant to float precision, including
  the energy **mean-field** rung — it is built only from `A·T·tr(ε)` and
  `A·|ε|²`, both invariants, so its exact zero is an independent check that
  the harness is not simply reporting zeros everywhere.
- The energy `+cos4θ×dev` and `feature floor` rungs are the first to move,
  by 1.71e-4 of their MSE. The
  anisotropy columns are not a clean invariant basis: `A·c4·ed²` is
  `cos4θ` multiplied by an invariant, which is not itself invariant.
- Both thermal MPNNs are exactly rotation-safe but **not** mirror-safe.
  They read `sinψ` and never learned to be even in it.

The `within-R²` column is the harness's own identity arm — a frozen
re-run of each published rung on this subset — and it lands on
`results/cubic/RESULTS.md` throughout (dissipation MPNN 0.9993 vs 0.9993,
energy MPNN 0.9994 vs 0.9994, EdgeMPNN 0.9870 vs 0.9856, dissipation
floor 0.9406 vs 0.9405), the small gaps being the 1,500-realization
subset. Nothing in the pipeline drifted before the group was applied.

![Rotation vs mirror](figures/08_rotation_vs_mirror.png)

## Which channel leaks

![Angular spectrum](figures/05_angular_spectrum.png)

Decomposing the orbit response into harmonics separates the two channels
cleanly, because objects of different tensor rank turn at different rates:
a rank-2 object (the strain tensor, an edge direction) turns at 2α, while
the crystal's four-fold orientation turns at 4α.

| model | k=2 (strain & direction) | k=4 (crystal orientation) |
|---|---|---|
| energy MPNN | 14% | **74%** |
| energy MPNN, orientation ablated | **83%** | 13% |

The full model's leak is 74% k=4 — the `cos4θ`, `sin4θ` node
features and their `cos4Δθ`, `sin4Δθ` edge counterparts. Remove those and
the residue flips to 83% k=2, which is all that is left: the raw
`exx, exy, eyy` globals and the lab-frame edge vectors `ux, uy`, `nx, ny`.
Two independent lines of evidence — the ablation and the spectrum — put the
failure in the same place. It is not diffuse frame sensitivity; it is the
anisotropy channel being read in the lab frame.

![Where](figures/06_where.png)

## The payoff, and its catch

![Symmetrization](figures/07_symmetrization.png)

Averaging a model's predictions over the orbit (a Reynolds projection)
costs only inference. For the energy MPNN:

| orbit | MSE | within-R² (J) | density within-R² | median rel. err |
|---|---|---|---|---|
| as trained | 5.17e-21 | 0.9994 | 0.9587 | 0.0147 |
| D4 (8 elements) | 4.13e-21 | 0.9995 | 0.9648 | 0.0133 |
| D4 rotations only (4) | 4.53e-21 | 0.9995 | 0.9630 | 0.0138 |
| SO(2) (24) | 7.46e-21 | 0.9991 | 0.9511 | 0.0162 |
| full O(2) (48) | 7.31e-21 | 0.9991 | 0.9517 | 0.0162 |

**Averaging over D4 cuts MSE by 20.1% for free
(density within-R² 0.9587 → 0.9648). Averaging over the full continuous
orbit raises it by 41.2% — that makes the model worse.**

That is not a contradiction, it is the confound the sweep was built to
expose. The loading was sampled in a **box**, not isotropically: `exx`,
`exy`, `eyy` are each uniform on ±1e-4, so the deviatoric strain angle
carries a strong four-fold modulation and a rotated load can leave the
training range entirely. The D4 subgroup maps that box exactly onto
itself; a generic rotation does not. So averaging over D4 is a pure
symmetry operation, while averaging over the full orbit mixes in
predictions the model was never trained to make.

The second control isolates the same thing without touching the group:
restrict each rotated element to the realizations whose rotated strain
still lies inside the training box `|exx|,|exy|,|eyy| ≤ 1e-4`. For the
energy MPNN, over the non-D4 rotations:

| subset | mean squared prediction shift | share of realizations |
|---|---|---|
| all | 1.00e-20 | 100% |
| rotated load still in the training box | 6.49e-21 | 72% |

Restricting to in-support loads lowers the shift by 35%, so extrapolation past the training range
does contribute. But the remaining in-support shift is still
1.25× the model's own test MSE — the symmetry
break is plainly there for loads the model was trained on, and cannot be
written off as out-of-range behaviour.

Neither caveat threatens the *validity* of EE — the ground truth is exactly
constant along every orbit, so the spread is model error either way. They
only affect attribution, which is why the table reports the D4 and the
full-orbit numbers side by side.

## Where this landed

The audit's defects are closed. Each ladder's final rung is a parity
model — canonical (strain-frame) features for energy, the unchanged
thermal set for the other two, all on the parity-graded trunk — and is
**exactly O(2)-invariant** in this sweep (rotation and mirror both zero
at float precision) while *improving* on the published models:

| ladder | published MSE | parity MSE | change |
|---|---|---|---|
| energy | 5.17e-21 | 3.43e-21 | **-33.6%** |
| dissipation | 6.44e-4 | 4.42e-4 | **-31.4%** |
| interface | 0.0528 | 0.0439 | **-16.8%** |

(MSE here is measured on this sweep's 1,500-realization subset — the
report's single source of truth is `results/sweep.json`. The normative
full-test numbers are the ladder tables in `results/cubic/RESULTS.md`; the
subset and full-test figures agree in sign and magnitude.)

Full rows, run commentary and provenance: the ladder tables in
`results/cubic/RESULTS.md`. Architecture: `poly/models/mpnn.py`
(ParityMPNN / ParityEdgeMPNN).

The gates remain the standing regression test: they run in seconds, and
the thermal ladders' exact zeros pin the feature builder — any future
edit that introduces a lab-frame quantity into a thermal feature set
breaks them immediately.

## Reproducing

```
python equivariance/equiv_gates.py     # stage 0 + 1, seconds
python equivariance/equiv_rungs.py     # frozen fits, one-time
python equivariance/equiv_sweep.py     # the orbit sweep
python equivariance/equiv_plots.py     # figures, from JSON only
```

Test realization ids are seeded (`--seed 0`); `results/sweep.json` records
the exact list, the angle grid and the frozen-fit metadata.
