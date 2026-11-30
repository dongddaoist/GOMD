# GOMD — Complete Technical Documentation

**GOMD (GPU-accelerated Open MD)** is a from-scratch JAX/GPU molecular dynamics
engine for **polarizable force fields**. Its inputs currently use the
**APPLE&P-styled format**: the APPLE&P force field served as the worked example,
and a new input format will be adopted later. In this record "APPLE&P" names
that example model and format. It reproduces a validated
Python/Fortran reference (kept in `pkg/`) bit-for-bit and owns every layer of
the science stack, so the polarization SCF can later be replaced by ML
(roadmap step 3).

Target systems:
- `md-input`: LiFSI in F5DEE (a fluorinated 1,2-diethoxyethane, C₆H₉F₅O₂):
  36 Li⁺, 36 FSI⁻, 320 F5DEE, **8,716 sites** (7,400
  atoms + 1,316 lone-pair/dummy sites), periodic;
- `md-input3`: Zn²⁺ electrolyte between two graphite electrodes held at
  constant potential, **17,544 sites**, slab (§4.23–4.38).

User-facing pages (how to run each feature, with every option) are in
`README.md` and `docs/`. This file is the development record: design, validation
and the dated work log.

Runs locally on an RTX 5070 Laptop GPU (8 GB) under WSL (`tools/wsl_run.sh`,
conda env `gomd`), where the timings below were measured, and on Google Colab
GPUs (`GOMD_colab.ipynb`, current JAX / Python 3.12). The code still keeps to
the Python 3.8 grammar of the older OSC Pitzer environment (V100, JAX 0.4.13).

---

## 1. Status at a glance

| Milestone | What | State |
|-----------|------|-------|
| M1 | JAX scaffold (pytree state, velocity Verlet) | done (scaffold code retired) |
| M2 | Full **classical** APPLE&P MD | done, validated |
| M3 | **Polarization** — field, SCF, energy, forces — wired into the step loop | done, validated |
| M4 | Performance: on-device neighbor list, `lax.scan` loop, `segment_sum` pair kernel, PCG with a predicted SCF start | done |
| M5 | NVT (Nose–Hoover chain); MLIP provider (UMA via fairchem) run alongside the PFF or driving the dynamics; Colab runner; self-test | done (UMA validated on a Colab L4, §4.22) |
| M6 | Constant-potential electrodes: fixed electrodes, slab (2D) Ewald, PME, constant potential coupled to the induced dipoles | P0–P5 done and validated (§4.23–4.29) |
| M6, P6–P7 | Production outputs, lone-pair Thole damping, and the long-range dipole–dipole term for slab runs (APPLE&P short range + full dipole Ewald, the electrode default) | done and validated (§4.30–4.36); production runs under way (§4.37–4.38) |
| Task 4 | Virial and NPT (C-rescale barostat; EDL runs stay NVT) | N0 (box in the step state), N1 (virial, pressure, bulk dispersion tail), N2 (C-rescale barostat, `--ensemble npt`) and N3 (semi-isotropic and anisotropic coupling, fixed axes, PME in NPT) done and validated (§4.39–4.42) |

Measured on the RTX 5070 Laptop GPU, 2026-11-17 to 11-25 (NVE runs of
200–2,000 steps, and NVT production runs; §7 has the history):

| System | Force field | ms/step |
|--------|-------------|---------|
| `md-input`, 8,716 sites, periodic | classical | **6.6** |
| `md-input` | polarizable (PCG + predicted start, tolpol 1e-8) | **21.6** |
| `md-input3`, 17,544 sites, 205 Å slab, PME | classical, constant potential at 2 V | **15.7** (16.4 with fixed charges) |
| `md-input3` | polarizable, fixed electrode charges | **44** |
| `md-input3` | polarizable, constant potential at 2 V (tolpol 1e-9) | **64** (69 before P4) |
| `md-input3` | production settings: the above + NVT, dispersion, lone-pair damping (§4.31), real-space dipole–dipole only (`--dipole-lr off`) | **69.5** (≈39 h per ns) |
| `md-input3` | production settings with the long-range dipole–dipole term, the slab default since P7 (tolpol 1e-10; §4.36) | **94.8** (52.7 h per ns) |

Since 2026-11-29 (XLA command buffers, fp32 polarization pair kernels with fp64 sums, strided
pair order; §4.44–4.45; NVT, runs alternated): `md-input` 5.1 ms/step classical and 15.5–16.8
polarizable, `md-input3` production settings with the long-range term **68.4** (38.0 h per ns).

On a Colab L4 the production settings without the long-range term ran at
81 ms/step (44.9 h per ns; the notebook's cell 12 benchmark, 2026-11-20,
recorded in PROJECT_STATUS.md, P6-1). The L4 has not been timed with the term
on.

The old Fortran code ran `md-input3` at about 225 ms/step on 40 MPI ranks. The
laptop GPU switches between two clock states (up to ±50 %), so compare only
runs made back to back. The V100 numbers quoted before 2026-11-17 (9.2 ms/step
classical, 56 polarizable) came from the earlier engine; §7 keeps them as
history.

The 2026-11-16 release also changes two defaults for energy conservation
(§4.8, §4.14): SHAKE tolerance 1e-12 (the reference's 1e-6 makes the total
energy ring by ±4 kcal/mol every other step) and the k-space charge–dipole
polarization force, which the reference omits. Two later defaults also depart
from the reference: Thole damping of the lone-pair fields (`--lp-damping`, §4.31)
and, in slab runs, the long-range dipole–dipole term (`--dipole-lr`, §4.34). Since
2026-11-29 the k-space sum is smooth PME in bulk too (§4.47), not the reference's
explicit-k sum with the input's kmax (`--kspace explicit`).
`--reference-parity` restores the reference behaviour; §4.19 lists everything it
switches.

In development (not in this tree): hybrid PFF/MLIP regions, coupled
electron–ion transport.

---

## 2. Repository layout

```
GOMD/
├── gomd/                          # the engine (import root: python -m gomd.main_scan)
│   ├── main_scan.py               # driver — THE one you run
│   ├── mlip_md.py                 # MLIP-only MD on lone-pair-free systems from extended XYZ (§4.22)
│   ├── integrator_scan.py         # MD step (pre_force / force / post_force) + lax.scan runner
│   ├── thermostat.py              # Nose–Hoover chain (NVT), port of the reference
│   ├── virial.py                  # molecular virial, pressure, dispersion tail, molecular scaling (§4.40)
│   ├── barostat.py                # C-rescale barostat for NPT (§4.41)
│   ├── electrodes.py              # electrode selection, graphene snapping, slab box (§4.23)
│   ├── cpm.py                     # constant-potential electrode charges (§4.26–4.29)
│   ├── poisson.py                 # laterally averaged charge density, field and potential along z (§4.28)
│   ├── profiles_io.py             # time-averaged profile sums -> _profiles.npz / _poisson.csv / _density.csv (§4.30)
│   ├── species.py                 # molecules and species of a loaded system (§4.30)
│   ├── selftest.py                # python -m gomd.selftest: forces vs autodiff, NHC + torsion vs reference, k-space, MLIP plumbing
│   ├── profile_step.py            # python -m gomd.profile_step: per-phase GPU timing, stale-list check, SCF solvers
│   ├── tools/
│   │   ├── merge_segments.py      # join restart segments of one electrode run (§4.30)
│   │   ├── felt_field.py          # which field the induced dipoles feel (§4.32)
│   │   ├── edl_check.py           # progress check of an electrode run against a reference (§4.37)
│   │   └── npt_stats.py           # <P>, <V>, density, compressibility of an NPT run (§4.41)
│   ├── tests/                     # check and benchmark scripts (docs/testing-and-performance.md lists them)
│   ├── mlip/
│   │   ├── client.py              # MLIPProvider: x -> (E kcal/mol, F kcal/mol/Å), starts the server
│   │   ├── server.py              # standalone MLIP process (UMA via fairchem, or mock); numpy only
│   │   ├── elements.py            # atomic numbers from force-field masses
│   │   └── compare.py             # PFF vs MLIP agreement metrics -> CSV
│   ├── forces/
│   │   ├── neighbor.py            # host cell-list neighbor pairs (setup only: sizes capacity)
│   │   ├── neighbor_ondevice.py   # on-device neighbor build, fixed-capacity padded pairs
│   │   ├── pair_splined.py        # splined vdW + real-space electrostatics (fp64 / fp32)
│   │   ├── pair_splined_segsum.py # fp32 pair kernel with segment_sum scatter (default)
│   │   ├── bonded.py              # bonds / bends / torsions / impropers
│   │   ├── ewald.py               # explicit-k reciprocal + self + exclusion correction
│   │   ├── recip_shared.py        # one shared k-space pass for energy, forces and the SCF field (§4.7b)
│   │   ├── pme.py                 # smooth PME for charges and (P7) dipoles (§4.25, §4.34)
│   │   ├── ewald2d_ref.py         # numpy slab-Ewald and dipolar-Ewald references (§4.24, §4.33)
│   │   ├── slab_dispersion.py     # long-range dispersion correction for the slab (§4.29)
│   │   ├── dummy.py               # lone-pair placement + force redistribution
│   │   ├── all_forces.py          # classical force field: sums the terms above
│   │   ├── polarization.py        # SCF solver, polarization energy, main induced force
│   │   ├── pol_field.py           # charge electric field that drives the SCF
│   │   ├── pol_corrections.py     # exclusion + 1-4 induced-force corrections
│   │   └── polarization_full.py   # full polarizable term: field → SCF → energy → forces
│   ├── constraints/
│   │   └── shake.py               # Jacobi SHAKE (lax.while_loop)
│   └── io/
│       ├── assembly_loader.py     # numpy → JAX boundary: one-time reference setup
│       ├── restart.py             # restart input directories (§4.21)
│       ├── trajectory.py          # DCD + PDB trajectory output and reader (§4.30)
│       ├── xyz.py                 # extended XYZ for MLIP systems
│       ├── make_lp_free.py        # lone-pair-free copy of a system (§4.22)
│       └── make_subsystem.py      # smaller MLIP test systems of complete molecules (§4.22)
├── pkg/                           # reference Python package (20 modules) — ground truth + setup
├── md-input/                      # ff.dat, coords.inp, connectivity.dat, mdrun.params
├── md-input2/                     # system.xyz, sphere_2000.xyz: lone-pair-free systems for MLIP runs (§4.22)
├── md-input3/                     # graphite | Zn²⁺ electrolyte | graphite cell, + params.h (§4.23)
├── md-output/                     # logs are written here
├── tools/wsl_run.sh               # run GOMD in WSL from Git Bash (mirrors the tree into ~/gomd_run)
├── run_scan_md.slurm              # SLURM script (classical or polarizable)
├── GOMD_colab.ipynb               # Google Colab runner (Drive: My Drive/GOMD/code/GOMD)
├── README.md                      # user-facing overview, links to docs/
├── docs/                          # user-facing feature pages (getting started, engine, polarization, electrostatics, constant potential, tools, MLIP, testing)
├── GOMD_DOCUMENTATION.md          # this file
└── PROJECT_STATUS.md              # done / open tracker and change log
```

`gomd/` depends on `pkg/` at setup time only: `assembly_loader` runs the
reference parsers and `setup_system` once, then everything per-step is pure JAX
(or, for the MLIP, a separate process). `gomd/mlip/server.py` imports nothing
from `gomd` and runs from any Python that has numpy (plus fairchem for UMA).

---

## 3. Design principles (why it's built this way)

1. **Own every layer.** External libraries only for primitives that the
   science never touches (FFT, low-level GPU ops). DMFF / jax-md are rejected
   as functional dependencies because roadmap step 3 requires surgically
   replacing the SCF with ML — you cannot swap code you do not own.
2. **Validate bit-for-bit against the reference.** Every component is checked
   against the Python/Fortran reference on the real 8,716-site system. The bar
   is machine-precision agreement (or, where an algorithm legitimately differs
   like Jacobi-vs-Gauss-Seidel SHAKE, the same physical invariant).
3. **Clean numpy→JAX boundary at the loader.** All one-time setup (parsing,
   spline-coefficient construction, connectivity, constraints, polarization
   arrays) runs once in the reference (numpy) and is extracted as JAX-ready
   arrays. The per-step evaluation is pure JAX, jit'd, on GPU.
4. **The SCF is a swappable pure function.** `solve_scf(field, pair_factors,
   alpha) -> dipoles`, wrapped by `make_polarization_fn`, is the exact seam
   where ML will later replace physics.
5. **Profile before optimizing.** Twice the documented bottleneck was not the
   real one (§7, §10).

---

## 4. Implementation specifics — per module

Conventions throughout: positions are `(nat, 3)` row-major (the reference uses
`(3, nat)`; converted once at load). The classical kernels use the minimum
image `d - box*round(d/box)` (orthorhombic box); the polarization kernels use
the reference's single conditional shift (`d -= sign(d)*box` where
`|d| > box/2`), which agrees inside the cutoff but matches the reference form
exactly. Forces are scatter-summed, so pair ordering is irrelevant.

### 4.1 `io/assembly_loader.py` — the numpy→JAX boundary
- `load_m2_system(input_dir, ref_pkg_dir)`: adds `ref_pkg_dir` to `sys.path`,
  `chdir`s into `input_dir`, runs the reference `load_simulation` +
  `setup_system` ONCE, then extracts JAX-ready arrays: positions/velocities/
  masses, per-atom charges, spline tables (+ moved-axis `coefft_m`),
  connectivity, exclusions (set + directed qq list), Ewald params, constraints,
  dummy connectivity.
- **`pol_data`** (M3): per-atom polarizability, Thole `c1`, `arf`, `rtaper`,
  `tauden`, `tolpol`, half-box `el`, directed 1-4 and exclusion pair lists,
  `lredQ_mu14` / `redQmufactor`, `lredonefour` / `redfactor`. `None` for a
  non-polarizable force field.
- **`ensemble`** (M5): NVE/NVT/NPT flags, `Tset`, chain length `nnos`,
  `qfreq` (OmegaQ), `ndof` (3·natreal − nconst = 15,192 here), `natreal`,
  `multibig`, and the thermostat restart state (`xlogs`, `vlogs`, `glogs`)
  read from `coords.inp`. `atom_labels` per force-field type.
- Both directories are resolved to absolute paths up front (the reference
  `load_simulation` also `chdir`s).

### 4.2 `forces/neighbor.py` — host neighbor list (setup only)
- Cell list: `ncell = floor(box/(rcut+skin))` cells per dim, 14-entry
  half-stencil, brute-force fallback below 3 cells/dim. OrderedSparse
  `(idx_i, idx_j)` with `i < j`, exclusions removed.
- **Used once** in `main_scan` to size the fixed pair capacity (1.25× the first
  build). All rebuilds during MD happen on device (§4.3).
- Validation: bit-identical to the reference — 2,635,583 pairs at rcut 12 Å,
  20,952 exclusions.
- Cost: **~4.5 s** on the host for this box. It only yields 3×3×3 cells at
  rlist 13 Å, so it is near all-pairs work in Python. (Older docs said ~150 ms;
  that was wrong and hid the real bottleneck — §7.)

### 4.3 `forces/neighbor_ondevice.py` — on-device neighbor build (M4)
- `build_neighbor_ondevice_count(x, box, rlist2, excl_flat, nat, capacity,
  tile=512) → (idx_i, idx_j, count)` works in two passes (2026-11-17):
  1. All-pairs r² in fp32, tiled over rows (`lax.fori_loop`). Every candidate
     inside rlist is compacted into the list in (i, j) order. Rejected
     candidates (about 95% of the 76 M) go to an out-of-range slot with
     `mode='drop'`.
  2. Exclusions are removed once, by `searchsorted` over the ~3.4 M compacted
     keys rather than all 76 M, and the list is compacted again. Real pairs
     come first; the padding is `(0,0)`.

  Keys `i*nat + j` are int32 when nat² < 2³¹.
- **Speed:** 16 ms on the RTX 5070, down from 186 ms. The old one-pass build
  sent every rejected candidate to one dummy slot, which serialized the
  scatter, and it searched exclusions with int64 keys over all candidates.
  The output is element-for-element identical to the old build
  (`python -m gomd.tests.bench_neighbor`).
- For this box all-pairs is the right primitive (~76 M distances) and needs no
  host↔device traffic.
- **Validation:** the same pair set as the host cell-list build, except pairs
  within fp32 rounding of rlist. On `coords.inp` that is one pair, 9e-7 Å
  outside 13 Å. Such pairs lie in the skin and every kernel masks them by
  rcut. The earlier claim of a "bit-identical" pair set was off by exactly
  this one pair. Self-test check 7 runs this comparison.
- `tile`: 512 by default; a larger GPU (V100, A100) may gain from 1024–2048.
- With rcut 12 Å + skin 1 Å the list holds 3,354,520 pairs; capacity
  4,193,150.
- **Validity checks (2026-11-17)** — written, not yet run on a GPU:
  - `build_neighbor_ondevice_count` also returns the true pair count;
    count > capacity is an overflow.
  - `count_pairs_within(x, i, j, box, rcut²)` counts the listed pairs inside
    rcut. At a rebuild, count(fresh) − count(stale) at the same positions is
    exactly the number of interacting pairs the stale list was missing.
  - The MD loop rebuilds on the `--rebuild-every` schedule and whenever a site
    has drifted more than skin/2 − 0.01 Å since the last build (§4.15).

### 4.4 `forces/pair_splined.py` — splined non-bonded
- **Physics:** APPLE&P short-range = exp-6 / 12-6 vdW + erfc-damped real-space
  electrostatics, pre-tabulated by the reference as **quintic splines in
  z = r²**.
- **Per pair:** z = r² (min image), clamp to the spline domain, piece index
  `ipiece = floor((z - zs0)*deltainv) + 1`, gather the 6 coefficients via
  `coefft_m[ipiece, itypee]` (`itypee = typee[type_i, type_j]`), Horner
  evaluation of energy and force, scatter `f_i += ff*dx`, `f_j -= ff*dx`.
- **Table layout:** reference `(6, npiece, ninter)` moved to
  `(npiece, ninter, 6)` so one gather yields all six coefficients.
- **Mask:** `in_cut = (z <= rcut2) & (idx_i != idx_j)` removes skin and padded
  pairs.
- Holds the fp64 kernel and an fp32 `.at[].add` variant; the driver uses the
  segsum kernel (§4.5).
- Validation: energy 1.5e-10, forces 1.3e-13 (fp64).

### 4.5 `forces/pair_splined_segsum.py` — default pair kernel (M4)
- fp32 end to end (positions, box, tables, distances, spline evaluation,
  reduction); returns fp64 energy and forces.
- **`jax.ops.segment_sum`** over the concatenated `(+fvec on i, −fvec on j)`
  replaces two contended atomic `.at[].add` scatters.
- Validation: segment_sum vs `.at[].add` force difference **0.0**; fp32 vs fp64
  energy rel 1.6e-7, force rel 3.3e-6.

### 4.6 `forces/bonded.py` — bonded terms
- **Bonds:** `E = ½k(r−r0)²`; vmap over `bonds (3, nbond)`.
- **Bends:** `E = ½k(θ−θ0)²`; analytic dcosθ/dr; θ0 degrees → radians.
- **Torsions:** dihedral φ from m = r_ij×r_jk, n = r_jk×r_kl, sign from the
  triple product `−r_ij·n` (IUPAC convention, matching the derivative
  formulas); Fourier series `V0 − Σ ½Vₙcos(nφ)` bounded by a static
  `max_terms`; forces via dφ/dr on all four atoms, with the j/k coefficients
  written for r_kj = x_k − x_j (hence `a = −r_ij·r_jk/|r_jk|²`,
  `b = −r_jk·r_kl/|r_jk|²`).
- **Impropers:** ported; `ndeforms = 0` on this system.
- Validation: bond E 9e-16 / F 4e-12; bend exact / F 2e-13; torsion E 3e-13.
  Torsion F vs −∇E (autodiff) 5.6e-12 and vs the fixed reference 3.9e-14.
  Before 2026-11-09 both GOMD and the reference had two sign errors in the
  torsion force (it matched the buggy reference to 1e-10); that bug drove the
  NVE energy drift (§6).

### 4.7 `forces/ewald.py` — reciprocal electrostatics
- **Explicit-k Ewald** (not FFT-PME), to match the reference exactly:
  half-space k-vectors within the spherical cutoff (klimit 7 → 709 vectors).
- Structure factor `S(k)=Σ qᵢ exp(ik·rᵢ)` as `(nat × nk)` cos/sin; energy
  `Σ |S(k)|²·akvec`; forces `Σ akvec·(cossum·sin − sinsum·cos)·h`.
- Self-energy `COULOMB·α·Σqᵢ²/√π`; exclusion correction removes the erf field
  for bonded pairs.
- **COULOMB_CONST = 332.08** (the reference value, not 332.0716 — the wrong one
  gave a ~0.4 kcal/mol self-energy error).
- Validation: reciprocal E 3e-14 / F 4e-14; self 5e-10; correction 4e-12.

### 4.7b `forces/recip_shared.py` — one shared k-space pass (2026-11-17)
- `make_recip(box, q, kx, ky, kz, alpha)` returns `tables(x)`, `energy(rt)`,
  `force(rt)` and `qmu_grad(rt, μ)`.
- `tables` builds cos/sin(k·r) (nat × nk), the structure factors C_k and S_k,
  and the reciprocal field, once per step. The integrator passes them (`rt`)
  to the classical term and to the polarization function.
- The table is factorized per axis: exp(ik·r) = exp(ik_x t_x) exp(ik_y t_y)
  exp(ik_z t_z), with t = 2πr/L. That is 8 + 15 + 15 cos/sin per site instead
  of 709, plus two complex multiplies per (site, k).
- **Classical:** the force is COULOMB · q_i times the field (the same
  prefactors), and the energy comes from C_k² + S_k².
- **k-space Q–μ force**, in closed form at fixed μ, with m_lk = μ_l·h_k,
  A_k = Σ m_ik sin_ik and B_k = Σ m_ik cos_ik:
  - dW/dr_l = q_l Σ_k P_k h_k (−A_k sin_lk − B_k cos_lk)
    + Σ_k P_k h_k m_lk (C_k cos_lk + S_k sin_lk).
  - This replaced `jax.grad` through the field pass.
- **Validation** (self-test check 8, `gomd/tests/bench_recip.py`): against
  `ewald.reciprocal_energy_force`, `pol_field._recip_field` and autodiff,
  within 1e-14 relative.
- **Speed:** timed alone, 6.0 instead of 16.0 ms for the three separate
  passes. The fused MD step barely changed (27.8 → 27.6 ms), because XLA
  already shared that work inside one jit'd program.

### 4.8 `constraints/shake.py` — SHAKE
- The reference is sequential (Gauss-Seidel). GOMD is **Jacobi**: all 7,008
  constraints compute corrections from the same start-of-iteration positions,
  then scatter-add at once, inside `lax.while_loop`. Converges when
  `mean((d²−|r|²)²) ≤ tol`.
- Both reach the same constraint surface; trajectories track the reference but
  are not bit-identical step to step.
- **Tolerance.** `mdrun.params` says 1e-4, but the reference never copies that
  value into `constraints.tol` and uses its dataclass default 1e-6. At 1e-6
  the Jacobi loop stops after ~2 sweeps with bond errors up to 3e-4 Å (rms
  4e-5 Å). The next predictor-corrector removes them, and the SHAKE-combined
  force rings with period two steps: its alternating part is ~20 kcal/mol/Å
  on the heavy atoms (the physical force's is ~0.1). PE, and so TE, alternate
  by ±4 kcal/mol, in GOMD and in the reference alike. Printing every 10 steps
  hid it. At 1e-12 (~11 sweeps, bond errors 2e-6 Å) the ringing is gone. GOMD
  now defaults to **1e-12**; `--shake-tol` sets it, `--reference-parity` uses
  1e-6.

### 4.9 `forces/dummy.py` — lone-pair virtual sites
- **Placement:** `rid = −bb·(r_ij+aa·r_jk)/|r_ij+aa·r_jk| + cc·(r_ij×r_ik)/|r_ij×r_ik|`,
  `x_dummy = x_iat + rid` (LpGeomType ≤ 2; all 1,316 sites here).
- **Force redistribution:** the force on each site is pushed onto its three
  parents through the chain rule of the placement formula, then zeroed.
- Validation: placement 7e-15, redistribution 9e-16.

### 4.10 `forces/all_forces.py` — classical force field
- `compute_all_forces(x, D, idx_i, idx_j, kx, ky, kz, ewself)` sums splined pair
  + bonded + reciprocal − self + exclusion correction:
  `PE = E_bond + E_bend + E_tort + E_vdw + E_realelec + E_recip − E_self + E_corr`.
- Kernel choice: `D['use_segsum_pair']` (set by the driver) → §4.5;
  `D['use_fp32_pair']` → fp32 `.at[].add`; otherwise fp64.

### 4.11 `forces/polarization.py` — SCF, energy, main induced force
- **`solve_scf(Efield, alpha, pairs, factors, mu_init, arf, tolpol, nat,
  max_iter, min_iter=0)`** — `lax.while_loop`; each iteration contracts the
  dipole-dipole tensor over pairs with **Thole damping**
  (λ3 = 1−exp(−c1r³), λ5 = 1−exp(−c1r³)(1+c1r³)) and the tau taper, then
  `μ_i = α_i·(E + T·μ + arf·μ_i)`; converged when `max|Δμ|² ≤ tolpol` (and at
  least `min_iter` iterations).
- **`town_product`** is one T·μ product: a gather over pairs plus two
  `.at[].add` scatters. The Jacobi SCF calls it once per iteration; it is the
  old inner function, moved out.
- **Padding (2026-11-17):** padded `(0,0)` slots now scatter to a dropped
  index (`mode='drop'`) instead of adding zeros into atom 0. That contention
  serialized every pair scatter, here and in `pol_forces`,
  `_field_pairs_tab` and the classical pair kernels. The product went from
  6.8 to 3.6 ms on the RTX 5070; the arithmetic is unchanged.
- **`solve_scf_pcg`** (2026-11-17; the default since its 2,000-step NVE
  check, §5) is a preconditioned conjugate gradient.
  - It solves A·μ = E with A = diag(1/α − arf) − T, restricted to sites with
    α > 0. T is symmetric, so A is SPD when there is no polarization
    catastrophe.
  - Preconditioner: 1/A_ii.
  - Stopping test: max|α_i·r_i|² ≤ tolpol on the current residual r = E − A·μ.
    That is the size of the next Jacobi step, so the number means the same as
    the Jacobi `tolpol`. Because it measures the equation itself, a warm start
    is safe.
  - μ_init=None is a cold start and skips the product A·0.
  - Returns (μ, niter, r). niter is the number of T·μ products, as for Jacobi.
  - If p·A·p ≤ 0 (no longer positive definite: a polarization catastrophe or
    a CG breakdown), it stops at once and reports niter = max_iter. The
    driver then warns that the SCF is unconverged.
  - Energy: CG minimizes U = ½μ·A·μ − E·μ, and U = −½E·μ − ½μ·r. This equals
    the reference −½E·μ at convergence, with a second-order error before it.
    The PCG path logs U.
- **`pol_energy`** = `−½·COULOMB·Σ E·μ`.
- **`pol_forces`** — dipole-dipole + charge-dipole gradients over pairs.
  Optional per-pair charge overrides let the caller zero skin and padded
  pairs (§4.14).
  - erfc(αr) and exp(−α²r²) come from the reference's 16,384-knot tables,
    the same ones the SCF field and the reference `compute_pol_forces` use
    (`erfc_tab`/`exp_tab`/`dx_inv`, passed by `polarization_full`).
  - Before 2026-11-17 GOMD used exact fp64 erfc. The two differ by
    ≤ 2.7e-7 kcal/mol/Å, but exact fp64 erfc made this the most expensive
    kernel of the step.
- `pack_pairs` precomputes per-pair factors for a fixed pair list.
- `charge_field_realspace` is the **legacy, incomplete** real-space field (it
  lacks the 1-4 fold-in and is ~23% off). Superseded by `pol_field.py`; not
  used by the engine.
- System specifics: arf = 0, tau = 1 everywhere (rtaper 14.5 > ro 12).

### 4.12 `forces/pol_field.py` — SCF charge field (M3)
The reference builds the field that drives the SCF in four parts; all are here:

| Part | Reference | GOMD |
|------|-----------|------|
| real-space field + 1-4 Q-μ fold-in (tabulated erfc, rcut mask) | `compute_charge_efield_and_pairs` | `_field_pairs_tab` |
| reciprocal-space field (no COULOMB factor) | `compute_recip_efield` | `_recip_field` |
| exclusion field correction (erf, ½) | `_apply_elfown_correction` | `_field_correction` |
| 1-4 Q-μ field correction | `_apply_elfown_14_correction` | `_field_correction` |

- Erfc/exp tables match `ewald_tables.py` (16,384 knots on [0, 6], linear
  interpolation); the corrections use the A&S erfc polynomial, as the
  reference does.
- Validation: total field **1.4e-15**.

### 4.13 `forces/pol_corrections.py` — induced-force corrections (M3)
- Phase 6 `qmu_exclusion_correction` — erf charge-dipole correction over
  excluded pairs (½).
- Phase 7 `qmu_14_correction` — the `lredQ_mu14` branch (active here,
  factor 0.8). The `lredonefour` branch is off on this system and not ported.
- Phase 8 (`recipQmu`, the k-space charge–dipole force) is a TODO in the
  reference and missing from its forces. GOMD now adds it in
  `polarization_full.py` (§4.14).
- Validation: phase 6 2.6e-14, phase 7 5.8e-16.

### 4.14 `forces/polarization_full.py` — full polarizable term (M3)
- `make_polarization_fn(D, kx, ky, kz, scf_max_iter=50, scf_min_iter=0,
  recip_qmu_force=True, solver='jacobi'|'pcg')` returns jit'd
  `compute_polarization(x, idx_i, idx_j, mu_init=None) → (E_pol, f_pol, μ,
  {'niter'})`. The stages are: pair geometry → field (§4.12) → SCF → energy →
  forces (main + phases 6, 7 + k-space Q–μ) × COULOMB.
- `make_polarization_parts(...)` returns each stage as its own function
  (`geometry`, `field`, `field_parts`, `town`, `scf`, `energy`, `forces`,
  `force_parts`, `compute`), so the profiler can time them one by one. The
  arithmetic and its order are the same as before the split.
- Takes the **same rcut+skin, padded** pairs as the classical kernels. Skin and
  padded pairs are masked out of the field, the SCF factors and — through
  zeroed charges and displacements — the main induced force. (Without that
  mask the skin pairs gave a force error of ~4.6e4 relative.)
- Validation (positions in, everything self-contained): dipoles 2.8e-15,
  E_pol −7025.987542 (diff 1.2e-11), total induced force 8.0e-9 (with
  `recip_qmu_force=False`, the reference's forces).
- **k-space charge–dipole force** (`recip_qmu_force=True`, default). E_pol
  contains the reciprocal-space charge field, so −dE_pol/dx contains
  `COULOMB·∂/∂x[Σᵢ μᵢ·E0_recip,i(x)]` at fixed μ (E_pol is stationary in μ at
  the SCF solution). The reference leaves this term out. It is computed
  exactly with `jax.grad` of `_recip_field` with μ held fixed. On this system
  it has rms 0.19 and max 3.2 kcal/mol/Å, and its power at t = 0 is
  −0.095 kcal/mol/fs. That accounts for the +0.12 kcal/mol/fs NVE drift of the
  polarizable runs (§5). `--reference-pol-forces` drops it again.
- **SCF tolerance.** `tolpol` 1e-4 (`mdrun.params`) stops the cold-start
  Jacobi SCF after 4 iterations. E_pol is then 19 kcal/mol from converged:
  initial PE −3611.537 at 1e-4, −3631.319 at 1e-6, −3630.603 at 1e-10 (12
  iterations, matching the reference's −3630.602 at the same tolerance). The
  driver warns when tolpol > 1e-6. `--tolpol` overrides the file.

### 4.15 `integrator_scan.py` — the MD step (M4, M5)
`make_md_step(Dj, ..., polarization_fn=None, nhc_params=None, natreal=None,
shake_max_iter=100)` returns the step as pieces that share one arithmetic:

- `pre_force(S)`: [NHC half step] → first half kick
  `v += ½dt·(41.84·massinv)·f` → drift `x += v·dt·1e-5` + PBC wrap → SHAKE of
  the drifted positions with bond vectors from the pre-drift positions
  (reference `velocity_verlet_step`).
- `force_fn(x, idx_i, idx_j, mu_init)`: place lone-pair sites → classical PFF
  (+ polarization) → redistribute site forces.
- `post_force(S, x, pe, f)`: SHAKE predictor-corrector
  `x2 = x + 1e-5·dt·v + 1e-5·dt²·f/m`, constrained against the **post-drift**
  x, combined force `f = (x2c − x − 1e-5·dt·v)·m/(41.84e-5·dt²)` → second half
  kick → [NHC half step → COM-velocity removal] → KE, H_ext.
- `scan_body`, all on device:
  1. a scheduled neighbor rebuild (`lax.cond`) at the start of the step when
     `step % rebuild_every == 0`, as before;
  2. `pre_force`;
  3. a drift rebuild when any site of the force-evaluation configuration
     (after the drift, lone pairs placed) is more than skin/2 − 0.01 Å from
     its position at the last build. That test is exact for any dt; the
     0.01 Å only absorbs fp32 rounding in the build;
  4. the force and `post_force`.

  `make_runner` runs it in `lax.scan` for a fixed chunk length.

`S = {x, v, f, nhc, step}`. The scan carry, built with `init_carry`, adds:
- the pairs and the positions they were built at (`x_nb`);
- neighbor statistics `nb`: rebuilds, rebuilds on drift alone, overflows,
  maximum missed pairs, maximum pair count, peak drift;
- the dipole history (μ1, μ2, μ3);
- the last physical PE and force (`pe`, `fphys`), so an MLIP evaluated
  alongside is compared with exactly the force the integrator used.

The per-step output adds `scf_it` (T·μ products), `rebuilt` and `ncut`.

**Per-step rcut compaction** (`cut_capacity`, driver `--cut-capacity 1.10`,
2026-11-17):
- `force_fn` first runs `neighbor_ondevice.compact_pairs`. That cuts the
  rlist pairs to those inside rcut + 0.05 Å (fp32 test), in list order, into
  `cut_capacity` slots padded with `(0,0)`.
- The classical pair kernel and every polarization pair kernel run on this
  list: 2.94 M slots instead of 4.19 M.
- The margin keeps every pair either kernel's own rcut test (fp32
  round-based, fp64 single-shift) could accept.
- `ncut > cut_capacity` stops the run.
- It costs 1.3 ms per step and took the 2,000-step NVE step from 32.9 to
  27.8 ms (§7).

For MLIP propagation the driver calls `jit(pre_force)`, the MLIP, then
`jit(post_force)` per step.

[...] = NVT only. This is the reference `_vanilla_vv_step` plus the COM
removal of its `run_simulation`. SHAKE after the drift is applied in NVE as
well, as in the reference. Once the trajectory is on the constraints the
predictor-corrector already lands the drift there and the loop exits
immediately. With the reference's 1e-6 tolerance it is a no-op even on step 1,
so NVE at `--reference-parity` is bit-identical to the Nov 9 engine.

- `use_aspc` (`--scf-guess predict`, the default with PCG): the SCF is
  warm-started from 3(μ1 − μ2) + μ3, with all three slots seeded with μ0.
  At tolpol 1e-8 that averages 2.3 T·μ products per step.
  `--scf-guess cold` starts from μ = 0 each step, which the Jacobi solver
  needs (§6).
- NPT (2026-11-28): the C-rescale barostat move sits between the drift and the
  force evaluation (§4.41).

### 4.16 `thermostat.py` — Nose–Hoover chain (M5)
- Port of the reference `init_thermostat` / `init_integration` /
  `nhc_integrate`: MTK chains, 5 × 5 Yoshida–Suzuki factorization, a half step
  before and after velocity Verlet, chain masses Q₁ = gNkT/ω², Qᵢ = kT/ω²
  (ω = OmegaQ), gNkT = ndof·k·Tset. The chain length is static, so its loops
  unroll at trace time.
- The initial chain state comes from `coords.inp` (restart).
- Logged: `T = 2KE/(ndof·k)` and the conserved energy
  `H_ext = KE + PE + Σ ½Qᵢvᵢ² + gNkT·ξ₁ + kT·Σᵢ₌₂ ξᵢ`, which the reference
  never reports.
- Left out on purpose: the reference's clamping of exp() arguments to ±700,
  chain-velocity reset on NaN, and velocity-scale clipping to [0.1, 10].
  These guards never fire in a healthy run and silently corrupt the dynamics
  when they do; a blow-up shows in H_ext instead.
- Validation: half step vs the reference, chain lengths 1 and 3, four
  successive half steps: v 1e-15, ξ 6e-16, v_ξ 6e-15, G_ξ 1.4e-14 relative.

### 4.17 `mlip/` — ML interatomic potentials (M5)
- **Process split.** `MLIPProvider.start(...)` launches `mlip/server.py` as
  its own process (`python -I`), optionally from another Python
  (`--mlip-python`, e.g. a venv with fairchem). PyTorch and JAX never share a
  process, CUDA context or memory pool, and fairchem can pin its own
  torch / numpy (fairchem-core 2.25 needs torch ~= 2.13 and numpy < 2.5).
- **Protocol.** Length-prefixed JSON header + raw float64 blob over
  stdin/stdout: `init` (atomic numbers, cell, pbc, charge, spin, positions),
  `eval` (positions → energy + forces), `quit`. Library prints to fd 1 are
  redirected to stderr so they cannot corrupt the channel. Errors come back
  with their traceback and are raised as `MLIPServerError`.
- **UMA backend.** `fairchem.core.pretrained_mlip.get_predict_unit(model,
  inference_settings, device)` + `FAIRChemCalculator(predictor,
  task_name)`. One persistent `ase.Atoms` (pbc, cell = diag(box),
  `info = {charge, spin}`), positions updated per call. Models: `uma-s-1p2p1`
  (default), `uma-s-1p2`, `uma-s-1p1`, `uma-m-1p1`, or a checkpoint path.
  Tasks: `omol` (default), `omc`, `omat`, `odac`, `oc20`.
- **Settings.** Any fairchem preset name works: in 2.26 `default` (= nitro,
  TF32), `high-precision` (FP32, compiled), `batch`, ….
- **GOMD's own settings:** `lowmem` is FP32 with activation checkpointing on,
  merged MOLE experts and no compilation; `lowmem-fp64` is the same in
  float64.
  - Both presets above turn checkpointing off. On 7,400 atoms they needed
    more than 21 GB (L4) and more than 37 GB (A100-40) for one force
    evaluation.
  - float64 removes the fp32 resolution limit on omol's absolute energy,
    about 25 kcal/mol at 2×10⁸ kcal/mol.
- The server sets `MPLBACKEND=Agg` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Cache the model on local disk, not on Drive. huggingface_hub's cache uses
  symbolic links, which Drive stores as small text files (2026-11-18).
- **Mock backend.** Harmonic springs (10 eV/Å²) over all pairs closer than
  1.9 Å in the first frame. It is conservative and numpy-only, for testing the
  path without fairchem.
- **Units and sites.** Only real atoms are sent (elements from the
  force-field masses, `elements.py`), so lone-pair sites get zero force. eV →
  kcal/mol × 23.0605 (96.48533212/4.184). The default charge is the rounded
  sum of PFF charges (0 here), with spin multiplicity 1.
- **Comparison** (`compare.py`), real atoms only, one CSV row per sample:
  - E_pff, E_mlip, and `dE_shift` = (E_mlip − E_pff) minus its value at the
    first sample (the two zeros are unrelated), also per atom.
  - Force RMSE, MAE, max per-atom |ΔF|, relative error ‖ΔF‖/‖F_pff‖, global
    cosine, rms of each force, and RMSE per element.
  - F_pff is the physical force after lone-pair redistribution, not the
    SHAKE-combined one.

### 4.18 `selftest.py`
`python -m gomd.selftest --input-dir ./md-input --ref-dir ./pkg` (CPU by
default; `--gpu` uses the JAX default backend) builds its reference from
`pkg/` on the fly and checks:
1. every classical force term against −∇E (autodiff);
2. lone-pair redistribution against the chain rule;
3. torsion against the reference;
4. the NHC half step against the reference;
5. the mock MLIP server round trip against finite differences;
6. (2026-11-17, polarizable systems) two SCF checks:
   - PCG and Jacobi give the same dipoles at a tight tolerance;
   - PCG, warm-started from a 1%-biased guess, comes back to the converged
     energy at tolpol 1e-8. The Jacobi result from the same guess is printed
     for contrast. `--skip-pol` skips both;
7. the on-device neighbor build against the host cell-list build: same pairs
   (except those within fp32 rounding of rlist), (i, j) order, `(0,0)`
   padding;
8. the shared k-space pass (`recip_shared`, §4.7b) against the separate
   passes: classical reciprocal energy and force, the SCF field, and the
   k-space Q–μ force in closed form against autodiff (relative 1e-10);
   - 8b. smooth PME (spacing 1 Å, order 8) against a converged explicit-k
     sum with kmax 14/14/14 (relative 1e-5);
   - 8c. (2026-11-28, task 4 N3) PME at a traced, changed box against a pass
     built for that box (relative 1e-12);
9. (2026-11-28, task 4 N1) the molecular virial against central differences
   of the classical PE under molecular scaling, and its reciprocal term under
   affine scaling against the reference's analytic Ewald tensor;
10. (2026-11-28, task 4 N2) the barostat's molecular scaling (rigid molecules,
    centres of mass and K_com scaled) and the C-rescale step on a toy with a
    known NPT distribution.

The run prints 20 results (8c added in N3); `md-output/test_selftest_n3.txt` records 20/20 in
104 s beside a GPU run (19/19 in
81 s in N2; 15/15 in 93 s before task 4). `--skip-mlip` skips the MLIP round trip. Exit code 0
only if every check passes.

### 4.19 `main_scan.py` — the driver
Loads via the assembly loader, resolves the ensemble, builds k-vectors and
self-energy, sizes the pair capacity from one host build, builds the
polarization function if `--polarizable`, starts the MLIP server if `--mlip`,
then runs the trajectory. PFF propagation runs in `lax.scan` chunks of
gcd(`--print-every`, `--compare-every`, and `--traj-every` when set) steps; the
first chunk is a discarded warm-up compile. MLIP propagation runs one host round
trip per step. A SIGINT takes effect only when the running chunk returns, and
then no final restart or profiles are written; stop a long run right after a
restart write (§4.37). The full user-facing option reference is
`docs/md-engine.md`.

| Flag | Default | Meaning |
|------|---------|---------|
| `--input-dir`, `--ref-dir` (required) | | inputs; reference package |
| `--steps`, `--print-every`, `--rebuild-every` | 200, 50, 100 | rebuild-every = scheduled interval, 0 = only on drift |
| `--dt` | `mdrun.params` | time step, fs |
| `--skin`, `--nb-capacity` | 1.0 Å, 1.25 | rlist − rcut; pair capacity as a multiple of the first build |
| `--cut-capacity` | 1.10 | per-step list of pairs inside rcut + 0.05 Å, as a multiple of the first count; 0 = off |
| `--restart-dir`, `--restart-every` | `<out without its extension>_restart`, 0 | restart input directory, written at the end (and every N steps); `none` disables (§4.21) |
| `--no-drift-rebuild` | off | no drift trigger; the log reports pairs a stale list missed |
| `--polarizable` | off | full induced-dipole force field |
| `--ensemble auto\|nve\|nvt\|npt` | auto | auto = `mdrun.params`; npt = NHC + C-rescale, bulk runs (§4.41) |
| `--pressure`, `--tau-p`, `--compressibility`, `--pcouple-every`, `--barostat-seed`, `--barostat-check` | Pfix or 1 atm, 1 ps, 4.5e-5 1/atm, 10, 1, off | the barostat (§4.41) |
| `--pcouple isotropic\|semiisotropic\|anisotropic`, `--pcouple-fixed AXES` | isotropic, none (`mdrun.params` flags with auto) | coupled groups of box lengths, fixed axes (§4.42) |
| `--pressure-every`, `--pressure-check`, `--dispersion-tail` | 0, off, auto | pressure output, atomic-pressure check, bulk tail correction (§4.40) |
| `--tolpol`, `--scf-max-iter` | file, 50 | SCF tolerance on max\|Δμ\|². Without `--tolpol` the file value is tightened to 1e-12 with damped charges (`--cpm-rate` < 1), else to 1e-10 with the long-range dipole term |
| `--scf-solver pcg\|jacobi` | pcg (jacobi with `--reference-parity`) | PCG: residual test, variational energy (§4.11) |
| `--scf-guess predict\|cold` | predict with pcg, cold with jacobi | predict = extrapolate the last 3 steps |
| `--shake-tol`, `--shake-max-iter` | 1e-12, 100 | SHAKE tolerance on mean(Δd²)². The value in `mdrun.params` is not used (the reference keeps its own 1e-6) |
| `--reference-pol-forces` | off | drop the k-space charge–dipole force |
| `--reference-parity` | off | the reference model and solver: SHAKE 1e-6, `--reference-pol-forces`, Jacobi SCF with a cold start, lone-pair damping off, explicit-k (refuses `--kspace pme`), long-range dipole term off (refuses `--dipole-lr on`) |
| `--mlip none\|uma\|mock` | none | ML potential |
| `--propagate pff\|mlip` | pff | which engine drives the dynamics |
| `--compare-every N` | `--print-every` | evaluate the other engine every N steps |
| `--compare-out` | `<out>.compare.csv` | comparison table |
| `--mlip-model`, `--mlip-task`, `--mlip-settings`, `--mlip-device` | uma-s-1p2p1, omol, default, auto | fairchem options |
| `--mlip-python` | this Python | interpreter for the MLIP server |
| `--charge`, `--spin` | Σq rounded, 1 | UMA omol |
| `--electrode-lower`, `--electrode-upper`, `--electrode-geometry`, `--slab-height` | none, flat | fixed electrodes and the slab box (§4.23, §4.24) |
| `--kspace auto\|explicit\|pme`, `--pme-spacing`, `--pme-order` | auto, 1.0 Å, 6 | auto = PME (§4.25), in bulk too since 2026-11-29 (§4.47); explicit-k with `--reference-parity`, or without electrodes when `--kmax` is given |
| `--cpm-dv`, `--cpm-psi-lower`, `--electrode-eta` | off, −ΔV/2, 1.979 Å⁻¹ | constant potential (§4.26, §4.27) |
| `--cpm-ramp` | 0 ps | ramp Ψ from 0 over this time; logs W_psi and TE + W_psi (§4.28) |
| `--cpm-rate` | 1 | electrode charge relaxation per step, q += r (q* − q); 1 = exact solve; r < 1 logs dV_el and W_q (§4.29) |
| `--slab-dispersion`, `--disp-bin` | off, 0.05 Å | long-range dispersion correction for the slab, every step, exact gradient (§4.29) |
| `--charge-every` | 10 | electrode totals and layer charges to `<out>_charges.csv`; 0 = off. This and the Poisson/density/profile outputs below are written only with constant potential (`--cpm-dv`), not with fixed electrodes alone |
| `--poisson-every`, `--poisson-start`, `--poisson-bin` | 10, end of ramp, 0.1 Å | time-averaged Poisson and density profiles to `<out>_poisson.csv`, `<out>_density.csv`, raw sums `<out>_profiles.npz` (§4.30); 0 = off |
| `--traj-every` | 0 | DCD trajectory + PDB topology every N steps (§4.30) |
| `--lp-damping on\|off`, `--lp-damping-a` | on (off with `--reference-parity`), 2.5 | Thole-damp lone-pair fields on the induced dipoles, c = a/α (§4.31) |
| `--dipole-lr auto\|on\|off`, `--dipole-beta` | auto: on for polarizable electrode (slab) runs, off in bulk and with `--reference-parity`; β 0.30 Å⁻¹ | APPLE&P short range + full dipole Ewald (k-space on the PME grid, self, planar), §4.33–4.34. On in bulk needs `--kspace pme` |
| `--continue-on-scf-cap` | off | only warn when the SCF hits `--scf-max-iter` (default: stop, keep the last good restart) |
| `--cpu`, `--out` | | |

Log: NVE `step PE KE TE [scf_it] ms/step`; NVT
`step PE KE TE T H_ext [scf_it] ms/step`; NPT adds `V_A3 rho P_atm [H_npt]`
before `ms/step` (§4.41).
- `scf_it` (polarizable PFF runs) is the mean number of T·μ products per step
  over the print interval. A change in it explains steps in PE when tolpol is
  loose.
- With `--propagate mlip` PE is the MLIP energy.
- ms/step is MD time only; comparisons are timed separately.
- Comparison lines start with `#`.
- Neighbor-list events are `#` lines:
  - extra rebuilds on drift;
  - missed pairs;
  - an overflow, which stops the run with exit code 2.
- A summary line closes the run. With an
MLIP the driver sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` before JAX starts,
so JAX does not reserve 75% of the GPU the MLIP server also uses.

### 4.47 Smooth PME is the default k-space sum, bulk included (2026-11-29)
At the user's "PME as default and make it still support explicit k", after §4.46.

**What changed.**
- `main_scan --kspace auto` (the default) now picks smooth PME (`--pme-spacing 1.0`,
  `--pme-order 6`) in every run, bulk included. It picks the explicit-k sum only:
  - with `--reference-parity`, which still refuses `--kspace pme`;
  - in a run without electrodes when `--kmax` is given, since asking for k-limits means asking
    for the explicit sum. With electrodes, `--kmax` is ignored as before.
- `--kspace explicit` keeps the reference's sum with the `mdrun.params` kmax, unchanged.
- In a bulk run with `auto`, the k-space log line names the way back:
  `k-space: alpha 0.23, SPME grid 48x48x48 (...), order 6 (--kspace explicit: the reference's
  explicit-k sum, kmax 7/7/7); 3D Ewald, tinfoil boundaries`.
- The test helpers follow the driver: `tests/common.py: build_md(kspace='pme', pme_spacing=1.0,
  pme_order=6)` (used by `check_restart` and `ensemble_check`), `trace_step --kspace` (default
  pme), `profile_step --kspace` (default pme).
- Electrode runs were already on PME and are unchanged.

**Checks** (`md-output/pd_*.out`; scratch batch `pme_def.sh`):

| Run | k-space in the log | Initial PE, kcal/mol |
|---|---|---|
| classical, defaults | PME 48³, order 6 | 3314.5213 (includes E_tail −105.0816) |
| classical, `--kspace explicit` | explicit 7/7/7, 709 vectors | 3309.3696 |
| classical, `--reference-parity` | explicit 7/7/7 | 3414.4507 (the reference's value, no tail) |
| classical, `--kmax 9,9,9` | explicit 9/9/9, 1,535 vectors | 3314.2219 |
| polarizable, tolpol 1e-8, defaults | PME | −3735.0505 (E_pol −7049.5723) |
| polarizable, `--kspace explicit` | explicit 7/7/7 | −3735.6122 (E_pol −7044.9818) |

- `--reference-parity --kspace pme` is still refused.
- These ran without error with the new default:
  - polarizable NPT;
  - classical NVT with `--pressure-every 50`;
  - the `md-input3` classical constant-potential cell (PME 36×36×216, as before, without the
    bulk note).
- `check_restart` (now on PME) reports ALL OK, and `profile_step` runs.
- Selftest 21/21. Its k-space checks build their own explicit and PME passes, so they are
  unaffected.
- The input's kmax 7/7/7 is short of converged by 5.2 kcal/mol in the classical PE here and
  4.6 kcal/mol in E_pol (11.1 on the equilibrated state, §4.46). 9/9/9 is within 0.3 of PME.

**Docs** updated for the new default: README, electrostatics, md-engine (options, expected
start), getting-started (expected log and initial energies), polarization (reference-parity
table, `--dipole-lr`), constant-potential, testing-and-performance, and §1, §6, §7, §8 here.
The getting-started and §8 initial energies were also stale since the bulk dispersion tail
(§4.40). `GOMD_colab.ipynb` was not edited; its bulk cells now get PME through the default.

### 4.46 Bulk k-space re-timed: PME against explicit k (2026-11-29)
At the user's "Re-time PME vs explicit k". On 11-18 the two were about even in bulk (§4.25,
§7), and the user kept explicit k as the bulk default on 11-19. Since §4.45, explicit k-space has
been a third of the polarizable kernel time.

**Accuracy** (new `gomd/tests/kspace_bulk.py`; the equilibrated 296 K restart
`md-output/n1_pol_eq_restart`, box 46.957 Å, α 0.23 Å⁻¹; reference PME 0.5 Å / order 8 on 96³;
induced dipoles converged to tolpol 1e-12 from a cold start, fp64 pair kernels; report
`md-output/kspace_bulk_20261129.txt`):

| Setting | E_recip | E_pol | k-space force rms / max | field rel. rms | dipoles rel. rms | total force rms / max |
|---|---|---|---|---|---|---|
| explicit 7/7/7 (709 vectors, the bulk default) | −8.0745 | +11.1486 | 0.0185 / 0.2006 | 2.5e-2 | 1.7e-3 | 0.0152 / 0.1443 |
| explicit 9/9/9 (1,535) | −0.4486 | +0.5099 | 0.0011 / 0.0091 | 1.4e-3 | 1.1e-4 | 0.0013 / 0.0111 |
| PME 1.0 Å, order 6 (48³) | −0.0009 | +0.0012 | < 5e-5 / 1e-4 | 5.9e-6 | 4.7e-7 | < 5e-5 / 1e-4 |
| PME 1.0 Å, order 5 | +0.0040 | −0.0044 | < 5e-5 / 6e-4 | 4.7e-5 | 3.7e-6 | 1e-4 / 0.0011 |
| PME 1.5 Å, order 6 (32³) | −0.0144 | +0.0214 | 1e-4 / 0.0010 | 7.8e-5 | 6.0e-6 | 1e-4 / 0.0009 |
| PME 1.5 Å, order 8 (32³) | −0.0009 | +0.0014 | < 5e-5 / 1e-4 | 5.4e-6 | 4.2e-7 | < 5e-5 / 1e-4 |
| PME 2.0 Å, order 8 (24³) | −0.0249 | +0.0267 | 1e-4 / 0.0011 | 9.2e-5 | 7.4e-6 | 1e-4 / 0.0013 |

Energies are differences from the reference in kcal/mol, forces in kcal/mol/Å. "Total" is the
k-space plus the induced force, so the error of the whole force. Scales: k-space force rms 0.80,
induced 4.67, dipoles 0.0705 e Å.
- kmax 7 cuts the sum where exp(−k²/4α²) ≈ 0.01. The total-force error is three times the
  real-space cutoff error (≈ 0.005 kcal/mol/Å at 12 Å, §4.25). §4.42 saw the same truncation of
  E_pol (9.9 kcal/mol) on another configuration.

**Step time** (`main_scan`, defaults otherwise: mixed pair kernels, stride 32, command buffers;
NVT from the restarts, two rounds alternated; ms/step):

| k-space | classical | polarizable |
|---|---|---|
| explicit 7/7/7 | 5.1, 5.1 | 14.9, 15.0 |
| PME 1.0 Å, order 6 | **3.6, 3.6** | **13.3, 13.2** |
| PME 1.5 Å, order 6 | 3.5, 3.6 | 14.2, 12.9 |
| PME 1.5 Å, order 8 | 3.7, 3.7 | 17.1, 14.8 |
| PME 2.0 Å, order 8 | 3.7, 3.7 | 15.7, 14.2 |

- PME 1.0 Å / order 6: −29 % classical, −11 % polarizable. The 20,000-step NVE runs agree:
  13.16 ms/step against 14.88 for explicit k (§4.45's run).
- The coarser grids at order 8 are as accurate as 1.0 Å / order 6 but not faster in the whole
  step. Their first print interval ran at 21.7–21.9 ms/step: they are also noisier.
- `trace_step` (new `--kspace`, `--pme-spacing`, `--pme-order`), polarizable, explicit against
  PME 1.0 Å / order 6, the same clock state (SCF block 3.90 vs 3.91 ms):
  - kernel time 20.65 → 16.44 ms per step;
  - k-space for the charges 3.17 → 0.75 ms;
  - induced forces 7.51 → 5.64 ms (their charge–dipole k-space part).

  The PME 1.5 Å / order 8 trace ran in the faster clock state (every block at about 0.6× of the
  others), so it is not comparable.

**NVE drift**, 10 ps (kcal/mol/ps):

| Run | explicit 7/7/7 | PME 1.0 Å, order 6 | PME 1.5 Å, order 8 |
|---|---|---|---|
| polarizable, 0.5 fs | +1.11 | +0.97 | +0.30 (sd 1.50) |
| classical, 1 fs | −0.133 | | −0.109 |

SCF products per step (2.34) and rebuilds are unchanged.

**Default:** the user then chose PME as the default with explicit k still supported (§4.47).
`--reference-parity` keeps explicit k. Logs in
`md-output/` (`kt_*`, `trace_{pol,cls}_{explicit,pme}_*_20261129.txt`, `kt_check_20261129.log`).

### 4.45 Speed-ups: fp32 polarization pair kernels with fp64 sums, strided pair order (2026-11-29)
Items 3 and 4 of the speed-up list, at the user's "Yes, 3 and 4": fp32 polarization kernels with
fp64 sums, and the last SCF product fused with the induced-force pass. Item 4 changed shape (below).

**Why fp32 had not paid before.** The per-step compacted list is sorted by i: the ~306 partners of
an atom sit side by side, so the 32 threads of a warp scatter-add into the same atom and the
atomics serialize. Halving the bytes changes little while the scatter waits on itself.

**1. Strided slot order** (`forces/neighbor_ondevice.py: compact_pairs(stride=)`, `PAIR_STRIDE =
32`, `round_capacity`; `make_md_step(pair_stride=)`; `main_scan --pair-stride`, default 32, 1 with
`--reference-parity`).
- List position p goes to slot (p mod S)·32 + p div S, S = capacity/32, so a warp holds pairs of
  32 different atoms. The capacity is rounded up to a multiple of 32.
- The same pairs in a different order: only the rounding of the sums changes. Every pair kernel
  (classical and polarization) uses it.

**2. Mixed-precision polarization pair kernels** (`forces/polarization_full.py`,
`precision='fp64'|'mixed'`; `main_scan --pol-precision`, default `mixed`, `fp64` with
`--reference-parity`; the CPM `pol_parts` follow it, the pressure's virial stays fp64).
- `geometry_mixed`, once per step: d = x_j − x_i from the fp64 minimum image, cast to fp32. Then
  in fp32: the Thole λ3, λ5 and their derivatives, the taper, the SCF factors (`tfact`,
  `three_zf_l5`), the real-space field factor e6 = erfc(αr)/r³ + (2α/√π) e^{−α²r²}/r² (exact
  fp32 erfc instead of the reference tables) and four induced-force coefficients. The dipole_lr
  extras are shared with the fp64 path (`_geometry_lr`).
- The field, every T·μ product (`town_mixed`, passed to the PCG and Jacobi solvers as `town_fn`)
  and the induced-force pass gather fp32 copies of q and μ, work in fp32 and scatter-add into
  fp64 per-site arrays. PCG vectors, dot products, the energy, k-space and the corrections stay
  fp64.
- Pitfall: the np.float64 constants in `_erf_kernels` promote fp32 arrays, so the stored factors
  are cast with `.astype(f32)`.
- fp32 x_j − x_i (instead of fp64 differences) made the geometry 5× less accurate, so it is not
  used.

**3. Item 4: the literal fusion is not worth doing; the force pass reads precomputed
coefficients instead.** The induced forces need the final dipoles, which exist only after the
last product's PCG reduction. A fused pass would have to run speculatively on x + a·p and fix it
up bilinearly, which moves about as many bytes through the scatter as the pass it saves. What
the geometry pass now hands the force pass, with p_i = μ_i·d, p_j = μ_j·d, m = μ_i·μ_j:

  f_i = [A p_i p_j + B m + C (q_i p_j − q_j p_i)] d − (e6 q_i + D p_i) μ_j + (e6 q_j − D p_j) μ_i,
  f_j = −f_i,

with A = 15 r⁻⁷ τ λ5 − 3 r⁻⁶ (τ′ λ5 + τ dλ5), B = −3 r⁻⁵ τ λ3 + r⁻⁴ (τ′ λ3 + τ dλ3),
C = r⁻² (3 ee1 + ee3), D = 3 r⁻⁵ τ λ5, where ee1 = erfc(αr) r⁻³, ee2 = (2α/√π) e^{−α²r²} r⁻²,
ee3 = ee2 (3 + 2α² r²). The pass is then a handful of fp32 multiply-adds per pair.

**Kernel times** (`gomd/tests/bench_pol_mixed.py --profile`, `md-input`, RTX 5070, ms per call,
minimum of three interleaved rounds):

| Kernel | fp64, list order | fp64, strided | fp32 math, strided, fp32 sums | fp32 math, strided, fp64 sums (default) |
|---|---|---|---|---|
| geometry | 1.25 | 1.31 | 0.86 (with the force coefficients) | 0.86 |
| real-space field | 2.52 | 1.97 | 0.57 | 0.67 |
| one T·μ product | 2.02 | 1.40 | 0.90 | 0.96 |
| induced forces | 4.63 | 3.26 | 1.89 | 1.61 |

fp32 math in list order: field 1.04, T·μ 1.40, forces 2.69 (fp32 sums) or 1.85 (fp64 sums).
fp64 sums cost almost nothing and are kept.

**Accuracy against fp64.**
- Term by term (bench): field 3.3e-6 max / 3.4e-7 rms relative, T·μ 7e-7 / 2e-7, induced forces
  3.7e-7 / 2.8e-7; E_pol at fixed μ 5e-6 kcal/mol.
- Self-test check 6b (new, so 21 checks): stride 1 and 32 give the same 2,669,118 pairs; `compute`
  mixed vs fp64 at tolpol 1e-12 with lone-pair damping: forces 9.5e-7 and dipoles 3.7e-7 of their
  largest value, E_pol 8.1e-6 kcal/mol of −6,501.83.
- NVE drift, 10 ps on `md-input` (fp64 runs from the same afternoon, §4.44 item 2):

  | Run | fp64, list order | Default |
  |---|---|---|
  | polarizable, 0.5 fs | +1.13 | +1.11 kcal/mol/ps |
  | polarizable, 1 fs | +1.60 | +1.57 |
  | classical, 1 fs | −0.131 | −0.133 |
  | md-input3 polarizable at 2 V, long-range dipoles, 1 ps | +0.184 | +0.183 |

  SCF products per step and rebuilds are unchanged (2.34, 2.45, 3.00; 1,139 vs 1,140 rebuilds).

**Step time** (`main_scan`, NVT, every variant twice, alternated, command buffers on):

| Run | fp64, list order | Default | Change |
|---|---|---|---|
| md-input polarizable | 22.9, 22.9 | 16.8, 15.5 | −30 % |
| ... strided only (`--pol-precision fp64`) | | 20.3, 20.4 | −11 % |
| ... mixed only (`--pair-stride 1`) | | 19.9, 18.1 | −17 % |
| polarizable NPT with PME | 23.9, 23.8 | 15.6, 17.4 | −30 % |
| md-input3 polarizable at 2 V, long-range dipoles | 92.0, 92.1 | 68.4, 68.4 | −26 % |
| md-input classical (stride only) | 5.5, 5.5 | 5.1, 5.1 | −7 % |
| md-input3 classical at 2 V (stride only) | 16.5, 16.9 | 16.5, 16.6 | 0 |

- md-input3 at production settings with the long-range term: 38.0 h per ns, from 52.7.
- `trace_step` (back to back, the laptop in its slower clock state): polarizable kernel time 34.7 →
  21.6 ms per step. The real-space induced-force work fell from about 9.1 to 3.7 ms; explicit
  k-space (3.2 ms for the charges, 3.8 ms of charge–dipole k-space products inside the induced
  forces) is now a third of the step.
- Against OpenMM on the same GPU ([head-to-head](docs/testing-and-performance.md#gomd-against-openmm-on-the-same-gpu)): classical 4.4× (was 5.6×), polarizable 2.6–2.8×
  against its induced-dipole run (was 4.0–4.3×), EDL with the long-range term 7.3× (was 9.9×).

New tools: `gomd/tests/bench_pol_mixed.py` (variants, accuracy, kernel times),
`gomd/tests/kernel_prof.py` (profiler kernel times in interleaved rounds; a single pair-kernel
call's wall time is mostly ~1 ms of Python dispatch). `trace_step` and `tests/common.py` take the
precision and the stride. Logs in `md-output/` (`mx_*`, `trace_{pol,cls}_{fp64,mixed}_s{1,32}_20261129.txt`,
`mx_check_20261129.log`).

### 4.44 Speed-ups: XLA command buffers, 1 fs on md-input, GPU neighbor list for MACE (2026-11-29)
The first three items of the speed-up list. The user chose 1 and 2 first ("easy to implement"),
then the GPU neighbor list.

**1. XLA command buffers by default.**
- New `gomd/xla_flags.py` adds
  `--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,CONDITIONAL,WHILE --xla_gpu_graph_min_graph_size=1`
  to `XLA_FLAGS` before JAX starts.
- `main_scan --xla-command-buffers auto|on|off`: `auto` turns it on for jaxlib ≥ 0.12 (the tested
  version), because an older XLA aborts on flag values it does not know. A command-buffer flag
  already in `XLA_FLAGS` wins. The log's second line says which applies.
- `trace_step --command-buffers` now profiles these flags.
- Check over every mode, off and on alternated, two rounds. All runs end in the same state within
  the GPU's own spread (two "off" runs differ by as much as "off" and "on").

  | Mode | ms/step, off → on |
  |---|---|
  | classical NVT | 5.9 → 5.45 (−8 %) |
  | classical NPT | 7.25 → 6.8 (−6 %) |
  | polarizable NVT | 24.1 → 23.15 (−4 %) |
  | polarizable NPT with PME | 24.8 → 23.9 (−4 %) |
  | md-input3 classical at constant potential | 16.9 → 16.6 (−2 %) |
  | md-input3 polarizable with long-range dipoles | 92.5 → 91.95 (−0.6 %) |

**2. 1 fs on md-input.** Every real bond is rigid (7,008 SHAKE constraints).
- Pairs of runs from the same 296 K restarts, 0.5 vs 1 fs:

  | | 0.5 fs | 1 fs |
  |---|---|---|
  | classical NVE 20 ps, TE drift (kcal/mol/ps) | −0.050 | −0.131 |
  | polarizable NVE 10 ps, tolpol 1e-8, TE drift (kcal/mol/ps) | +1.13 | +1.60 |
  | SCF products per step | 2.34 | 2.45 |

- Neighbor lists: no pairs missed at either step; the peak drift before a rebuild is 0.56 vs
  0.53 Å.
- NVT means agree within error:
  - classical ⟨P⟩ −161 vs −175 ± 15 atm;
  - polarizable ⟨P⟩ −118 vs −136 ± 60 atm;
  - polarizable ⟨PE⟩ over 10–20 ps −8,415 vs −8,398 ± 25 kcal/mol. The PE was still falling at
    either step, about 280 kcal/mol in 20 ps, because the restart had only 5 ps under the
    polarizable model.
- Cost per simulated ps halves: classical 10.8 → 5.9 s, polarizable 46 → 23.6 s.
- `main_scan` now warns when dt > 0.5 fs and any moving real bond is unconstrained. md-input3 at
  1 fs: 11,280 flexible bonds, 6,400 of them to H. md-input stays silent.
- The input's 0.5 fs is left as it is: 1 fs is `--dt 1.0`, or the user's edit to `mdrun.params`.

**3. GPU neighbor list for MACE.**
- `gomd/mlip/server.py: gpu_neighborhood` is a brute-force fp64 list over row chunks (4 M pairs
  for the cluster), in mace's convention (sender, receiver, shift).
- It handles clusters, and orthorhombic boxes with every length ≥ 2 r_max (minimum image). Any
  other cell falls back to mace's CPU list.
- It is the default on CUDA; `+cpunl` selects mace's list.
- `check_mace_routes`:
  - the same edge sets as mace (104,694 on the cluster; 164,760 on 2,000 random points in a
    periodic 28 Å box, also with 50 points shifted a box length out);
  - default vs `+cpunl`: forces within 1.6e-14 of their rms in fp64;
  - the fp64 FD check is unchanged.
- Timing (2,002-atom cluster, ms/step, alternated):

  | Model | GPU list | CPU list | OpenMM-ML |
  |---|---|---|---|
  | MPA-0 medium | 74.8, 77.0 | 87.5, 87.5 | 87.2, 89.7 |
  | OMAT-0 small | 60.0, 62.8 | — | 73.4, 73.5 |

- So GOMD is now 13–18 % faster than OpenMM-ML 1.7 with the same model, which builds its list on
  the CPU every step.

Selftest 20/20 after all three. Logs in `md-output/` (`cb_*`, `dt_*`, `nl_*`, and the batch logs
`bench_*_20261129.log`).

### 4.43 MACE backend and the MLIP comparison with OpenMM-ML (2026-11-29)
This adds the MLIP rows of the OpenMM head-to-head ([docs/testing-and-performance.md](docs/testing-and-performance.md#gomd-against-openmm-on-the-same-gpu)),
at the user's "Yes, install". UMA needs a Hugging Face login, which WSL lacks, so the local MLIP is
MACE, whose weights are public.

**Environment.** A new WSL env, `mlip`:
- conda-forge PyTorch 2.12.1 (CUDA 12.9, with sm_120), OpenMM 8.5.2, openmm-torch 1.5.1 and
  openmm-ml 1.7;
- pip mace-torch 0.3.17 and cuEquivariance 0.14;
- OpenMM 8.6.1 is not possible there: its openmm-torch builds require CUDA 13, beyond driver
  577.03.

**Backend (`gomd/mlip/server.py`, `MACEBackend`).**
- Models: `mp:<name>`, `off:<size>`, `omol:<name>`, or a `.model` path.
- The raw model is cast to the run's dtype and, with `cueq`, converted by mace's
  `convert_e3nn_cueq`.
- Each call:
  1. builds mace's CPU neighbor list (`get_neighborhood`);
  2. fills a prepared input dict (one-hot node attributes, ptr/batch, pbc, cell, total
     charge and spin);
  3. calls `model(d, compute_force=True)`.
- This is OpenMM-ML 1.7's own path (`PythonForce` → `_computeMACE`), so the two codes run the
  same work.
- `+ase` in the settings selects mace's `MACECalculator` instead. It rebuilds `AtomicData` and a
  `Batch` on every call: 95.5 ms/step against 90.3–93.2 direct.
- The `eval` reply now carries the backend's own time (`ms`); `mlip_md` reports the model's share
  of the MD steps.

**Validation (2,002-atom cluster, RTX 5070 Laptop).**
- Forces = −∇E in `cueq-fp64`: max abs diff 4.2e-4 / 5.4e-4 kcal/mol/Å (4-point, 0.01 Å).
- Direct = ASE route (`gomd/tests/check_mace_routes.py`): 1e-12 in energy, 1.3e-8 of the rms
  force. My first tolerance, 1e-8, was a guess; it is now 1e-6.
- GOMD and OpenMM-ML with the same saved model: initial energies within fp32 rounding, equal rms
  forces.
- NVE fp32 for 150 fs: TE sd 0.16 kcal/mol.
- Selftest 20/20.

**Results** (ms/step, fp32 with cuEquivariance, 0.5 fs, alternated):

| Model | GOMD | OpenMM-ML |
|---|---|---|
| MPA-0 medium | 90.3, 93.2 | 87.6, 92.8 |
| OMAT-0 small | 75.5–79.2 | 74.4–74.7 |

- GOMD spends 0.6–0.7 ms per step outside the model; expandable segments make no difference.
- With an MLIP the engines are at parity. GOMD's 4–20× gap to OpenMM is in its own force-field
  kernels, not in the MLIP path.

**Memory, and two crashes.**
- MACE needs cuEquivariance to fit the cluster in 8 GB (e3nn alone runs out of memory).
- MACE-OMOL-0 extra-large (1024x0e+1024x1o+1024x2e, 52 M parameters) was not run.
- On the 7,400-atom box MPA-0 medium needs 8.2 GiB. Under WSL ordinary allocations spill into
  shared memory; expandable ones fail cleanly.
- Two OpenMM-ML runs on that box each crashed the laptop within a minute: bugcheck 0x20001,
  HYPERVISOR_ERROR, 11:01 and 13:45. I first took the first crash for Windows updates.
- Since then:
  - laptop MLIP work uses only the cluster (the user's instruction);
  - the server keeps `expandable_segments:True` under WSL as well;
  - the benchmark scripts cap PyTorch at `--mem-fraction` 0.85.

**Levers.**
- A GPU neighbor list: done the same day (§4.44), saving 10.5–12.7 ms per step.
- Not done: CUDA graphs or `torch.compile` of the model.

### 4.42 Virial and NPT, N3: coupled groups of box lengths, PME in NPT (2026-11-28)
N3, at the user's "Yes, start N3": semi-isotropic and anisotropic coupling of
the orthorhombic box, fixed axes, and the bulk PME pass with a changing box.
The MTK barostat, the plan's other option, was not asked for and is not built.
- **Groups of axes** (`barostat.coupling_groups`, `make_crescale(coupling=,
  fixed=)`). The free axes split into groups that scale together:
  - isotropic: one group of the free axes;
  - semiisotropic: {x, y} and {z};
  - anisotropic: one group per free axis;
  - `--pcouple-fixed` removes axes from every group.
- **The equation per group.** With one hydrostatic P0 and ε_a = ln L_a, holding
  the scaled centre-of-mass coordinates and momenta fixed, the target density
  in the free ε's is ∝ V exp(−β(H + P0 V)): the flat measure on the lengths.
  - Its gradient along ε_a is βV(P0 − P_aa) − 1.
  - For a group g of n_g axes scaled together, ε_g = Σ_g ε_a, the Itô
    Fokker–Planck condition with D_g = n_g kT β_T/(3Vτ_p) gives
      dε_g = −(n_g β_T/3τ_p)(P0 − P_g) dt + sqrt(2 n_g kT β_T/(3Vτ_p)) dW_g,
    P_g the mean of P_aa over the group. The ∂D_g/∂ε_g = −D_g term cancels the
    −1, as in N2.
  - n_g = 3 is Eq. 5. {x, y} and {z} are the paper's semi-isotropic Eqs. 9a and
    9b with γ0 = 0.
  - Different P0 per axis would make Σ P0_a V dε_a inexact (not a state
    function), so they are not offered.
- **Virial along the groups.** `virial(..., dirs=G)` returns the virial along
  each row of G, Σ_a G_ga W_aa, with one forward-mode tangent per row.
  - The isotropic case is the N2 trace.
  - A pressure-output step uses the diagonal and projects it.
- **Step.** The scan's barostat state is now per group (`dlt` (G,)) and per axis
  (`alpha`, `nbs` (3,)).
  - Each axis of group g scales by exp(dε_g/n_g); `virial['scale']` takes a
    per-axis α.
  - H_npt's trapezoid is −Σ_g (W_g,before + W_g,after) dε_g/(2 n_g).
  - The neighbor trigger uses the smallest per-axis α_cum: the most compressed
    axis bounds every pair.
  - The noise is a scalar draw for one group, as in N2 (the isotropic path is
    unchanged: the smoke run matches the N2 one to GPU noise), and a (G,) draw
    otherwise.
- **PME with a changing box** (`forces/pme.py`). `tables(x, q, box=b)` computes
  the box-dependent factors from b: u = K x / L, the gradient factors K/L, the
  influence function C(m) on the grid, and V. The grid sizes K and the B-spline
  moduli stay.
  - The factors travel in rt, so energy, force and qmu_grad follow the box.
  - The pieces the constant-potential code uses (stencil, potential_grid)
    default to the built-in box.
  - The virial differentiates the PME energy itself (forward mode through the
    B-spline weights, the scatter, the FFT and C(m)). The PME refusals in the
    virial, the step and the driver are lifted for bulk (slab PME stays
    refused).
  - `--dipole-lr on` stays refused: the virial's fixed-dipole energy has no
    long-range dipole term.
- **Driver.**
  - `--pcouple isotropic|semiisotropic|anisotropic` and `--pcouple-fixed AXES`.
  - `--ensemble auto` with NPT in `mdrun.params`: the axes with rescaling flag F
    are fixed. The Pfix values of the free axes must agree, or `--pressure` is
    given.
  - `<out>_npt.csv` adds `P_<group>_atm` columns when there are several groups;
    box lengths are written to 8 decimals.
  - The run stops if a box length falls below 2 r_list: a liquid's shape is free
    under these modes.
  - The closing lines report each group's pressure and the box shape.
- **Tools.** `check_npt_run --pcouple ... --pcouple-fixed ...` recovers each
  group's noise from the box lengths. `npt_stats` prints the group pressures
  and the box lengths.

**Checks:**
- `check_barostat`, all pass:
  - **2b**, the group toy: each group's length samples its exact distribution
    (isotropic ⟨L⟩ 2.03348 ± 0.00113 against 2.03306; semi-isotropic xy and z;
    anisotropic x, y, z; isotropic with z fixed, the fixed axis exact).
  - **2c**, per-axis scaling: exact to 7e-15 Å.
  - **4**, PME at a traced box equals a pass built for that box: energy exact,
    force 7e-16. The PME molecular virial equals central differences of the
    classical PME energy to 5e-10 of its largest term.
- Self-test check 8c added: 20/20.
- `mdrun.params` auto with z's rescaling flag F ran isotropic over x y with z
  held at 46.135 Å.

**Classical `md-input`, 1 atm, 296.15 K**, from the end of the N2 strong run
(τ_p 1 ps, β_T 1.3e-4/atm, `--barostat-check`, 100 ps each, statistics after
10 ps):

| | semi-isotropic | anisotropic | isotropic, PME |
|---|---|---|---|
| ⟨P_g⟩, atm | xy +13.2 ± 10.2, z +6.8 ± 13.9 | x +1.9 ± 15.1, y +11.4 ± 15.8, z −7.8 ± 16.5 | +9.7 ± 7.1 |
| ⟨V⟩, density | 97,367 ± 123 Å³, 1.2508 | 97,118 ± 236 Å³, 1.2540 | 97,529 ± 136 Å³, 1.2487 |
| β_T from ⟨δV²⟩ | 1.52e-4 /atm (28 independent samples) | 2.44e-4 /atm (14) | 1.31e-4 /atm (30) |
| box shape | Lx/Lz 1.000 → 1.032 | Lx/Lz → 0.895, Ly/Lz → 0.939; 43.5 × 45.6 × 48.6 Å at the end | cubic |
| H_npt slope | −0.035 kcal/mol/ps | −0.041 | −0.043 |
| `check_npt_run` | noise to 1e-6; xy z −1.2, z z −0.6 | noise to 8e-7; x, y, z z −1.2, −0.6, +1.4 | noise to 1.8e-6 |

- The volumes agree with the isotropic runs (97,370 ± 103 and 97,676 ± 131),
  and with the NVT dP/dV volume at 1 atm (97,677).
- The compressibilities agree with dP/dV's 1.28e-4 ± 0.10e-4 within their
  errors, which with 14–30 independent samples are about ±25–40 % (the block
  errors printed are smaller than that).
- The anisotropic run is also not stationary in shape: its box drifted by 10 %
  in Lx/Lz over 100 ps, a liquid's free random walk.
- H_npt is as flat as in the isotropic runs.

**PME against the explicit-k sum.**
- On one classical configuration the PME and explicit-k (kmax 7/7/7) virials
  differ by 17 kcal/mol, 11 atm. On one polarizable configuration
  (`n2_pol_restart`) the pressure is +13.9 (PME) against +8.3 atm (kmax 7).
- The explicit sum at kmax 14 gives PME's energy (−8963.3622 against −8963.3618
  kcal/mol). kmax 7 truncates E_pol by 9.9 kcal/mol (−10965.71 against
  −10975.58). The explicit-k pressure at kmax 14 and 20 did not complete; not
  investigated.

**Polarizable `md-input`, PME, 30 ps** (from the end of the N2 polarizable run,
tolpol 1e-8):
- ρ 1.2765 g/cm³ after 5 ps (7 independent samples), β_T 9.2e-5/atm.
- H_npt +0.62 kcal/mol/ps, the tolpol drift.
- Noise recovered to 1.8e-6; 2.38 SCF products per step.
- The density is 1.1 % above N2's explicit-k figure (1.2621). That is mostly
  not PME:
  - N2's run had not levelled off. Its 5 ps block volumes fell from about 96,800
    to 95,900 Å³ over 15–60 ps.
  - PME's pressure on the same configuration is only 5.6 atm higher, which
    would lower the density, not raise it.
  - **The polarizable NPT density is not converged after 60–90 ps.** Its slow
    relaxation needs a longer run; the N2 figure is an upper bound on the
    volume.

**Cost** (alternated runs, 4,000 classical or 2,000 polarizable steps,
`n2_cls_strong_restart` / `n2_pol_restart`; the GPU was in a slower clock state
than for §4.41):

| ms/step | classical | polarizable (tolpol 1e-8) |
|---|---|---|
| NVT, explicit-k | 6.65 | 25.4 |
| NVT, PME | 6.6 | 23.85 |
| NPT isotropic, explicit-k | 7.3 (+10 %) | 27.2 (+7 %) |
| NPT semi-isotropic | 7.6 (+14 %) | — |
| NPT anisotropic | 7.85 (+18 %) | — |
| NPT isotropic, PME | 6.95 (+5 % over NVT PME) | 25.05 (+5 %) |

- One more forward-mode tangent per group of axes costs about 0.3 ms
  (classical).
- On `md-input` the PME pass is as fast as the explicit-k sum (classical) and
  6 % faster polarizable.

### 4.41 Virial and NPT, N2: the C-rescale barostat, `--ensemble npt` (2026-11-28)
N2 adds NPT for bulk runs: the Nose–Hoover chain plus isotropic stochastic cell
rescaling (Bernetti & Bussi, J. Chem. Phys. 153, 114107 (2020); the user's
choice, 2026-11-27), driven by the molecular pressure of N1. EDL runs stay NVT.
- **The equation** (paper Eq. 5, Itô, ε = ln V):
  dε = −(β_T/τ_p)(P0 − P_int) dt + sqrt(2 kT β_T / (V τ_p)) dW.
  - P_int = (tr K_com + tr W_mol)/(3V) + P_tail, with the instantaneous
    centre-of-mass kinetic energy.
  - The paper's V form has a +kT/V term in the drift. The Itô change of
    variable to ε cancels it (checked by deriving the Fokker–Planck stationary
    density, and in the paper), so Eq. 5 has none. The toy test below fails if
    it is put back.
- **The move.** `virial.make_virial(...)['scale']`: every centre of mass moves to
  α = exp(dε/3) times its position, taken in each site's periodic image as the
  virial's strain. The sites keep their offsets and the box becomes α box. The
  centre-of-mass velocities are divided by α; relative velocities are kept.
  - So the bonds, the lone-pair offsets and the SHAKE velocity conditions do
    not change, and no re-constraining is needed.
  - With the scaled centre-of-mass coordinates and momenta held fixed, the
    Jacobians V^N and V^−N cancel. The stationary distribution is then
    exp(−β(H + P0V)) dV.
- **Discretization (new `gomd/barostat.py`):** the paper's Euler scheme, with
  the move inside the step.
  - Every N_P steps (`--pcouple-every`, default 10), at the end of step n, the
    trace virial (one forward-mode tangent) gives P_int, and dε is one
    Euler–Maruyama step over h = N_P dt.
  - The move is applied in step n + 1 after the drift and before the force, so
    the kicks never use forces of unscaled positions. In the paper's Euler
    variant the next kick keeps the old forces. The one-step lag of P_int is the
    same as in a leap-frog code.
  - Coupling steps are counted from t = 0 of the run clock. The noise is
    `fold_in(PRNGKey(seed), absolute step)`, so restart segments continue one
    schedule and one sequence. A move drawn at the last step of a run is
    dropped.
  - Restarts now write `Time =` to 6 decimals: 3 decimals lose half steps at
    0.5 fs, and with them the absolute step.
- **Neighbor list.** At every move the list's build positions are scaled
  affinely with the box, so minimum-image pair vectors of the old list scale
  exactly by α. A pair outside r_list at the build is then at least
  α_cum r_list − 2 d_max apart, d_max being the largest site displacement from
  the scaled build positions.
  - The drift trigger (0.49 Å) is therefore lowered by (1 − α_cum) r_list / 2
    under compression, and the list is rebuilt when that reaches zero.
  - α_cum is the product of the moves since the last build, in
    `carry['baro']['nbs']`.
  - Without the term, a compression to 0.908 linear left 149,361 pairs inside
    r_c missing; with it, none (`check_barostat` 3).
  - In production at 1 atm the rebuild rate is the same as in NVT (about 11 per
    200 steps on `md-input`).
- **Conserved quantity** (`--barostat-check`): H_npt = H_ext + P0 V − Q.
  - Q sums each move's input: the exact change of the centre-of-mass kinetic
    energy, the exact change of E_tail, P0 ΔV, and the rest of ΔU from the
    trapezoid rule −(tr W_before + tr W_after) dε/6.
  - tr W_after is evaluated at the end of the step that applied the move: the
    scaled positions with their converged dipoles. That is the check's second
    virial per move.
  - tr W_before is one step older than the positions it stands for, which
    adds a small random error.
  - A first-order ΔU (tr W_before alone) would drift by about
    (K∞/K_T) kT / τ_p: roughly 1–2 kcal/mol/ps here. So it is not offered.
- **Driver.**
  - `--ensemble npt` uses the NVT thermostat setup and turns on `--dynamic-box`.
  - `--ensemble auto` with NPT in `mdrun.params` runs at Pfix when the three
    values are equal and all axes may rescale; OmegaW is not used.
  - Refused: electrodes ("EDL runs stay NVT"), an MLIP (fixed cell in the
    server), `--kspace pme` (lifted in N3, §4.42), `--dipole-lr on`,
    `--reference-parity`, `--no-drift-rebuild`.
  - Log columns `V_A3 rho P_atm [H_npt]`; `<out>_npt.csv` at every move; closing
    `# NPT`, volume-fluctuation and `# H_npt` lines.
  - The restart and every DCD frame carry the current box. The pressure CSV
    takes each sample's own volume.
  - Loader: `ensemble` exposes `Pfix`, `box_rescale`, `OmegaW` and `flag4`.
- **New tool** `gomd/tools/npt_stats.py`: ⟨P⟩, ⟨V⟩ and density with block
  errors, the volume's integrated autocorrelation time, β_T = ⟨δV²⟩/(kT⟨V⟩)
  with a block error, and the slopes of H_ext and H_npt from the logs.

**Checks** (RTX 5070 laptop; files in `md-output/`):

| Check | Result |
|---|---|
| Self-test (check 10 added) | 19/19 in 81 s on the CPU (`test_selftest_n2.txt`) |
| `check_barostat` 1: molecular scaling at α = 0.99 and 1.01 | offsets, centres of mass and re-placed lone pairs to 7e-15 Å; internal velocities 1e-16; K_com × α² and momentum × α to 2e-16 |
| `check_barostat` 2: Eq. 5 on a Gaussian toy, 2,000 walkers | three (τ_p, β_T) pairs: mean z −0.8, −0.9, −0.9; variance z +1.0, +1.9, +1.6. Control with a kT/V term in the drift: z +34 |
| `check_barostat` 3: forced compression to 0.908 linear | compression term on: 2 drift rebuilds, 0 pairs missed. Off: 149,361 missed at the step-50 rebuild |
| Restart round trip (1,005 + 995 steps against 2,000) | B starts at A's V and PE exactly. V tracks the uninterrupted run to < 0.001 Å³ for 200 steps and 0.09 Å³ after 1,000; the first moves agree to 1e-4 Å³ and 0.01 atm. Constant offsets: ΔH_ext 0.22 kcal/mol (the first kick after a restart has no SHAKE part, §4.21) and ΔH_npt 1.23 (its tally Q restarts with the run) |
| `check_npt_run` on both long classical runs | every move's noise number recovered from the CSV equals the generator's to 2e-6; the recovered numbers have mean z −1.6 and +0.7, variance 1.0007 and 1.011 |

**Classical `md-input` NPT at 1 atm and 296.15 K**, from the 30 ps NVT state
of §4.40 (V 103,535.6 Å³, density 1.1762 g/cm³, P −175 atm in NVT):
- The box shrinks by 6 % and levels off after about 25 ps at the weak coupling.
  The input box is in tension at 296 K (`coords.inp` holds a 504 K state).
- The secant compressibility over that range (3.4e-4/atm) is well above the
  local one below. The P(V) curve flattens under tension.

| | weak coupling | strong coupling | NVT at V(1 ∓ 2 %) |
|---|---|---|---|
| τ_p, β_T given | 0.5 ps, 4.5e-5/atm | 1 ps, 3.6e-4/atm (β_T/τ_p × 4) | — |
| start, length used | input state; 230 of 250 ps | end of the weak run; 145 of 150 ps | end of the weak run ± 2 % in V; 25 of 30 ps each |
| ⟨P_int⟩ (target 1 atm) | +11.2 ± 6.3 atm | −1.2 ± 4.0 atm | +223.0 ± 20.6 and −89.1 ± 12.3 atm |
| ⟨V⟩, density | 97,370 ± 103 Å³, 1.2507 g/cm³ | 97,676 ± 131 Å³, 1.2468 g/cm³ | 97,677 Å³ at 1 atm from the slope |
| β_T | ⟨δV²⟩/(kT⟨V⟩) = 1.21e-4 ± 0.16e-4/atm | 1.31e-4 ± 0.25e-4/atm | −(ΔV/V)/ΔP = 1.28e-4 ± 0.10e-4/atm |
| τ_int of V | 3.1 ps (37 independent samples) | 2.0 ps (37) | — |
| H_npt slope | −0.039 kcal/mol/ps | −0.029 kcal/mol/ps | NVT H_ext: −0.05 (§4.40) |

- The compressibility from the NPT volume fluctuations agrees between the two
  couplings, and with the response dP/dV of plain NVT runs. That is the test that
  the barostat samples the right volume distribution, not only the right mean.
- The volume of the strong run equals the NVT slope's volume at 1 atm.
- **⟨P_int⟩ = P0 holds by construction in a stationary run.** Summed over the
  moves, Δε_total = (β_T h/τ_p) Σ (P_k − P0) + Σ σ_k R_k. So ⟨P_int⟩ − P0 is the
  net volume change plus the noise sum, and the noise sum's 1σ is its honest
  error (`check_npt_run`).
  - In the weak run the +10.2 atm offset is a −1.6σ noise sum: +10.34 of the
    +10.23 atm.
  - The test is then that the pressure is right (N1) and that V is distributed
    right (the table).
- Stronger coupling shortens the volume correlation time from 3.1 to 2.0 ps,
  not by 8×. The rest is the liquid's own slow volume relaxation, which no
  barostat setting shortens.
- H_npt drifts as little as H_ext in NVT; the barostat's bookkeeping closes.
  H_ext itself wanders (+0.27 kcal/mol/ps in the strong run).
- The neighbor list rebuilds at the same rate as in NVT (about 58 per 1,000
  steps), and no run missed a pair.

**Polarizable `md-input` NPT** (PCG, tolpol 1e-8; τ_p 1 ps, β_T 3.6e-4/atm,
`--barostat-check`), 60 ps from the 30 ps polarizable NVT state of §4.40 (P −136
atm in NVT; −292 atm at the start):
- The box shrinks as the classical one did.
- Over the last 50 ps:
  - ⟨P_int⟩ −0.1 ± 6.8 atm;
  - ⟨V⟩ 96,492 ± 143 Å³, density 1.2621 ± 0.0019 g/cm³, not converged: the
    volume was still falling (N3 continued it to about 1.276, §4.42) (classical 1.247–1.251:
    the induced dipoles add cohesion);
  - β_T = ⟨δV²⟩/(kT⟨V⟩) = 1.17e-4/atm, from only 13 independent samples, so
    about ±40 %;
  - τ_int of V 1.9 ps.
- H_npt drifts +0.68 kcal/mol/ps. That is the polarizable drift at tolpol
  1e-8: H_ext of the 20 ps polarizable NVT run that produced the start state
  drifted +0.76 kcal/mol/ps (§4.40).
- `check_npt_run`: the noise is recovered to 1.5e-6; mean z 0.0, variance
  1.0003.
- 2.40 SCF products per step; 28.4 ms/step with the check.

**Cost** (alternated A/B runs, 4,000 classical or 2,000 polarizable steps from
the N1 restarts):

| ms/step | classical | polarizable (tolpol 1e-8) |
|---|---|---|
| NVT | 6.25 | 23.75 |
| NPT, a move every 10 steps | 6.9 (+10 %) | 25.65 (+8 %) |
| NPT + `--barostat-check` | 7.45 (+19 %) | 27.4 (+15 %) |

- The NPT cost is the trace virial every 10 steps (4.8 and 17.4 ms, §4.40),
  plus about 0.15 ms per step for the move and the switch.
- The check doubles it.
- `--pcouple-every 20` halves both.

### 4.40 Virial and NPT, N1: virial, pressure, dispersion tail (2026-11-28)
N1 adds the pressure of bulk runs and the bulk C6 tail correction. NPT itself
(the C-rescale barostat) is N2.
- **New module `gomd/virial.py`.**
  - `make_virial(Dj, mol, recip, pol_parts, cut_capacity)` returns `virial(x,
    box, mu, idx_i, idx_j, mode, diag)`. That is W_aa = −dU/dε_a for a
    diagonal box strain ε, per term (`pair`, `recip`, `pol`, `bonded`, `excl`).
  - **U** is an fp64 energy of positions and box at fixed induced dipoles:
    - the energy spline of the pair term;
    - the shared explicit-k pass with its factors from the traced box;
    - for polarizable runs, C[−μ·E0(x) − ½ μ·T(x)μ]. E0 comes from the new
      `polarization_full` `field_exact`: the SCF field with the exact erfc/exp
      in its real-space and 1-4 fold-in parts instead of the 16,384-knot
      linear tables, whose derivative is a step function.
  - At SCF convergence the variational polarization energy is stationary in
    μ, so the dipoles' response does not enter (Hellmann–Feynman).
  - **W is the forward-mode derivative.** `jax.jacfwd` gives the three diagonal
    components, three tangents batched; `diag=False` gives the trace in one
    tangent.
  - **Modes of the strain:**
    - `molecular`, the one the pressure and barostat use: x_i + ε(x_i − d_i),
      with d_i the offset from the molecule's centre of mass (minimum image from
      the molecule's first atom), so wrapped sites are handled. Molecules stay
      rigid, so bonded, exclusion and 1-4 terms and the SHAKE constraints
      contribute nothing; bonded and excl are skipped in this mode.
    - `atomic`: atoms scale, lone pairs placed from them.
    - `affine`: every site scales, lone pairs too, for comparing with the
      textbook r ⊗ f and analytic Ewald tensors.
  - `kinetic(v, mode)`: centre-of-mass (molecular) or atomic 2 × KE tensor.
  - `constraint_virial`: Σ dᵢ f^c_i.
  - `dispersion_tail(D)`: E_tail = −(2π / 3 V r_c³) Σ_{i≠j} C_ij and the
    virial-route P_tail = 2 E_tail / V (W_tail,aa = 2 E_tail).
  - The loader now also exports `vdw_A`, `vdw_B` (the check integrates the full
    potential).
- **Integrator** (`make_md_step`):
  - `disp_tail=` adds E_tail(V) to every PE (`comps['etail']`).
  - `virial=`, `pressure_every=N` evaluate `pressure_terms(carry)` at the end
    of every N-th step inside the scan (`lax.cond`; zeros otherwise) and
    return `out['press']` = {W (ncomp, 3), K (3,)}.
  - `pressure_atomic=True` adds the atomic virial, the atomic K and the
    constraint virial from S['f'] − the physical force.
  - `pressure_diag=False` evaluates only the trace.
  - Electrodes, constant potential and slab dispersion are refused, for both the
    pressure and the tail.
- **Driver:**
  - `--pressure-every N` (default 0, off) adds the log column `P_atm` (the
    mean of the samples since the last line) and `<out>_pressure.csv` (P, the
    three axes, kinetic, each term, tail, V; atm).
  - `--pressure-check` adds the atomic pressure.
  - The pressure is refused with electrodes, PME, `--dipole-lr on` and
    `--propagate mlip`.
  - An `Initial pressure` line, and a closing `# pressure:` line with a
    5-block standard error.
  - `--dispersion-tail auto|on|off`: auto is on for bulk runs, off with
    electrodes and `--reference-parity`.
  - **The logged PE of bulk runs is now 105.0816 kcal/mol lower on
    `md-input`** (a constant at fixed V). The initial-PE line says so.
- **Checks** (`gomd/tests/check_virial.py`, RTX 5070, `md-input` input
  configuration, tolpol 1e-12; `md-output/test_check_virial.txt`, all pass):

  | Check | Classical | Polarizable |
  |---|---|---|
  | molecular virial vs central differences of the step energy (SCF re-solved, δ = 1e-8 and 3e-8, no pair crossing r_c) | 1e-8–8e-8 of the largest term | 2.5e-7–5.7e-6 (tabulated erfc); with the exact erfc (check 1b) 2e-9–1.2e-7 |
  | fixed μ, own energy, pairs inside r_c − 0.02 Å, δ = 1e-6 | 1–5e-10 | 1–6e-10 |
  | W_mol = W_at,pot − Σ dᵢ Fᵢ with F = −dU/dx (autodiff) | 3.9e-16 | 3.7e-16 |
  | the same with the step's own forces | 1.1e-6 (0.012 kcal/mol) | 1.2e-6 |
  | affine pair virial vs −Σ ff dx_a² (force spline) | 2.1e-14 | same |
  | affine reciprocal virial vs the reference tensor (`pkg/ewald._reciprocal_space`) | 2.3e-15 | same |

  - The polarizable step energy tabulates erfc. Its derivative differs from the
    analytic one by up to 0.013 kcal/mol in W_xx (0.008 atm), which check 1b
    separates.
  - The step's forces differ from −dU/dx by 3.6e-7 (rms, relative). The Ewald
    exclusion force takes the analytic derivative of erf while its energy uses
    the A&S polynomial (self-test check 1 allows 1e-4 for it). That explains
    the 1.1e-6 in the identity.
  - The force spline is the exact derivative of the energy spline (2e-14).
  - **Tail:** formula −105.081590, quadrature of A exp(−Br) − C r⁻⁶ +
    0.5e-4 (12/B)¹² r⁻¹² beyond 12 Å −105.081584 kcal/mol. The difference is
    the repulsive parts beyond r_c (5.6e-6). W_tail,aa −210.16318
    (quadrature −210.16316); P_tail −139.185 atm.
  - **Self-test check 9** (molecular virial vs differences of the classical PE;
    reciprocal vs the reference tensor): 2.2e-10 and 2.2e-15; 17/17 pass in
    79–89 s on the CPU.
  - **Input configuration** (the md-input coords.inp is at 504 K): classical
    P = +1358 atm (kinetic +274, pair +1365, recip −142, tail −139);
    polarizable +818 (pol −540).
- **Molecular against atomic pressure, 20 ps NVT at 296 K** (`--pressure-every
  10 --pressure-check`, 4,000 samples each):
  - The runs started from 10 ps of classical NVT from the 504 K input
    (`md-output/n1_cls_eq_restart`), plus 5 ps polarizable for the polarizable
    one (`n1_pol_eq_restart`). Outputs: `md-output/n1_{cls,pol}_20ps*`.

  | Run | molecular P | atomic P | molecular − atomic |
  |---|---|---|---|
  | classical, dt 0.5 fs | −174.9 ± 15.1 | −177.5 ± 15.4 | +2.5 ± 1.0 |
  | polarizable, dt 0.5 fs | −136.3 ± 62.3 | −139.4 ± 61.7 | +3.0 ± 1.0 |
  | classical, dt 1.0 fs | −160.7 ± 15.3 | −172.1 ± 15.1 | +11.3 ± 0.5 |

  (atm; standard errors from 5 block means.)
  - The difference is the same with and without polarization, and it grows
    as dt², by 4.5× from 0.5 to 1 fs.
  - It is velocity Verlet's bias on the fast internal modes. A harmonic mode
    sampled at dt has −⟨x·F⟩ = kT / (1 − (ωdt/2)²), so the atomic virial
    overshoots the kinetic term by about (ωdt/2)² kT per mode: 0.5 % for
    1,500 cm⁻¹ bends at 0.5 fs. For about 5,000 such modes that is about +3 atm.
    The molecular route sees no internal motion. Extrapolated to dt → 0 the
    difference is −0.4 ± 1.1 atm.
  - The molecular pressure is the barostat's.
  - The polarizable pressure falls from +100 to −300 atm over the 20 ps (it is
    still relaxing after the switch from the classical model), hence its larger
    error.
  - Cost with the check: 8.6 / 33.2 ms/step (two virials every 10 steps)
    against 6.3 / 23.4 without.
- **Fix found by the 1 fs run.** One atomic-virial sample in 4,000 was NaN; the
  molecular one was fine. The forward-mode derivative of the bend and torsion
  energies is singular at a straight angle or a planar dihedral (arccos′ and
  √′ at 0). In the atomic and affine modes the bonded virial is now Σ dᵢFᵢ from
  the bonded forces, which is exact for intramolecular terms. The checks are
  unchanged (identity 3e-16), and the 1 fs rerun has no NaN.
- **Cost** (RTX 5070, runs alternated three times, `n1_ab.py`):
  - One sample with the three diagonal components (tangents batched) costs
    11.6 ms classical and 37.8 ms polarizable; the step is 5.9 and 22.9 ms.
  - Sequential tangents (`lax.map`, a third of the memory) cost 13.5 and
    50.1 ms; the trace alone 4.8 and 17.4 ms.
  - In the scan, every 50 steps: classical 5.90 → 6.15 ms/step (trace
    6.05), polarizable 22.85 → 23.71 (trace 23.31).
  - The cost is per sample; there is no fixed per-step cost.
  - An earlier sequence of single runs suggested a 17 ms/step fixed overhead
    in polarizable runs. It was the laptop GPU's clock state (the baseline
    itself read 23.4 and then 39.5 ms/step between runs); compare timings
    only in alternated runs.
  - For N2 with coupling every 10 steps, the trace adds about 8 %.
- **Limits:**
  - Diagonal components only (orthorhombic box).
  - The hard cutoffs are not corrected beyond the C6 tail: real-space Coulomb
    is screened (erfc(α r_c) ≈ 1e-4), and the induced dipole–dipole
    interaction is cut at r_o = 12 Å without a taper on this input.
  - `--reference-pol-forces` drops the k-space Q–μ force but not its energy
    term in the virial.

### 4.39 Virial and NPT, N0: the box in the step state (2026-11-27)
Task 4 adds a virial and an NPT ensemble (C-rescale barostat, the user's choice;
plan in PROJECT_STATUS OPEN item 2). EDL runs stay NVT. N0 lets the box change
during a run, with no change to the physics.
- **Before N0** the box was fixed when each stage was built: the k-space factors
  (V, k = 2πn/L, the Gaussian weights), the polarization stages (`box`, and
  `el` = box/2 for the single-shift minimum image), the classical force sum, the
  lone-pair placement, SHAKE, drift and wrap, and the neighbor list.
- **Now:**
  - `make_md_step(dynamic_box=True)` keeps the box in the scan state, `S['box']`.
    Every stage takes it as an optional argument; None means the built-in box,
    which is the old code path.
  - `recip_shared.make_recip`: `tables(x, box=b)` computes the factors from a
    traced b. They travel in the tables, so energy, force and `qmu_grad` follow
    them. The integer k set does not depend on the box.
  - `polarization_full`: each box-dependent stage (fields, geometry, the Q–μ
    corrections, lone-pair damping, forces) takes `cell=` and uses
    (cell, cell/2). `compute(..., box=b)` passes it down.
  - `compute_all_forces(..., box=b)`.
  - Driver: `--dynamic-box` (for testing; NPT will set it). Bulk runs only: the
    driver refuses electrodes, constant potential, slab dispersion, Poisson
    output, the PME pass and MLIPs, whose setup bakes the box in.
- **Checks** (RTX 5070 laptop; md-input classical NVT and polarizable NVE at
  tolpol 1e-8, 1,000 steps; md-input3 2 V, 200 steps). The baselines were run on
  a frozen copy of the old code.
  - **GPU runs are not deterministic.** The fp32 `segment_sum` scatter order
    varies, so the old code run twice already differs by 0.0007 kcal/mol in PE
    after 1,000 steps. The new code differs from the old by 0.0015 (classical),
    0.001 (classical, `--dynamic-box`) and 0.003–0.004 (polarizable, with and
    without). That is chaotic growth from the same noise. The initial PE is the
    same to the printed digit.
  - **On the CPU, which is deterministic**, `--dynamic-box` and the fixed box
    give the same PE, KE and TE at every printed row (classical 20 steps,
    polarizable 10 steps).
  - **Timing**, alternating old and new three times:
    - classical: old 6.30 / 6.38 / 6.44, new 6.38 / 6.40 / 6.22, new with
      `--dynamic-box` 6.34 / 6.30 / 6.32 ms/step;
    - polarizable: 31.31 old, 31.42 new, 31.36 `--dynamic-box`;
    - EDL: 94.1 / 92.1 old, 94.1 / 94.1 new.

    So there is no measurable cost. A first single EDL run read 106 ms/step; it
    was a GPU clock state, gone on repeat.
  - `--dynamic-box` on md-input3 is refused with a message. The self-test
    passes 15/15.

### 4.38 Long-range dipole–dipole term, P7-4: the 2 V branch (2026-11-25 to 11-26)
- **Run:** `edl_lr_v2_seg001`, from the 0 V restart at t = 263 ps, term on,
  tolpol 1e-10.
  - `--cpm-dv 2.0 --cpm-ramp 10`; the Poisson average runs from the end of
    the ramp (273 ps).
  - It continues the 0 V state exactly: the initial PE and Q_lower equal
    the 0 V run's step 480,000. 94.7 ms/step.
  - Stopped at the user's request after the t = 493 ps restart
    (`md-output/edl_lr_v2_seg001_restart`).
  - Outputs: `_check.txt` and `_analysis.txt` in `md-output/`.
- **Electrode charge.**
  - Q_lower goes −0.23 → −0.61 e by the end of the ramp, then
    −0.706 ± 0.042 e over 393–493 ps. So ΔQ = −0.47 e for +2 V, which is
    0.30 μF/cm² for the cell (A = 1,157 Å²).
  - The fit over everything since the ramp is −0.46 ± 0.22 me/ps (10 ps
    blocks), −0.48 ± 0.16 (20 ps) and −0.40 ± 0.20 (40 ps), with the errors
    corrected for lag-1 autocorrelation.
  - **It is still creeping at about −0.5 e/ns.** APPLE&P alone crept at
    −0.36 e/ns at 1–2 ns after its branch.
  - A 100 ps second-half test (+0.21 ± 0.42 me/ps) cannot see this, so
    judge a plateau from the whole post-ramp period.
- **Potential profile.**
  - ψ is flat at 55–75 Å (+0.64 V above the lower electrode) and at
    120–155 Å (about 1.9–2.0 V).
  - Between them, 1.2–1.3 V drops over about 50 Å.
  - The drop ψ(117.5–127.5 Å) − ψ(67.5–77.5 Å) is +1.23, +1.28 and +1.24 V
    in windows 273–373, 373–423 and 423–473 ps. These are differences of
    the cumulative profile sums copied at each restart. The profile repeats
    bin by bin to within about 0.1 V.
  - The 0 V run's bulk is flat to within ±0.2 V (the same difference is
    +0.18 V).
- **What sits there.**
  - 31 of the 40 Zn²⁺ and about half the OTf⁻ are at 95–135 Å, and none of
    either is near the upper electrode. The per-slab counts are the same at
    0 V and 2 V.
  - z MSD of molecular centres over 200 ps: Pyr14⁺ and TFSI⁻ 1.8–2.0 Å²
    (D_z ≈ 4–5e-11 m²/s); Zn²⁺ and OTf⁻ 0.6–0.8 Å² (caged); DME
    3.9e-10 m²/s. The values are the same at 0 V.
- **Unresolved.**
  - Linear response at that Pyr/TFSI mobility under 24 mV/Å should move
    about 0.7 e in 200 ps and shrink the drop. Neither happens.
  - Either the drop is a structural potential tied to the frozen
    Zn²⁺/OTf⁻ arrangement, or transport over long distances is much slower
    than the 200 ps MSD shows.
  - If the drop is a field that will discharge at the present EDL
    capacitances, Q_lower would end near −1.4 e.
- **The fix at 2 V.** felt_field (273–493 ps, 60–150 Å) gives E_felt
  −0.009, E_tot −0.016 and E_free −0.023 V/Å, with P/ε₀ = 0.29 E_free.
  - The dipoles feel about the Poisson field. APPLE&P alone had
    P/ε₀ = 1.03 E_free and felt fields of −1.3 to −1.5 V/Å (§4.32).
  - ε∞ from the ratio (≈ 1.4) is poorly determined, because the bulk field
    is small and slab values swing by ±0.1 V/Å. The controlled check of
    §4.35 (≈ 2) stands.
  - Read ε∞ as 1/(1 − (P/ε₀)/E_free) for runs with the term on. felt_field's
    last line ("with the depolarization field …", 1.29 here) adds −P/ε₀ to a
    near-field factor that already contains it. That line is meant for
    `--dipole-lr off` runs (§4.32).

### 4.37 Long-range dipole–dipole term, P7-4: the 0 V equilibration and the early-stop check (2026-11-25)
- **Run:** `edl_lr_v0_seg001`, 0 V, from P7-3's 23 ps restart, term on,
  tolpol 1e-10. Planned to 1,003 ps (about 52 h on the laptop). The user
  asked to verify the fix first and stop early once it is confirmed.
- **Tool:** `python -m gomd.tools.edl_check PREFIX --ref REF1,REF2
  [--block 20] [--edl 10]` (the block default is 20 ps; the checks here used
  `--block 10`).
  - It reads a run while it is still being written (`read_dcd` now stops at
    the last complete frame).
  - Per block it prints Q_lower, the electrolyte's permanent-charge M_z
    about the mid-plane, and the net mobile charge and ion counts within
    `--edl` Å of each electrode, for the run and for a reference from the
    same start. It also prints the run's second-half Q trend.
  - Ion counts use the unweighted mean z of each molecule's sites, lone
    pairs included. The density CSV uses the centre of mass instead.
- **Result at t = 254 ps** (230 ps into the run;
  `md-output/edl_lr_v0_seg001_check.txt`). The reference is the APPLE&P-only
  0 V run (`edl_v0_seg001` + `seg002`):

  | t (ps) | Q_lower, term on (e) | Q_lower, APPLE&P alone | M_z, term on (e·Å) | M_z, APPLE&P alone |
  |---|---|---|---|---|
  | 23–33 | −0.107 | −1.103 | −13 | +68 |
  | 63–73 | −0.136 | −1.755 | −12 | +111 |
  | 113–123 | −0.150 | −2.425 | −17 | +190 |
  | 163–173 | −0.193 | −2.529 | −26 | +232 |
  | 243–253 | −0.216 | −2.728 | −28 | +260 |

  - Second half (138–254 ps), term on: Q_lower −0.208 ± 0.031 e, trend
    −0.20 ± 0.11 me/ps. APPLE&P alone at the same stage: −4.8 me/ps. On its
    plateau (583–1,003 ps): −0.37 me/ps at −3.0 e.
  - Block means flat since about 133 ps: Q −0.19 to −0.23 e, M_z −26 ± 3 e·Å.
  - Ion counts near the electrodes stay within ±1 molecule. The one change is
    OTf⁻ at the upper electrode, 3 → 4, at about 195 ps.
  - **The fix is confirmed.** After 230 ps the two models differ by 2.5 e in
    electrode charge, about 80 times the block sd, and by 290 e·Å in M_z.
    Where the residual −0.2 e comes from is not determined.
  - NVT H_ext +0.065 kcal/mol/ps; 91.8 ms/step.
- **Stopped at t = 263 ps** (2026-11-25), right after the restart write.
  - The restart `md-output/edl_lr_v0_seg001_restart` (t = 263.000 ps) is
    the 0 V start for what follows.
  - A SIGINT to the driver takes effect when the running jitted chunk
    returns, up to one `--print-every` interval later.
  - The Poisson, density and profile files are rewritten at every restart,
    so a stopped run keeps them up to its last restart.

### 4.36 Long-range dipole–dipole term, P7-3: physics check and timing (2026-11-24)
- **SCF tolerance with the term on** (NVE at 2 V, 1 ps, md-input3, from the
  same 2 ps NVT state; TE slope in kcal/mol/ps):

  | tolpol | TE slope | SCF products | ms/step |
  |---|---|---|---|
  | 1e-9 | +2.42 | 2.37 | 88.5 |
  | 1e-10 | **+0.04** | 3.00 | **94.3** |
  | 1e-11 | +0.04 | 3.47 | 99.3 |
  | 1e-12 | −0.02 | 4.00 | 105 |

  1e-10 is enough. **Driver default with the term on: tolpol 1e-10**
  (changed from P7-2's 1e-12); `--tolpol` overrides. For comparison,
  APPLE&P alone at 1e-9 is +0.3 at 69 ms/step. So the term costs +37 % per
  step in this NVE comparison (94.3 against 69 ms): +25 ms, of which ~6 is
  the tighter tolerance. The NVT production figure below, 94.8 against
  69.5 ms/step, is +36 %.
- **Static check on one frame** (`edl_v0_seg002_restart` at 0 V: the
  positions equilibrated under APPLE&P alone; dipoles and electrode charges
  from the coupled solve; `tests/p7_field_decomposition.py`). These are
  α-weighted bulk (60–150 Å) means of the z-field the dipoles feel, in V/Å:

  | | felt μ/α | from charges | APPLE&P dipoles | T_LR | Poisson E_free | P/ε₀ |
  |---|---|---|---|---|---|---|
  | off | −1.387 | −1.395 | +0.008 | 0 | −1.000 | −1.028 |
  | on | −0.543 | −0.814 | +0.007 | **+0.264 = −0.655 P/ε₀** | −0.419 | −0.403 |

  - T_LR supplies −0.655 P/ε₀, the far-field depolarization (continuum
    value −2/3 P/ε₀).
  - The APPLE&P near sum averages to about 0, as in the cubic-lattice test.
  - Against the charge field they feel, the dipoles now respond with
    P/ε₀ = χ′/(1 + 0.655 χ′) = 0.50 of it (ε∞ ≈ 2.0). APPLE&P alone gives
    0.74 (no depolarization).
  - Q_lower goes from −2.96 to +0.76 e, and the induced M_z from −646 to
    −247 e·Å.
  - **But on this frozen frame the charges' field at the polarizable sites
    exceeds the laterally averaged free field by −0.39 V/Å**, the same with
    and without the term. It is local structure: the ions and solvation
    shells were arranged under the overpolarized model. So P/ε₀ is still
    0.96 of the macroscopic E_free here, and only the dynamics can test the
    macroscopic screening.
  - `tests/p7_static_screening.py` prints the coarse Poisson-level
    comparison for one frame.
- **Dynamics:** 20 ps NVT at 0 V from md-input3 (t = 3 ps, the start of
  `edl_v0_seg001`), term on, tolpol 1e-10, β 0.30 (`md-output/p7_v0_lr20ps_*`;
  all numbers in `md-output/p7_v0_lr20ps_analysis.txt`). It is compared with
  the first 20 ps of `edl_v0_seg001` (APPLE&P alone, same start):

  | | APPLE&P alone | + full dipole Ewald |
  |---|---|---|
  | Q_lower, 3–4 ps (e) | +0.01 | −0.03 |
  | Q_lower, 12–13 ps | −0.51 | −0.03 |
  | Q_lower, 22–23 ps | −0.92 | −0.07 |
  | Q_lower, 13–23 ps mean ± sd | −0.73 ± 0.13 | **−0.06 ± 0.03** |
  | electrolyte M_z at 4 / 13 / 23 ps (e·Å, permanent charges) | +4 / +28 / +63 | −8 / −2 / −7 |
  | bulk E_felt = Σμ_z/Σα (V/Å) | −0.69 | **+0.006** |
  | bulk E_tot (Poisson) | +0.016 | +0.003 |
  | bulk E_free | −0.49 | +0.007 |
  | bulk P/ε₀ | −0.50 | +0.004 |
  | H_ext slope (kcal/mol/ps) | −0.34 (tolpol 1e-9) | −0.04 (1e-10) |
  | ms/step | 69.5 | **94.8** |

  The bulk fields are 60–150 Å means: APPLE&P alone over its 3–175 ps
  Poisson window, the term on over 13–23 ps.
  - **With APPLE&P alone, the electrode charge and the electrolyte's
    permanent-charge dipole grow together from the start**: about −0.05 e/ps
    and +3 e·Å/ps, on the way to the −3 e plateau the 1 ns run reached.
    **With the term on, neither grows.** Q_lower stays at −0.06 ± 0.03 e,
    and M_z fluctuates around 0. This is the unpenalized charge-separation
    mode of §4.32, and the term removes it.
  - With the term on, the dipoles in the bulk feel the macroscopic field
    (E_felt +0.006 against E_tot +0.003 V/Å). APPLE&P alone gives −0.69
    against +0.016.
  - The net ionic charge in each half fluctuates by ±1–3 e in both runs as
    ions cross the mid-plane. So it is not the signal; Q and M_z are.
  - **This run cannot measure ε∞.** At 0 V with the term on, there is no
    bulk field to screen. So the ratios `felt_field` prints for it
    (P/ε₀ / E_free = 0.60, "ε∞ ~ 1.59") are ratios of noise. The
    screening in a field was checked in P7-2 (2 V: Poisson drop 1.9998 V,
    ε∞ ≈ 2; §4.35). The 1 V / 2 V runs of P7-4 will give the time-averaged
    value.
  - Electrode against bulk potential at 0 V: −0.574 V for both electrodes
    (13–23 ps). APPLE&P alone gave −0.744 V over the 1 ns `edl_v0_seg002`,
    which is a different window, so this is not a comparison.
  - **Conclusion: the ±3 e at 0 V in P6 was the artifact diagnosed in
    §4.32.** The P6 0 V and 2 V equilibrations have to be redone with the
    term on (P7-4).
- **Timing at production settings** (RTX 5070 laptop, md-input3, 0.5 fs):
  94.8 ms/step with 3.00 SCF products, +36 % over APPLE&P alone (69.5).
  That is **52.7 h per ns** against 38.6. Colab L4 with the term on is not
  measured yet (81 ms/step without it).

### 4.35 Long-range dipole–dipole term, P7-2: unit checks (2026-11-24)
- **Found and fixed: the taper.** See §4.33: T_LR now subtracts τ(r)·T_erf
  for the listed pairs, in both the SCF factors and the force (with the
  −u τ′ d/r term). The reference has the same option (`taper=`).
- **`tests/check_dipole_lr.py`** (md-input3 slab, β 0.30, GPU, 134 s; all
  pass):
  - **Against the reference.** The engine's T_LR·μ is compared with
    `dipole_lr` (taper-weighted) for two sets of dipoles:
    - 300 random dipoles: the field differs by 2.8e-5 of the whole dipole
      field (3.0e-4 of T_LR), the T_LR forces by 1.8e-3.
    - 12 whole molecules (210 dipoles, 574 excluded pairs among them):
      1.2e-5 of the field, forces 4.8e-3.
    - These are the PME discretization error.
  - **β-dependence.** The model itself moves with β (it drops T_erfc beyond
    rc and blends across the taper): by 1.2e-4 of the field from 0.30 to
    0.25, and by 3.7e-6 from 0.30 to 0.35. The engine follows it. What is
    left is the PME error of the two β values: 2.3e-5 (0.25) and 9.3e-5
    (0.35, the larger PME error there).
  - **Symmetry.** T_LR, and the whole PCG operator, are symmetric to 1e-14.
  - **Bulk md-input** (8,716 sites, 3D tinfoil, PME), term on against off:
    - E_pol −7,049.65 → −7,047.28 kcal/mol (+2.37, +0.034 %);
    - polarization forces differ by 0.022 kcal/mol/Å rms (1.1 % of their
      rms), 0.52 at most;
    - dipoles differ by 1.5 % rms.
    - So the bulk model would change at the percent level in forces, which
      is why it stays off by default there.
- **`check_cpm_pol --dipole-lr on`** (md-input3, constant potential at 2 V;
  all pass):
  - The coupled solve equals the alternating one (|dq| 9e-10 e, |dμ| 1e-8).
  - The dipole equation holds with an independently built field
    (|α r| 2.8e-7).
  - Forces equal −dW/dx by central differences, with the charges and
    dipoles re-solved, to **1.1e-5** relative.
  - The Poisson drop is 1.9998 V for 2 V applied. Leaving the dipoles out
    of ρ gives 3.92 V, so the electronic screening is now a factor of about
    2 (ε∞ ≈ 2).
- **`check_polforce_fd --dipole-lr on`** (bulk md-input): forces equal
  −dE_pol/dx to 4.7e-4 relative (absolute ≤ 3e-5 kcal/mol/Å). With the term
  off the same check gives 8.5e-4, so this level is the tabulated erfc, not
  the new term.
- **Off is the old code.** With `--dipole-lr off`, the results are
  bit-identical, on the CPU, to the pre-P7 `pme.py` and
  `polarization_full.py`. Those files were rebuilt by removing the P7
  additions (`tests/p7_rebuild_pre.py`, back to their old 407 and 199
  lines). The comparison (`tests/p7_offparity_run.py`, log
  `md-output/check_dipole_lr_offparity.txt`) covers the md-input3 plain SCF
  and the coupled CPM solve at 2 V (charges, dipoles, energy, forces) and
  bulk md-input.
- **NVE at 2 V** (md-input3 from the 0 V restart: 2 ps NVT with a 1 ps ramp
  and the term on, then NVE; 1 ps each, slope of TE):

  | run | tolpol | TE slope, kcal/mol/ps | SCF products | ms/step |
  |---|---|---|---|---|
  | on | 1e-9 | +2.50, then +2.42 over the next ps | 2.37 | 88.5 |
  | on | 1e-12 | **−0.02** | 4.00 | 105 |
  | off (from the 2 V state) | 1e-9 | +0.33 | 2.6 | 69 |
  | off | 1e-12 | +0.51 | 4.09 | 82 |

  - With the term on, energy is conserved essentially exactly at 1e-12. At
    1e-9 the drift comes from the SCF stop: the long-range coupling makes
    the forces more sensitive to it, and smooth long-range residuals sum
    coherently.
  - **Driver default:** with `--dipole-lr on`, tolpol becomes 1e-12 unless
    `--tolpol` is given, as for damped charges (P5). P7-3 measures 1e-10
    and 1e-11 for a cheaper setting. (Superseded: since P7-3 the default
    with the term on is 1e-10, §4.36.)
  - The NVE Poisson drop is 2.0002 V for 2 V applied.

### 4.34 Long-range dipole–dipole term, P7-1: the engine (2026-11-24)
- **PME** (`forces/pme.py`, `make_recip_pme(..., dipole_beta=β)`).
  - `spread_dipoles(st, μ)` puts Σ μ_i·∇θ_i on the grid, the B-spline form of
    −μ·∇δ.
  - `potential_grid_dip` applies a second influence array with the dipole β
    on the same grid and FFTs.
  - The field is the existing `field_from_grid`.
- **Polarization** (`forces/polarization_full.py`, `dipole_lr=True`).
  - `geometry` folds −τ T_erf into the listed pairs' factors inside rc
    (`tfact += τ B1_erf`, `three_zf_l5 −= τ B2_erf`, with `_erf_kernels` in
    cancellation-safe form; τ was added in P7-2). It also builds the
    polarizable sites' PME stencils and the excluded-pair geometry once per
    step.
  - `lr_field(p, G)` is k-space + self (4β³/3√π) + planar (slab) on the
    polarizable sites, minus T_erf over the excluded polarizable pairs. It
    has 31,520 such pairs on md-input3: the `excl_set` pairs, which the
    neighbour list leaves out.
  - `scf` composes `lr_field` with any caller's `extra_op` (the CPM Schur
    term). The plain, coupled and damped solves all get it, and the
    operator stays symmetric (to 1e-15 on md-input3).
  - `force_lr` is the exact gradient at fixed μ: closed-form erf pair forces
    (listed and excluded), with the −u τ′ d/r term of the taper, and
    jax.grad of the dipoles' k-space energy through the stencils.
- **Driver.** `--dipole-lr auto|on|off`, `--dipole-beta`. A log line names
  the model.
  - It refuses the explicit-k pass, the Jacobi solver, a reaction field, and
    polarizable electrode sites (their frozen–frozen pairs are not in the
    neighbour list).
- **The dipole β** (`tests/spot_dipole_lr_pme.py`: T_LR·μ against
  `ewald2d_ref.dipole_lr`, 300 random dipoles on md-input3). The PME
  difference relative to the T_LR field:

  | β, grid, order | field rel rms | force rel rms |
  |---|---|---|
  | 0.35, 1.0 Å, 6 | 1.2e-3 | 2.7e-2 |
  | 0.35, 0.7 Å, 6 | 1.5e-4 | 4.5e-3 |
  | 0.35, 1.0 Å, 8 | 9.8e-5 | 2.2e-3 |
  | 0.30, 1.0 Å, 6 | 2.9e-4 | 6.4e-3 |
  | 0.25, 1.0 Å, 6 | 5.5e-5 | 1.3e-3 |

  - The error falls with grid, order and β, so it is discretization, not a
    bug. T_LR is a small part of the dipole field (rms 7e-4 against about
    1e-2 e/Å² near neighbours).
  - Relative to the whole dipole field, the PME error at β 0.30 is about
    1.5e-5, and the cutoff remainder T_erfc(r ≥ 12 Å) is 1e-6 (P7-0). At
    0.35 the PME error is 7e-5 and the remainder 1e-8. **Default 0.30.**
  - The forces are exact gradients of the PME energy, so energy
    conservation does not depend on this error.
- **Smoke test** (md-input3 from `edl_v0_seg002_restart`, 0 V, polarizable,
  slab dispersion, 200 steps NVT, β 0.35):
  - Off: E_pol −28,363.58 kcal/mol and Q_lower −2.95 e, as in the 0 V run.
  - On: E_pol −20,402.51 kcal/mol (+7,961), because the overpolarized
    dipoles of §4.32 collapse. Q_lower changes sign within 10 fs: +0.83 e
    at step 20, +1.00 e at step 200. That is the sign Q_upper = −M_perm/d_eff
    predicts for the electrolyte's M_z ≈ +307 e·Å, which confirms the
    diagnosis.
  - H_ext is steady in both (±0.6 kcal/mol over 200 steps).
  - 3.5 SCF products per step on, against 2.6 off (the state is far from
    equilibrium).
  - Speed: about 91 ms/step on, against 69–83 off, once warm. That is more
    than the +10–25 % estimate; P7-3 measures it properly.

### 4.33 Long-range dipole–dipole term, P7-0: the numpy reference (2026-11-24)
- **Models (user decision).** Two polarizable models are kept, because bulk
  and EDL are distinct systems. Both use APPLE&P's short range (Thole, 12 Å,
  taper, exclusions):
  - APPLE&P as validated, with real-space-only dipole–dipole: the bulk
    default;
  - APPLE&P + full dipole Ewald: the electrode (slab) default.
- **The added term.**
  - T_LR = T_kspace(β) + T_self + T_planar − Σ_(pairs r < rc) τ(r) T_erf(r),
    with T_erf = T_bare − T_erfc(β).
  - τ is APPLE&P's dipole–dipole taper (1 below rtaper, a cubic to 0 at
    ro = rc; on md-input3 it runs over 11.5–12 Å).
  - The erf part comes off every pair and image within rc, the excluded
    pairs included.
  - Inside rtaper the total is APPLE&P's T to round-off. Across the taper
    region it goes over smoothly to T_erf. Beyond rc it is the bare tensor up
    to T_erfc(r ≥ rc).
  - **Why τ (P7-2, 2026-11-24).** With an unweighted erf subtraction, the
    total would fall to 0 at rc with the APPLE&P taper and then jump to T_erf
    just beyond it. That makes a hole in the interaction over 11.5–12 Å and
    an energy jump of about the bare pair energy at rc.
    `check_dipole_ewald_ref` measures it on a pair across rc: the jump is
    1.0 of the bare pair energy unweighted, and 5e-8 weighted. The split
    identity with the taper holds to 2e-15. Without a taper (τ = 1)
    nothing changes.
- **Reference** (`forces/ewald2d_ref.py`, Gaussian units).
  - `dipole_B`: kernels B_0 = erfc(βr)/r and
    B_l = [(2l−1)B_(l−1) + (2β²)^l e^(−β²r²)/(β√π)]/r².
  - `dipole_real`, `dipole_recip`, `dipole_self`, `dipole_planar` are the
    parts. `dipole_ewald` gives the slab (EW3DC) or 3D-tinfoil sum, and
    `dipole_lr` gives T_LR.
  - `dipole_direct_lateral`: the 2D sum done directly over lateral images,
    with a continuum tail.
- **Checks** (`gomd/tests/check_dipole_ewald_ref.py`, all pass):
  - gradients by finite differences to 1e-10;
  - β-independence to 1e-14 (slab and 3D);
  - the slab sum against the direct 2D sum: 6e-9;
  - the APPLE&P split identity to 6e-15.
- **The dipole β.** The remainder T_erfc(r ≥ 12 Å) is 1e-4 of the field at
  the charges' β = 0.23 and 1e-8 at β = 0.35, so the dipoles get their own
  β ≈ 0.35.
- **Physics.** Deep in a uniformly polarized cubic-lattice slab:
  - the full sum gives the Lorentz field −(8π/3)P;
  - APPLE&P's 12 Å sphere gives exactly 0, which is the §4.32 defect;
  - APPLE&P + T_LR restores −(8π/3)P.

### 4.32 The 2 V equilibration and the missing long-range dipole–dipole field (P6-3, 2026-11-24)
- **The run.** `edl_v2_seg001` branches from the 0 V state at 1,003 ps,
  ramps to 2 V over 10 ps, then runs 1 ns (2,000,000 steps, 68.3 ms/step on
  the RTX 5070). Numerically it is clean:
  - no missed pairs; neighbour list at 80 % of capacity;
  - H_ext + W_psi drifts −312 kcal/mol/ns, the same as at 0 V
    (−1.1e-4 kJ/mol/ps per atom);
  - the Poisson drop is 1.998 V for 2 V applied.
- **The electrode charge has not levelled off.** Q_lower goes from −3.56 e
  after the ramp to −4.05 e at 1,753–2,003 ps, still moving −0.36 e/ns. The
  0 V state holds −3.01 e.
- **Finding.**
  - In APPLE&P (the reference, the base Fortran `WMI-MD.f`, and GOMD), the
    induced dipole–dipole interaction is real-space only: a 12 Å cutoff with
    a taper. Charge–dipole goes through Ewald (`recipQmu`), and the planar
    term holds the charges' M_z only (`recip_shared.py`).
  - With tinfoil bulk boundaries that is the model. In the slab, a dipole
    never feels the field of the bound charge −∇·P that the other dipoles
    make, so the depolarization field −P/ε₀ of the laterally averaged mode
    is missing.
- **Evidence** (from each run's `_profiles.npz` and `_poisson.csv`;
  `python -m gomd.tools.felt_field md-output/edl_v2_seg001` prints it):
  - In 60–150 Å, the mean field the dipoles feel, Σμ_z/Σα, is −1.32 V/Å at
    0 V and −1.55 V/Å at 2 V. The Poisson (total) field there is
    +0.03 V/Å.
  - The bound charge cancels the free charge (electrodes + permanent
    charges) to ±10 % at every z: P/ε₀ = 1.03 E_free.
  - The polarizability density gives χ′ = 4πΣα/V = 0.74, and the truncated
    μμ sum adds +0.38 P/ε₀. So P/ε₀ = 0.74 E_free/(1 − 0.28) = 1.03 E_free.
  - With the depolarization field included (−P/ε₀ + P/3ε₀), the same
    numbers give P/ε₀ = 0.51 E_free, i.e. ε∞ ≈ 2.0, the expected value.
- **Consequence.**
  - The laterally averaged charge-separation mode costs no electrostatic
    energy; it is marginally unstable (effective χ above 1). The ±5.3 e
    ionic imbalance between the two halves of the cell is therefore not
    penalized. It would relax within picoseconds with ε∞ ≈ 2.
  - The 0 V electrode charge (±3 e) and the slow growth of Q at 0 V and 2 V
    are probably artifacts. The EDL observables (σ, capacitance, profiles)
    from these runs should not be used.
- **Fix (proposed, not done).** Add the long-range dipole field:
  - dipoles in the PME (k-space μμ, self term, Σμ_z in the planar term);
  - minus the erf part for pairs within the cutoff, so the APPLE&P short
    range is unchanged.
  - Estimated cost: one more PME pass per SCF product, +15–25 % per step.

### 4.31 Thole damping of lone-pair fields (`--lp-damping`, 2026-11-19)
- **Why.** Lone-pair sites carry charge only: no polarizability and no
  repulsion against anything. In the reference and the Fortran a pair with a
  non-polarizable site gets the Thole constant c1 = 10⁶, i.e. no damping. So
  a lone pair's field on a polarizable atom is bare Coulomb at any distance,
  and the charge–induced-dipole attraction has no floor. On md-input3 a
  Zn²⁺ drives a TFSI⁻ nitrogen lone pair onto a sulfonyl O of the same ion
  every ~4–11 ps (§4.30), and the run blows up.
- **What.** The field at polarizable site i from a lone-pair charge q_j
  becomes q_j r_ij λ₃/r³, with λ₃ = 1 − exp(−c r³) and c = a/α_i. It
  falls to q c r as r → 0, so it is bounded.
- **The constant a** (`--lp-damping-a`). The default is 2.5, the user's
  choice (2026-11-19) after this comparison at the md-input3 start
  configuration:

  | a | E_pol change | lone-pair field reduction at 1.0 / 1.4 / 2.0 Å (H, α 0.35; O, α 1.0) |
  |---|---|---|
  | 0.2 (the dipole–dipole value) | +1,356 kcal/mol (9 %) | H 57 / 21 / 1 %; O 82 / 58 / 20 % |
  | 1.0 | +24 | H 5.7 / 0 / 0 %; O 37 / 6.4 / 0 % |
  | 2.5 | **+0.21** | H 0.1 / 0 / 0 %; O 8.2 / 0.1 / 0 % |

  With a = 2.5 the damping acts only below about 1.2 Å, where nothing sits
  in normal configurations, and the largest field a lone pair can put on an
  O is about 0.2 e/Å². Both a = 0.2 and a = 2.5 carry the reproduced
  collapse (a rerun from 1 ps before it) through without a blow-up.
- **How** (`polarization_full.make_polarization_parts(lp_damping=True)`):
  - The bare field is untouched. A correction −(bare field)·exp(−c r³) is
    added over the listed (lone pair, polarizable) pairs within 6 Å (weight
    1; 1-4 pairs weight −redQ, matching their scaled field; md-input3 has
    none). Excluded pairs carry no field and get none.
  - The pairs are compacted from the neighbor list once per evaluation;
    capacity `lp_pair_capacity` is the start count +30 %. The step reports
    the count (`nlp`) and the driver stops on overflow.
  - The force is `jax.grad` of μ·correction at fixed μ, so it stays the
    exact gradient. The field change enters the SCF, the energy and every
    path (bulk, coupled and damped constant potential).
- **Defaults.** On in the driver (`--lp-damping on`); `--reference-parity`
  turns it off. The library default is off, so the reference comparisons
  (self-test, P2–P5 checks) still test the reference force field.
- It is a change to the force field that the user chose, not a numerical
  fix. With a = 2.5 the change is confined to configurations that the
  undamped model cannot survive.
- **Validation** (`gomd/tests/check_lp_damping.py`; md-input3, a = 0.2 in
  checks 1–3; all pass):
  1. the correction equals a direct numpy sum over the 180,464 (lone pair,
     polarizable) pairs within 6 Å to 1e-14;
  2. lp_damping off is the reference field to round-off; the a table above;
  3. forces = −dE/dx with the dipoles re-solved, on a TFSI N, a DME ether O
     (both lone-pair parents) and an H 1.29 Å from a lone pair: 6e-5
     relative, the resolution of this difference quotient. The damping
     term alone at fixed dipoles matches finite differences to 2e-8;
  4. the damped field of a −0.179 e lone pair on an α = 1.0 site stays
     below 0.04 e/Å² for a = 0.2 as r → 0 (bare: 72 e/Å² at 0.05 Å).
- **MD with a = 2.5:**
  - **md-input3 at production settings:** polarizable, 2 V constant
    potential, dispersion on, NVT 300 K, 20 ps in two restart segments. The
    undamped model blew up at 4 and 11 ps; this run had no event in 40,000
    steps.
    - T was 300 ± 4 K and H_ext drifted −1.5e-4 kcal/mol/step, with 2.6
      PCG products per step.
    - The Poisson drop is 1.999 V at 2 V.
    - It cost 69.5 ms/step (64 without damping and dispersion).
    - The electrode charge is still rising after 20 ps (Q −1.72 e, sd 0.52,
      block error 0.25). The double layer needs the planned 1 ns of
      equilibration; the fluctuation capacitance of this window is drift,
      not a result.
  - **bulk md-input NVE** (2,000 steps, tolpol 1e-8): drift −2.0e-4
    kcal/mol/step against −1.8e-4 undamped, 24.2 ms/step.

### 4.30 Production outputs for electrode runs (P6-0, 2026-11-19)
- **Species** (`species.py`). Molecules are the connected components of the
  bond graph; lone-pair sites join their parent atom's molecule; frozen
  electrode sites are left out. A species is the set of molecules with the
  same element counts and net charge, named by an alias where there is one
  (Zn2+, OTf-, TFSI-, Pyr14+, DME, Li+, FSI-, …), else by Hill formula and
  charge.
- **Density profiles.** These come on the same samples and z grid as the
  Poisson profile (`--poisson-every`, `--poisson-bin`): the step adds, with
  linear assignment,
  - the site count of every force-field atom type (lone-pair types
    included), and
  - the molecular centre of mass of every species (z only: the slab does not
    wrap in z).

  `<out>_density.csv` holds number densities per Å³; multiply by 1660.539
  for mol/L.
- **Raw sums for segments** (`profiles_io.py`). `<out>_profiles.npz` holds
  the accumulators (charge, μ_z, electrode charges, site and molecule
  counts, sample count) with the grid, the electrode layers and the
  sampling window on the run clock. It is written at every restart and at
  the end. The Poisson and density CSVs are computed from it. The log adds
  the potential drops at each interface against the bulk (the middle 20 Å
  of the gap).
- **Run clock.** The driver reads `Time = … picoseconds` from the input
  `coords.inp`; a restart directory carries its time. The `time_ps` column
  of `<out>_charges.csv` and the sampling window continue across segments.
- **Trajectory** (`--traj-every N`, `io/trajectory.py`):
  - `<out>_traj.dcd` is CHARMM/NAMD DCD: all sites as float32, an
    orthorhombic unit cell per frame, the time step in AKMA units. The frame
    count is rewritten after every frame, so a run that stops early leaves a
    readable file.
  - `<out>_traj.pdb` is the topology: residue names ZN, OTF, TFSI, PYR,
    DME, GRA for the electrodes; residue number = molecule; lone-pair sites
    have no element.
  - Frames are taken at steps N, 2N, … of each segment (no step-0 frame), so
    segments join without duplicates. Each frame is 0.21 MB; one per ps is
    0.2 GB/ns.
  - `read_dcd` reads them back. VMD and MDAnalysis read the format, but
    neither is installed here to cross-check.
- **Merging segments** (`python -m gomd.tools.merge_segments SEG1 SEG2 …
  --out PREFIX [--skip-ps T] [--blocks 5] [--temp 300] [--dcd]`). Each
  segment counts up to its last saved state (the time of its `_profiles.npz`):
  a segment whose session died continues from that restart, so its later
  output is an abandoned branch and is dropped. The tool writes
  - the joined charges, profile sums, Poisson and density CSVs and DCD;
  - a summary: mean and sd of Q per electrode and layer with block errors;
    σ in μC/cm²; integral capacitance σ/ΔV of the cell; differential
    capacitance ⟨δQ²⟩/(k_B T A); the Poisson drops across the cell and per
    interface; and the per-interface capacitances σ/|drop|.
- **Validation** (`gomd/tests/check_outputs_p6.py`, md-input3; all pass):
  1. species: 480 DME, 40 Zn2+, 80 OTf-, 80 Pyr14+, 80 TFSI-. All 13,960
     mobile sites (2,000 lone pairs) are in 760 molecules, net charges are
     integral and the cell is neutral;
  2. DCD round trip: frames bit for bit, cell and header back. PDB
     coordinates, residue name and element are in their columns;
  3. the scan's site and centre-of-mass histograms after one step equal a
     direct numpy histogram to 2e-12;
  4. two segments' sums add exactly and give the same profiles.
- **Smoke test through the driver** (polarizable, 2 V, NVT, two 100 fs
  segments, the second from the first's restart, then `merge_segments
  --dcd`):
  - the clock runs 3.000 → 3.100 → 3.200 ps;
  - the boundary row is dropped (21 + 20 charge rows); 8 DCD frames;
  - drop across the cell 1.9998 V.
- **Force-field note:** in md-input3 the type `Zn 1` has mass 55.845 amu,
  iron's (Zn is 65.38). The species code names single-atom ions by their
  label and warns. Equilibrium averages do not depend on masses; Zn²⁺
  dynamics do.
- **Blow-up guard** (driver). The run stops with exit code 2 and writes no
  restart over the last good one when:
  - the SCF hits `--scf-max-iter` (opt out: `--continue-on-scf-cap`); or
  - a site moves more than the skin between neighbor-list builds.

  Before this, a blown-up run only warned, wrote a broken restart and kept
  averaging.
- **Force-field instability found by the 20 ps NVT check** (md-input3,
  2 V, polarizable). It happens every ~4–11 ps:
  - A Zn²⁺ bound to a TFSI⁻ sulfonyl O pulls that TFSI's nitrogen lone
    pair (charge only, 1.4 Å from N), opening S–N–S from 108° to 147°.
  - The lone pair then collapses onto the Zn-bound O of its own molecule
    (1.2 → 0.16 Å in 200 steps, the last four e-folding).
  - A lone pair is non-polarizable, so its field on a polarizable site is
    undamped (Thole c1 = 10⁶), and nothing repels it. The charge–induced-
    dipole attraction has no floor.
  - GOMD, the Python reference and the Fortran treat these pairs
    identically, so this is the model, not the engine. Production waits for
    the user's choice of remedy (PROJECT_STATUS 1b, P6).

### 4.29 Damped electrode charges and slab dispersion (P5, 2026-11-19)
- **Damped charges** (`--cpm-rate r`, default 1 = the exact solve). This is the
  old Fortran code's scheme, as the user described it: each step the charges
  move a fraction r of the way to the constant-potential charges.
  - Classical: q ← q_prev + r (q* − q_prev), q* the P2 solution at the new
    positions.
  - Polarizable (`cpm.damped_solve`): the target is the constant-potential
    solution at the predicted dipoles, q* = q₀ + Ã⁻¹Cᵀμ_pred. After the
    update the dipoles are solved at the fixed new charges (plain PCG with
    the field C q added, no Schur term), so the dipoles always sit at their
    minimum for the charges the forces use.
  - Step 0 uses the exact solve. The previous charges travel in the scan
    carry (`init_carry(q_e=...)`).
  - The electrode potentials then lag Ψ. The step reports dV_el, the actual
    potential difference between the electrodes (mean site potential, upper
    minus lower), and the rms spread of the site potentials around each
    electrode's mean. Both go to the log and to `<out>_charges.csv`.
  - Each update moves the charges off the minimum, so TE changes by the work
    of the update. The step logs
    dW_q = Δq·[A q_mid + ½(φ_ext,n + φ_ext,n−1) − sΨ],
    where φ_ext = b + φ_μ is the potential at the electrode sites from
    everything except the electrode charges (force-field charges and
    dipoles). The previous step's value travels in the carry.
    - At fixed positions this is the exact energy change, by the trapezoid
      rule on an energy quadratic in q. The dipoles' response to Δq enters
      through φ_μ at both ends.
    - In MD, averaging φ_ext over the two steps also adds velocity Verlet's
      cross term ½(F(q_n) − F(q_{n−1}))·ΔR: the drift into R_n ran with
      q_{n−1}, but the second half-kick uses forces at q_n.
    - The first version used φ_ext at q_n only. It missed both parts:
      6.3 % of the work at fixed positions with dipoles, and a systematic
      drift of TE − W_q in MD of 15–40 % of W_q (+0.3 kcal/mol in 400 steps
      classical, +0.8 polarizable).
    - The driver sums W_q and logs `TE-W_q` (with a ramp, `TE+W_psi-W_q`),
      which stays conserved.
- **Slab dispersion** (`--slab-dispersion`, `--disp-bin` 0.05 Å;
  `forces/slab_dispersion.py`). This is the long-range −C/r⁶ correction for
  a laterally uniform slab.
  - E_disp = (1/2A) Σ_ij C_ij u(z_i − z_j), with u(Δ) = −(π/2)/max(Δ², rc²)².
    This is the tail energy of Janeček (2006) and of WMI-MD's `surftrunc`.
  - C₆ comes per vdW type pair from the force field; lone-pair types have
    none.
  - Each step it is evaluated on a 0.05 Å z grid: linear assignment per type,
    a zero-padded FFT convolution, no z images. The force is `jax.grad` of
    that energy.
  - Two deliberate differences from `surftrunc`. `surftrunc` freezes the
    density for 50 ps, so the energy steps at every refresh; here the density
    follows the sites. `surftrunc`'s force from layers within rc is the sum of
    the pair forces beyond rc, −2πCnΔ/rc⁶, which is not the gradient of its
    energy. In a laterally uniform system the truncated pair energy already
    carries the matching boundary term (the cutoff sphere moves with the
    site), so the consistent correction force is −dE/dz: zero from layers
    within rc. The two forces differ by an rms of 1.4e-3 kcal/mol/Å on
    `md-input3` (max 0.015).
  - Only the tail beyond rc is corrected: not the taper region, not the r⁻¹²
    term. That matches `surftrunc`.
  - In the run4-resize input it was off: `lprofile`, the 4th flag of
    `mdrun.params` line 1, is `.false.`.
- **Validation** (`gomd/tests/check_cpm_p5.py`; `md-input3`, 2 V, rate 0.3,
  tolpol 1e-12; 13/13 pass):
  1. the exact solution is a fixed point of the damped update. Classical and
     polarizable both give the same charges back (8e-17 e), the same energy,
     forces to 2e-13 and dipoles unchanged, with zero update work, dV_el =
     2.00000000 V and a site spread of 1e-12 mV;
  2. logged update work = W(q_new) − W(q_prev) at fixed positions, for a
     2.3e-3 e update off the minimum, given the previous state's φ_ext.
     Classical: 1.4e-12 relative. Polarizable: 2.3e-10. With the new dipole
     potential at both ends the polarizable error is 6.3e-2: the dipoles'
     response is that large a share of the work;
  3. classical NVE at rate 0.3, 200 steps: TE − W_q stays flat (drift of the
     40-step means +0.16 against W_q −0.78 kcal/mol). The electrodes lag dV
     by up to 47 mV, with a site spread up to 4 mV;
  4. C₆ per vdW type pair equals the splines' C for all 729 charge-type
     pairs;
  5. grid E_disp = the direct O(N²) sum over all sites: −397.6144 vs
     −397.6131 kcal/mol (3e-6);
  6. force = −dE/dz by central differences to 3.5e-5 relative, and the
     lateral components are zero;
  7. `surftrunc` (3,600 slices) gives the same tail energy, −397.712
     kcal/mol (+0.025 %). Its force differs from the exact gradient by an
     rms of 1.4e-3 kcal/mol/Å (max 0.015; 3.6e-3 within 6 Å of the
     electrode), against an exact-gradient rms of 8e-4.
- **Speed** (alternated in one process, RTX 5070, ms/step):

  | run | exact solve | rate 0.3 |
  |---|---|---|
  | classical | 15.6 | 16.2 |
  | classical + `--slab-dispersion` | 16.0 | |
  | polarizable | 65.2 | 60.2 at tolpol 1e-9; 69 at the 1e-12 it needs |

  Damped charges are not faster with dipoles. The Schur applications they
  avoid cost about what the extra C and Cᵀ passes add, and energy
  conservation needs the tighter SCF tolerance. They are there to reproduce
  the old scheme, not to save time.
- **MD** (`md-input3`, 2 V, NVE, rate 0.3, 1,000 steps; linear fits over
  100 samples, kcal/mol per 1,000 steps):

  | run | W_q | TE − W_q |
  |---|---|---|
  | classical | −3.50 | −0.03 ± 0.46 |
  | polarizable, tolpol 1e-9, predicted SCF start | −4.28 | **+1.38 ± 0.17** |
  | polarizable, tolpol 1e-12, predicted start (4.0 products/step, 69 ms/step) | −4.28 | +0.08 ± 0.17 |
  | polarizable, tolpol 1e-9, cold start (7.1 products/step, 93 ms/step) | −4.37 | +0.08 ± 0.17 |
  | polarizable, exact solve (reference): TE | | −0.16 ± 0.17 |

  - Damped charges jump the SCF right-hand side by C Δq every step. A
    predicted start converged only to 1e-9 then leaves a dipole error that
    correlates with the motion, and its first-order force error does net
    work. The exact mode is immune, because charges and dipoles are
    converged together.
  - So with `--cpm-rate < 1 --polarizable` and no `--tolpol`, the driver
    uses 1e-12 (it says so in the log). An explicit looser `--tolpol` gets a
    warning.
  - The electrodes lag: the mean dV_el is 1.9960 V polarizable and 1.9971 V
    classical, and the rms spread of the site potentials is about 3–4 mV.
    The time-averaged Poisson drop agrees (1.9957 and 1.9971 V).
  - TE itself falls by the work of the damping: the lagging charges
    dissipate energy, which an NVT thermostat would replace.
- **Step-by-step energy decomposition** (scratch diagnostic, 100 steps,
  rate 0.3). For each step it computes the exact jump of the charge update
  (dipoles re-solved at q_{n−1}) and the exact Verlet cross term, from forces
  at q_{n−1}:
  - classical: logged W_q = Σ(J + c) to 4.9e-7 kcal/mol rms per step;
  - polarizable: 1.5 % (−0.411 vs −0.405 over 100 steps; 3.3e-4 rms per
    step). The dipoles' response at the mixed states (R_n, q_{n−1}) and
    (R_{n−1}, q_n) enters only at second order.

### 4.28 Constant potential in production runs (P4, 2026-11-19)
- **Voltage ramp** (`--cpm-ramp PS`). The electrode potentials are s(n)·Ψ,
  with s(n) = min(1, n·dt / t_ramp) at MD step n. s = 0 at the step-0 force
  call, so a run starts from the uncharged capacitor (charges induced by the
  electrolyte only) and the double layer builds over the ramp instead of the
  electrode charges jumping at step 1. `cpm.solve`, `charge_terms` and
  `coupled_solve` take the scale; the MD step derives it from `S['step']`.
  - The ramp counts from step 0 of this run. Leave it off when continuing
    from a restart that already reached the full potential.
  - While s changes, the Hamiltonian depends on time and TE is not conserved:
    the source does work. At fixed positions, dW/ds = −Ψ_full·q (W =
    min over q, μ of U − sΨ·q; envelope theorem). The driver integrates
    W_psi = ∫ Ψ_full·q ds by the trapezoid rule over every step and logs
    `dV`, `W_psi` and `TE+W_psi` (NVE) or `H_ext+W` (NVT). That sum is the
    conserved quantity through the ramp and after it.
- **Electrode charge file** (`--charge-every N`, default 10):
  `<out>_charges.csv` with step, time, the applied ΔV, Q_lower, Q_upper and
  the charge of every electrode layer, numbered bottom to top in each
  electrode (the header line gives each layer's z). The layer sums come from
  the step (`make_md_step(cpm_layer_id=...)`), so they cost nothing extra.
- **Time-averaged Poisson profile** (`--poisson-every N`, default 10;
  `--poisson-start`, default the end of the ramp; `--poisson-bin`, 0.1 Å).
  - Inside the scan (`make_md_step(poisson=...)`, carry `pois`), every N-th
    step adds the point charges and the induced μ_z per z bin, and the
    electrode charges per site.
  - Point charges and dipoles are assigned to the two nearest bin centres
    linearly (cloud-in-cell). Nearest-bin assignment moves each charge by up
    to dz/2, which shifts the potential drop: on `md-input3` it read 1.984 V
    at 2 V (−0.8 %).
  - `poisson.profile_binned` turns the sums into ρ(z) (mobile, electrode
    Gaussian marginals, bound −dP_z/dz), E(z) and Ψ(z). The driver writes
    `<out>_poisson.csv` at the end and at every restart, and logs the drop
    between the electrode interiors (all layers but the one facing the
    electrolyte) against ΔV.
- **Speed of the coupled solve.** Measured in one process, alternating
  100-step NVE chunks (`md-input3`, polarizable, 2 V, tolpol 1e-9), and per
  operator inside a 20-iteration `fori_loop`, which removes the ~1.3 ms
  launch floor a standalone call shows:

  | | before P4 | P4 |
  |---|---|---|
  | one Schur application C Ã⁻¹ Cᵀ μ | 6.2 ms | 3.1 ms |
  | real-space part of one C q | 1.43 ms | 0.18 ms |
  | MD, coupled constant potential | 69.3 ms/step | **63.8 ms/step** |
  | MD, polarizable with fixed electrode charges (reference) | 44.2 | 44.1 |

  - The gain is the padding. The electrode–electrolyte pair list has 30 %
    spare slots, and they all pointed at atom 0 and electrode site 0, so
    every scatter over the pairs (C q, its transpose, b, the charge forces)
    piled ~200 k zeros into one row. Unused slots now hold out-of-range
    indices, and the gathers whose transposes are scatters use
    `mode='fill'`, so the scatters drop them. This is the same fix as for the
    bulk pair kernels (2026-11-17, 46.2 → 32.9 ms/step).
  - The k-space part of C now spreads only the electrode charges, whose
    B-spline stencils are built once (the electrodes are frozen), and
    interpolates the field only at the 11,960 polarizable sites, whose
    stencils are built once per step (`cpm.prep_coupling`, `pme.stencil /
    spread / potential_grid / field_from_grid`). It equals the full pass to
    3e-17 relative, and Cᵀ to 2e-16. It makes one Schur application 20 %
    cheaper in a loop, but the MD step does not get measurably faster (64.0
    vs 63.8 ms/step). `cpm.cfield_full` keeps the full-pass form for the
    checks.
  - What remains (~20 ms/step over fixed charges): about 3.6 Schur
    applications per step (2.6 PCG products + the initial residual), C q₀
    for the right-hand side, the final Cᵀμ, the stencils and the real-space
    electrode–dipole force. Every one of them is needed for the solve to be
    the exact minimum that the Hellmann–Feynman forces assume.
- **Validation** (`gomd/tests/check_cpm_p4.py`; `md-input3`, polarizable,
  2 V, tolpol 1e-12, coupled solve):
  1. the restricted coupling equals the full PME pass: C q to 5e-15 and Cᵀμ
     to 3e-15 relative; the step energy is identical, forces agree to 3e-13
     kcal/mol/Å and charges to 3e-16 e;
  2. dW/ds = −Ψ_full·q(s) at fixed positions, by central differences in s
     (charges and dipoles re-solved), to 4.6e-7 relative at s = 0.25 and
     0.75: the identity behind W_psi;
  3. the layer charges add up to the electrode totals (2e-16 e);
  4. the scan's Poisson accumulator after one step gives the same Ψ(z) as
     `poisson.profile` on that configuration, to 1.5e-13 V over 2,050 bins;
  5. NVE through a 0 → 2 V ramp over 40 steps (80 steps in all): TE falls by
     10.26 kcal/mol (20-step means at the start and end), W_psi = 11.46, and
     TE + W_psi moves by +0.02. Step to step it spreads 1.94 kcal/mol, the
     same as TE alone after the ramp.
  - Linear assignment also tightened the P2/P3 Poisson checks (one
    configuration, 2 V): 1.9999 V (was 2.0033) and, with dipoles, 1.9997 V
    (was 2.0031).
- **MD** (`md-input3`, classical, 2 V, NVE, 0.1 ps ramp in a 0.2 ps run,
  nearest-bin Poisson assignment):
  - TE falls by 6.7 kcal/mol over the ramp; the source does
    W_psi = 6.06 kcal/mol; TE + W_psi stays within ±0.8 kcal/mol, the band of
    the run without a ramp;
  - the electrode charges grow from ±0.045 e (step 0, Ψ = 0) to ±0.20 e at
    the end of the ramp;
  - almost all the charge sits on the layer facing the electrolyte (−0.233 e
    of −0.221 e on the lower electrode, with +0.012 e on the next layer);
  - 16.0 ms/step, the same as without the P4 output.
- **MD** (`md-input3`, polarizable, coupled, 2 V, NVE, 0.05 ps ramp in a
  0.2 ps run, `main_scan`, linear Poisson assignment):
  - TE + W_psi stays within 3631.2–3632.6 kcal/mol through and after the
    ramp, while TE falls by about 10 and W_psi reaches 11.98;
  - the electrode charges grow from ±0.042 e to ±0.42–0.49 e;
  - the time-averaged Poisson drop over 61 samples after the ramp is
    1.9998 V at 2 V (−0.01 %);
  - 2.63 PCG products per step; 63.4–64.8 ms/step once the GPU left its slow
    clock state (113 ms/step for the first 160 steps).

### 4.27 Constant potential with induced dipoles (P3, 2026-11-19)
- **One energy:**
  W(q, μ) = W_P2(q) + ½ μ·(α⁻¹ − arf − T)·μ − μ·(E_ff + C q)
  is minimised jointly in q and μ, at fixed total electrode charge.
  - C q is the field of the electrode charges at every site:
    - the PME pass with q on the electrode sites (k-space + planar);
    - the real-space Gaussian part −q v′(r) r̂ over the electrode–electrolyte
      pairs, with v = [erfc(αr) − erfc(ηr)]/r and no Thole damping.
  - Cᵀμ, the potential at the electrode sites from the dipoles, is `jax.vjp`
    of the same map. So the two directions are exact transposes and the
    coupled matrix stays symmetric. This is the consistency that two
    separately written forces, as in OpenMM's AMOEBA with constant
    potential, do not have.
- **Solve** (`cpm.coupled_solve`). q is eliminated exactly:
  - q(μ) = q₀ + Ã⁻¹Cᵀμ, with q₀ the P2 charges (μ = 0) and Ã⁻¹ the inverse
    on the fixed-charge subspace;
  - PCG solves (α⁻¹ − arf − T − C Ã⁻¹ Cᵀ) μ = E_ff + C q₀, through
    `solve_scf_pcg(extra_op=...)`. Every product applies the Schur term
    with one C and one Cᵀ;
  - the energy is −½ COULOMB (E_tot·μ + μ·r), with E_tot·μ =
    E_rhs·μ + dq·Cᵀμ;
  - the ASPC predictor warm-starts μ as before.
- **Forces** (Hellmann–Feynman at fixed q, μ):
  - the P2 charge forces with the final q;
  - the usual dipole forces on the k-space tables built with all charges
    (`qmu_grad` with the electrode charges included);
  - −COULOMB ∇ of the real-space electrode–dipole energy
    (`edip_energy_real`, by `jax.grad`).
- **Driver:** `main_scan --polarizable --cpm-dv V` (PCG required).
  `make_md_step(pol_parts=...)` routes the polarizable term through the
  coupled solve.
- **Validation** (`gomd/tests/check_cpm_pol.py`; `md-input3`, 2 V,
  tolpol 1e-12; all pass):
  1. coupled solve = an alternating solve (dipoles at fixed q, then q at
     fixed dipoles): charges to 5e-9 e, dipoles to 1.3e-6 e Å, the tolpol
     level. That takes 11 PCG products, against 57 full alternations.
  2. the dipole equation holds against a field rebuilt without the coupling
     operator (fresh PME with the final charges + numpy Gaussian field):
     max |α(E_tot − Aμ)| 5.8e-7.
  3. forces = −dW/dx by central differences with q and μ re-solved at every
     displacement, to 1.1e-5 relative. Checked on atoms 2 Å from the
     electrode and 66 Å away.
  4. Poisson profile with the dipoles' bound charge: a 1.9997 V drop at 2 V
     (−0.01 %; 2.0031 V with the nearest-bin assignment used before P4).
     Without the dipoles in ρ it would be 6.76 V, so Cᵀ carries
     the physics.
  - The default pair kernel sums its energy over 7.7 M pairs in fp32: the
    energy moves in about 5e-4 kcal/mol steps, too coarse for central
    differences at 1e-4 Å, though its forces equal the fp64 ones. The check
    therefore uses the fp64 kernel. Per term, all fp64 classical pieces pass
    finite differences on `md-input3` to ≤1.2e-6.
- **MD** (`md-input3`, polarizable, 2 V, NVE, 200 fs, tolpol 1e-9):
  - TE stays within ±0.9 kcal/mol with no drift, the same band as without
    electrodes;
  - 2.60 PCG products per step, against 2.38 without electrodes;
  - electrode charges ±0.43–0.51 e, against ±0.21 e for the non-polarizable
    electrolyte and ±0.45 e at step 0;
  - about 69 ms/step at P3, against 44 without constant potential; 64
    ms/step since P4 (§4.28).

### 4.26 `cpm.py` — constant-potential electrodes (P2, 2026-11-18)
- **Model** (Siepmann & Sprik 1995; Reed, Lanning & Madden 2007): every
  electrode site carries a Gaussian charge q (η = 1.979 Å⁻¹ by default,
  `--electrode-eta`). Each step the charges minimise U − Ψ·q at a fixed total
  (the cell is neutral), so the potential dU/dq at every site of an electrode
  equals its Ψ. The charges are solved exactly each step; there is no lag.
- **Setup:** `make_cpm`.
  - A, the electrode–electrode matrix, is built once from three parts:
    - real-space Gaussian–Gaussian pairs, [erf(ηr/√2) − erf(αr)]/r within
      r_c;
    - the self terms, 2(η/√(2π) − α/√π);
    - the k-space (+ planar) response of the very PME pass the dynamics
      uses, from unit charges vmapped in batches. That keeps the solve
      exactly consistent with the forces.
  - A is factored by Cholesky; A⁻¹ and A⁻¹1 are kept (3,584 sites:
    103 MB, about 6 s).
- **Per step** (`make_md_step(cpm=...)`; `--kspace pme` is required):
  1. b = the PME potential of the force-field charges at the electrode sites
     (the electrodes are at zero there), plus the real-space
     electrode–electrolyte part [erfc(αr) − erfc(ηr)]/r over the
     electrode–electrolyte pairs, compacted from the neighbor list each
     step.
  2. q = A⁻¹(Ψ − b) − A⁻¹1·(1ᵀA⁻¹(Ψ − b) − Q)/(1ᵀA⁻¹1).
  3. A second PME pass with all charges, plus the real-space
     electrode–electrolyte term, ½ qᵀA_real q and −Ψ·q.
  - Forces are Hellmann–Feynman (Coulomb at fixed q). The reported PE is
    U − Ψ·q, the conserved quantity.
- **Driver:**
  - `main_scan --cpm-dv V` sets Ψ_upper − Ψ_lower. The lower electrode is at
    −dV/2 and the upper at +dV/2, or `--cpm-psi-lower` sets the lower one.
  - Needs the electrodes and `--slab-height`. Refused with `--polarizable`
    until P3. (Lifted in P3, §4.27. The current driver also needs PME and,
    with induced dipoles, the PCG solver.)
  - The log adds Q_lower / Q_upper columns. Overflowing electrode–electrolyte
    pairs stop the run.
- **Units:** Ψ is converted with 23.0605 kcal/mol/e per V. APPLE&P's Coulomb
  constant is 332.08, against CODATA's 332.0637, so the model's volt is
  5.1e-5 off the physical one. Compare potentials in model units.
- **`gomd/poisson.py`:** the laterally averaged ρ(z) is built from three
  parts: binned point charges, the 1D marginals of the electrode Gaussians,
  and −dP_z/dz from induced dipoles. Integrating with zero field below the
  stack gives Ψ(z) in V.
- **Validation** (`gomd/tests/check_cpm.py`, all pass):
  1. charges solved on the GPU, potentials evaluated by the exact 2D Ewald
     reference: φ − Ψ is the same on every electrode site to 5.6e-9 V
     (small cell, 144 Gaussian sites and 12 points);
  2. gauge: (−½, +½) V and (0, 1) V give the same charges to 4e-16 e;
  3. forces on the electrolyte at the solved charges = reference to
     7.5e-6 kcal/mol/Å;
  4. finite differences of W = U − Ψ·q, with the charges re-solved at every
     displacement = the Hellmann–Feynman force to 6e-8 kcal/mol/Å;
  5. `md-input3` empty capacitor at 1 V: Q = 0.059559 e against A·ΔV/(4πd) =
     0.059371 e (+0.32 %; Reed et al. +0.18 %). The inner layer carries
     105.2 % of the electrode charge; the layers behind it alternate
     −5.5 %, +0.29 %, −0.01 %, the metallic screening pattern of Siepmann &
     Sprik's Table II;
  6. a +1 e charge at z = d/4 between grounded electrodes induces
     −0.7508 / −0.2492 e (images: −0.75 / −0.25); at d/2, −0.5000 / −0.5000;
  7. Poisson profile of one `md-input3` configuration at 2 V: a 1.9999 V
     drop between the electrode interiors (−0.00 %; 2.0033 V with the
     nearest-bin assignment used before P4), flat to 0.2 mV inside
     each electrode.
- **MD** (`md-input3`, classical APPLE&P, slab 205 Å, PME, ΔV 2 V, NVE,
  200 fs):
  - U − Ψ·q + KE stays within ±0.8 kcal/mol with no drift.
  - The electrode charges grow from ±0.164 e to about ±0.23 e as the double
    layer forms; the empty capacitor would hold ±0.119 e.
  - 15.7 ms/step on the RTX 5070, against 16.4 ms/step for the same run
    without constant potential. The second PME pass, the
    electrode–electrolyte pairs and the 3,584² matvec cost nothing
    measurable, within the GPU's clock noise.

### 4.25 `forces/pme.py` — smooth particle-mesh Ewald (2026-11-18)
- **What:** `make_recip_pme(box, q, alpha, spacing=1.0, order=6, slab)` is
  SPME (Essmann et al. 1995) with the same interface as
  `recip_shared.make_recip`, so the classical force, the SCF field and the
  charge–dipole force use it unchanged. `rt` also carries `phi`, the
  reciprocal (+ planar) potential at each site, and the charges can be
  passed per call; both are for the constant-potential electrodes.
- **How:**
  - Cardinal B-spline spreading, FFT convolution with B(m)·C(m), and
    interpolation of φ and E.
  - force = q E, which is exactly −∂E/∂x of the SPME energy.
  - `qmu_grad` is the autodiff of Σ μ·E through the same discrete pipeline,
    so it is exactly consistent with the field the SCF uses. There is no
    hand-written dipole spreading.
  - The slab planar term is as in `recip_shared`.
- **Driver:**
  - `main_scan --kspace auto|explicit|pme` (`--pme-spacing`, default 1.0 Å;
    `--pme-order`, default 6).
  - `auto` picks PME when electrodes are set and the explicit-k sum
    otherwise, so bulk runs keep the reference code's k-space.
  - `--reference-parity` forces explicit.
- **Gaussian electrode charges enter k-space as points.** Their width is an
  exact short-ranged real-space correction, −erfc(ηr)/r: energy and forces
  agree to 4e-15 with the Gaussian-factor form; site potentials agree up to
  a uniform constant.
- **Validation:**
  - `gomd/tests/check_pme.py`, 300 random charges, slab and bulk:
    - at 0.5 Å / order 8, PME = converged explicit-k to 4e-9 (energy) and
      5e-10 (field), with errors falling steadily with spacing and order;
    - force = −∇E to 8e-14;
    - `qmu_grad` = analytic explicit-k to 3e-9.
  - Self-test check 8b (`md-input`): PME 1.0 Å / order 8 = explicit-k
    14/14/14 to 3e-7. The self-test is now 15/15.
- **Accuracy and cost on the `md-input3` slab** (α 0.23, vs explicit
  11/11/66; table in `md-output/kspace_convergence_pme_md-input3.txt`).
  The GPU time is one pass with energy, force and the Q–μ gradient on the
  RTX 5070.

  | k-space | F rms / max (kcal/mol/Å) | electrode φ rms / max | GPU |
  |---|---|---|---|
  | explicit 7/7/25 | 0.035 / 0.40 | 3.4 / 10.6 mV | 20–40 ms |
  | explicit 8/8/35 | 0.0022 / 0.036 | 0.18 / 0.60 mV | 70–84 ms |
  | PME 2.0 Å p6 (18×18×108) | 0.0009 / 0.021 | 0.014 / 0.077 mV | 2.7 ms |
  | PME 1.5 Å p6 (24×24×144) | 0.0001 / 0.0026 | 0.002 / 0.016 mV | 2.9 ms |
  | PME 1.0 Å p6 (36×36×216), default | <1e-4 / 0.0002 | 0.0001 / 0.0008 mV | 3.5 ms |
  | PME 1.0 Å p8 | <1e-4 / <1e-4 | ~0 | 5.6 ms |
- **MD:**
  - `md-input3` slab, polarizable NVE over 200 fs with PME: TE within
    ±1 kcal/mol; 44 ms/step, vs 57–67 with explicit 7/7/25.
  - Bulk `md-input`: about even, 22.5–24.4 vs 21.7 ms/step, with a
    standalone pass of 2.6 vs 3.6 ms.
  - The laptop GPU switches between two clock states (bulk: ~22 vs
    ~34 ms/step), so compare timings only within a run, or alternate runs.
- **Harness note:** the WSL VM has 7 GB of RAM. Scoring several large k-space
  settings in one process gets the process killed, so
  `kspace_convergence.py --cache` stores the prepared cell and the reference
  for one-setting-per-process runs.

### 4.24 Slab electrostatics: 2D Ewald (constant-potential task, P1, 2026-11-18)
- **`forces/ewald2d_ref.py`**: fp64 numpy references for point and Gaussian
  charges, for small N. Each returns the energy, the potential at each site
  (dU/dq, which a constant-potential electrode needs) and the forces.
  - **`ewald2d_exact`:** the 2D Ewald sum (Hu, JCTC 2014 eqs 37–39) with
    Gaussian charges as in Reed et al. 2007 (eq A31).
    - Pair smearings: 1/σ² = 1/α² + 1/η_i² + 1/η_j².
    - Unlike Reed's A31, the real-space kernel keeps the full
      erf(s r)/r − erf(σ r)/r. For graphite (C–C 1.41 Å, η 1.979 Å⁻¹) the
      term Reed drops is 0.6 % at nearest neighbours.
  - **`ewald3dc` / `recip3d`:** the 3D sum in a box taller than the slab plus
    the planar dipole term 2π M_z²/V. This is the trapezoid rule for the
    2D sum's k_z integral.
- **GPU path:** `recip_shared.make_recip(..., slab=True)` adds the planar term.
  - Energy: + 2π M_z²/V, with M_z = Σ q z.
  - The field gets a uniform −4π M_z/V in z, so the classical force, the
    SCF field and the charge–dipole energy all carry it.
  - `qmu_grad` gets −4π q_l Σ μ_z / V.
  - Induced dipoles do not enter M_z: APPLE&P's μ–μ interaction is real-space
    only (RF/taper), so it has no k = 0 term. (This holds with
    `--dipole-lr off`. With the long-range dipole term on, the default for
    slab runs since P7, the planar term includes the dipoles' Σμ_z; §4.34.)
- **Driver:**
  - `main_scan --slab-height` turns the planar term on; `--no-planar-term`
    turns it off, for comparisons.
  - `--kmax kx,ky,kz` overrides the k-limits; restarts keep them.
  - The log names the k-space mode.
- **Validation** (`gomd/tests/check_ewald2d.py`; 184 sites: 4 Gaussian layers
  plus 40 points, in a 12 × 13 Å cell):
  - exact 2D sum independent of α (0.3 / 0.4 / 0.5): energy, site potentials
    and forces to 2e-15;
  - isolated Gaussian–Gaussian and point–Gaussian pairs in a 300 Å cell:
    analytic energy to the predicted lateral-image term (1.5e-6);
  - 3D sum + planar term vs exact, as the vacuum gap grows (Lₓ 12 Å):

    | gap | 18 Å | 24 Å | 36 Å | 48 Å |
    |---|---|---|---|---|
    | max dF | 5e-7 | 3e-8 | 7e-11 | 2e-13 |

    This tracks exp(−2π·gap/Lₓ). Without the planar term the error stays at
    6e-2.
  - GPU pass = numpy reference to 2e-13 kcal/mol/Å; force = −∇E; `qmu_grad`
    = autodiff.
  - For `md-input3` (Lₓ 33.8 Å) the 76.8 Å gap of the 205 Å slab puts the
    image error near exp(−14).
- **k-space convergence on the `md-input3` slab** (α 0.23, reference
  11/11/66; `gomd/tests/kspace_convergence.py`, table in
  `md-output/kspace_convergence_md-input3.txt`):

  | kmax | k-vectors | dE (kcal/mol) | F rms / max (kcal/mol/Å) | field rms (V/Å) | electrode φ rms / max | GPU pass |
  |---|---|---|---|---|---|---|
  | 7/7/25 (input, scaled) | 2,535 | −14.0 | 0.035 / 0.40 | 5e-3 | 3.4 / 10.6 mV | 36 ms |
  | 8/8/35 | 4,645 | −0.80 | 0.0022 / 0.036 | 3e-4 | 0.18 / 0.60 mV | 70 ms |
  | 9/9/45 | 7,639 | −0.028 | 0.0001 / 0.0015 | 9e-6 | 0.004 / 0.015 mV | does not fit 8 GB |

  - The real-space cutoff error at α 0.23 and 12 Å is roughly 0.005
    kcal/mol/Å (Kolafa–Perram estimate; erfc(α r_c) = 9.5e-5). That makes
    8/8/35 the balanced choice.
  - In a full polarizable step on the 8 GB RTX 5070, 8/8/35 does not fit:
    each (sites × k) fp64 table is 652 MB and the pass keeps several. It
    needs Colab (L4 / A100) until the pass is made memory-lean (k-chunked or
    PME).
- **NVE in the slab with the planar term** (7/7/25, 200 fs): TE within
  3640.3–3642.2 kcal/mol, the same band as without it.
  - With neutral electrodes the term is small (0.02 kcal/mol at step 0).
  - It will dominate once the electrodes carry charge: ±5 e, 108 Å apart,
    gives about 2,500 kcal/mol.

### 4.23 `electrodes.py` — fixed electrodes (constant-potential task, P0, 2026-11-18)
Sets up an electrode | electrolyte | electrode cell with both electrodes held
fixed. Their charges are still the force field's (0 for graphite Cg); P2 makes
them variable (design in `PROJECT_STATUS.md`, task 3).
- **Driver options** (`main_scan`):
  - `--electrode-lower SPEC --electrode-upper SPEC`. A SPEC is
    `first:N`, `last:N`, `a-b` (1-based, inclusive) or single indices,
    comma-separated. The electrodes are normal to z, lower below the
    electrolyte; other axes are not supported yet.
  - `--electrode-geometry flat|snapshot` (default flat).
  - `--slab-height L` (Å).
  - `--dt` (fs) overrides `mdrun.params`; it is a general option, added for
    the time-step tests.
- **Layers.** Each electrode is unwrapped in z about its first atom and split
  into layers at gaps > 1 Å.
- **Flat geometry.** Each layer goes to its mean z. A layer that is a graphene
  sheet commensurate with the box (4·nx·ny atoms; a rectangular cell of
  3b × √3b in either orientation) is snapped onto the ideal lattice:
  - every atom goes to its nearest ideal site, one-to-one, with the lattice
    offset fitted per layer;
  - other layers keep x, y and are only flattened.
  - On `md-input3` each sheet is 8 × 14 cells, b = 1.4100 Å, armchair along
    x. In-plane moves were rms 0.04–0.05 Å, at most 0.14 Å.
- **Slab layout.** The box becomes L tall. The stack is centred, with vacuum
  above and below; the vacuum must be at least rlist.
  - Every mobile site keeps its height above the lower electrode's bottom
    layer, measured going up the old box. A stack that the input wrapped
    across z comes out whole.
  - kmax_z scales with the height (16 → 25 for 131.6 → 205 Å), which keeps
    the z k-space cutoff.
  - The k-space sum is still 3D Ewald with tinfoil boundaries until P1 adds
    the planar dipole term. (Done in P1, §4.24; `--no-planar-term` keeps the
    3D sum for comparisons.)
- **Freezing.**
  - Electrode velocities are zeroed and `D['frozen']` is set.
    `make_md_step(frozen=...)` removes frozen atoms from the moved, kicked
    and thermostatted set.
  - NVT COM-velocity removal is off with fixed atoms present: they take
    momentum, so the mobile COM momentum is not conserved, and ndof does
    not count it.
  - ndof loses 3 per frozen atom and regains any SHAKE constraint dropped
    between two frozen atoms.
  - Dropped terms: bonds, bends and torsions among frozen atoms only; also
    out-of-plane terms, which GOMD never evaluates. The driver now refuses
    out-of-plane terms on mobile atoms; it used to ignore them silently.
  - The device neighbor build (`skip=` mask) and the one-time host build
    both leave out frozen–frozen pairs.
  - The PE therefore excludes the constant frozen–frozen terms.
- **Loader:**
  - `conn['deforms']` carries the out-of-plane list.
  - `pkg` reads `params.h` limits (`constants.apply_params_h`; only raised,
    and none is used inside numba code).
  - `pkg` reads Fortran `d` exponents in `mdrun.params` (`_ffloat`).
- **Tests:**
  - `gomd/tests/check_electrodes.py` (CPU): flat ideal graphene to 5e-10 Å,
    layer spacings equal in both layouts, the electrolyte inside the gap
    and moved rigidly (3e-14 Å over 621k pairs), and the dropped-term and
    ndof counts (46632 → 35880).
  - MD on `md-input3`, polarizable, RTX 5070: in every run the frozen atoms
    moved 0 Å with zero velocity.
    - NVE over 200 fs: TE within ±1 kcal/mol at dt 0.5 fs and ±0.4 at
      0.25 fs, with no drift.
    - Slab restart round trip: the continuation tracks the uninterrupted
      run to 0.005 kcal/mol.
    - Bulk self-test still 14/14.

### 4.22 MLIP-only systems and driver (2026-11-17, task 2)
MLIP runs use systems without lone-pair sites: the MLIP knows only real atoms.
They are validated separately from the PFF.

- **`io/make_lp_free.py`**: `python -m gomd.io.make_lp_free --input-dir
  md-input --out-dir md-input2` loads a GOMD system the usual way and drops
  every lone-pair site. It writes `system.xyz` (elements from the
  force-field masses; positions wrapped into the box; velocities and masses
  unchanged; `site` = the index in the source system; charge = the source's
  total, 0 here; spin 1) and a README.
- **`io/xyz.py`**: one-frame extended XYZ. The comment line holds
  `Lattice=`, `Properties=species:S:1:pos:R:3:vel:R:3:mass:R:1:site:I:1`,
  `pbc`, `charge`, `spin`, `time_ps` and, in restarts, `nhc_xlogs/vlogs/glogs`.
  Velocities are in m/s, not ASE's units. Orthorhombic cells only.
- **`mlip_md.py`**: `python -m gomd.mlip_md --input md-input2/system.xyz
  --mlip uma|mock [--ensemble nvt] [--fd-check N]`.
  - The MLIP runs in its own process through `mlip/server.py`, as in §4.17.
  - Velocity Verlet with v += dt/2 · 41.84 F/m and x += 1e-5 dt v. There are
    no constraints, so dt ≤ 0.5 fs and ndof = 3N − 3.
  - COM momentum is removed at the start and after each NVT step, as a
    uniform shift.
  - NVT uses `thermostat.py`'s chain on the CPU (`JAX_PLATFORMS=cpu`; the GPU
    is the MLIP's), in fp64 (`jax_enable_x64`).
    - **Until 2026-11-18 this ran in fp32**, which rounded v and the chain
      state every half step. H_ext then drifted ~ −6e-4 kcal/mol per step,
      independent of dt (2,002 atoms).
    - The chain length defaults to 3 (`--nhc-chain`), not mdrun.params' 1. A
      single thermostat rings at its own period on a flexible cluster:
      sd(T) 24 K with 1 vs 5.9 K with 3, the canonical value being 5.4 K
      (mock, 1 ps).
    - A restart whose chain has another length starts a fresh chain, and
      the log says so.
    - `nhc_half` and `nhc_energy` are `jax.jit`-compiled once. Run eagerly,
      the chain's unrolled scalar ops cost ~57 ms/step on Colab's CPU; they
      now cost ~1 ms/step.
  - Log columns: `step PE KE TE [T H_ext] ms/step mlip_ms`. A closing
    summary gives the drift and sd of TE / H_ext and the mean T.
  - `--fd-check N` checks forces against a 4-point central difference of
    the energy on N atoms, at the start and at the end. The step is `--fd-h`,
    default 0.01 Å. The error is O(h⁴) plus ~ε/h for an energy rough at ε;
    UMA in fp32 has ε ≈ 1e-3 kcal/mol, which a 2-point stencil at 1e-3 Å
    turned into ~0.5 kcal/mol/Å of noise. The log gives both the relative
    and the absolute difference.
  - Before each check, an **energy probe** looks at how finely the model
    resolves E. It evaluates E twice at the same configuration, then moves
    the atom with the largest force by 1e-4, 1e-3 and 1e-2 Å along that
    force and compares ΔE with −|F|·s.
    - This matters because UMA's omol head predicts absolute DFT energies
      (~ −9×10⁶ eV here). Summed in fp32, those move in ~1 eV steps.
    - If the probe shows such steps, finite-difference and NVE-energy checks
      are meaningless at kcal/mol level. Try `--mlip-settings high-precision`.
    - Measured (uma-s-1p2p1, `high-precision`, 2026-11-18): no such steps.
      ΔE follows −|F|·s + ½k s² to ~1e-3 kcal/mol at |E| = 5.7×10⁷ kcal/mol.
  - Writes `<out>_restart.xyz` (`--restart-every`) and, optionally, a
    trajectory (`--traj-every`). Colab cell 11 runs it.
- **Mock validation:** NVE sd(TE) scales as dt² (ratios 4.0 and 16.5);
  drift ≤ 7e-5 kcal/mol/fs; forces = −∇E to 2e-4 (h = 1e-3 Å); NVT mean T
  296.0 K.
  - That NVT run's H_ext drift, −0.004 kcal/mol/fs, was the fp32
    thermostat.
  - In fp64, on the cluster: H_ext drift ≤ 2e-5 kcal/mol/fs, and its sd
    scales as dt² (0.046 / 0.011 kcal/mol at 0.5 / 0.25 fs).
- **Smaller systems** (`io/make_subsystem.py`, 2026-11-18). UMA on all 7,400
  atoms did not fit a 40 GB A100, so the builder cuts a test system out of
  the GOMD system:
  1. Molecules are the connected components of the bond graph over all
     sites, lone pairs included, so each has an integer charge.
  2. Each molecule is made whole across the PBC and placed at the image of
     its COM nearest the center.
  3. Whole molecules are selected by COM: `sphere` takes all within R, grown
     to `--natoms`; `cube` takes those inside a cube of edge a.
  4. The nearest counter-ions are added until the system is neutral.
  5. Only real atoms are written, with velocities, masses and `site`. The
     closest contact between molecules is reported.
- **Sphere vs cube:**
  - `sphere` writes a cluster in vacuum (`pbc="F F F"`), the setting UMA's
    `omol` head was trained for. `mlip_md`, the client and the mock all
    honor `pbc=False`.
  - `cube` writes a periodic box. The molecules that cross its faces wrap
    onto others: 0.089 Å closest contact at 2,000 atoms, so it is not usable
    as built.
- **`md-input2/sphere_2000.xyz`:**
  - R 18.56 Å, 2,002 atoms (H774 Li11 C516 N11 O216 F452 S22);
  - 108 complete molecules: 86 solvent, 11 Li⁺, 11 FSI⁻ (2 counter-ions
    added);
  - charge 0; closest contact between molecules 1.845 Å; 353 K over
    6,003 dof.
  - Mock NVE on it: sd(TE) 0.020 / 0.080 kcal/mol at dt 0.25 / 0.5 fs
    (ratio 4.0); forces = −∇E to 1.5e-4 (2-point, 1e-3 Å), 7e-7 (4-point,
    0.01 Å).
- **UMA on `sphere_2000.xyz`** (Colab L4, uma-s-1p2p1 omol,
  `high-precision`, 2026-11-18):
  - it fits the 22 GB L4, at 583 ms per evaluation (≈ 74 ps/day at 0.5 fs);
  - PE −1236.34 eV/atom; the evaluation is deterministic;
  - energy resolved to ~1e-3 kcal/mol, and forces = −∇E within that;
  - NVE at 0.5 fs: TE sd 0.18 kcal/mol about its fit over 90 fs, with no
    significant drift.
  - **Start-up transient:** the cluster's bonds sit at the PFF's
    constrained lengths with no bond velocity. Under UMA they relax within
    5 fs: PE falls ~370 kcal/mol, T rises 353 → ~400 K, and TE shifts by
    −0.9 kcal/mol. The source velocities are themselves hot: 503.7 K over
    the PFF's dof. Equilibrate under UMA (NVT) before any measurement.
  - **First NVT** (1 ps at 296.15 K, chain 1, still the fp32 thermostat,
    from the NVE restart): heat was removed (TE −1,766 kcal/mol), but T
    rang between 219 and 387 K at the thermostat period (~600 fs). H_ext
    lost 3.9 kcal/mol, mostly while heat was being removed. Both were
    driver issues, fixed as described above; the run's final state is
    still a valid start.
  - **NVT with the fixed driver** (1 ps, chain 3, fp64):
    - H_ext drift +2e-5 kcal/mol/fs, sd 0.089 kcal/mol;
    - T 295.0 K, sd 5.45 K (canonical 5.40 K).
  - **Restarts:** KE carries over exactly. PE carries over to ≤ 8e-4
    kcal/mol, which is UMA's noise from one process to the next.
  - **NVE time-step test** (from the NVT restart at 296 K, 200 fs each):
    - sd(TE) 0.0851 kcal/mol at 0.5 fs and 0.0214 at 0.25 fs, a ratio of
      3.98, which is dt²;
    - drift +2e-5 / −1e-5 kcal/mol/fs.
    - The first NVE's −0.0024 kcal/mol/fs came from its non-equilibrium
      start.
    - §5 has the full UMA scorecard.

### 4.21 `io/restart.py` — restart input directories (2026-11-17)
- `write_restart_dir(input_dir, out_dir, x, v, box, nhc, time_add_ps, klimit)`
  writes `out_dir/coords.inp` and copies `mdrun.params`, `ff.dat`,
  `connectivity.dat` (and `temp.ramp`, `params.h` when present), so the next
  run is just `--input-dir out_dir`.
- `klimit`: the Ewald k-limits the run used. When they differ from the
  copied `mdrun.params` (a slab run scales kmax_z), `set_kmax` writes them
  into it. Read back with the input's kmax_z, the 205 Å slab started
  9.2 kcal/mol off.
- **The new `coords.inp` uses the run's input `coords.inp` as a template:**
  - every site keeps its label and charge type, so the reference parser
    reads it unchanged;
  - positions are written with 12 decimals and velocities (m/s) with 9;
  - Xlogs / Vlogs / Glogs are replaced by the chain state for NVT runs and
    kept otherwise, and the barostat lines are kept;
  - `Time = … picoseconds` is advanced.
- All sites, lone pairs included, are wrapped into [0, L). The parser shifts
  every atom when it meets a negative coordinate.
- **`main_scan`** writes it at the end of a valid run (default
  `<out>_restart`, the extension stripped) and every `--restart-every` steps.
  `coords.inp` is written to a temporary file and renamed, so it is never
  half-written; the copied inputs and `_profiles.npz` are plain writes.
  After an overflow it is not written.
- **Round trip** (`gomd/tests/check_restart.py`):
  - read back: positions 1.4e-12 Å, velocities 5e-10 m/s, chain state exact;
  - over 100 steps the restarted run tracks the uninterrupted one to
    ΔPE ≤ 0.3 and ΔH_ext ≤ 0.42 kcal/mol, the chaotic divergence plus the
    cutoff noise floor.
- **Limitation:** `coords.inp` cannot hold the SHAKE constraint part of the
  last force. A restarted run's first half kick therefore uses the physical
  force, as any run from `coords.inp` does: ΔKE 0.05 kcal/mol at step 1. The
  neighbor list and the SCF predictor history also start fresh.

### 4.20 `profile_step.py` — per-phase profiler (2026-11-17; run on the RTX 5070 the same day, `md-output/profile_polarizable_RTX5070_20261117*.txt`, §7)
`python -m gomd.profile_step --input-dir ./md-input --ref-dir ./pkg
--polarizable --tolpol 1e-8 --out md-output/profile.txt`, or Colab cell 10.
Each phase is jit'd and timed on its own: the median of `--reps` calls, with
`block_until_ready` and the compile excluded. The report has five sections:
1. fp64/fp32 elementwise throughput, and scatter costs (`.at[].add` vs
   `segment_sum`, fp64 vs fp32).
2. Neighbor build time; pairs in rlist vs inside rcut vs capacity.
3. Classical terms, lone pairs, every polarization field part, one T·μ
   product, the SCF (and its products), every induced-force part, SHAKE
   (sweeps), `pre_force` / `post_force`, and the whole `force_fn`.
4. The MD step in `lax.scan` with no neighbor rebuild. At each `--chunk`
   checkpoint it prints ms/step, the largest site drift since the build, and
   the pairs inside rcut the stale list misses. That shows how long a list
   with this skin stays valid.
5. Polarizable only: Jacobi vs PCG at tolpol 1e-4 … 1e-12, from a cold start.
   For each: T·μ products, ms, max and rms dipole error, and E_pol and
   variational-energy error, all against a tightly converged PCG reference.
   It also prints the PCG and Jacobi references against each other, which is
   the PCG validation.

Phase times do not add up exactly to the step time, because XLA fuses across
phase boundaries in the full step.

---

## 5. Validation scorecard (vs the reference, 8,716 sites)

| Component | Energy diff | Force diff |
|-----------|------------|-----------|
| Neighbor list (host and on-device) | exact pair set | — |
| Splined pair (vdW + real elec), fp64 | 1.5e-10 | 1.3e-13 |
| Splined pair, fp32 segment_sum (default) | 1.6e-7 rel | 3.3e-6 rel |
| Bonded — bond | 9e-16 | 4e-12 |
| Bonded — bend | exact | 2e-13 |
| Bonded — torsion | 3e-13 | 3.9e-14 (fixed reference); 5.6e-12 vs −∇E |
| Ewald reciprocal | 3e-14 | 4e-14 |
| Ewald self-energy | 5e-10 | — |
| Ewald exclusion correction | 4e-12 | 6e-14 |
| SHAKE | constraints satisfied to tol | — |
| Dummy placement | 7e-15 | — |
| Dummy force redistribution | — | 9e-16 |
| **Assembled classical** | **6.7e-10** | **1.4e-10** |
| SCF charge field (all four parts) | 1.4e-15 | — |
| Induced dipoles | 2.8e-15 | — |
| Polarization energy | 1.2e-11 | — |
| Induced forces (phases 5 + 6 + 7) | — | 8.0e-9 rel |

Trajectory checks:
- Classical: the on-device scan loop reproduces the earlier host-loop driver
  (itself validated against the reference) to every printed digit (step 10 PE
  3414.6104 / KE 7661.5807; step 20 PE 3499.6967 / TE 11222.7591).
- Polarizable: initial PE −3611.5363 vs the reference total −3611.5355.

Component validations were run in development sessions against one-off
reference dumps. `python -m gomd.selftest` (§4.18) now rebuilds the key
checks from `pkg/` on the fly.

Ensembles and MLIP (2026-11-16, CPU, fp64):

| Check | Result |
|-------|--------|
| NHC half step vs reference `nhc_integrate` (chain 1 and 3, 4 half steps) | 1.4e-14 rel |
| NVT polarizable, 10 steps vs reference (tolpol 1e-10, SHAKE 1e-12, reference forces) | KE 2.4e-3 kcal/mol; fresh PE at the same positions 7e-3 |
| Converged initial PE (tolpol 1e-10) | GOMD −3630.6030, reference −3630.6017 |
| MLIP server: forces vs finite differences of its energy (mock) | 3e-9 rel |
| MLIP units (stand-in calculator, −1000 eV) | −23060.5478 kcal/mol, exact |
| MLIP propagation, mock elastic network, NVE 60 steps | TE 7601.6–7603.8, no drift |
| MLIP propagation, mock, NVT 30 steps | H_ext within ±1 kcal/mol, no drift |
| PFF scan with MLIP alongside (chunked at 5 steps) | trajectory identical to the unchunked run |
| `--reference-parity` NVE classical, 20 steps vs Nov 9 engine | x, v, f bitwise equal |
| PCG vs Jacobi SCF, tight tolerance (2026-11-17, CPU, `gomd.selftest`) | dipoles 8.4e-13 rel, E_pol 2.4e-10 kcal/mol; 17 vs 32 T·μ products; converged E_pol −7045.0605 |
| PCG warm start from a 1%-biased guess, tolpol 1e-8 | energy +0.0006 kcal/mol after 3 products (Jacobi from the same guess: −0.19 after 4) |

Energy conservation, 0.5 fs, from step 2 (step 1 carries a start-up transient
from input velocities that have components along the constrained bonds):

| Run | TE / H_ext |
|-----|-----------|
| classical NVE, SHAKE 1e-6 (Nov 9) | ±4 kcal/mol alternation every step; −0.05 kcal/mol/fs on even steps |
| classical NVE, SHAKE 1e-12 (default) | ±0.1 fluctuation, −0.002 kcal/mol/fs over 20 fs |
| polarizable NVE, tolpol 1e-10, SHAKE 1e-12, reference forces | +0.13 kcal/mol/fs |
| polarizable NVE, same, with the k-space charge–dipole force (default) | +0.006 kcal/mol/fs |
| polarizable NVT, tolpol 1e-10, default forces | H_ext ±0.03, +0.005 kcal/mol/fs (TE falls 28 kcal/mol: thermostat) |
| classical NVT, default | H_ext ±0.15, −0.013 kcal/mol/fs over 20 fs |
| polarizable NVE, 2,000 steps, Jacobi cold 1e-8 (RTX 5070, 2026-11-17) | TE sd 0.43; −0.0010 kcal/mol/fs (block −0.00003) |
| same, PCG + predict 1e-8 (default since 2026-11-17) | TE sd 0.42; −0.0004 kcal/mol/fs (block +0.0005); 2.34 T·μ/step |
| same, PCG + predict 1e-6 | TE sd 0.42; +0.0016 kcal/mol/fs (block +0.0025): use 1e-8 |


Ensembles (2026-11-17, RTX 5070, from `coords.inp`; `gomd/tests/ensemble_check.py`):

| Check | Result |
|-------|--------|
| NVE polarizable, 1 ps at dt 0.25 / 0.5 / 1.0 fs | drift −0.0009 / −0.0004 / +0.0007 kcal/mol/fs; sd(TE) 0.38 / 0.42 / 0.77, a floor from the hard μ-μ cutoff (§6) |
| NVE classical, same | sd(TE) 0.061 / 0.154 / 0.583, ≈ dt² |
| Velocity along constrained bonds | 0.000% of KE; rms 0.2 / 1.0 / 4.0 m/s (∝ dt²) |
| NVT polarizable, 20 ps after 15 ps equilibration | T 296.14 ± 0.05 K (Tset 296.15); sd(KE) 51.31 ± 2.7 vs canonical 51.29; H_ext +0.00074 kcal/mol/fs |
| NVT classical, same | T 296.14 ± 0.11 K; sd(KE) ratio 1.12 ± 0.08; H_ext −0.00004 kcal/mol/fs |
| Equipartition (COM T of Li⁺, FSI⁻, solvent vs T) | not yet testable: PE still falls 4.5–6.6 kcal/mol/ps and the gap closes over the run (solvent 324 → 296 K) |
| Induced force vs −∇E_pol (finite differences, taper on and off) | 8.5e-4 relative (erfc-table limited); `gomd/tests/check_polforce_fd.py` |

UMA, MLIP-only MD (2026-11-18; `gomd.mlip_md` on `md-input2/sphere_2000.xyz`,
2,002 atoms in vacuum; uma-s-1p2p1 omol, `high-precision`; Colab L4):

| Check | Result |
|-------|--------|
| Memory, speed | fits the 22 GB L4; 587–613 ms per evaluation (≈ 70 ps/day at 0.5 fs) |
| Energy resolution (probe) | ~1e-3 kcal/mol at \|E\| = 5.7×10⁷ kcal/mol; deterministic within a process |
| Forces vs −∇E (4-point, h = 0.01 Å) | max abs diff 0.044 / 0.088 kcal/mol/Å: the energy's noise (2-point at 1e-3 Å: up to 1.2) |
| NVE from 296 K, 200 fs at dt 0.5 / 0.25 fs | sd(TE) 0.0851 / 0.0214 kcal/mol, ratio 3.98 (dt²); drift +2e-5 / −1e-5 kcal/mol/fs |
| NVT 296.15 K, 1 ps, chain 3 | T 295.02 K, sd 5.45 K (canonical 5.40); H_ext +2e-5 kcal/mol/fs |
| Restart continuity (4 hand-offs) | KE exact; PE ≤ 1.2e-3 kcal/mol (UMA's noise between processes) |
| From the PFF state directly | 5 fs transient: bonds relax from the PFF's constrained lengths, T 353 → ~400 K; equilibrate first |

Conservativeness (analytic F vs −∇E from JAX autodiff, fp64, 2026-11-09):
pair 2e-15, bond exact, bend 2e-15, torsion 5.6e-12 (after the fix), Ewald
reciprocal 1e-15, Ewald exclusion correction 9e-6 (A&S erfc in the energy),
lone-pair redistribution vs the chain rule 2e-16.

---

## 6. Known gaps / caveats (honest status)

- **UMA is validated on a Colab L4 on the 2,002-atom vacuum cluster**
  `md-input2/sphere_2000.xyz` (§4.22), not on the full systems.
  - UMA on the 7,400-atom `md-input2/system.xyz` ran out of memory on a
    40 GB A100.
  - The science: UMA's `omol` head was trained on non-periodic molecules.
    Compare with `omc` before using it on a periodic condensed phase, and
    treat UMA-vs-PFF differences as model differences, not errors.
- **NPT is GOMD's own, bulk and isotropic only.** The reference NPT is driven
  by a wrong pressure (pair virial set equal to the pair energy; no bonded,
  SHAKE or lone-pair virial; the Ewald virial tensor is never reset), so it was
  not ported. GOMD's C-rescale barostat (§4.41) uses its own molecular pressure
  (§4.40).
  - Not available: NPT with the long-range dipole term (`--dipole-lr on`), a
    different pressure per axis or a surface tension, and NPT with electrodes
    (EDL runs stay NVT by design). Semi-isotropic and anisotropic coupling of
    a liquid lets its box shape drift (§4.42).
  - A barostat move drawn at a run's last step is dropped at the restart.
- **Deliberate departures from the reference** (restore with
  `--reference-parity`, which also switches to the Jacobi SCF with a cold
  start and the explicit-k sum):
  - SHAKE tolerance 1e-12 instead of 1e-6 (§4.8);
  - the k-space charge–dipole polarization force (§4.14);
  - Thole damping of the lone-pair fields, a = 2.5 (§4.31);
  - in slab runs, the long-range dipole–dipole term (§4.34).
- **APPLE&P in a slab misses the depolarization field.** With
  `--dipole-lr off`, the real-space-only μ–μ interaction lets the
  electrolyte over-polarize (P/ε₀ ≈ 1.03 E_free instead of about 0.5), which
  produced the ±3 e electrode charge at 0 V in P6 (§4.32). The long-range
  term, on by default for polarizable electrode runs, removes it (§4.36–4.37).
- **SCF tolerance is an input.** `mdrun.params` sets 1e-4 for `md-input`,
  which leaves E_pol 19 kcal/mol unconverged; the driver warns. 1e-8
  converges in about 12 iterations instead of 4. `md-input3` sets 1e-9.
  Without `--tolpol`, the driver tightens it to 1e-12 with damped electrode
  charges, or to 1e-10 with the long-range dipole term (§4.19).
- **ASPC warm start is unsafe with the Jacobi SCF.** From a biased start the
  step-change test `max|Δμ|² ≤ tolpol` stops at the wrong fixed point (a 1%
  dipole error → E_pol ~24 kcal/mol off; a `min_iter` floor did not fix it).
  So Jacobi always starts cold. The default is PCG with a predicted start,
  whose residual test is safe (§4.11). The reference warm-starts, and its
  logged PE drifts away from a fresh evaluation at its own positions by
  ~0.04 kcal/mol per step even at tolpol 1e-10.
- **SHAKE Jacobi vs reference Gauss-Seidel** — same constraint surface,
  trajectories not bit-identical step to step (2e-3 kcal/mol in KE after 10
  steps at tight tolerances).
- **RESPA** (Large Steps > 1) is not ported; the driver warns and uses dt.
- **Smooth PME is the default, bulk included, since 2026-11-29** (§4.47). The
  explicit-k sum (`--kspace explicit`, and with `--reference-parity`)
  bit-matches the reference. PME exists since 2026-11-18 (§4.25) and is
  validated against a converged explicit-k sum (self-test 8b). The input's 7/7/7 is truncated: E_recip −8.1 and E_pol +11.1
  kcal/mol, total-force error 0.015 rms / 0.14 max kcal/mol/Å on `md-input`;
  PME 1.0 Å / order 6 is about 1,000 times closer and faster in bulk (§4.46).
- **Hard μ-μ cutoff in this input.** rtaper 14.5 > rcut 12, so the
  dipole–dipole terms stop abruptly at 12 Å, in the reference too.
  - Each pair crossing the cutoff makes E_pol jump by ~1e-4 kcal/mol.
  - In NVE that gives a dt-independent total-energy noise floor of
    ~0.38 kcal/mol over 1 ps, against ~0.05 classical. There is no
    systematic drift.
  - A taper (rtaper < rcut) removes the floor, but showed a small
    dt-dependent drift. GOMD implements the taper with the true derivative.
    The reference `dtau_func`, (r − ro)(r − rtaper)²/tauden, is not the
    derivative of its `tau_func`.
- **Restart output exists since 2026-11-17** (§4.21), and DCD + PDB
  trajectory output (`--traj-every`) since 2026-11-19 (§4.30). The
  equipartition test is still waiting on an equilibrated configuration.
- **Stopping and failed runs.**
  - A SIGINT has no handler. It takes effect when the running chunk returns,
    and then no final restart or profiles are written.
  - A run that stops with exit code 2 (SCF cap, blow-up guard, list
    overflow) writes no restart, but its profile files include the failed
    chunk. Their `t_last` then lies past the last good restart, so leave
    them out of a `merge_segments` join.
- **Small behaviours worth knowing.**
  - The SHAKE tolerance in `mdrun.params` is parsed but not used; see
    `--shake-tol` in §4.19.
  - Reaching `--shake-max-iter` is silent.
  - The SCF-cap test uses `>=`, so a solve that converges on exactly its
    `--scf-max-iter`-th product also stops the run.
- **Neighbor capacity.** The on-device list holds 1.25× the first build's
  pairs (`--nb-capacity`). Since 2026-11-17 an overflow stops the run instead
  of dropping pairs silently.
- **Neighbor validity before 2026-11-17.** Lists were rebuilt every 100
  steps (50 fs) with a 1 Å skin and no drift check. Whether pairs were missed
  in those runs is not known yet; profiler section 4 or a
  `--no-drift-rebuild` run answers it.
- **Padded pair work** — fixed 2026-11-17. The pair kernels now run on a
  per-step list compacted to rcut + 0.05 Å (1.11× the interacting pairs,
  down from 1.59×), and padded slots are dropped from the scatters.
- **Use the kernel trace to see where the fused step's time goes.** The
  per-phase profiler times separately jit'd pieces, but XLA fuses and shares
  work across them inside the step. `python -m gomd.tests.trace_step
  --polarizable` traces the real step instead and maps each GPU kernel to
  its `gomd_*` named scope, jit function and source line. It turns off XLA
  command buffers, which otherwise hide the kernels.

  On the RTX 5070 (2026-11-17), shares of kernel time:
  - induced forces 44%, including the `pol_forces` pair fusion (exact fp64
    erfc/exp) at 8.4 ms;
  - SCF 14%; classical 14%; k-space tables 8%; field 8%; geometry 4%.
  - Pair scatter-adds total ~13 ms over ~10 passes per step.

  See `PROJECT_STATUS.md` for the table and the levers.
- **Self-test coverage.** `gomd.selftest` has no term-by-term check of the
  induced forces against the polarization functional; the polarizable energy
  conservation is the indirect check.

---

## 7. Performance — measurements and findings

All current numbers are from the RTX 5070 Laptop GPU (8 GB, local WSL). Its
clocks switch between two states (bulk polarizable: ~22 vs ~34 ms/step), so
compare only runs made back to back, or alternate them.

**Bulk `md-input`** (8,716 sites), polarizable NVE, 2,000 steps, tolpol 1e-8,
neighbor rebuilds on drift (159 in 2,000 steps). Energy conservation is the
same in every row (2026-11-17):

| Stage | ms/step |
|-------|---------|
| Jacobi, cold start | 103.0 |
| PCG + predicted start (2.35 T·μ products/step instead of 10) | 60.5 |
| + two-pass neighbor build (186 → 16 ms) | 46.2 |
| + padded slots dropped in every pair scatter | 32.9 |
| + per-step compaction to pairs inside rcut + 0.05 Å | 27.8 |
| + one shared k-space pass | 27.6 |
| + induced-force erfc/exp from the reference tables | **21.6** |
| classical force field, same run settings | **6.6** |

On 2026-11-29 (NVT, alternated, a slower clock state than on 11-17): command buffers 22.9,
then the strided pair order and fp32 polarization pair kernels with fp64 sums 15.5–16.8
ms/step; classical 5.5 → 5.1 (§4.44, §4.45).

With PME instead of explicit k-space the bulk step was about even on 11-18
(22.5–24.4 vs 21.7 ms/step). Re-timed on 11-29 after the fp32 pair kernels,
PME 1.0 Å / order 6 is faster (classical 3.6 vs 5.1, polarizable 13.2 vs 14.9
ms/step) and about 1,000 times more accurate than kmax 7/7/7 (§4.46), and it
is the bulk default since then (§4.47).

**Electrode slab `md-input3`** (17,544 sites, 205 Å slab, PME 1 Å / order 6,
NVE, 200 fs, 2026-11-18/19):

| Run | ms/step |
|-----|---------|
| classical, fixed electrode charges | 16.4 |
| classical, constant potential at 2 V | **15.7** |
| polarizable, fixed electrode charges | **44** (57–67 with explicit k 7/7/25) |
| polarizable, constant potential at 2 V, tolpol 1e-9 | **64** (69 before P4) |
| old Fortran code, 40 MPI ranks | ≈225 |

The constant-potential solve itself is free in the classical run (one extra
PME pass, a 3,584² matvec). Coupled to the dipoles it costs about 20 ms/step
(25 before P4 dropped the padded slots of the electrode–electrolyte pair
list): two PME-sized operations per Schur application, about 3.6
applications per step (§4.28).

**History: the earlier engine on the OSC Pitzer V100** (200-step runs, before
the 2026-11-16 defaults; not re-measured since):

| Stage | V100 ms/step |
|-------|--------------|
| Host-loop driver, recompile every neighbor rebuild | 2253 |
| Fixed-capacity padded pairs (no recompile) | 843 → ~810 |
| On-device neighbor build + `lax.scan` + segsum, classical | 9.2 |
| Same, full polarizable (Jacobi SCF) | 53–58 (56 avg) |

Findings:
1. **The 800 ms/step was the host neighbor build**, not the force kernels:
   ~4.5 s per build, every 10 steps. Moving the build on device (and the loop
   into `lax.scan`) gave the ~90× win.
2. **fp32 alone did nothing** (810 → 807) while the scatter was atomic and
   fp64: the pair kernel is gather/scatter-bound. fp32 pays off together with
   the `segment_sum` scatter.
3. **Padding and scatters dominated the GPU step**, not arithmetic. The
   per-phase profile on the RTX 5070
   (`md-output/profile_polarizable_RTX5070_20261117b.txt`) showed the padded
   `(0,0)` slots and the serialized neighbor-build scatter as the largest
   costs; dropping them gave 46.2 → 27.8 ms/step.
4. After those fixes the reciprocal-space passes were the largest group
   (~15 ms per evaluation); XLA already shared most of their work, so one
   shared pass saved only 0.2 ms.

Next levers: nothing large is left without a change of method: fewer SCF
products per step, or a learned SCF (roadmap step 3). For the coupled
constant-potential step the Schur applications are the floor of an exact
solve (§4.28).

---

## 8. How to run

Layout (run from the folder that holds all four):
```
GOMD/
├── gomd/        (the engine)
├── pkg/         (20 reference .py modules)
├── md-input/    (4 input files)
└── md-output/   (logs)
```

**Google Colab** (primary): put the folder at `My Drive/GOMD/code/GOMD`, open
`GOMD_colab.ipynb`, select a GPU runtime and run the cells in order:

1. mount Drive and find the project;
2. check the layout and the torsion fix;
3. check the GPU and JAX (in a subprocess);
4. settings;
5. UMA environment (only for `MLIP = uma`);
6. run;
7. summary and run history (`md-output/colab_runs.csv`);
8. plots;
9. self-test;
10. per-phase profile;
11. MLIP-only MD (md-input2);
12. electrode runs on md-input3 (constant potential; run cells 1–3 first).
    Cell 12 is self-contained: it copies `gomd/`, `pkg/` and `md-input3/` to
    the VM and writes to `md-output/` on Drive.
    - `EDL_MODE = 'benchmark'`: 1,000 steps at the production settings
      (polarizable, constant potential, dispersion, lone-pair damping).
      Prints ms/step and hours per ns for this GPU.
    - `EDL_MODE = 'segment'`: one production segment of `EDL_SEGMENT_PS` of
      run `EDL_RUN`, as `md-output/edl_<run>_segNNN`. It continues from the
      newest `edl_<run>_seg*_restart`, or starts from `EDL_START` for the
      first segment.
      - Re-run the cell once per session. A restart is written every
        `EDL_RESTART_PS`, so a session that dies loses at most that much.
      - `EDL_RAMP_PS` applies to the first segment only. Branch the 1 V and
        2 V runs from the 0 V restart at 1 ns with `EDL_START`.
      - Join the segments with `python -m gomd.tools.merge_segments`
        (§4.30).

Logs go straight to `md-output/` on Drive. For UMA, add the Colab secret
`HF_TOKEN` with access to `facebook/UMA`. The model is cached on the VM's
local disk by default; with `UMA_CACHE_ON_DRIVE = True` in cell 5 it is
cached in `My Drive/GOMD/fairchem_cache` instead. GPU choice: A100/H100 have
fast fp64; T4/L4 do not, and the SCF, Ewald and bonded terms run in fp64.

**Command line:**
```bash
# classical / polarizable, ensemble from mdrun.params (NVT here)
python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg \
    --steps 200 --print-every 50 --rebuild-every 100 [--polarizable --tolpol 1e-8] \
    --out md-output/md_scan.out

# NVE instead of mdrun.params' ensemble
...  --ensemble nve

# PFF dynamics, UMA evaluated alongside every 50 steps (-> md_scan.compare.csv)
...  --mlip uma --compare-every 50 [--mlip-python /path/to/uma_env/bin/python]

# UMA dynamics, PFF evaluated alongside
...  --mlip uma --propagate mlip --compare-every 50

# reproduce the reference pkg (SHAKE 1e-6, no k-space charge-dipole force)
...  --reference-parity

# self-test (CPU, a few minutes)
python -m gomd.selftest --input-dir ./md-input --ref-dir ./pkg
```
`--cpu` forces the CPU backend (debugging only). SLURM on OSC: `sbatch
run_scan_md.slurm` from `GOMD/` (pick run A or B inside).

Pre-flight check:
```bash
python -c "import gomd; print(gomd.__version__, gomd.__file__)"
ls md-input/ff.dat pkg/input_parser.py
ls pkg/*.py | wc -l                             # 20
```

Expected setup time, from the recorded `.console` files: `md-input` about
25 s on the laptop and about 100 s on Colab; `md-input3` 100–120 s on the
laptop and 400–450 s on an L4. Then, with the current defaults (smooth PME,
bulk dispersion tail, PCG with a predicted start, lone-pair damping on;
`md-output/pd_*.out`, 2026-11-29), `Initial classical PE: 3314.521` (includes
E_tail −105.082), or for `--polarizable --tolpol 1e-8` `Initial polarizable
PE: -3735.051`. With `--kspace explicit` they are 3309.370 and −3735.612; with
`--reference-parity` the classical value is the reference's 3414.451. Before the
tail correction (§4.40) and PME (§4.47) the polarizable value was −3630.531
(`md-output/p6_lpdamp_bulk_nve.out`), −3630.610 without lone-pair damping; the
fully converged value at tolpol 1e-10 then was −3630.603 (§5). The last digit
varies by ~5e-4 with the fp32 summation order. Then one log line per
`--print-every` steps.

Environment variable for the reference setup: `GOMD_GPU_PAIR=0` disables the
GPU pair builder used during setup (default on); `GOMD_GPU_PAIR_VERIFY=1`
cross-checks it against the CPU path.

---

## 9. Roadmap position

- Done:
  - classical and fully polarizable APPLE&P MD on the GPU, validated against
    the reference (6.6 / 21.6 ms/step on the RTX 5070 laptop for
    `md-input`);
  - PCG SCF with a predicted start, per-phase GPU profile, PME;
  - NVT;
  - MLIP provider with PFF/MLIP comparison and MLIP-driven dynamics, UMA
    validated on a Colab L4;
  - constant-potential electrodes P0–P5 (fixed electrodes, slab Ewald, PME,
    constant potential coupled to the induced dipoles, voltage ramp, charge
    and Poisson output, damped charges, slab dispersion; §4.23–4.29);
  - production outputs, lone-pair Thole damping, and the long-range
    dipole–dipole term that slab runs need (P6–P7; §4.30–4.36);
  - EDL runs with the term on: 0 V to 263 ps and a 2 V branch to 493 ps
    (§4.37–4.38).
- Next engine work:
  - constant potential: decide the remaining production runs (0 V
    production, 1 V, more 2 V) and where they run. The 2 V branch had not
    levelled off at 493 ps, and the 1.2 V drop across its bulk is
    unexplained (§4.38);
  - NPT: done for bulk runs (§4.39–4.42), with semi-isotropic and anisotropic
    coupling and PME (N3). The MTK barostat or surface tension only if asked;
  - UMA `omol` vs `omc`.
- Roadmap:
  - step 2: constant-potential EDL (engine side done, above; production
    runs under way);
  - step 3: ML replaces `solve_scf`;
  - step 4: ML/MM — the hybrid PFF/MLIP region (subtractive ONIOM first) on
    top of the provider interface.

---

## 10. Lessons recorded

- Profile before optimizing. The documented bottleneck ("the force kernels")
  was wrong; the host neighbor build was ~4.5 s, not the ~150 ms on record.
- `step` in a pytree's aux_data → recompile every step. Keep changing counters
  out of the pytree.
- Pair-array shape changes → recompile every rebuild. Pad to fixed capacity;
  pass pairs as arguments, not closure constants.
- fp32 helps compute and gathers but not contended atomic scatters; use
  `segment_sum`.
- The SHAKE reference position is the **post-drift** position; using the
  pre-drift one blew KE up to 1e11.
- The real-space SCF field must include the 1-4 Q-μ fold-in, tabulated erfc
  and the rcut mask; missing the fold-in made it ~23% off.
- Polarization forces must mask skin pairs explicitly: the charge-dipole terms
  do not vanish just because the Thole factors are zeroed.
- A Jacobi SCF with a step-change convergence test is only safe from a cold
  start.
- A few steps of MD say little about energy drift; judge conservation over
  hundreds of steps.
- Matching the reference is not proof of correctness: the torsion force matched
  the reference to 1e-10 and both were wrong. Check each force term against
  −∇E from JAX autodiff, and run a timestep-halving test: drift that does not
  shrink with dt is a force/energy mismatch, not integration error.
- COULOMB_CONST must be 332.08 (reference value). Fortran `derfc()` is
  double-precision erfc, not a derivative.
- Validate every component bit-for-bit, or errors hide until they compound.
- Log every step when judging conservation at least once: printing every 10
  steps hid a ±4 kcal/mol period-two ringing caused by a loose SHAKE
  tolerance.
- When the energy includes a term (here the k-space charge field acting on
  the dipoles), the force must include its gradient. The power Σ F·v of the
  missing force predicts the drift (−0.095 vs the observed +0.12 kcal/mol/fs).
- Compare energies at the same positions, from a fresh evaluation, before
  blaming the dynamics: the reference's logged PE was biased by its warm-start
  SCF while its trajectory was fine.
- Keep PyTorch (MLIP) and JAX in separate processes. They pin different
  library versions and each wants the GPU memory.
- **Fixed-capacity padding needs a dropped target.** Padding slots that all
  scatter into one index (atom 0, or a dummy slot) serialize the scatter.
  That cost 11.7× in the neighbor build and 1.9× in every pair kernel.
  Point padding at an out-of-range index with `mode='drop'`.
- **Time the fused step, not only its pieces.** The three k-space passes
  cost 16 ms when timed separately and almost nothing inside the jit'd step,
  where XLA already shares common work. Confirm a gain in a real MD run
  before counting it.
