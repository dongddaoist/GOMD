# Testing and performance

GOMD checks itself at three levels: a self-test that rebuilds the key
correctness checks from the reference package in a few minutes
(`python -m gomd.selftest`), a per-phase profiler that shows where the time of
one MD step goes on a given GPU (`python -m gomd.profile_step`), and a set of
check and benchmark scripts in `gomd/tests/` for single features. Run the
self-test after any change to the engine or a new environment; use the
profiler and the benchmarks before and after a performance change.

Commands below run from the project root. On the Windows laptop the same
arguments go through `tools/wsl_run.sh` (see [getting started](getting-started.md)).
On Google Colab, cell 9 of `GOMD_colab.ipynb` runs the self-test, cell 10 the
profiler and cell 12 (`EDL_MODE = 'benchmark'`) a 1,000-step timing at the
electrode production settings.

## Quick start

```bash
# correctness: 15 checks, CPU, a few minutes; exit code 0 only if all pass
python -m gomd.selftest --input-dir ./md-input --ref-dir ./pkg

# where the step time goes on this GPU
python -m gomd.profile_step --input-dir ./md-input --ref-dir ./pkg \
    --polarizable --tolpol 1e-8 --out md-output/profile.txt
```

## Self-test: `python -m gomd.selftest`

The self-test loads `md-input` through the reference setup in `pkg/` and builds
its references on the fly, so it needs no stored reference data. It runs on the
CPU in float64 by default: it is a correctness test, not a benchmark. Each check
prints `[PASS]` or `[FAIL]` with its numbers; the run ends with
`N/M checks passed` and exits with code 0 only if every check passes.

| # | Check | Pass limit |
|---|-------|------------|
| 1 | Every classical force term is the exact negative gradient of its energy (analytic force vs JAX autodiff): pair (vdW + real-space electrostatics), bond, bend, torsion, Ewald reciprocal, Ewald exclusion correction | max relative difference 1e-8; 1e-4 for the exclusion correction, whose energy uses the reference's approximate erfc polynomial |
| 2 | Lone-pair force redistribution equals the exact chain rule of the lone-pair placement | 1e-10 |
| 3 | Torsion energy and force: GOMD vs the reference `pkg` | force 1e-10 relative, energy 1e-8 kcal/mol |
| 4 | Nose–Hoover chain half step vs the reference `nhc_integrate`, chain lengths 1 and 3 | 1e-12 relative |
| 5 | MLIP plumbing: mock MLIP server round trip, forces vs finite differences of its energy, zero force on lone-pair sites | 1e-5 relative |
| 7 | On-device neighbor build = host cell-list build: same pairs (except pairs within fp32 rounding of the list radius), (i, j) order, `(0,0)` padding | pairs that differ within 1e-4 Å of the list radius |
| 8 | The shared k-space pass = the separate passes: reciprocal energy and force, SCF field, k-space charge–dipole force (closed form vs autodiff) | 1e-10 relative |
| 8b | Smooth PME (1 Å grid, order 8) = a converged explicit-k sum (kmax 14/14/14): energy, force, field, charge–dipole force | 1e-5 relative |
| 6 | SCF solvers (polarizable systems): PCG and Jacobi give the same dipoles at a tight tolerance; PCG warm-started from a 1 %-biased guess returns to the converged energy at tolpol 1e-8 (the Jacobi result from the same guess is printed for contrast) | dipoles 1e-8 relative and E_pol 1e-6 kcal/mol; warm start within 0.1 kcal/mol |

The numbering follows the source; the checks run in the order shown. Check 1
reports six results and check 6 two, so a full run reports 15.

| Flag | Default | Meaning |
|------|---------|---------|
| `--input-dir` | `./md-input` | system to test |
| `--ref-dir` | `./pkg` | reference package |
| `--gpu` | off | run on the default JAX backend instead of the CPU |
| `--skip-mlip` | off | skip check 5 |
| `--skip-pol` | off | skip the SCF solver checks (6) |

Expected output: the reference setup prints its own summary first (file reads,
lone pairs, SHAKE, the initial energies), then one line per check. A recorded
run (`md-output/test_selftest.txt`, CPU backend) passed 15/15 in 93 s, with the
system loaded in 27 s.

Not covered: the self-test has no term-by-term check of the induced
(polarization) forces against the polarization energy. `check_polforce_fd`
below does that by finite differences, and polarizable energy conservation is
the indirect check.

## Per-phase profiler: `python -m gomd.profile_step`

The profiler times each phase of the MD step on its own: each is `jax.jit`
compiled, called `--reps` times with `block_until_ready`, and the median is
reported, with the compile excluded. The report has five sections:

1. Device and fp64/fp32 throughput: elementwise math and pair scatters
   (`.at[].add` vs `segment_sum`, fp64 vs fp32). It tells whether fp32 or
   `segment_sum` pays off on this GPU.
2. Neighbor list: build time; pairs in the list vs inside the cutoff vs the
   capacity.
3. Every force phase on its own: classical terms, lone pairs, each part of the
   polarization field, one SCF matrix-vector product (T·μ), the SCF, each part
   of the induced force, SHAKE, the integrator halves and the whole force call.
4. The MD step itself in `lax.scan`, with no neighbor rebuild. At each
   `--chunk` checkpoint it prints ms/step, the largest site drift since the
   build and the pairs inside the cutoff that the stale list misses, which
   shows how long a list with this skin stays valid.
5. Polarizable only: Jacobi vs PCG at tolpol 1e-4 to 1e-12 from a cold start:
   T·μ products, time, dipole and energy errors against a tightly converged
   reference, and the PCG and Jacobi references against each other (the PCG
   validation).

Phase times do not add up exactly to the step time, because XLA fuses work
across phase boundaries inside the full step. For the fused step itself use
`gomd.tests.trace_step` (below).

| Flag | Default | Meaning |
|------|---------|---------|
| `--input-dir` | `./md-input` | system |
| `--ref-dir` | `./pkg` | reference package |
| `--polarizable` | off | profile the polarizable force field |
| `--tolpol` | 1e-8 | SCF tolerance for the phase timings and the MD step |
| `--scf-solver jacobi\|pcg` | `pcg` | solver timed in section 3 and used in section 4 (PCG starts from the predicted dipoles, as in `main_scan`) |
| `--scf-max-iter` | 300 | SCF iteration cap |
| `--ensemble auto\|nve\|nvt` | `auto` | integrator for the timings; `auto` = `mdrun.params` |
| `--skin` | 1.0 | neighbor-list skin, Å |
| `--reps` | 10 | timed calls per phase (median) |
| `--md-steps` | 200 | MD steps without a neighbor rebuild (section 4) |
| `--chunk` | 25 | checkpoint interval of section 4 |
| `--skip-solvers` | off | skip section 5 |
| `--cpu` | off | force the CPU backend |
| `--out` | none | also write the report to this file |

The profiler builds the bulk setup: explicit-k Ewald, no electrodes, no PME and
no long-range dipole term. The recorded profile
`md-output/profile_polarizable_RTX5070_20261117b.txt` (polarizable, NVT,
tolpol 1e-8) shows 46.2 ms/step in section 4. It predates the padding and
compaction fixes in [the optimisation history](#bulk-step-optimisation-history),
so its phase budget no longer describes the current step.

## Check and benchmark scripts: `gomd/tests/`

Run them as `python -m gomd.tests.<name>` from the project root unless the
table says otherwise. Each prints its numbers and `[PASS]`/`[FAIL]` lines, and
the checks exit with code 0 when everything passes. Several file names carry
the development phase they were written in; the record is in
[GOMD_DOCUMENTATION.md §4.20–4.37](../GOMD_DOCUMENTATION.md).

### Force field, integrator and restarts

| Script | Checks | Run |
|--------|--------|-----|
| `check_polforce_fd` | Induced force = −dE_pol/dx by central differences, dipoles re-solved at every displacement, on `--natoms` (8) random atoms × 3; `--rtaper` below the cutoff turns the dipole taper on; `--dipole-lr on` adds the long-range dipole term | `python -m gomd.tests.check_polforce_fd --input-dir ./md-input --ref-dir ./pkg [--rtaper 10] [--dipole-lr on]` |
| `check_restart` | Restart round trip: N NVT steps, write a restart directory, read it back with the reference parser (positions, velocities, chain state), then N more steps from it vs uninterrupted | `python -m gomd.tests.check_restart --input-dir ./md-input --ref-dir ./pkg --polarizable [--steps 100]` |
| `ensemble_check` | NVE: TE drift and fluctuation vs dt (fluctuation ∝ dt²). NVT: mean T vs the set point, KE fluctuation vs the canonical value. Both: centre-of-mass temperature of Li⁺, FSI⁻ and solvent (equipartition), velocity along constrained bonds. Errors from 10 block averages; report in `md-output/ensemble_<mode>.txt` | `python -m gomd.tests.ensemble_check nve --input-dir ./md-input --ref-dir ./pkg --polarizable --dts 0.25,0.5,1.0 --time 1000`, or `... nvt --equil 30000 --steps 40000` |
| `check_lp_damping` | Thole damping of lone-pair fields on `md-input3`: the field correction against a direct numpy sum (at a = 0.2), off = the reference field exactly, forces = −dE/dx with the dipoles re-solved, the damped field stays finite as a lone pair closes on a site; tabulates the E_pol change for a = 0.2 … 5.0 | `python -m gomd.tests.check_lp_damping [--ref-dir pkg]` |

### Electrostatics

| Script | Checks | Run |
|--------|--------|-----|
| `check_ewald2d` | Slab electrostatics on a small cell: the exact 2D Ewald reference is independent of alpha and matches analytic limits; the 3D sum with vacuum plus planar term converges to it (and without the planar term does not); GOMD's shared k-space pass in slab mode matches the numpy reference, and its forces are −dE/dx | `python -m gomd.tests.check_ewald2d` |
| `check_pme` | Smooth PME vs a converged explicit-k sum on 300 random charges, slab and bulk: energy, field, site potential; the error falls with grid spacing and order; force = −dE/dx; the charge–dipole gradient matches the analytic one | `python -m gomd.tests.check_pme` |
| `kspace_convergence` | How converged the k-space sum is on the `md-input3` slab cell: for each k-limit set (`--sets`, and PME settings with `--pme-sets`) the energy, force, field and electrode-potential errors against a tight reference (`--reference 11,11,66`); `--gpu-timing` also times GOMD's pass for each set; `--cache` stores the prepared cell for one-setting-per-process runs | `python -m gomd.tests.kspace_convergence --input-dir md-input3 --ref-dir pkg --slab-height 205 [--gpu-timing] [--out md-output/kspace_convergence.txt]` |
| `check_dipole_ewald_ref` | The numpy dipolar Ewald reference on its own: kernels, gradients by finite differences, independence of beta (slab and 3D), agreement with an independent ±q-pair route, the APPLE&P-styled short-range + long-range split, and a polarized cubic-lattice slab that recovers the Lorentz field only with the long-range term | `python -m gomd.tests.check_dipole_ewald_ref` |
| `check_dipole_lr` | The engine's long-range dipole–dipole term against that reference on the `md-input3` slab (field and force errors, beta dependence, operator symmetry) and its effect on bulk `md-input`. Needs the 0 V restart directory given by `--input-dir` (default `md-output/edl_v0_seg002_restart`) | `python -m gomd.tests.check_dipole_lr [--input-dir DIR] [--bulk-dir md-input] [--ref-dir pkg] [--beta 0.30]` |

### Electrodes and constant potential

| Script | Checks | Run |
|--------|--------|-----|
| `check_electrodes` | Fixed electrodes on `md-input3`: flat ideal-graphene layers, layer spacings and slab layout, electrolyte moved rigidly, frozen atoms, dropped bonded terms and degrees of freedom | `python -m gomd.tests.check_electrodes --input-dir md-input3 --ref-dir pkg [--slab-height 205]` |
| `check_cpm` | Constant potential on a small cell against the exact 2D Ewald sum (equal potential on each electrode, gauge invariance, forces, Hellmann–Feynman) and on the `md-input3` electrodes (empty-capacitor charge, image charge of a point charge between grounded plates) | `python -m gomd.tests.check_cpm [--skip-md-input3]` |
| `check_cpm_pol` | Constant potential coupled to induced dipoles on `md-input3`: coupled solve = alternating solve, the dipole equation with an independently rebuilt field, forces = −dW/dx with charges and dipoles re-solved, Poisson drop = applied voltage only when the dipoles are included; `--dipole-lr on` repeats all four with the long-range dipole term | `python -m gomd.tests.check_cpm_pol [--ref-dir pkg] [--dipole-lr on]` |
| `check_cpm_p4` | Production constant-potential pieces on `md-input3`: the restricted electrode–dipole coupling = the full PME pass, the voltage-ramp work identity, per-layer charges sum to the totals, the in-scan Poisson accumulator = a direct profile, and NVE through a ramp conserves TE + W_psi | `python -m gomd.tests.check_cpm_p4 [--ref-dir pkg] [--dv 2.0]` |
| `check_cpm_p5` | Damped electrode charges (`--cpm-rate`): the exact solution is a fixed point, the logged update work is exact, NVE conserves TE − W_q. Slab dispersion: C6 table, grid energy = direct pair sum, force = −dE/dx, comparison with WMI-MD's slice method (`surftrunc`) | `python -m gomd.tests.check_cpm_p5 [--ref-dir pkg] [--rate 0.3]` |
| `check_outputs_p6` | Electrode-run outputs on `md-input3`: molecules and species from the bond graph, DCD + PDB round trip, the in-scan density accumulators = a direct histogram, profile sums add correctly | `python -m gomd.tests.check_outputs_p6 [--ref-dir pkg]` |

### Long-range dipole diagnostics (one frame, scratch)

These print numbers for the development record; they have no pass/fail. The
first three read the 0 V restart `md-output/edl_v0_seg002_restart`; the last
two read `md-input3` and `md-input`.

| Script | Measures | Run |
|--------|----------|-----|
| `p7_static_screening` | On one frame, the mean field the dipoles feel against the free-charge field and P/ε₀, in 5 Å slabs, with the APPLE&P-styled model alone and with the long-range term | `python -m gomd.tests.p7_static_screening [--input-dir DIR] [--dv 0.0] [--beta 0.30]` |
| `p7_field_decomposition` | The bulk (60–150 Å) field the dipoles feel, split into charges, APPLE&P-styled dipole pairs and the long-range term, term off and on | `python gomd/tests/p7_field_decomposition.py` |
| `spot_dipole_lr_pme` | Spot check of the long-range term against the numpy reference for one beta / PME spacing / order | `python gomd/tests/spot_dipole_lr_pme.py BETA SPACING ORDER` |
| `p7_offparity_run`, `p7_rebuild_pre` | Bit-for-bit check that the term-off path equals the code before the term was added: `p7_rebuild_pre` rebuilds the older force files (`SRC_GOMD DEST_GOMD`), `p7_offparity_run` saves the polarization results of one tree (`TREE OUT.npz`) | see each file's docstring |

### Benchmarks and profiling

| Script | Measures | Run |
|--------|----------|-----|
| `trace_step` | Kernel-level profile of the real fused step: records one `lax.scan` run with the JAX profiler and maps every GPU kernel to its `gomd_*` named scope, jit function and source line; wall time, kernel time, launches and gaps per step. XLA command buffers are off unless `--command-buffers`, because they hide the kernels | `python -m gomd.tests.trace_step --input-dir ./md-input --ref-dir ./pkg --polarizable [--steps 20] [--out FILE]` |
| `bench_neighbor` | On-device neighbor build: current vs original version (identical arrays), pair set vs the host build, time per build for several row tiles (`--tiles`) | `python -m gomd.tests.bench_neighbor --input-dir ./md-input --ref-dir ./pkg` |
| `bench_pairs` | One T·μ product in five pair layouts (current, compacted, sorted `segment_sum`, prefix sums, dense table), each checked against the current kernel, with their preparation cost | `python -m gomd.tests.bench_pairs --input-dir ./md-input --ref-dir ./pkg` |
| `bench_polforces` | Induced-force pair term: exact fp64 erfc/exp vs the reference's 16,384-knot tables vs fp32, accuracy and speed | `python -m gomd.tests.bench_polforces --input-dir ./md-input --ref-dir ./pkg` |
| `bench_recip` | The shared reciprocal-space pass vs the three separate ones: agreement and timing | `python -m gomd.tests.bench_recip --input-dir ./md-input --ref-dir ./pkg` |

`common.py` is not a script: it builds the MD step exactly as `main_scan` does
(PCG + predicted start, drift rebuilds, per-step cutoff compaction, shared
k-space pass, SHAKE 1e-12) for the scripts above.

Recorded results: `md-output/test_check_cpm.txt`, `test_check_cpm_pol.txt`,
`test_check_cpm_p4.txt`, `test_check_cpm_p5.txt`, `test_check_lp_damping.txt`,
`test_check_outputs_p6.txt`, `check_dipole_ewald_ref.txt`, `check_dipole_lr.txt`
and `check_cpm_pol_lr.txt` all end in `ALL PASS`. `check_polforce_fd_off.txt`
and `check_polforce_fd_lr.txt` give a largest relative difference of 8.5e-4
and 4.7e-4, limited by the tabulated erfc in the field.

## Validation scorecard in short

Against the reference package on `md-input` (8,716 sites), from
[GOMD_DOCUMENTATION.md §5](../GOMD_DOCUMENTATION.md). Differences as recorded
there; "rel." marks relative ones.

| Component | Energy | Force |
|-----------|--------|-------|
| Neighbor list (host and on-device) | exact pair set | — |
| Splined pair term, fp64 | 1.5e-10 | 1.3e-13 |
| Splined pair term, fp32 `segment_sum` (default) | 1.6e-7 rel. | 3.3e-6 rel. |
| Bonded terms | ≤ 3e-13 | ≤ 4e-12 |
| Ewald reciprocal | 3e-14 | 4e-14 |
| **Assembled classical force field** | **6.7e-10** | **1.4e-10** |
| SCF charge field / induced dipoles | 1.4e-15 / 2.8e-15 | — |
| Polarization energy | 1.2e-11 | — |
| Induced forces | — | 8.0e-9 rel. |

- **Initial energies.** Polarizable PE −3611.5363 vs the reference −3611.5355
  kcal/mol at the input's tolpol 1e-4; converged (tolpol 1e-10) −3630.6030 vs
  −3630.6017.
- **Conservative forces.** Analytic forces vs JAX autodiff of the energy, fp64:
  pair 2e-15, bend 2e-15, torsion 5.6e-12, Ewald reciprocal 1e-15, lone-pair
  redistribution 2e-16; the Ewald exclusion correction 9e-6, from the
  reference's approximate erfc in its energy.
- **Energy conservation** (RTX 5070, from `coords.inp`, 0.5 fs unless stated):
  - polarizable NVE, 2,000 steps, PCG + predicted start at tolpol 1e-8 (the
    default): TE sd 0.42 kcal/mol, drift −0.0004 kcal/mol/fs;
  - classical NVE, 1 ps at dt 0.25 / 0.5 / 1.0 fs: sd(TE) 0.061 / 0.154 /
    0.583 kcal/mol, ∝ dt²;
  - polarizable NVE, same: sd(TE) 0.38 / 0.42 / 0.77 kcal/mol. The floor comes
    from the hard 12 Å cutoff of the dipole–dipole terms in this input (each
    pair crossing it makes E_pol jump by about 1e-4 kcal/mol), not from the
    integrator.
- **NVT** (20 ps after 15 ps equilibration): polarizable T 296.14 ± 0.05 K at a
  set point of 296.15 K; sd(KE) 51.31 ± 2.7 vs the canonical 51.29 kcal/mol.
- **Restarts** (`check_restart`): positions read back to 1.4e-12 Å, velocities
  to 5e-10 m/s, chain state exact; over 100 steps the restarted run tracks the
  uninterrupted one to ΔPE ≤ 0.3 and ΔH_ext ≤ 0.42 kcal/mol.
- **Open:** the equipartition test (centre-of-mass temperatures per species)
  waits for an equilibrated bulk configuration.

The MLIP scorecard is in [ML interatomic potentials](mlip.md#validation-and-limits),
the electrode and constant-potential checks in [constant potential](constant-potential.md)
and [electrostatics](electrostatics.md), the long-range dipole term in
[polarization](polarization.md).

## Measured performance

Unless stated otherwise the numbers are from the **RTX 5070 Laptop GPU (8 GB)
under WSL**, NVE, 0.5 fs, from
[GOMD_DOCUMENTATION.md §1, §4.36 and §7](../GOMD_DOCUMENTATION.md) (measured
2026-11-17 to 11-24).

**The laptop GPU switches between two clock states** (bulk polarizable: about
22 vs 34 ms/step, up to ±50 %). Compare only runs made back to back, or
alternate them.

| System | Force field and settings | ms/step |
|--------|--------------------------|---------|
| `md-input`, 8,716 sites, periodic | classical | **6.6** |
| `md-input` | polarizable, PCG + predicted start, tolpol 1e-8 | **21.6** |
| `md-input3`, 17,544 sites, 205 Å slab, PME | classical, fixed electrode charges | 16.4 |
| `md-input3` | classical, constant potential at 2 V | **15.7** |
| `md-input3` | polarizable, fixed electrode charges | **44** |
| `md-input3` | polarizable, constant potential at 2 V, tolpol 1e-9 | **64** |
| `md-input3` | production settings: the above + NVT, slab dispersion, lone-pair damping | **69.5** (38.6 h per ns) |
| `md-input3` | production settings + long-range dipole–dipole term (tolpol 1e-10, 3.00 SCF products per step) | **94.8** (52.7 h per ns) |

- The long-range dipole–dipole term costs about **+36 %** per step at the
  production settings: +25 ms, of which about 6 ms is the tighter SCF
  tolerance it needs (1e-10 instead of 1e-9). The 0 V equilibration with the
  term on ran at 91.8 ms/step.
- **Colab L4**, production settings without the long-range dipole term:
  **79.9–82.3 ms/step, about 81, ≈ 44.9 h per ns** (cell 12 benchmark,
  1,000 steps at 0 V, 2026-11-20). The L4 with the term on is not measured
  yet.
- The old Fortran code ran `md-input3` at about 225 ms/step on 40 MPI ranks.
- UMA (MLIP) on the 2,002-atom cluster, Colab L4: 583–613 ms per evaluation
  ([ML interatomic potentials](mlip.md)).

Hours per ns are at 0.5 fs, i.e. 2,000,000 steps per ns.

### SCF tolerance with the long-range term on

NVE at 2 V, 1 ps, `md-input3`, from the same 2 ps NVT state (§4.36):

| tolpol | TE slope (kcal/mol/ps) | SCF products per step | ms/step |
|--------|------------------------|-----------------------|---------|
| 1e-9 | +2.42 | 2.37 | 88.5 |
| 1e-10 | **+0.04** | 3.00 | **94.3** |
| 1e-11 | +0.04 | 3.47 | 99.3 |
| 1e-12 | −0.02 | 4.00 | 105 |

1e-10 is enough, and it is the driver's default when the term is on. For
comparison, the APPLE&P-styled model alone at 1e-9 gives +0.3 at 69 ms/step.

### Bulk step optimisation history

`md-input`, polarizable NVE, 2,000 steps, tolpol 1e-8, neighbor rebuilds on
drift (159 in 2,000 steps); energy conservation is the same in every row
(2026-11-17):

| Stage | ms/step |
|-------|---------|
| Jacobi SCF, cold start | 103.0 |
| PCG + predicted start (2.35 T·μ products per step instead of 10) | 60.5 |
| + two-pass neighbor build (186 → 16 ms per build) | 46.2 |
| + padded slots dropped in every pair scatter | 32.9 |
| + per-step compaction to pairs inside rcut + 0.05 Å | 27.8 |
| + one shared k-space pass | 27.6 |
| + induced-force erfc/exp from the reference tables | **21.6** |

Earlier engine on an OSC Pitzer V100 (before these changes, not re-measured):
the host-loop driver took 2,253 ms/step; on-device neighbor build + `lax.scan`
+ `segment_sum` brought it to 9.2 ms/step classical and 53–58 polarizable
(Jacobi SCF).

## What drives the step time

- **SCF products per step.** Each T·μ product is a pass over all dipole pairs.
  PCG with a predicted start needs about 2.3 per step at tolpol 1e-8, Jacobi
  from a cold start about 10; tighter tolerances add products (table above).
- **Pair gathers and scatters, not arithmetic.** fp32 alone did nothing while
  the scatter was atomic and fp64; it paid off together with `segment_sum`.
  Padding slots that all scatter into one index serialize the scatter (11.7×
  in the neighbor build, 1.9× in every pair kernel), so padding now points at a
  dropped index. The per-step compacted list holds 1.11× the interacting pairs
  instead of 1.59×.
- **Where the fused step spends its kernel time** (`trace_step`, bulk
  polarizable, RTX 5070, 2026-11-17): induced forces 44 %, SCF 14 %, classical
  14 %, k-space tables 8 %, field 8 %, geometry 4 %.
- **Neighbor rebuilds** happen on drift (skin/2 − 0.01 Å) and every
  `--rebuild-every` steps; one build costs about 16 ms on the laptop.
- **k-space.** In bulk, PME and explicit k are about even (22.5–24.4 vs
  21.7 ms/step), so explicit k stays the bulk default; slab runs use PME.
- **Constant potential.** Free in a classical run (one extra PME pass and a
  3,584 × 3,584 matrix-vector product); coupled to the induced dipoles it costs about
  20 ms/step, two PME-sized operations per application of the coupled
  operator, about 3.6 applications per step.
- **fp64 on the GPU.** The SCF, Ewald and bonded terms run in fp64. A100 and
  H100 have fast fp64; T4 and L4 do not.
- **MLIP.** With `--propagate mlip` each step is one host round trip to the
  MLIP process; with the PFF driving, comparisons are timed separately and are
  not in `ms/step`.

Nothing large is left without a change of method: fewer SCF products per step
or a learned SCF. For the coupled constant-potential step the operator
applications are the floor of an exact solve.

## Measuring well

- Compare timings only from runs made back to back on the same GPU (laptop
  clock states).
- Time the fused step in a real MD run, not only its pieces: the three k-space
  passes cost 16 ms when timed separately and almost nothing inside the
  compiled step, where XLA already shares their work.
- `main_scan`'s `ms/step` is MD time only; the first `lax.scan` chunk is a
  discarded warm-up compile.
- Judge energy conservation over hundreds of steps, and run a time-step halving
  test: drift that does not shrink with dt is a force/energy mismatch, not
  integration error.
- Log every step at least once when judging conservation: printing every 10
  steps once hid a ±4 kcal/mol period-two ringing from a loose SHAKE tolerance.
- Check forces against −∇E (autodiff or finite differences), not only against
  the reference: the torsion force once matched the reference to 1e-10 and
  both were wrong.

## See also

- [Getting started](getting-started.md): environments and the pre-flight check.
- [MD engine](md-engine.md): `main_scan` options, neighbor lists, capacities.
- [Polarization](polarization.md): SCF solvers, tolpol, the long-range term.
- [Constant potential](constant-potential.md): production timing and practical
  notes.
- [ML interatomic potentials](mlip.md): MLIP validation.
- Development record: [GOMD_DOCUMENTATION.md §4.18](../GOMD_DOCUMENTATION.md)
  (self-test), [§4.20](../GOMD_DOCUMENTATION.md) (profiler),
  [§5](../GOMD_DOCUMENTATION.md) (scorecard), [§6](../GOMD_DOCUMENTATION.md)
  (caveats), [§7](../GOMD_DOCUMENTATION.md) (performance),
  [§10](../GOMD_DOCUMENTATION.md) (lessons). The dated history is in
  `PROJECT_STATUS.md`.
