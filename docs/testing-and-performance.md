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
# correctness: 21 checks, CPU, a few minutes; exit code 0 only if all pass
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
| 8c | PME at a changed box (task 4, N3): `tables(x, box=b)` of the pass built for the input box = a pass built for b with the same grid (every site scaled with the box): energy, force, charge–dipole force | 1e-12 relative |
| 9 | Virial (task 4): the molecular virial = central differences of the classical potential energy under molecular scaling (pairs listed only inside r_c − 0.02 Å, strain ±1e-6, so no pair crosses the cutoff); its reciprocal term under affine scaling = the reference's analytic Ewald tensor (`pkg/ewald._reciprocal_space`) | 1e-6 of the largest virial term; 1e-10 relative |
| 10 | Barostat (task 4): the molecular scaling (α = 0.99) keeps every site's offset from its molecular centre of mass and moves the centres to α times their positions, with the centre-of-mass kinetic energy times 1/α²; the C-rescale step (Eq. 5) on a toy with a known Gaussian NPT distribution of V, 500 walkers (a kT/V drift term would move the mean by about 25 standard errors) | 1e-9 Å and 1e-12; mean within 4 standard errors, variance within 3 % |
| 6 | SCF solvers (polarizable systems): PCG and Jacobi give the same dipoles at a tight tolerance; PCG warm-started from a 1 %-biased guess returns to the converged energy at tolpol 1e-8 (the Jacobi result from the same guess is printed for contrast) | dipoles 1e-8 relative and E_pol 1e-6 kcal/mol; warm start within 0.1 kcal/mol |
| 6b | Speed-ups 3 and 4 (2026-11-29): the strided per-step pair list (`--pair-stride 32`) holds the same pairs as list order; the mixed-precision induced-dipole term (`--pol-precision mixed`) = fp64 on that list (tolpol 1e-12, lone-pair damping on): forces, dipoles, E_pol | same pair set; forces and dipoles 1e-5 of their largest value, E_pol 1e-3 kcal/mol |

The numbering follows the source; the checks run in the order shown. Check 1
reports six results, check 6 two, check 9 two and check 10 two, so a full run reports 21 (with 6b,
8b and 8c).

| Flag | Default | Meaning |
|------|---------|---------|
| `--input-dir` | `./md-input` | system to test |
| `--ref-dir` | `./pkg` | reference package |
| `--gpu` | off | run on the default JAX backend instead of the CPU |
| `--skip-mlip` | off | skip check 5 |
| `--skip-pol` | off | skip the SCF solver and mixed-precision checks (6, 6b) |

Expected output: the reference setup prints its own summary first (file reads,
lone pairs, SHAKE, the initial energies), then one line per check. A recorded
run (`md-output/test_selftest_n3.txt`, CPU backend, 2026-11-28, beside a GPU run) passed 20/20 in 104 s; the
19-check run (`md-output/test_selftest_n2.txt`) took 81 s, the
earlier 17-check run (`md-output/test_selftest_n1.txt`) took 79 s and the 15-check run
(`md-output/test_selftest.txt`) 93 s, with the system loaded in 27 s.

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
| `check_virial` | Virial, pressure and dispersion tail on `md-input`, classical and polarizable: the molecular virial against central differences of the step energy (SCF re-solved; with the exact erfc too); at fixed dipoles against differences of its own energy; the exact identity W_mol = W_at − Σ dᵢ Fᵢ; the pair term against r ⊗ f and the reciprocal term against the reference's analytic tensor; the tail against a numerical integral; `--timing` the cost of one evaluation | `python -m gomd.tests.check_virial --input-dir ./md-input --ref-dir ./pkg [--skip-pol] [--timing]` |
| `check_barostat` | The C-rescale barostat: the molecular scaling on `md-input` (α = 0.99, 1.01: offsets, centres of mass, re-placed lone pairs, internal velocities, K_com and momentum); the C-rescale step on a toy with a known NPT distribution for three (τ_p, β_T) pairs, with a control that adds a kT/V drift term and must fail; the neighbor list under a forced compression (linear 0.998 per step for 50 steps): nothing missed with the compression term in the drift trigger, 149k pairs missed without it. N3 adds: the coupled-group step (`make_crescale`) on a toy whose exact distribution has the length Jacobian ℓ^(n−1), for isotropic, semi-isotropic, anisotropic and z-fixed coupling; per-axis scaling; PME at a traced box against a pass built for that box, and the molecular virial with PME against central differences (5e-10). Report in `md-output/test_check_barostat.txt` | `python -m gomd.tests.check_barostat --input-dir ./md-input --ref-dir ./pkg [--skip-nb]` |
| `check_npt_run` | A finished NPT run against the C-rescale equation. From `<out>_npt.csv` it recovers each move's noise number, which must equal the generator's for that step (about 1e-6, the CSV rounding), and checks that the numbers are standard normal. It then splits ⟨P_int⟩ − P0 into the net volume change and the noise sum: in stationary state that identity is exact, so the noise sum's 1σ is the honest error of ⟨P_int⟩. With semi-isotropic or anisotropic coupling it does this per group, from the box lengths. Give the run's barostat options | `python -m gomd.tests.check_npt_run md-output/run_npt.csv --tau-p 1 --compressibility 4.5e-5 [--pressure 1] [--discard 20] [--pcouple anisotropic] [--pcouple-fixed z]` |
| `check_restart` | Restart round trip: N NVT steps, write a restart directory, read it back with the reference parser (positions, velocities, chain state), then N more steps from it vs uninterrupted | `python -m gomd.tests.check_restart --input-dir ./md-input --ref-dir ./pkg --polarizable [--steps 100]` |
| `ensemble_check` | NVE: TE drift and fluctuation vs dt (fluctuation ∝ dt²). NVT: mean T vs the set point, KE fluctuation vs the canonical value. Both: centre-of-mass temperature of Li⁺, FSI⁻ and solvent (equipartition), velocity along constrained bonds. Errors from 10 block averages; report in `md-output/ensemble_<mode>.txt` | `python -m gomd.tests.ensemble_check nve --input-dir ./md-input --ref-dir ./pkg --polarizable --dts 0.25,0.5,1.0 --time 1000`, or `... nvt --equil 30000 --steps 40000` |
| `check_lp_damping` | Thole damping of lone-pair fields on `md-input3`: the field correction against a direct numpy sum (at a = 0.2), off = the reference field exactly, forces = −dE/dx with the dipoles re-solved, the damped field stays finite as a lone pair closes on a site; tabulates the E_pol change for a = 0.2 … 5.0 | `python -m gomd.tests.check_lp_damping [--ref-dir pkg]` |

### Electrostatics

| Script | Checks | Run |
|--------|--------|-----|
| `check_ewald2d` | Slab electrostatics on a small cell: the exact 2D Ewald reference is independent of alpha and matches analytic limits; the 3D sum with vacuum plus planar term converges to it (and without the planar term does not); GOMD's shared k-space pass in slab mode matches the numpy reference, and its forces are −dE/dx | `python -m gomd.tests.check_ewald2d` |
| `check_pme` | Smooth PME vs a converged explicit-k sum on 300 random charges, slab and bulk: energy, field, site potential; the error falls with grid spacing and order; force = −dE/dx; the charge–dipole gradient matches the analytic one | `python -m gomd.tests.check_pme` |
| `kspace_convergence` | How converged the k-space sum is on the `md-input3` slab cell: for each k-limit set (`--sets`, and PME settings with `--pme-sets`) the energy, force, field and electrode-potential errors against a tight reference (`--reference 11,11,66`); `--gpu-timing` also times GOMD's pass for each set; `--cache` stores the prepared cell for one-setting-per-process runs | `python -m gomd.tests.kspace_convergence --input-dir md-input3 --ref-dir pkg --slab-height 205 [--gpu-timing] [--out md-output/kspace_convergence.txt]` |
| `kspace_bulk` | k-space accuracy in the periodic bulk box: the explicit-k sum (`explicit`, `explicit:kx,ky,kz`) and PME settings (`pme:spacing,order`) against a converged PME reference (`--reference pme:0.5,8`). Reciprocal energy, k-space force, field, and with induced dipoles converged to 1e-12 the E_pol, dipole, induced-force and total-force errors | `python -m gomd.tests.kspace_bulk --input-dir ./md-input --ref-dir ./pkg [--sets "explicit;pme:1.0,6"] [--out md-output/kspace_bulk.txt]` |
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
| `trace_step` | Kernel-level profile of the real fused step: records one `lax.scan` run with the JAX profiler and maps every GPU kernel to its `gomd_*` named scope, jit function and source line; wall time, kernel time, launches and gaps per step. XLA command buffers are off unless `--command-buffers`, because they hide the kernels. `--pol-precision`, `--pair-stride` and `--kspace` (with `--pme-spacing`, `--pme-order`) as in `main_scan` (defaults mixed, 32, explicit) | `python -m gomd.tests.trace_step --input-dir ./md-input --ref-dir ./pkg --polarizable [--steps 20] [--pol-precision fp64] [--pair-stride 1] [--kspace pme] [--out FILE]` |
| `bench_neighbor` | On-device neighbor build: current vs original version (identical arrays), pair set vs the host build, time per build for several row tiles (`--tiles`) | `python -m gomd.tests.bench_neighbor --input-dir ./md-input --ref-dir ./pkg` |
| `bench_pairs` | One T·μ product in five pair layouts (current, compacted, sorted `segment_sum`, prefix sums, dense table), each checked against the current kernel, with their preparation cost | `python -m gomd.tests.bench_pairs --input-dir ./md-input --ref-dir ./pkg` |
| `bench_polforces` | Induced-force pair term: exact fp64 erfc/exp vs the reference's 16,384-knot tables vs fp32, accuracy and speed | `python -m gomd.tests.bench_polforces --input-dir ./md-input --ref-dir ./pkg` |
| `bench_recip` | The shared reciprocal-space pass vs the three separate ones: agreement and timing | `python -m gomd.tests.bench_recip --input-dir ./md-input --ref-dir ./pkg` |
| `bench_pol_mixed` | The induced-dipole pair kernels (geometry, real-space field, one T·μ product, induced forces) in fp64 vs fp32 variants (fp32 or fp64 sums), in i-sorted vs strided pair order: accuracy against fp64 and time per call; `--profile` gives kernel times in three interleaved rounds (`kernel_prof.py`), since a single call's wall time is mostly Python dispatch | `python -m gomd.tests.bench_pol_mixed --input-dir ./md-input --ref-dir ./pkg [--profile]` |

`common.py` is not a script: it builds the MD step exactly as `main_scan` does
(PCG + predicted start, drift rebuilds, per-step cutoff compaction with the strided slot
order, mixed-precision induced-dipole kernels, shared k-space pass, SHAKE 1e-12) for the
scripts above. `kernel_prof.py` is the kernel-time helper of `bench_pol_mixed`.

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
| Induced-dipole term, `--pol-precision mixed` (default) vs fp64 | 8e-6 kcal/mol of 6,500 | 9.5e-7 of the largest |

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
- **NPT** (classical `md-input`, 1 atm, 296.15 K; [MD engine](md-engine.md#npt)):
  - The compressibility from the volume fluctuations, 1.21e-4 and 1.31e-4 /atm at
    two couplings 4× apart, equals −(ΔV/V)/ΔP of two NVT runs at ±2 % volume,
    1.28e-4 ± 0.10e-4.
  - H_npt drifts −0.03 to −0.04 kcal/mol/ps.
  - Each recorded move matches the equation and its random number to 2e-6
    (`check_npt_run`).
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

- **Since 2026-11-29** (fp32 polarization pair kernels with fp64 sums, strided pair order,
  command buffers; NVT, runs alternated, two rounds): `md-input` classical **5.1** ms/step,
  polarizable **15.5–16.8** (NPT with PME 15.6–17.4); `md-input3` classical at 2 V 16.5,
  production settings + long-range dipole term **68.4** (38.0 h per ns, from 92.0 the same
  evening). The steps are in the [optimisation history](#bulk-step-optimisation-history).
- The long-range dipole–dipole term costs about **+36 %** per step at the
  production settings: +25 ms, of which about 6 ms is the tighter SCF
  tolerance it needs (1e-10 instead of 1e-9). The 0 V equilibration with the
  term on ran at 91.8 ms/step.
- **Colab L4**, production settings without the long-range dipole term:
  **79.9–82.3 ms/step, about 81, ≈ 44.9 h per ns** (cell 12 benchmark,
  1,000 steps at 0 V, 2026-11-20). The L4 with the term on is not measured
  yet.
- The old Fortran code ran `md-input3` at about 225 ms/step on 40 MPI ranks.
- **NPT on `md-input`** (2026-11-28, runs alternated, NVT 6.25 / 23.75 ms/step
  classical / polarizable that day):
  - a barostat move every 10 steps costs +10 % / +8 % (6.9 / 25.65 ms/step);
  - with `--barostat-check`, +19 % / +15 % (7.45 / 27.4).
- UMA (MLIP) on the 2,002-atom cluster, Colab L4: 583–613 ms per evaluation
  ([ML interatomic potentials](mlip.md)).
- MACE on the 2,002-atom cluster, RTX 5070 Laptop, float32 with cuEquivariance, GPU neighbor
  list: MPA-0 medium 75–77 ms/step, OMAT-0 small 60–63 ms/step. That is 13–18 % faster than
  OpenMM-ML with the same model, which builds its list on the CPU (next section).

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

The same box on 2026-11-29, polarizable NVT, 2,000 steps, tolpol 1e-8, every variant run
twice, alternated (the laptop was in a slower clock state than on 11-17, so the first row
is not 21.6):

| Stage | ms/step |
|-------|---------|
| XLA command buffers on (the default since that morning) | 22.9 |
| + strided pair order (`--pair-stride 32`) | 20.3, 20.4 |
| fp32 pair kernels with fp64 sums alone (`--pol-precision mixed --pair-stride 1`) | 19.9, 18.1 |
| + both (the default since that evening) | **16.8, 15.5** |

- The same evening, with and without the two changes: classical 5.5 → 5.1, NPT with PME
  23.8 → 15.6 and 17.4, `md-input3` classical at 2 V 16.5 → 16.5, `md-input3` production
  settings + long-range dipole term 92.0 → 68.4.
- NVE energy drift is the same as with fp64 and list order (kcal/mol/ps, 10 ps each; fp64
  runs from the same afternoon): polarizable at 0.5 fs +1.13 → +1.11, at 1 fs +1.60 → +1.57;
  classical at 1 fs −0.131 → −0.133; `md-input3` polarizable at 2 V, 1 ps, +0.184 → +0.183.

Earlier engine on an OSC Pitzer V100 (before these changes, not re-measured):
the host-loop driver took 2,253 ms/step; on-device neighbor build + `lax.scan`
+ `segment_sum` brought it to 9.2 ms/step classical and 53–58 polarizable
(Jacobi SCF).

## GOMD against OpenMM on the same GPU

Measured 2026-11-29 on the RTX 5070 Laptop GPU with OpenMM 8.6.1 (CUDA, mixed precision), with
GOMD and OpenMM runs alternated, two rounds each. Tools and the port:
[benchmarks/openmm](../benchmarks/openmm/README.md).

**OpenMM's standard suite on this GPU**, for comparison with published numbers elsewhere:

| Test | Atoms | Time step | ns/day (single / mixed) | ms/step (mixed) |
|---|---|---|---|---|
| `pme` (DHFR, amber99sb) | 23,558 | 4 fs | 823 / 785 | 0.44 |
| `apoa1pme` | 92,224 | 4 fs | 309 / 275 | 1.26 |
| `amoebapme` (DHFR, mutual induction) | 23,558 | 2 fs (MTS) | 18.1 / 17.9 | 9.6 |

**The same systems in both codes** (0.5 fs, ms/step; GOMD's ns/day at 0.5 fs in brackets):

| System and model | GOMD | OpenMM | OpenMM faster by |
|---|---|---|---|
| `md-input` classical (exact port: PE within 2e-5) | 6.6 (6.5 ns/day); PME 6.45 | 1.16 (37 ns/day) | 5.6–5.7× |
| `md-input` polarizable: GOMD's APPLE&P SCF (tolpol 1e-8) | 25.5 (1.7 ns/day); PME 23.6 | — | — |
| ... OpenMM induced dipoles (`AmoebaMultipoleForce`, same q and α, 12 Å) | | 5.94 | 4.0–4.3× |
| ... the same with a 7 Å real-space cutoff | | 5.56 | |
| ... OpenMM Drude (16,116 particles) | | 1.20 | 20–21× |
| EDL, fixed charges at constant potential, 2 V (17,544 sites) | 16.55 | 3.17 (`ConstantPotentialForce`) | 5.2× |
| EDL polarizable at constant potential: GOMD APPLE&P / + long-range dipoles | 69.0 / 93.2 | Drude + `ConstantPotentialForce` 9.39 (29,504 particles) | 7.3× / 9.9× |
| EDL, induced point dipoles at constant potential | 69.0 / 93.2 | not possible (refused by OpenMM) | — |

Since this table (same day): XLA command buffers are on by default, which makes `md-input` 5.45 ms/step
classical and 23.15 polarizable (−8 %, −4 %; [MD engine](md-engine.md#the-on-device-loop)). And
`md-input` is validated at 1 fs ([MD engine](md-engine.md#1-fs-on-md-input)), which halves GOMD's cost
per ns: about 1.6 h/ns classical and 6.6 h/ns polarizable. The table compares both codes at the
same 0.5 fs step; OpenMM would gain the same from 1 fs.

That evening the polarization pair kernels moved to fp32 with fp64 sums and the compacted pair
list to a strided order (`--pol-precision`, `--pair-stride`;
[optimisation history](#bulk-step-optimisation-history)). At 0.5 fs `md-input` then runs at
5.1 ms/step classical and 15.5–16.8 polarizable, and the EDL with the long-range dipole term at
68.4. OpenMM's lead becomes 4.4× classical, 2.6–2.8× against its induced-dipole run, and 7.3×
on the EDL with the long-range term. At 1 fs (15.4 ms/step in the NVE check) the bulk polarizable run costs about 4.3 h/ns.

Reading the table:
- Only the classical rows are the same model. The polarizable OpenMM runs are conversions: the
  Drude version has no damping of lone-pair fields; the induced-dipole version uses AMOEBA's
  Thole damping and PME for the dipoles. They show the cost class, not the same physics.
- The Drude conversion was stable only with `DrudeLangevinIntegrator` and its 0.2 Å wall. The
  Nose–Hoover and SCF Drude integrators gave NaN.
- The EDL Drude run needed its Drude particles to start on their atoms: relaxing them first
  collapsed a Drude, the lone-pair catastrophe GOMD's `--lp-damping` exists for.
- OpenMM in single precision took 4.2 ms/step on classical `md-input`: its constraint solver
  cannot reach 1e-6 with every bond rigid in fp32. Mixed precision is the fair figure.
- The MLIP rows are in the next table.

**MLIP: the same model in both codes.** The 2,002-atom vacuum cluster
`md-input2/sphere_2000.xyz`, NVE at 0.5 fs, 300 steps per run, GOMD and OpenMM alternated, two
rounds (2026-11-29). MACE ran in float32 with cuEquivariance kernels, from the `mlip` environment.
GOMD ran `gomd.mlip_md`, with the model in its own server process. OpenMM-ML 1.7 (OpenMM 8.5.2)
ran the same saved model in a `PythonForce`.

| Model | GOMD, GPU neighbor list (default) | GOMD, mace's CPU list (`+cpunl`) | OpenMM-ML | ns/day, GOMD / OpenMM-ML | Peak GPU memory |
|---|---|---|---|---|---|
| MACE-MPA-0 medium (128x0e+128x1o, 9.1 M parameters) | 74.8, 77.0 | 87.5, 87.5 (earlier 90.3, 93.2) | 87.2, 89.7 (earlier 87.6, 92.8) | 0.57 / 0.49 | 2.33 GiB |
| MACE-OMAT-0 small (128x0e, 8.2 M parameters) | 60.0, 62.8 | 75.5–79.2 (5 runs) | 73.4–74.7 (5 runs) | 0.70 / 0.59 | 1.69 GiB |
| UMA `uma-s-1p2p1`, `high-precision` (Colab L4, not this laptop) | 583–613 per evaluation | | not run | 0.07 / — | fits in 22 GB |
| MACE-OMOL-0 extra-large (1024x0e+1024x1o+1024x2e, 52 M parameters) | not run | | not run | — | tens of GiB (estimate) |

All values are ms/step. The GPU-list rows come from the second batch: GOMD GPU list, CPU list
and OpenMM-ML alternated, two rounds.

Reading the MLIP table:
- Both codes ran the same weights, kernels and dtype, so this is the one comparison besides
  classical `md-input` where the physics is identical. The initial energies agree to fp32
  rounding (0.2 kcal/mol of 2.5×10⁵), and the rms forces are equal (18.947 kcal/mol/Å).
- **With the same neighbor list the engines are at parity.** Both leave the GPU every step: the
  positions go to the host, mace builds its neighbor list on the CPU, and the model runs on the
  GPU.
  - Outside the model, GOMD spends 0.6–0.7 ms per step (pipe and numpy integrator) and OpenMM
    about 1 ms (outside the callback).
  - The remaining 1–4 ms on the small model is within the spread between runs. Expandable
    segments (on in GOMD's server) made no difference: 75.5 and 78.2 on, 77.1 and 77.5 off.
- **GOMD's GPU neighbor list** (`gpu_neighborhood` in `gomd/mlip/server.py`, the default on
  CUDA since 2026-11-29) replaces mace's CPU list.
  - It saves 10.5–12.7 ms per step, which makes GOMD 13–18 % faster than OpenMM-ML 1.7 with the
    same model.
  - It finds exactly mace's edges (104,694 on the cluster; 164,760 on a periodic test box), and
    the forces match the CPU list's to 1.6e-14 of their rms in fp64
    (`gomd/tests/check_mace_routes.py`).
- An MLIP step costs 30–45 µs per atom: 40–60 times the classical step, 10–15 times the
  polarizable one.
  - The small model is only 20 % faster than the medium one. Much of the per-edge work (the
    embeddings, the spherical harmonics) does not scale with the channel count.
  - All dynamics with MLIPs here use 0.5 fs, since every bond is flexible.
- What does not run on this 8 GB GPU:
  - MACE without cuEquivariance: e3nn's tensor products run out of memory on the cluster.
  - MACE-OMOL-0 extra-large: about 18 times MPA-0 medium's features per atom, with 3
    interactions instead of 2.
  - The 7,400-atom box `md-input2/system.xyz`: MACE-MPA-0 medium needs 8.2 GiB there. Under WSL
    the excess spills into shared memory, and two such runs crashed the laptop (bugcheck 0x20001).
  - UMA: it needs a Hugging Face login, which WSL does not have.
- The fp64 force check and the route check are in [MLIP](mlip.md#mace-on-the-laptop).

**Where GOMD's step goes** (`gomd/tests/trace_step.py`, 2026-11-29; full reports in
`md-output/trace_{cls,pol}_RTX5070_20261129.txt`):

| | classical | polarizable |
|---|---|---|
| Wall time per step | 7.8 ms | 24.0 ms |
| Kernel time | 5.3 ms | 20.6 ms |
| Kernel launches | 229 | 302 |
| Idle gaps between launches | 2.1 ms | 2.7 ms |
| Largest blocks | pair kernel 1.9, explicit k 1.7, compaction 0.5, rebuilds 0.4 | induced forces 7.0, SCF 5.4, field 1.85, k-space 1.8, classical 1.65, geometry 1.25 |

- The pair gathers and scatters dominate: generic memory traffic, where OpenMM's tiled kernels
  accumulate in registers.

**The same after the fp32 pair kernels and the strided order** (traces made back to back that
evening; reports in `md-output/trace_{pol,cls}_{fp64,mixed}_s{1,32}_20261129.txt`). The laptop
was in its slower clock state for these: the kernel times are above `main_scan`'s wall times
from the same evening. Compare the columns with each other, not with the table above.

| Kernel time per step (ms) | polarizable, fp64, list order | polarizable, default | classical, list order | classical, default |
|---|---|---|---|---|
| Total | 34.7 | **21.6** | 9.1 | **8.5** |
| Induced forces | 13.0 (3.9 of it k-space) | 7.5 (3.8 k-space) | | |
| SCF (T·μ products) | 5.8 | 3.0 | | |
| Field | 2.9 | 2.0 | | |
| Geometry | 1.6 | 0.2 (fused into the field and forces) | | |
| Classical pair and bonded | 5.3 | 2.4 | 3.0 | 2.3 |
| k-space (charges) | 3.1 | 3.2 | 3.2 | 3.2 |
| Rebuilds, compaction | 1.6 | 1.8 | 1.6 | 1.7 |

- The real-space induced-force pair work went from about 9.1 to 3.7 ms. The fp64 classical block
  holds a 2.7 ms kernel into which XLA fused part of the polarization geometry; the default
  build fuses it elsewhere.
- Explicit k-space is now the largest piece of the polarizable step: 3.2 ms for the charges plus
  3.8 ms of k-space matrix products (the dipoles' charge–dipole k-space force) in the induced
  forces, a third of the kernel time.
- Kernel launches are unchanged (327 and 245); the gaps between them are 2.7 and 2.6 ms.
- XLA command buffers (`XLA_FLAGS=--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,CONDITIONAL,WHILE --xla_gpu_graph_min_graph_size=1`)
  cut the gaps: classical 6.55 → 5.55 ms/step, polarizable 25.1 → 23.65. The trajectories are the
  same within GPU noise.
  - Since 2026-11-29 they are `main_scan`'s default (`--xla-command-buffers auto`).
  - The check over every run mode that day measured −8 % classical NVT, −6 % NPT, −4 %
    polarizable (NVT and NPT with PME), −2 % and −0.6 % for the electrode cell
    ([MD engine](md-engine.md#the-on-device-loop)).
  - That day's classical baseline was already 5.9 ms/step, not 6.55, so the gain looked smaller.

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
- **Atomic contention in the scatters.** The list is sorted by i, so the ~300
  partners of an atom sit in neighbouring slots and the 32 threads of a warp
  add into the same atom. Dealing the compacted list over 32 blocks
  (`--pair-stride 32`, 2026-11-29) puts 32 different atoms in each warp. With
  that, fp32 per-pair arithmetic finally pays: fp32 gathers and math, fp64
  differences and sums (`--pol-precision mixed`). Together −32 % on the bulk
  polarizable step, −7 % classical.
- **Where the fused step spends its kernel time** (`trace_step`, bulk
  polarizable, RTX 5070, 2026-11-29, defaults): induced forces 35 % (half of it
  k-space), k-space for the charges 15 %, SCF 14 %, classical 11 %, field 9 %,
  rebuilds 5 %. On 2026-11-17 it was induced forces 44 %, SCF 14 %, classical
  14 %, k-space tables 8 %, field 8 %, geometry 4 %.
- **Neighbor rebuilds** happen on drift (skin/2 − 0.01 Å) and every
  `--rebuild-every` steps; one build costs about 16 ms on the laptop.
- **k-space.** In bulk, since the fp32 pair kernels, PME 1.0 Å / order 6 is
  faster than the reference's explicit 7/7/7: 3.6 against 5.1 ms/step
  classical, 13.2 against 14.9 polarizable (2026-11-29). It is also about
  1,000 times more accurate ([electrostatics](electrostatics.md#accuracy-and-cost)).
  So PME is the default everywhere since that day; `--kspace explicit` (and
  `--reference-parity`) keeps the explicit-k sum.
- **Constant potential.** Free in a classical run (one extra PME pass and a
  3,584 × 3,584 matrix-vector product); coupled to the induced dipoles it costs about
  20 ms/step, two PME-sized operations per application of the coupled
  operator, about 3.6 applications per step.
- **fp64 on the GPU.** The SCF vectors and dot products, Ewald k-space and
  bonded terms run in fp64; since 2026-11-29 the polarization pair kernels run
  in fp32 and only sum in fp64. A100 and H100 have fast fp64; T4 and L4 do not,
  so the mixed kernels should gain more there (not measured yet).
- **MLIP.** With `--propagate mlip` each step is one host round trip to the
  MLIP process; with the PFF driving, comparisons are timed separately and are
  not in `ms/step`.

What is left: with PME the bulk k-space is a small share of the step again;
tiled pair kernels that accumulate in registers; fewer SCF products per step or a learned
SCF. For the coupled constant-potential step the operator applications are the
floor of an exact solve.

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
