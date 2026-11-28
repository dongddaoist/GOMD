# MD engine and driver

`python -m gomd.main_scan` is the GOMD driver. It reads an input directory once through the
reference package in `pkg/`, builds the APPLE&P-styled force field on the GPU, and integrates the
trajectory on the device in `lax.scan` chunks, with no host round trip between steps. Use it
for every run with the APPLE&P-styled polarizable force field (PFF): classical or polarizable, bulk or
electrode slab, with or without an ML potential evaluated alongside. This page covers the
ensembles, the integrator, SHAKE, lone-pair sites, the neighbor list, the on-device loop,
restarts, precision and the full option list.

## Quick start

Run from the project root. On the Windows laptop the same arguments go through
`tools/wsl_run.sh -m gomd.main_scan ...` (see [getting started](getting-started.md)).

```bash
# classical force field, ensemble from mdrun.params (NVT for md-input), 200 steps
python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg \
    --steps 200 --print-every 50 --out md-output/md_scan.out

# polarizable, NVE, 2,000 steps (1 ps at 0.5 fs), one log line every 100 steps
python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg \
    --polarizable --tolpol 1e-8 --ensemble nve \
    --steps 2000 --print-every 100 --out md-output/pol_nve.out

# continue from the restart directory the last run wrote
python -m gomd.main_scan --input-dir md-output/pol_nve_restart --ref-dir ./pkg \
    --polarizable --tolpol 1e-8 --ensemble nve \
    --steps 2000 --print-every 100 --out md-output/pol_nve_b.out
```

What to expect on `md-input` (8,716 sites): about 30–110 s of setup, then the log header and
`Initial classical PE: 3414.451…` kcal/mol for the classical run. For a converged polarizable
start the development record gives −3630.603 kcal/mol (tolpol 1e-8 or tighter, recorded with the
reference force field; the default lone-pair damping can move it slightly). The last digit varies
by about 5e-4 with the fp32 summation order. Then one line per `--print-every` steps
([GOMD_DOCUMENTATION.md §8](../GOMD_DOCUMENTATION.md)).

## How a run proceeds

1. **Setup, on the host, once.** `gomd.io.assembly_loader` runs the reference parsers and
   `setup_system` on the input directory and extracts every array the GPU needs: positions,
   velocities, masses, charges, spline tables, bonded terms, exclusions, constraints, lone-pair
   geometry, polarization data and the ensemble settings
   ([inputs and outputs](inputs-and-outputs.md)).
2. **Model.** The driver resolves the ensemble, the electrodes and slab box, the k-space method,
   the SHAKE tolerance, the neighbor-list capacities, the polarization model and, if asked, the
   constant-potential electrodes. Each decision is printed as a log line.
3. **Step 0.** One force evaluation at the input positions (cold SCF start when polarizable),
   printed as `Initial ... PE` and `Initial KE`.
4. **Warm-up.** One chunk is compiled and run, and its result is thrown away, so compile time
   does not enter `ms/step`.
5. **Chunks.** The trajectory runs as `lax.scan` chunks on the device. After each chunk the host
   checks the run's health, writes log lines, restarts and trajectory frames.
6. **End.** A timing line, the restart directory and summary lines
   (`# neighbor list: ...`, `# SCF: ...`).

## Ensembles

| `--ensemble` | What runs |
|---|---|
| `auto` (default) | the ensemble flags of `mdrun.params`: NVT if set, NVE otherwise; NPT is refused |
| `nve` | microcanonical velocity Verlet |
| `nvt` | velocity Verlet with a Nose–Hoover chain thermostat |

- **NVT** is a port of the reference thermostat: Martyna–Tuckerman–Klein chains with a 5 × 5
  Yoshida–Suzuki factorization, applied as a half step before and after the velocity-Verlet
  step. Temperature, chain length (`Num_NHC`) and `OmegaQ` come from `mdrun.params`; the chain
  masses are Q₁ = g N k T / ω² and Qᵢ = k T / ω². The chain state (`Xlogs`, `Vlogs`, `Glogs`) is
  read from `coords.inp`, so restarts continue the thermostat.
- After each NVT step the centre-of-mass velocity is removed, as in the reference. With frozen
  electrodes this is off: the fixed atoms take momentum from the mobile ones.
- The log adds `T = 2 KE / (ndof k)` and `H_ext`, the conserved extended energy
  `KE + PE + Σ ½ Qᵢ vᵢ² + g N k T ξ₁ + k T Σᵢ₌₂ ξᵢ`. Watch `H_ext` in NVT and `TE` in NVE.
- GOMD leaves out the reference's guards (clamping exp() arguments, resetting chain velocities
  on NaN, clipping the velocity scale). They never fire in a healthy run; a blow-up shows in
  `H_ext` instead.
- **NPT is refused.** The reference barostat is fed an invalid virial (pair virial set equal to
  the pair energy; no bonded, SHAKE or lone-pair virial), and GOMD has no virial yet. With an NPT
  `mdrun.params`, `--ensemble auto` stops with a message; `--ensemble nvt` or `--ensemble nve`
  runs the same inputs at fixed volume.
- `ndof` comes from the reference setup (3 × real atoms − constraints; 15,192 on `md-input`) and
  is reduced for frozen electrodes.

## Integrator

One step, the reference `_vanilla_vv_step` plus the COM removal of its `run_simulation`
(brackets = NVT only):

```
[NHC half step] -> half kick -> drift + periodic wrap -> SHAKE -> place lone pairs
  -> forces -> SHAKE predictor-corrector (constraint force) -> half kick
  -> [NHC half step -> COM-velocity removal] -> KE, H_ext
```

- Units: positions in Å, velocities in m/s, time in fs, energies in kcal/mol, forces in
  kcal/mol/Å.
- The time step is `Delta(fs)` in `mdrun.params` (0.5 fs in `md-input` and `md-input3`);
  `--dt` overrides it and the log notes the change.
- **RESPA is not ported.** If `mdrun.params` sets `Large Steps` > 1, the driver warns and
  evaluates every force at `dt`.
- Frozen atoms (the electrodes) are not kicked, moved or thermostatted, and their velocities
  are zero ([constant potential](constant-potential.md)).
- Out-of-plane (deformation) terms are not evaluated. They are dropped on frozen electrodes; on
  mobile atoms the driver refuses the input.

Measured time-step behaviour on `md-input`, 1 ps NVE from `coords.inp` (RTX 5070 Laptop GPU;
[GOMD_DOCUMENTATION.md §5](../GOMD_DOCUMENTATION.md)):

| dt (fs) | 0.25 | 0.5 | 1.0 |
|---|---|---|---|
| polarizable: drift (kcal/mol/fs) | −0.0009 | −0.0004 | +0.0007 |
| polarizable: sd(TE) (kcal/mol) | 0.38 | 0.42 | 0.77 |
| classical: sd(TE) (kcal/mol) | 0.061 | 0.154 | 0.583 |

The classical fluctuation scales as dt². The polarizable floor of about 0.4 kcal/mol comes from
the hard 12 Å dipole–dipole cutoff of `md-input` (taper start 14.5 Å is beyond the cutoff), not
from the integrator ([polarization](polarization.md)).

## SHAKE

SHAKE holds constrained bonds at fixed length (7,008 constraints in `md-input`; `md-input3`
constrains none).

- GOMD runs SHAKE in **Jacobi form**: every constraint computes its correction from the same
  start-of-iteration positions and all corrections are added at once, inside a
  `lax.while_loop`. The reference is sequential (Gauss–Seidel). Both reach the same constraint
  surface; trajectories track each other but are not bit-identical step to step.
- Convergence test: mean over constraints of (d₀² − d²)² ≤ tol, in Å⁴.
- **Default tolerance 1e-12** (about 11 sweeps). The reference uses 1e-6: `mdrun.params` says
  1e-4, but the reference never copies it and keeps its built-in 1e-6. At 1e-6 the loop stops
  after about 2 sweeps, bond errors reach 3e-4 Å, and the SHAKE-combined force rings with a
  period of two steps, so TE alternates by ±4 kcal/mol (in the reference too). At 1e-12 the
  ringing is gone (±0.1 kcal/mol).
- `--shake-tol` sets the tolerance; `--reference-parity` uses the reference value.
- `--shake-max-iter` (100) caps the sweeps. The sweep count is not logged and hitting the cap
  does not stop the run.
- SHAKE is also applied after the drift in NVE, as in the reference. Once the positions are on
  the constraints it exits at once; it matters on step 1, where input velocities have
  components along constrained bonds.
- The log line reads `SHAKE: N constraints, tol T (reference R), max M iterations`.

Details: [GOMD_DOCUMENTATION.md §4.8](../GOMD_DOCUMENTATION.md).

## Lone-pair (dummy) sites

The APPLE&P-styled force field puts lone-pair sites on some atoms (1,316 in `md-input`, 2,000 in `md-input3`). A lone
pair is a virtual site: it carries charge only, with no polarizability and no repulsion, and its
position follows its parent atoms.

- Before every force evaluation, each site is placed from its three parent atoms by the
  reference's cross-product geometry (LpGeomType ≤ 2, the only geometry ported).
- The force on a site is passed to its parents by the chain rule of the placement formula, then
  zeroed. Placement and redistribution agree with the reference to 7e-15 and 9e-16.
- Lone pairs are not integrated: they are left out of the kicks, KE, the thermostat and `ndof`.
- Because a lone pair has no repulsion, its field on a polarizable atom is Thole-damped by
  default (`--lp-damping on`); see [polarization](polarization.md).
- An ML potential never sees lone pairs; for MLIP-only runs use a lone-pair-free system
  ([MLIP](mlip.md)).

## Neighbor list and capacities

Pair kernels work on a fixed-size, padded pair list, so the compiled step never changes shape.

- **List.** All pairs i < j within rlist = rcut + `--skin` (12 + 1 = 13 Å by default), minus the
  excluded bonded pairs, built on the GPU (fp32 all-pairs distances, two compaction passes;
  16 ms on `md-input` on the RTX 5070). With electrodes, pairs between two frozen atoms are left
  out.
- **Capacity.** One host cell-list build at setup counts the pairs; the device list holds
  `--nb-capacity` (1.25) times that. `md-input`: 3,354,520 pairs, capacity 4,193,150.
- **Rebuilds.** Every `--rebuild-every` steps (100; 0 = only on drift) at the start of a step,
  and whenever any site of the force configuration has moved more than skin/2 − 0.01 Å
  (0.49 Å) since the last build. The drift test runs on the exact positions the force sees,
  so the list holds every pair inside rcut for any dt. `--no-drift-rebuild` turns the drift
  trigger off (diagnostic only).
- **Per-step compaction.** Each step first compacts the list to pairs inside rcut + 0.05 Å into
  `--cut-capacity` (1.10) times the first count, and every pair kernel runs on that shorter
  list (2.94 M instead of 4.19 M slots on `md-input`; 1.3 ms per step, step time 32.9 → 27.8
  ms). `--cut-capacity 0` runs the kernels on the whole list.
- **Other lists**, sized automatically: the lone-pair damping pairs (start count within
  rcut + 1 Å, +30 % + 4,096) and, at constant potential, the electrode–electrolyte pairs
  (+30 % + 64).
- **Missed pairs.** At each rebuild the driver counts the interacting pairs the stale list was
  missing and logs a `# WARNING` if there are any. With the drift trigger on there should be
  none.

On `md-input3` at production settings (`md-output/edl_lr_v2_seg001.out`): 1,214,304 frozen–frozen
pairs left out, 7,745,001 pairs (capacity 9,681,251), 6,145,355 inside rcut + 0.05 Å (compacted
capacity 6,759,890), and 60–70 rebuilds per 1,000 steps, most on drift. A 1 ns run there used
80 % of the capacity ([GOMD_DOCUMENTATION.md §4.32](../GOMD_DOCUMENTATION.md)).

An overflow of any list stops the run (below) and the message suggests a new capacity, e.g.
`Rerun with --nb-capacity 1.43`.

## The on-device loop

- The PFF trajectory runs inside `lax.scan`: neighbor rebuild (`lax.cond`), first half of the
  step, force, second half, with no Python and no host transfer between steps.
- The chunk length is `--print-every`, or the greatest common divisor of `--print-every`,
  `--compare-every` (with an MLIP) and `--traj-every` (with a trajectory).
- Each distinct chunk length compiles once. If `--steps` is not a multiple of the chunk, the
  last, shorter chunk compiles again; pick `--steps` as a multiple of `--print-every`.
- Health checks, log lines, restart writes and trajectory frames happen at chunk ends, so a
  problem is detected up to one chunk after it occurs.
- `ms/step` in the log is the MD time per step over the print interval. MLIP comparisons are
  timed separately.
- With `--propagate mlip` the loop is a host loop instead, one round trip to the MLIP process per
  step ([MLIP](mlip.md)).

## Restarts

- At the end of a valid run the driver writes a restart input directory, `<out>_restart` by
  default (`--restart-dir DIR` to choose it, `none` to disable). `--restart-every N` also
  rewrites it during the run, at the first chunk end after every N steps.
- It holds a new `coords.inp` (positions to 12 decimals, velocities to 9, the Nose–Hoover chain
  state of an NVT run, `Time = ... picoseconds` advanced by the simulated time) and copies of
  `mdrun.params`, `ff.dat`, `connectivity.dat` and, if present, `temp.ramp` and `params.h`. The
  k-limits the run used are written into the copied `mdrun.params`. Writes are atomic.
- Continue with `--input-dir <out>_restart` and the same model flags. The restart directory must
  differ from the input directory. An electrode restart is already in the slab layout; give the
  same `--electrode-*` and `--slab-height` flags again ([constant potential](constant-potential.md)).
- Round trip ([GOMD_DOCUMENTATION.md §4.21](../GOMD_DOCUMENTATION.md)): positions to 1.4e-12 Å,
  velocities to 5e-10 m/s, chain state exact. Over 100 steps a restarted run tracks the
  uninterrupted one to ΔPE ≤ 0.3 and ΔH_ext ≤ 0.42 kcal/mol (chaotic divergence).
- Limits: `coords.inp` cannot hold the SHAKE part of the last force, so the first half kick uses
  the physical force (ΔKE 0.05 kcal/mol at step 1). The neighbor list and the SCF predictor
  history start fresh.
- When a run stops on an error, the final restart is **not** written, so the last periodic one
  survives. A Ctrl-C (SIGINT) takes effect when the running chunk returns, up to one
  `--print-every` interval later, and also leaves the last periodic restart.

## Precision

JAX runs with 64-bit types enabled. The mix is fixed (there is no precision flag):

| fp32 | fp64 |
|---|---|
| neighbor-list distance tests, per-step compaction, the splined vdW + real-space electrostatics pair kernel (`pair_splined_segsum`) | bonded terms, Ewald and PME, the polarization field, SCF, energy and forces, SHAKE, lone-pair placement, integrator, thermostat |

- The fp32 pair kernel agrees with fp64 to 1.6e-7 (energy) and 3.3e-6 (forces, relative)
  ([GOMD_DOCUMENTATION.md §4.5, §5](../GOMD_DOCUMENTATION.md)).
- The fp32 neighbor build can differ from the host build by pairs within fp32 rounding of rlist
  (one pair, 9e-7 Å outside 13 Å, on `coords.inp`). Such pairs lie in the skin, and every
  kernel masks by rcut.
- Polarizable runs lean on fp64. A100 and H100 have fast fp64; T4 and L4 do not. On `md-input3`
  at production settings without the long-range dipole term, a Colab L4 ran 79.9–82.3 ms/step
  against 69.5 on the RTX 5070 laptop at the same settings (1,000-step benchmark,
  [PROJECT_STATUS.md](../PROJECT_STATUS.md)).

## Log

The log (`--out`, also echoed to the terminal) starts with one line per setup decision, then a
column header and one row per `--print-every` steps:

```
NVE:  step  PE  KE  TE  [scf_it]  [electrode columns]  ms/step
NVT:  step  PE  KE  TE  T  H_ext  [scf_it]  [electrode columns]  ms/step
```

Energies in kcal/mol, T in K. `scf_it` (polarizable runs) is the mean number of SCF
matrix–vector products per step over the interval ([polarization](polarization.md)); the
electrode columns are described in [constant potential](constant-potential.md). Lines starting
with `#` are events: `# nb:` extra rebuilds on drift, `# WARNING:` and `# ERROR:` messages, the
closing summaries. The full format is in [inputs and outputs](inputs-and-outputs.md).

## When a run stops itself

These checks run at every chunk end. Each stops the run with exit code 2, prints a `# ERROR:`
line, and does not write the final restart:

| Condition | Message names | What to do |
|---|---|---|
| neighbor list overflow | `neighbor list overflow` | rerun with the suggested `--nb-capacity` |
| per-step rcut list overflow | `list of pairs inside rcut overflowed` | rerun with the suggested `--cut-capacity` |
| a site moved more than the skin between builds | `the dynamics blew up` | check the start structure, dt, the SCF |
| SCF reached `--scf-max-iter` | `the SCF hit --scf-max-iter` | see [polarization](polarization.md); `--continue-on-scf-cap` only warns |
| lone-pair damping list overflow | `lone-pair damping pair list overflowed` | continue from the last restart: the capacity is sized from the start configuration |
| electrode–electrolyte pair overflow | `electrode-electrolyte pairs overflowed` | continue from the last restart: the capacity is sized from the start configuration |

Input errors (a bad flag combination, an overflowing initial list, NPT in `mdrun.params`) stop
the driver before the run with a message.

## Options

Every option of `python -m gomd.main_scan`, checked against its argparse definitions. Options
with their own page are listed briefly here.

### Run control

| Flag | Default | Meaning |
|---|---|---|
| `--input-dir` | `.` | input directory (`coords.inp`, `mdrun.params`, `ff.dat`, `connectivity.dat`, optional `params.h`) |
| `--ref-dir` | required | the reference package (`./pkg`), used at setup |
| `--steps` | 200 | MD steps |
| `--print-every` | 50 | log interval and default chunk length |
| `--out` | `md_scan.out` | log file; other outputs are named from it |
| `--cpu` | off | force the CPU backend (debugging) |
| `--polarizable` | off | full induced-dipole force field ([polarization](polarization.md)) |

### Ensemble and integration

| Flag | Default | Meaning |
|---|---|---|
| `--ensemble auto\|nve\|nvt` | `auto` | `auto` = `mdrun.params`; NPT is refused |
| `--dt` | `mdrun.params` | time step, fs |
| `--shake-tol` | 1e-12 (reference value with `--reference-parity`) | SHAKE tolerance on mean (d₀² − d²)², Å⁴ |
| `--shake-max-iter` | 100 | SHAKE sweep cap |

### Neighbor list

| Flag | Default | Meaning |
|---|---|---|
| `--skin` | 1.0 Å | rlist − rcut; must exceed 0.1 Å |
| `--rebuild-every` | 100 | scheduled rebuild interval in steps; 0 = only on drift |
| `--no-drift-rebuild` | off | rebuild only on the schedule (diagnostic; needs `--rebuild-every` > 0) |
| `--nb-capacity` | 1.25 | pair-list capacity as a multiple of the first build |
| `--cut-capacity` | 1.10 | per-step list inside rcut + 0.05 Å, as a multiple of the first count; 0 = off |

### Restart

| Flag | Default | Meaning |
|---|---|---|
| `--restart-dir` | `<out>_restart` | restart input directory; `none` disables |
| `--restart-every` | 0 | also rewrite the restart every N steps; 0 = only at the end |

### Polarization and SCF ([polarization](polarization.md))

| Flag | Default | Meaning |
|---|---|---|
| `--tolpol` | `mdrun.params`, tightened to 1e-10 with the long-range dipole term and to 1e-12 with damped electrode charges when the file value is looser | SCF tolerance on max\|Δμ\|², (e·Å)² |
| `--scf-max-iter` | 50 | SCF cap, in matrix–vector products |
| `--continue-on-scf-cap` | off | only warn at the cap instead of stopping |
| `--scf-solver pcg\|jacobi` | `pcg` (`jacobi` with `--reference-parity`) | SCF solver |
| `--scf-guess predict\|cold` | `predict` with pcg, `cold` with jacobi | SCF start |
| `--reference-pol-forces` | off | drop the k-space charge–dipole force, as the reference |
| `--reference-parity` | off | reproduce the reference package |
| `--lp-damping on\|off` | `on` (`off` with `--reference-parity`) | Thole-damp lone-pair fields on the induced dipoles |
| `--lp-damping-a` | 2.5 | Thole constant of the lone-pair damping, c = a/α |
| `--dipole-lr auto\|on\|off` | `auto` | long-range dipole–dipole term; auto = on for polarizable electrode slab runs |
| `--dipole-beta` | 0.30 Å⁻¹ | Ewald parameter of the dipole k-space pass |

### k-space ([electrostatics](electrostatics.md))

| Flag | Default | Meaning |
|---|---|---|
| `--kspace auto\|explicit\|pme` | `auto` | auto = PME with electrodes, explicit-k otherwise |
| `--kmax kx,ky,kz` | `mdrun.params` (kz scaled with `--slab-height`) | explicit-k limits |
| `--pme-spacing` | 1.0 Å | PME grid spacing (sizes rounded up to 2ᵃ3ᵇ5ᶜ) |
| `--pme-order` | 6 | PME B-spline order |
| `--no-planar-term` | off | slab box without the planar dipole term (comparisons only) |

### Electrodes and constant potential ([constant potential](constant-potential.md))

| Flag | Default | Meaning |
|---|---|---|
| `--electrode-lower`, `--electrode-upper` | none | electrode atoms: `first:N`, `last:N`, `a-b` (1-based, inclusive) or indices, comma-separated |
| `--electrode-geometry flat\|snapshot` | `flat` | flatten layers and snap graphene to the ideal lattice, or keep input positions |
| `--slab-height` | none | box height in z (Å) with vacuum outside the electrodes; turns on the 2D Ewald sum |
| `--cpm-dv` | off | constant potential, Ψ_upper − Ψ_lower in V |
| `--cpm-psi-lower` | −ΔV/2 | Ψ_lower, V |
| `--cpm-ramp` | 0 ps | ramp the potentials from 0 over this time |
| `--cpm-rate` | 1.0 | electrode charge relaxation per step; 1 = exact solve |
| `--electrode-eta` | 1.979 Å⁻¹ | Gaussian width parameter of the electrode charges |
| `--slab-dispersion` | off | long-range dispersion correction for the slab |
| `--disp-bin` | 0.05 Å | z grid of `--slab-dispersion` |
| `--charge-every` | 10 | electrode charges to `<out>_charges.csv` every N steps; 0 = off |
| `--poisson-every` | 10 | Poisson and density profile sampling interval; 0 = off |
| `--poisson-start` | end of the ramp, else 1 | first step of the profile average |
| `--poisson-bin` | 0.1 Å | profile bin width |
| `--traj-every` | 0 | positions every N steps to `<out>_traj.dcd` plus `<out>_traj.pdb`; 0 = off |

### ML potential ([MLIP](mlip.md))

| Flag | Default | Meaning |
|---|---|---|
| `--mlip none\|uma\|mock` | `none` | ML potential run alongside or propagating |
| `--propagate pff\|mlip` | `pff` | which engine drives the dynamics |
| `--compare-every` | `--print-every` (with an MLIP) | evaluate the other engine every N steps |
| `--compare-out` | `<out>.compare.csv` | comparison table |
| `--mlip-model` | `uma-s-1p2p1` | fairchem model name or checkpoint path |
| `--mlip-task` | `omol` | UMA task head |
| `--mlip-settings` | `default` | fairchem inference settings |
| `--mlip-device` | `auto` | `auto`, `cuda` or `cpu` |
| `--mlip-python` | this Python | interpreter for the MLIP server process |
| `--charge` | sum of PFF charges, rounded | total charge for UMA omol |
| `--spin` | 1 | spin multiplicity for UMA omol |

`<out>` above means the `--out` path without its extension.

## Validation and limits

- The assembled classical force field matches the reference to 6.7e-10 (energy) and 1.4e-10
  (forces); each term was checked separately and against autodiff gradients
  ([GOMD_DOCUMENTATION.md §5](../GOMD_DOCUMENTATION.md)).
- `--reference-parity` NVE classical over 20 steps is bitwise equal to the earlier,
  reference-validated engine.
- NVT, polarizable, 20 ps after 15 ps of equilibration on `md-input`: T 296.14 ± 0.05 K
  (setpoint 296.15), sd(KE) 51.31 ± 2.7 against the canonical 51.29 kcal/mol, H_ext drift
  +0.00074 kcal/mol/fs.
- Not supported: NPT (no virial), RESPA, out-of-plane terms on mobile atoms, electrodes
  together with an ML potential.
- Energy-conservation and performance numbers are collected in
  [testing and performance](testing-and-performance.md).

## See also

- [Getting started](getting-started.md): environments, pre-flight check, first runs
- [Inputs and outputs](inputs-and-outputs.md): input files, systems, log format, every output
- [Polarization](polarization.md): induced dipoles, SCF, `--reference-parity`
- [Electrostatics](electrostatics.md): Ewald, PME, slab sums
- [Constant potential](constant-potential.md): electrode runs
- [MLIP](mlip.md): ML potentials
- History and module-level detail: [GOMD_DOCUMENTATION.md §4.1–4.21, §4.19 (driver), §6,
  §7](../GOMD_DOCUMENTATION.md)
