# Inputs and outputs

A GOMD run reads one **input directory**: the force field, the coordinates, the connectivity and
the run-control file, in the **APPLE&P-styled format** of the original Fortran code. The APPLE&P
force field served as the worked example; a new input format will be adopted later, and until then
this page calls the current one the APPLE&P-styled format. It also needs the **reference
package** `pkg/`, which parses these files and builds the system once. This page describes those
files, the systems that ship with the project, the restart directories, the log format, and every
output file with a link to the page that explains it.

Commands run from the project root. On the Windows laptop the same arguments go through
`tools/wsl_run.sh`; see [getting started](getting-started.md).

---

## Input directory

`python -m gomd.main_scan --input-dir DIR --ref-dir ./pkg ...` reads these files from `DIR`:

| File | Required | What it holds |
|---|---|---|
| `mdrun.params` | yes | run control: ensemble, cutoff, time step, thermostat, Ewald and SCF settings |
| `ff.dat` | yes | the force-field parameters in the APPLE&P-styled format |
| `connectivity.dat` | yes | molecules, bonds, bends, torsions and out-of-plane terms |
| `coords.inp` | yes | positions, velocities, box and thermostat state; also the run clock |
| `params.h` | no | array limits for systems larger than the parser's defaults (`md-input3` needs it) |
| `temp.ramp` | no | a temperature ramp for the Fortran code (GOMD does not apply it) |

All of these files treat a line that starts with `*` as a comment. Only the reference parsers in
`pkg/` read them, once, at setup. Every MD step after that is pure JAX. A restart directory
written by GOMD has the same layout, so it is a valid input directory
([restart directories](#restart-directories)).

### `mdrun.params`

`mdrun.params` has 15 data lines, read in order, with comment lines between them. Lines 13–15 start
with a fixed-width label: the parser skips the first 12 characters of lines 13 and 14 and the first
22 characters of line 15. Keep those widths when you edit the file.

Many fields serve only the Fortran code. The table lists what GOMD does with each one. Command-line
options override some of them.

| Line | Heading in the file | Fields | Used by GOMD |
|---|---|---|---|
| 1 | Ensemble control | NVE, NVT, NPT, anisotropic flags | NVE / NVT / NPT set the ensemble for `--ensemble auto` (exactly one must be true). NPT runs GOMD's isotropic barostat ([MD engine](md-engine.md#npt)). The anisotropic flag is not used. |
| 2 | Dispersive interaction and integration control | cutoff radius, maximum drift, time step (fs), number of steps | The **cutoff** is the real-space cutoff of every pair term; GOMD's neighbor list extends it by `--skin`. The **time step** is used (`--dt` overrides it). The maximum drift is read by the reference setup only. The number of steps is ignored: use `--steps`. |
| 3 | Thermostat | temperature (K), chain length (Num_NHC), OmegaQ (1/fs) | Used for NVT. |
| 4 | Barostat | pressure set point, rescaling and averaging flags, OmegaW | With NPT on line 1 and `--ensemble auto`: the **pressure set point** (atm) of the rescaled axes is the target pressure (they must agree: one hydrostatic pressure; `--pressure` overrides it). An axis whose **rescaling flag** is F keeps its length (`--pcouple-fixed` overrides it), and the others are coupled isotropically unless `--pcouple` says otherwise ([MD engine](md-engine.md#coupling-of-the-box-lengths)). The averaging flags and OmegaW (the reference's MTK barostat frequency) are not used; GOMD's barostat takes `--tau-p`. |
| 5 | Static polarization model | marked "no longer used, do not change" | Not used. |
| 6–8 | Statistics, trajectory output flags, trajectory output frequency | output intervals of the Fortran code | Not used. GOMD has its own outputs. |
| 9 | System adjustment and debugging | resize box, target box, extra output | Not used. GOMD ignores "Resize Box". |
| 10 | Interaction control | intermolecular, exclude 1-4, isokinetic | **Exclude 1-4** decides whether 1-4 pairs join the exclusion list, which the reference setup builds and GOMD takes over. The intermolecular flag affects only the reference's own pair list; GOMD builds its pair list itself. The isokinetic flag is not used. |
| 11 | 1-4 interaction scaling | reduce 1-4 (except μ–μ) flag and factor; reduce Q–μ 1-4 flag and factor | Used by the polarization terms. |
| 12 | Bond constraints (SHAKE) | constrain flag, tolerance | The **flag** switches SHAKE on. The **tolerance is read but not used**: the reference applies a fixed 1e-6, and GOMD uses 1e-12 (`--shake-tol` overrides it; `--reference-parity` sets 1e-6). |
| 13 | Long-range electrostatics (Ewald) | label, α, k-limits x y z, enable flag | **α** is the Ewald splitting parameter of every reciprocal method. The **k-limits** drive the explicit-k sum: they are scaled in z with `--slab-height`, overridden by `--kmax`, and written back into restarts. GOMD always computes the reciprocal part, whatever the enable flag says. |
| 14 | Integrator control | label, medium steps, large steps, short cutoff | GOMD has no multiple time stepping. With large steps > 1 it warns and evaluates every force at every step. |
| 15 | Many-body polarization control | label, SCF tolerance (tolpol), tapering flag, taper start, ε of the reaction field | **tolpol** is the default SCF tolerance (`--tolpol` overrides it, and some modes tighten it automatically; see [polarization](polarization.md)). The taper settings and ε are used by the polarization terms. |

### `ff.dat`

`ff.dat` holds the force-field parameters in the APPLE&P-styled format. **The included files hold
the actual APPLE&P example parameters, which are proprietary, and their distribution is
prohibited.** Keep them local and do not copy their contents into issues, docs or logs.

The file is a sequence of sections, read in this order:

1. the number of non-bonded (repulsion–dispersion) atom types;
2. for each type, a line with its label, its repulsion–dispersion parameters and its mass, followed
   by one indented line per **charge type** of that atom type, with its charge and
   polarizability; lone-pair types carry the label `Lp`;
3. explicit cross terms for pairs of types, which replace the mixing rules, ended by a line that
   starts with `!`;
4. bond types, bend types, torsion types, out-of-plane (deformation) types and lone-pair geometry
   types, each section a count followed by one line per type.

A system counts as polarizable when any charge type has a nonzero polarizability. `--polarizable`
on a system without one stops with an error.

### `coords.inp`

`coords.inp` holds the state of the system:

- **Two lines per site**, in the order of `connectivity.dat`, for atoms and lone pairs alike:
  - a position line, `x y z label chargetype`: Å, the force-field type label, and the index of
    the charge type within that label's list in `ff.dat`;
  - a velocity line, `vx vy vz`, in m/s.
- **Then seven lines:** the box lengths in Å (orthorhombic), the Nose–Hoover chain state (`Xlogs`,
  `Vlogs`, `Glogs`, one value per chain link), and three barostat lines (`Xlogv`, `Vlogv`, `Glogv`).
  GOMD keeps the barostat lines but does not use them.
- **Comment lines.** A comment of the form `Time = ... picoseconds` carries the **run clock**. GOMD
  reads it as the start time of the run and advances it in every restart. An optional first line
  `*!T: ...` continues a temperature ramp; it is read only when `temp.ramp` exists.

The file must list exactly as many sites as `connectivity.dat` declares. If any coordinate is
negative, the parser shifts every atom, which is why GOMD's restarts wrap all sites into [0, L).
GOMD recomputes the lone-pair positions from their parent atoms before the first force call.

### `connectivity.dat`

`connectivity.dat` describes the molecules:

1. one line with the number of molecules that have bonds ("chains") and the number of single-atom
   ions;
2. one line per molecule or ion: its numbers of atoms, bonds, bends, torsions and out-of-plane
   terms;
3. the bonds, molecule by molecule, as `i j type`. A molecule without bonds gives one line with its
   atom index instead;
4. the bends (`i j k type`), the torsions (`i j k l type`) and the out-of-plane terms
   (`i j k l type`).

Atom indices and types are 1-based. The atom counts add up to the number of sites, lone pairs
included.

**GOMD does not evaluate out-of-plane terms.** It drops them on frozen electrode atoms (the
graphene of `md-input3` has them) and refuses a system that has them on mobile atoms.

### `params.h`

`params.h` is the Fortran include file that the system generator writes for the Fortran build. The
reference parser reads its integer `parameter (name = value)` lines for the array limits it sizes
(`maxat`, `maxbonds`, `maxcharges`, `maxtypes`, `maxdummy` and the like). It only ever **raises**
the built-in limits, which are those of `md-input`. When it raises any limit, the console shows a
`File: params.h raises array limits: ...` line. `md-input3` cannot be read without its `params.h`.
Restart directories copy the file.

### `temp.ramp`

`temp.ramp` is optional. The parser reads it when present, but GOMD does not apply temperature
ramps: the NVT set point stays fixed for the whole run. Restart directories copy the file.

---

## The included systems

| Folder | System | Size | Used with |
|---|---|---|---|
| `md-input/` | bulk LiFSI in F5DEE (a fluorinated 1,2-diethoxyethane, C₆H₉F₅O₂): 36 Li⁺, 36 FSI⁻ and 320 F5DEE molecules, composition H2880 Li36 C1920 N36 O784 F1672 S72 | 8,716 sites = 7,400 atoms + 1,316 lone pairs; cubic box 46.96 Å, periodic | `main_scan` bulk runs, `selftest`, `profile_step` |
| `md-input2/` | lone-pair-free copies of `md-input` for MLIP runs, as extended XYZ | `system.xyz`: 7,400 atoms, periodic; `sphere_2000.xyz`: a 2,002-atom cluster in vacuum | `gomd.mlip_md` only |
| `md-input3/` | graphite electrode \| electrolyte \| graphite electrode: 480 DME, 40 Zn²⁺, 80 OTf⁻, 80 Pyr14⁺, 80 TFSI⁻ | 17,544 sites = 3,584 electrode carbons + 11,960 electrolyte atoms + 2,000 lone pairs; neutral | electrode and constant-potential runs |

Pictures of the three systems:
- `md-input`: [polarization](polarization.md), at the top.
- `md-input2`: [MLIP](mlip.md), at the top.
- `md-input3`: [constant potential](constant-potential.md), at the top. That figure shows the input
  cell next to the slab box the driver builds from it, with the vacuum added for the 2D-Ewald
  equivalence.

**`md-input`.** Its `mdrun.params` asks for NVT at 296.15 K with a 0.5 fs step and SHAKE on. SHAKE
constrains all 7,008 bonds between real atoms, which leaves 15,192 degrees of freedom. The SCF
tolerance in the file is 1e-4, which is too loose, so pass `--tolpol 1e-8`. The coordinates are at t = 1.5 ps, and the
stored velocities start at 503.65 K.

**`md-input2`.** `system.xyz` is the `md-input` state without its lone-pair sites: elements,
positions, velocities, masses and the cell, with no force field, constraints or connectivity.
`sphere_2000.xyz` is a cluster of 108 complete molecules cut from `md-input`, with two counter-ions
added for neutrality. `md-input2/README.txt` records the commands that made both files
(`gomd.io.make_lp_free`, `gomd.io.make_subsystem`). See [MLIP](mlip.md).

**`md-input3`.** The lower electrode is atoms 1–1792 and the upper electrode the last 1,792 atoms.
Each is four graphene sheets of 448 atoms. As provided, the box (33.84 × 34.19 × 131.6 Å) is
periodic in 3D, with the two electrodes back to back across the z boundary. GOMD rebuilds it as a
slab with vacuum outside the electrodes:

```bash
python -m gomd.main_scan --input-dir ./md-input3 --ref-dir ./pkg --polarizable \
    --electrode-lower first:1792 --electrode-upper last:1792 --slab-height 205 ...
```

Its `mdrun.params` asks for NVT at 300 K with a 0.5 fs step, no SHAKE, and an SCF tolerance of
1e-9. `md-input3/README.txt` describes the cell in detail. When this system is loaded, the driver
warns that the force field's zinc type has a mass that does not match zinc. Equilibrium averages do
not depend on masses, but Zn²⁺ dynamics do ([GOMD_DOCUMENTATION.md §4.30](../GOMD_DOCUMENTATION.md)).
See [constant potential](constant-potential.md) for the electrode options.

---

## The reference package `pkg/`

`pkg/` is the validated Python reference implementation of MD with the APPLE&P-styled force field: 20 modules with the input
parsers, the system setup, the reference force, polarization, Ewald and integrator code, and
helpers. GOMD uses it as ground truth and for setup:

- **Setup.** `--ref-dir` is required by `main_scan`; `selftest` and `profile_step` default to
  `./pkg`. The loader (`gomd/io/assembly_loader.py`) adds the folder to `sys.path`, runs the
  reference `load_simulation` and `setup_system` once inside the input directory, and extracts
  JAX-ready arrays: positions, velocities, charges, spline tables, connectivity, exclusions, Ewald
  settings, constraints, lone-pair geometry, polarization arrays and the ensemble. Nothing in
  `pkg/` runs during the MD steps.
- **Ground truth.** `gomd.selftest` and the check scripts in `gomd/tests/` compare GOMD's
  torsions, thermostat and other terms against the reference routines. `--reference-parity`
  reproduces the reference's behaviour ([MD engine](md-engine.md)).
- **numba.** Parts of the setup are numba-compiled and cached in `pkg/__pycache__`, so the first
  setup in a new environment is slower.
- **Optional GPU helpers.** With cupy installed, the setup uses a GPU pair builder.
  `GOMD_GPU_PAIR=0` turns it off ([getting started](getting-started.md#environment-variables)).

Do not edit `pkg/`. It is the reference that GOMD is validated against. Colab cell 2 checks that the
copy on Drive has all 20 modules and the torsion-force fix.

---

## Restart directories

Every valid `main_scan` run writes a **restart directory**: an input directory holding the final
state. To continue the run, pass it as the next run's `--input-dir`.

| Option | Default | Meaning |
|---|---|---|
| `--restart-dir DIR` | `<out>_restart`, where `<out>` is the `--out` path without its extension | where to write it; `none` disables it. It must differ from `--input-dir`. |
| `--restart-every N` | 0 | also rewrite it every N steps (0 = only at the end) |

**What it contains.** A new `coords.inp`, plus copies of `mdrun.params`, `ff.dat` and
`connectivity.dat`, and of `temp.ramp` and `params.h` when the input has them.

- The new `coords.inp` is built from the run's input `coords.inp` as a template. Every site keeps
  its label and charge type, so the reference parser reads it unchanged.
- Positions are written with 12 decimals and velocities (m/s) with 9.
- All sites, lone pairs included, are wrapped into [0, L).
- For NVT runs, `Xlogs`, `Vlogs` and `Glogs` hold the thermostat chain state. Otherwise they are
  kept from the template. The barostat lines are kept.
- `Time = ... picoseconds` is advanced by the simulated time, so the run clock continues across
  segments.
- When the run used different Ewald k-limits from its input (a slab run scales the z limit), they
  are written into the copied `mdrun.params`. Read back with the input's z limit, the 205 Å slab
  of `md-input3` started 9.2 kcal/mol off.
- `coords.inp` is written to a temporary file and then renamed, so an interrupted write never
  leaves a half-written file.

**When it is written.**

- At the end of a run that finished without an error.
- With `--restart-every N`, at the first chunk end at or after every multiple of N steps. Chunks are
  `--print-every` steps long, or shorter when `--compare-every` or `--traj-every` requires it.
- Never after a run stops on an error (exit code 2: an overflow, the SCF cap, a site that moved
  more than the skin). The last periodic restart, from before the problem, is kept.
- In constant-potential runs, each periodic restart also rewrites `<out>_profiles.npz` and the
  Poisson and density CSVs, so the profile sums match the saved state. This is what lets
  [`merge_segments`](analysis-tools.md) join the segments of a run whose session died.

**What it does not keep.**

- **Command-line options.** The physics flags, such as `--polarizable`, the electrode options,
  `--slab-height`, `--cpm-dv`, `--tolpol` and `--dt`, are not stored. Give them again when you
  continue. Leave `--cpm-ramp` off when continuing a run that already reached its full potential.
- **The constraint part of the last force.** `coords.inp` cannot hold it, so a restarted run's first
  half kick uses the physical force, as every run from a `coords.inp` does. The effect is ΔKE ≈ 0.05
  kcal/mol at step 1.
- **The neighbor list and the SCF predictor history.** Both start fresh.

**Round trip** (`gomd/tests/check_restart.py`): positions read back to 1.4e-12 Å, velocities to
5e-10 m/s, and the chain state exactly. Over 100 steps the restarted run tracks the uninterrupted
one to ΔPE ≤ 0.3 and ΔH_ext ≤ 0.42 kcal/mol. That is the chaotic divergence plus the cutoff noise
floor.

```bash
python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg --polarizable --tolpol 1e-8 \
    --steps 20000 --restart-every 2000 --out md-output/run1.out
# continue: the restart of run1 is md-output/run1_restart
python -m gomd.main_scan --input-dir ./md-output/run1_restart --ref-dir ./pkg --polarizable \
    --tolpol 1e-8 --steps 20000 --restart-every 2000 --out md-output/run2.out
```

The step column of the second run counts from 0 again. Its run clock (the `Time` in `coords.inp`,
and the `time_ps` column of the electrode outputs) continues from where run 1 ended.

**MLIP-only runs** (`gomd.mlip_md`) write a single file instead, `<out>_restart.xyz`. It is extended
XYZ with positions, velocities (m/s), masses, the source site index, and `charge`, `spin` and
`time_ps`, plus the chain state for NVT. Continue with `--input <that file>`. See [MLIP](mlip.md).

---

## The log

`main_scan` writes its log to `--out` (default `md_scan.out` in the current directory; the examples
use `md-output/`) and prints the same lines to the console. The console also carries the reference
setup's messages (`File: ... has been read`, `loaded in ... s`), the messages of configuration
errors, and tracebacks. The log file has none of these, so keep the console output too: Colab saves
it as `<log>.console`.

### Structure

1. **Header:** `# GOMD scan log  devices=[...]  jax <version>`. A `CpuDevice` here means the run is
   on the CPU.
2. **Setup lines,** one per component that is set up: electrodes and slab box, ensemble, k-space
   method, SHAKE, neighbor-pair counts and capacities, polarization (solver, start, tolpol,
   lone-pair damping, dipole–dipole model), constant potential, profiles, slab dispersion, the
   neighbor-list rule, and the MLIP. Lines that start with `# WARNING` flag a questionable setting.
3. **Initial state:** `Initial <classical|polarizable> PE: ... kcal/mol` (polarizable runs add the
   SCF product count and E_pol), then `Initial KE: ... kcal/mol  T = ... K`. Electrode runs add the
   initial electrode charges and the slab dispersion correction.
4. **The table:** a header row that starts with `step`, then one row every `--print-every` steps
   and at the last step.
5. **Event lines** between the rows, all starting with `#`.
6. **Closing lines:** `=== done: <s>s MD, <ms> ms/step avg ===`, then
   `restart: DIR  (step N; continue with --input-dir DIR)` or `restart: not written (the final
   state is not valid)`, then `#` summaries.

### Columns

| Column | Shown when | Meaning |
|---|---|---|
| `step` | always | steps done in this run; counts from 0 at the start of every run, including restarts |
| `PE` | always | potential energy, kcal/mol. With `--propagate mlip` it is the MLIP energy. With constant potential it is U − Ψ·q. |
| `KE` | always | kinetic energy of the real atoms (lone pairs excluded), kcal/mol |
| `TE` | always | PE + KE, kcal/mol; the conserved quantity in NVE |
| `T` | NVT, NPT | kinetic temperature over the run's degrees of freedom, K |
| `H_ext` | NVT, NPT | extended energy including the thermostat, kcal/mol; the conserved quantity in NVT (not in NPT, where the barostat exchanges energy) |
| `scf_it` | polarizable, PFF dynamics | mean SCF matrix–vector (T·μ) products per step over the print interval. A change in it explains steps in PE when tolpol is loose. |
| `Q_lower`, `Q_upper` | `--cpm-dv` | total charge of each electrode, e |
| `dV`, `W_psi` | `--cpm-ramp` > 0 | the applied potential difference now (V), and the work done by the potential source so far (kcal/mol) |
| `dV_el`, `W_q` | `--cpm-rate` < 1 | the actual electrode potential difference (V), and the work of the damped charge updates (kcal/mol) |
| `TE+W_psi`, `H_ext+W_psi`, `TE-W_q`, ... | ramp or damped charges | the conserved quantity of those runs |
| `P_atm` | `--pressure-every` > 0, or NPT | mean pressure of the samples taken since the last line, atm; `-` if none ([MD engine](md-engine.md#pressure)). In NPT the samples are the barostat's (P_int at every move) |
| `V_A3`, `rho` | NPT | the volume at the line's step, Å³, and the mass density, g/cm³ ([MD engine](md-engine.md#npt)) |
| `H_npt` | NPT with `--barostat-check` | H_ext + P0 V − the energy the barostat moves put in, kcal/mol; the conserved quantity in NPT |
| `ms/step` | always | wall time per MD step over the print interval. Compilation and MLIP comparisons are excluded. |

The electrode columns are explained in [constant potential](constant-potential.md).

### Event lines

- `# nb: N rebuilds since the last line, M of them on drift > 0.49 A`: neighbor-list rebuilds
  triggered by drift. The line appears only when there were any.
- `# WARNING: ...`: a loose tolpol, pairs missed by a stale neighbor list, the SCF reaching its cap
  with `--continue-on-scf-cap`, an unsupported `mdrun.params` setting, a mass that does not match
  its element, and similar.
- `# ERROR: ...`: the run stops with exit code 2. Causes: a neighbor-list overflow, an overflow of
  the compacted per-step pair list, the lone-pair damping list or the electrode–electrolyte list,
  the SCF reaching `--scf-max-iter` before tolpol, or a site that moved more than the skin between
  builds. The message names the option to raise, where there is one.
- `# compare step ...`: a PFF vs MLIP comparison ([MLIP](mlip.md)).
- `# note: ...`: information about a setting.

### Closing summaries

- `# neighbor list: ...`: rebuilds (and how many on drift alone), the peak drift before a rebuild,
  the maximum pair count against capacity, and the maximum number of pairs missed by a stale list
  (0 in a healthy run).
- `# pairs inside rcut + 0.05 A per step: max ... / capacity ...`.
- `# SCF: x T.mu products per step on average` (polarizable runs).
- `# pressure: N samples every M steps, mean P +- e atm ...` (`--pressure-every`): the mean with
  its standard error from 5 block means, the three diagonal components and each term's share; with
  `--pressure-check` also `# atomic pressure ...` and the molecular − atomic difference.
- Electrode runs: the trajectory frame count, the Poisson potential drops against the applied
  voltage, the ramp work, the damped-charge statistics, and the largest displacement of the frozen
  electrode atoms.
- MLIP runs: the evaluation count and time, `# compare summary ...` and
  `# compare F_rmse by element ...`.

### Reading the table in a script

Skip every line that starts with `#`. Take the line whose first word is `step` as the column
header. Keep the lines that have the same number of fields and an integer in the first field. Colab
cell 7 parses the log this way.

### The `gomd.mlip_md` log

The MLIP-only driver uses the columns `step PE KE TE ms/step mlip_ms` (NVE) or
`step PE KE TE T H_ext ms/step mlip_ms` (NVT). PE is the absolute MLIP energy in kcal/mol; its zero
is the model's. It closes with a drift fit of TE or H_ext, `=== done: ... ===` and
`restart: <path>`. See [MLIP](mlip.md).

---

## Output files

Below, `<out>` is the `--out` path without its extension. For example, `--out md-output/run.out`
gives `md-output/run_restart/` and `md-output/run_charges.csv`. Note that the MLIP comparison file
and the `mlip_md` trajectory use a dot (`<out>.compare.csv`, `<out>.traj.xyz`), while every other
file uses an underscore.

### `gomd.main_scan`

| File | Written when | Contents | Details |
|---|---|---|---|
| the `--out` path | always | the log | [the log](#the-log) |
| console (stdout, stderr) | always | the log lines, plus setup messages and errors | [the log](#the-log) |
| `<out>_restart/` | at the end of a valid run; every `--restart-every` steps | restart input directory | [restart directories](#restart-directories) |
| `<out>.compare.csv` (or `--compare-out`) | `--mlip` set; every `--compare-every` steps | PFF vs MLIP energies and force errors | [MLIP](mlip.md) |
| `<out>_charges.csv` | `--cpm-dv` and `--charge-every` > 0 (default 10); at step 0 and every N steps | electrode charges, totals and per layer, on the run clock | [constant potential](constant-potential.md) |
| `<out>_pressure.csv` | `--pressure-every N` > 0; every N steps | pressure samples on the run clock, atm: `P`, `Pxx`, `Pyy`, `Pzz`, the kinetic term, each virial term (`P_pair`, `P_recip`, `P_pol`), `P_tail`, the volume at that step; with `--pressure-check` also `P_atomic`, `P_atomic_kin`, `P_constraint` | [MD engine](md-engine.md#pressure) |
| `<out>_npt.csv` | NPT; every barostat move (`--pcouple-every`) | `step`, `time_ps` (run clock), `V_A3`, `Lx_A`, `Ly_A`, `Lz_A`, `density_g_cm3`, `P_atm` (the molecular pressure the move is drawn from, over the coupled axes); with semi-isotropic or anisotropic coupling also each group's `P_<group>_atm` (`P_xy_atm`, `P_z_atm`, ...); input of `gomd.tools.npt_stats` and `gomd.tests.check_npt_run` | [MD engine](md-engine.md#npt), [analysis tools](analysis-tools.md) |
| `<out>_poisson.csv` | `--cpm-dv` and `--poisson-every` > 0 (default 10); at each restart and at the end | time-averaged charge density, field and potential along z | [constant potential](constant-potential.md), [analysis tools](analysis-tools.md) |
| `<out>_density.csv` | as `_poisson.csv` | number densities along z per species (molecular centres of mass) and per force-field type | [constant potential](constant-potential.md) |
| `<out>_profiles.npz` | as `_poisson.csv` | the raw profile sums and their metadata, for merging segments | [analysis tools](analysis-tools.md) |
| `<out>_traj.dcd` | `--traj-every N` > 0 with PFF dynamics; every N steps | positions of all sites (float32, CHARMM/NAMD DCD) with the unit cell | [constant potential](constant-potential.md) |
| `<out>_traj.pdb` | with `_traj.dcd`, at the start | topology for the DCD: residue = molecule, lone pairs without an element | [constant potential](constant-potential.md) |

The charge, Poisson, density and profile files need constant potential (`--cpm-dv`). Fixed
electrodes alone do not write them. The trajectory option is not tied to electrodes, but it has been
validated on `md-input3` only.

### Other modules and tools

| Command | Files | Details |
|---|---|---|
| `python -m gomd.mlip_md` | the `--out` log (default `md-output/mlip_md.out`); `<out>_restart.xyz` at the end and every `--restart-every` steps; `<out>.traj.xyz` with `--traj-every` | [MLIP](mlip.md) |
| `python -m gomd.tools.merge_segments ... --out PREFIX` | `PREFIX_charges.csv`, `PREFIX_profiles.npz`, `PREFIX_poisson.csv`, `PREFIX_density.csv`, `PREFIX_summary.txt`; with `--dcd`, `PREFIX_traj.dcd` and `PREFIX_traj.pdb` | [analysis tools](analysis-tools.md) |
| `python -m gomd.tools.npt_stats` | console only (reads `<out>_npt.csv`) | [analysis tools](analysis-tools.md#npt_stats) |
| `python -m gomd.tools.edl_check`, `python -m gomd.tools.felt_field` | console only; redirect to keep, for example `> md-output/<run>_check.txt` | [analysis tools](analysis-tools.md) |
| `python -m gomd.selftest` | console only; exit code 0 when every check passes | [testing and performance](testing-and-performance.md) |
| `python -m gomd.profile_step` | the report on the console, and in the `--out` file when given | [testing and performance](testing-and-performance.md) |
| `gomd/tests/*.py` check scripts | some write reports or data under `md-output/`; each script's header says what | [testing and performance](testing-and-performance.md) |
| `python -m gomd.io.make_lp_free` | `<out-dir>/system.xyz` and `<out-dir>/README.txt` | [MLIP](mlip.md) |
| `python -m gomd.io.make_subsystem` | the `--out` XYZ, and a line appended to `README.txt` in its folder | [MLIP](mlip.md) |

### Colab notebook

| File | Written by | Contents |
|---|---|---|
| `md-output/gomd_<forcefield>_<ensemble>[_<mlip>-<propagate>]_<stamp>.out` and `.console` | cell 6 | log and screen output of a `main_scan` run, plus its `_restart/` and `.compare.csv` |
| `md-output/colab_runs.csv` | cell 7 | run history: stamp, GPU, force field, ensemble, MLIP, steps, tolerances, ms/step, conserved quantity and its drift, log name |
| `md-output/profile_<forcefield>_<gpu>_<stamp>.txt` | cell 10 | profiler report |
| `md-output/mlip_md_<backend>_<ensemble>_<stamp>.out` | cell 11 | `mlip_md` log, plus `_restart.xyz` |
| `md-output/edl_benchmark_<gpu>_<stamp>.out`, `md-output/edl_<run>_segNNN.*` | cell 12 | electrode benchmark, or production segments with all the electrode outputs |

See [getting started](getting-started.md#google-colab-gomd_colabipynb) for the cells.

---

## Exit codes

| Code | Meaning |
|---|---|
| 0 | the run finished; for `selftest`, every check passed |
| 1 | a configuration error stopped the driver before the MD steps, with the message on stderr (for example NPT in `mdrun.params` with different Pfix values on the rescaled axes, or incompatible options such as `--ensemble npt` with electrodes) |
| 2 | the run stopped itself on an `# ERROR` line, and no restart was written over the last good one. argparse also exits with 2 on an unknown or missing option. |

---

## See also

- [Getting started](getting-started.md): environments and first runs
- [MD engine](md-engine.md): the driver's general options, ensembles and neighbor lists
- [Constant potential](constant-potential.md): the electrode outputs in detail
- [Analysis tools](analysis-tools.md): merging segments and reading the profile sums
- [MLIP](mlip.md): extended XYZ inputs, `mlip_md`, the comparison CSV
- History: [GOMD_DOCUMENTATION.md §4.1](../GOMD_DOCUMENTATION.md) (loader), §4.21 (restarts), §4.30
  (electrode-run outputs), §4.19 (driver and log)
