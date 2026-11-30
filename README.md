# GOMD — GPU-accelerated Open MD

GOMD is a molecular dynamics engine for **polarizable force fields**, written from scratch in JAX
and run on the GPU. Its inputs currently use an **APPLE&P-styled format**: the APPLE&P force field
served as the worked example, and a new input format will be adopted later. It reproduces a
validated Python/Fortran reference (kept in `pkg/`) to machine precision. The whole science stack belongs to the project: pair terms, the
induced-dipole SCF, the electrostatics and the integrator. That makes it possible to replace the
polarization solve with a machine-learned model later.

It runs electrolytes in two settings:
- **Bulk:** periodic liquid electrolytes.
- **Electrode cells:** an electrolyte between two graphite electrodes held at a constant potential
  difference. This is used to study electric double layers (EDLs).

---

## Features

| Feature | What it gives you | Docs |
|---|---|---|
| Classical MD (APPLE&P-styled force field) | Splined non-bonded terms, bonded terms, lone-pair (dummy) sites, SHAKE, on-device neighbor lists | [MD engine](docs/md-engine.md) |
| Ensembles | NVE, NVT (Nose–Hoover chain) and, for bulk runs, NPT (the same chain + stochastic cell rescaling with molecular scaling: isotropic, semi-isotropic or anisotropic, fixed axes; explicit-k Ewald or PME). EDL runs stay NVT | [MD engine](docs/md-engine.md#npt) |
| Pressure and virial | Molecular virial as the exact strain derivative of the energy at fixed induced dipoles; pressure per axis and per term; bulk dispersion tail correction | [MD engine](docs/md-engine.md#pressure) |
| Polarizable force field | Induced point dipoles with Thole damping. The SCF uses PCG with a predicted start. Lone-pair fields can be damped. | [Polarization](docs/polarization.md) |
| Long-range dipole–dipole term | Full dipole Ewald on top of the APPLE&P-styled short range. It is on by default for slab runs and corrects the slab's missing depolarization field. | [Polarization](docs/polarization.md) |
| Electrostatics | Smooth PME (the default), the reference's explicit-k Ewald (`--kspace explicit`), slab (2D) Ewald with the planar correction | [Electrostatics](docs/electrostatics.md) |
| Constant-potential electrodes | Gaussian electrode charges solved every step (exact or damped) and coupled to the induced dipoles. Adds a voltage ramp and the slab dispersion correction. | [Constant potential](docs/constant-potential.md) |
| Electrode-run outputs | Electrode charges, time-averaged Poisson and density profiles, raw profile sums, DCD trajectory | [Constant potential](docs/constant-potential.md) |
| EDL benchmarks and consistency checks | The potential across the cell, the electrode charge, timings, and a table of the electrostatic and energy checks | [Constant potential](docs/constant-potential.md#benchmarks-and-consistency-checks) |
| Analysis tools | Join segments (`merge_segments`), check a running EDL run (`edl_check`), find the field the dipoles feel (`felt_field`), redraw the figures in these docs (`docs_figures`) | [Analysis tools](docs/analysis-tools.md) |
| ML interatomic potentials | UMA (fairchem), MACE (mace-torch) or a mock backend, in a separate process. It can run alongside the PFF (polarizable force field) for comparison, or drive the dynamics. Also MLIP-only MD on lone-pair-free systems. | [MLIP](docs/mlip.md) |
| Restarts | Restart input directories in the same format as the inputs, written periodically | [Inputs and outputs](docs/inputs-and-outputs.md) |
| Self-test and profiler | Forces against autodiff, thermostat and torsion against the reference; per-phase GPU timing | [Testing and performance](docs/testing-and-performance.md) |

---

## Systems

### Bulk, polarizable force field (`md-input`)

![Bulk polarizable system: the whole periodic box, and one Li⁺ with its neighbours, lone-pair sites and induced dipoles](docs/images/system_bulk.svg)

LiFSI in F5DEE, 8,716 sites in a 46.96 Å periodic box, drawn as ball and stick with the force
field's bonds. Panel (b) shows the induced dipoles of one SCF solve around a Li⁺. See
[polarization](docs/polarization.md).

### Electrode cell, constant potential (`md-input3`)

![EDL cell: the input cell, periodic in z, and the slab box with vacuum added for the 2D-Ewald equivalence](docs/images/system_edl.svg)

Zn²⁺ electrolyte between two graphite electrodes, 17,544 sites.
- **(a)** The input cell as given, periodic in z.
- **(b)** The slab box GOMD builds from it, shown during a 2 V run.

The 76.8 Å of vacuum in (b) is not part of the physical system. It is added so that the 3D Ewald
sum in the taller box, plus the planar dipole term, equals the slab (2D) Ewald sum. See
[constant potential](docs/constant-potential.md).

### MLIP systems (`md-input2`)

![MLIP systems: the lone-pair-free periodic copy of md-input, and the 2,002-atom vacuum cluster used to validate UMA](docs/images/system_mlip.svg)

Lone-pair-free systems of complete molecules for UMA, drawn as ball and stick. The bonds are
inferred from distances, because XYZ files carry no connectivity. See [MLIP](docs/mlip.md).

### EDL: potential across the cell

![Time-averaged Poisson potential across the EDL cell at 0 V and 2 V, with and without the long-range dipole term](docs/images/edl_potential.svg)

In every run the Poisson drop between the electrodes equals the applied voltage to within 2 mV.
The long-range dipole term removes the strong structure that the real-space-only dipole–dipole
interaction leaves in the bulk. The electrode-charge and timing charts, and a table of consistency
checks, are in
[constant potential → benchmarks and consistency checks](docs/constant-potential.md#benchmarks-and-consistency-checks).

The figures are drawn with `python -m gomd.tools.docs_figures`.

---

## Quick start

Set up an environment first: [Getting started](docs/getting-started.md) covers the WSL laptop
route, Google Colab and SLURM. Run every command from the project root, the folder that holds
`gomd/`, `pkg/`, the `md-input*/` folders and `md-output/`. On the Windows laptop, give the same
arguments to `tools/wsl_run.sh` in place of `python`.

```bash
# self-test (CPU, a few minutes)
python -m gomd.selftest --input-dir ./md-input --ref-dir ./pkg
```

```bash
# classical MD on the bulk LiFSI/F5DEE electrolyte (8,716 sites), ensemble from mdrun.params
python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg --steps 200 --print-every 50 --out md-output/md_scan.out
```

```bash
# the same, polarizable, in NVE
python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg --polarizable --tolpol 1e-8 --ensemble nve --steps 200 --out md-output/md_pol.out
```

```bash
# electrode cell at 2 V (17,544 sites): constant potential, induced dipoles, slab dispersion
python -m gomd.main_scan --input-dir ./md-input3 --ref-dir ./pkg \
    --electrode-lower first:1792 --electrode-upper last:1792 --slab-height 205 \
    --cpm-dv 2.0 --cpm-ramp 10 --polarizable --slab-dispersion \
    --steps 20000 --print-every 1000 --restart-every 20000 \
    --charge-every 10 --poisson-every 10 --traj-every 2000 --out md-output/edl_test.out
```

```bash
# MLIP-only MD on a lone-pair-free system (mock backend; --mlip uma for UMA, --mlip mace for MACE)
python -m gomd.mlip_md --input md-input2/sphere_2000.xyz --mlip mock --steps 200
```

The expected setup output and log format are in [Getting started](docs/getting-started.md) and
[Inputs and outputs](docs/inputs-and-outputs.md).

---

## Performance

RTX 5070 Laptop GPU under WSL, current defaults, NVT at 0.5 fs, two rounds alternated
(2026-11-30), unless a row says otherwise:

| System | Model | ms/step | Before 2026-11-29 |
|---|---|---|---|
| `md-input`, 8,716 sites, periodic | classical | **3.7** | 6.6 |
| `md-input` | polarizable (PCG, tolpol 1e-8) | **13.1** | 21.6 |
| `md-input3`, 17,544 sites, slab, PME | classical, constant potential at 2 V | **15** | 15.7 |
| `md-input3` | production settings, real-space dipole–dipole only (`--dipole-lr off`) | **55** (30.6 h per ns) | 69.5 |
| `md-input3` | production settings + long-range dipole term (the slab default) | **69** (38.5 h per ns) | 94.8 (52.7 h per ns) |
| `md-input3` on a Colab L4 | production settings, real-space dipole–dipole only | 81 (2026-11-20, not re-measured) | |

- The production settings are polarizable, constant potential at 2 V, NVT, slab dispersion and
  lone-pair damping.
- The 2026-11-29 speed-ups made the difference:
  - XLA command buffers;
  - fp32 polarization pair kernels with fp64 sums, and a strided pair order;
  - smooth PME instead of the explicit-k sum in bulk.
- `md-input` also runs at 1 fs (`--dt 1.0`, every bond rigid), which halves the cost per ns: about
  1.0 h per ns classical and 3.6 h per ns polarizable. `md-input3` stays at 0.5 fs.
- The old Fortran code ran `md-input3` at about 225 ms/step on 40 MPI ranks.
- The laptop GPU changes clock states, so compare only runs made back to back.

More, including the comparison with OpenMM, is in
[Testing and performance](docs/testing-and-performance.md).

---

## Repository layout

```
GOMD/
├── gomd/                  the engine (python -m gomd.<module>)
│   ├── main_scan.py       the MD driver
│   ├── mlip_md.py         MLIP-only MD driver
│   ├── integrator_scan.py the MD step and lax.scan loop
│   ├── electrodes.py, cpm.py, poisson.py, profiles_io.py, species.py   electrode cells
│   ├── forces/            pair, bonded, Ewald, PME, polarization, slab dispersion
│   ├── constraints/       SHAKE
│   ├── io/                loader, restarts, trajectories, XYZ, lone-pair-free and subsystem tools
│   ├── mlip/              MLIP client, server, element map, comparison
│   ├── tools/             merge_segments, edl_check, felt_field
│   ├── tests/             check and benchmark scripts
│   ├── selftest.py, profile_step.py
├── pkg/                   reference Python package (ground truth, used at setup)
├── md-input/              bulk LiFSI in F5DEE (36 LiFSI, 320 F5DEE), 8,716 sites
├── md-input2/             lone-pair-free systems for MLIP runs (extended XYZ)
├── md-input3/             Zn²⁺ electrolyte between graphite electrodes, 17,544 sites
├── md-output/             logs and outputs
├── tools/wsl_run.sh       run GOMD in WSL from Git Bash
├── GOMD_colab.ipynb       Google Colab runner
├── run_scan_md.slurm      SLURM job script
├── docs/                  user documentation (this README links to it)
├── GOMD_DOCUMENTATION.md  development record: per-module design, validation, dated work log
└── PROJECT_STATUS.md      task tracker and change log
```

`gomd/` uses `pkg/` only at setup. The reference parsers build the system once, then every step is
pure JAX on the GPU. The MLIP server is a separate process that imports nothing from `gomd`.

---

## Documentation

- [Getting started](docs/getting-started.md): environments, pre-flight check, first runs
- [Inputs and outputs](docs/inputs-and-outputs.md): input files, the included systems, restarts,
  the log, every output file
- [MD engine](docs/md-engine.md): the driver, ensembles, integrator, neighbor lists, general options
- [Polarization](docs/polarization.md): induced dipoles, SCF, lone-pair damping, the long-range
  dipole term
- [Electrostatics](docs/electrostatics.md): Ewald, PME, slab Ewald
- [Constant potential](docs/constant-potential.md): electrode cells, outputs, production workflow
- [Analysis tools](docs/analysis-tools.md): merge_segments, edl_check, felt_field, profile sums
- [MLIP](docs/mlip.md): UMA, MACE and mock potentials, comparison, MLIP-only MD
- [Testing and performance](docs/testing-and-performance.md): self-test, profiler, check scripts,
  timings
- [GOMD_DOCUMENTATION.md](GOMD_DOCUMENTATION.md): the full technical record, with design notes,
  the validation scorecard, known gaps and lessons
- [PROJECT_STATUS.md](PROJECT_STATUS.md): what is done, what is open, and the change log

---

## Force-field parameters

The input folders use the APPLE&P-styled format. The parameter files in them (`ff.dat`) hold the
actual APPLE&P example parameters, which are proprietary, and their distribution is prohibited. Keep them local. Do not publish, upload or share them, and do not copy
their contents into issues, docs or logs. The documentation describes what these files hold but
reproduces none of it.

---

## Design principles

1. **Own every layer.** External libraries are used only for primitives the science never touches
   (FFT, low-level GPU operations).
2. **Validate against the reference.** Each component matches the reference on the real systems
   to machine precision, or to the same physical invariant where the algorithm legitimately
   differs.
3. **A clean numpy → JAX boundary.** One-time setup runs in numpy; the step is jit-compiled JAX.
4. **The SCF is a swappable pure function.** That is the seam where ML will replace the physics.
5. **Profile before optimizing.**

---

## Roadmap

1. Efficient MD engine for the APPLE&P-styled force field, classical and polarizable: **done**.
   A new input format is planned to replace the APPLE&P-styled one.
2. Constant-potential EDL simulations: **the engine is done**. The long-range dipole term was
   added for slabs, and production runs are under way.
3. ML replaces the polarization SCF.
4. ML/MM: hybrid PFF/MLIP regions, or a full ML force field.

The current state of each item is in [PROJECT_STATUS.md](PROJECT_STATUS.md).
