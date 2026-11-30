# ML interatomic potentials (MLIP)

GOMD can evaluate a machine-learned interatomic potential (MLIP) next to the
APPLE&P-styled polarizable force field (PFF). The MLIP is UMA (the `facebook/UMA`
models, run through the fairchem library), MACE (the public MACE foundation
models, run through mace-torch) or a small numpy "mock" potential for testing the
plumbing. You can run the MLIP alongside the PFF and log how far
their energies and forces agree, let the MLIP drive the dynamics, or run MD with
the MLIP alone on a system without lone-pair sites.

The MLIP is meant for lone-pair-free systems made of complete molecules. An
MLIP knows only real atoms, so GOMD builds such systems from a PFF input with
`gomd.io.make_lp_free` (the whole box) or `gomd.io.make_subsystem` (a cluster
of whole molecules), and runs them with `python -m gomd.mlip_md`.

Commands below run from the project root. On the Windows laptop the same
arguments go through `tools/wsl_run.sh` (see [getting started](getting-started.md)).
UMA has only been run on Google Colab so far (cells 5 and 11 of
`GOMD_colab.ipynb`). MACE runs on the laptop from its own environment (see
[Setting up MACE](#setting-up-mace)). The mock runs anywhere GOMD runs.

![The MLIP systems in md-input2: the lone-pair-free periodic copy of md-input, and the 2,002-atom vacuum cluster used to validate UMA](images/system_mlip.svg)

**(a)** `md-input2/system.xyz`: `md-input` with its 1,316 lone-pair sites removed, 7,400 atoms in
the same 46.96 Å periodic box. UMA on this size ran out of memory on a 40 GB A100. **(b)**
`md-input2/sphere_2000.xyz`: 108 complete molecules (86 F5DEE, 11 Li⁺, 11 FSI⁻, two of them
counter-ions added for neutrality) cut from `md-input`. It is a neutral cluster in vacuum inside a
72.98 Å frame that is not periodic (pbc F), and is the system UMA was validated on.

Both panels are ball-and-stick models. XYZ files carry no connectivity, so the bonds are inferred
from distances (covalent radii × 1.2). This recovers exactly the force field's 7,008 bonds in
`system.xyz`, and 1,894 in the cluster. Made with `python -m gomd.tools.docs_figures --which mlip`.

## Quick start

Test the whole path with the mock first. It needs only numpy.

```bash
# MLIP-only MD on the 2,002-atom cluster, mock potential
python -m gomd.mlip_md --input md-input2/sphere_2000.xyz --mlip mock \
    --steps 200 --out md-output/mlip_md_mock.out

# PFF dynamics on md-input, mock evaluated alongside every 50 steps
python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg \
    --steps 200 --print-every 50 --mlip mock --compare-every 50 \
    --out md-output/md_scan_mock.out
```

UMA dynamics of the cluster, with the UMA environment that Colab cell 5 builds
(see [Setting up UMA](#setting-up-uma)):

```bash
python -m gomd.mlip_md --input md-input2/sphere_2000.xyz --mlip uma \
    --mlip-python /content/uma_env/bin/python --mlip-settings high-precision \
    --ensemble nvt --steps 2000 --fd-check 4 --out md-output/mlip_md_uma_nvt.out
```

On Colab, set `MLIP = 'uma'` in cell 4, run cell 5, then cell 11.

## Three ways to use an MLIP

| Mode | Command | Who drives the dynamics | System |
|------|---------|-------------------------|--------|
| Comparison | `gomd.main_scan ... --mlip uma\|mace\|mock` | the PFF; the MLIP is evaluated every `--compare-every` steps | a PFF input directory (lone-pair sites are not sent) |
| MLIP dynamics in the PFF driver | `gomd.main_scan ... --mlip uma\|mace\|mock --propagate mlip` | the MLIP; the PFF is evaluated every `--compare-every` steps | a PFF input directory |
| MLIP-only MD | `gomd.mlip_md --input FILE.xyz --mlip uma\|mace\|mock` | the MLIP alone; no force field, no constraints | a lone-pair-free extended XYZ file |

## How it works

### Separate processes

The MLIP runs in its own process, `gomd/mlip/server.py`, which the client
(`gomd/mlip/client.py`) starts with `python -I`. PyTorch (used by fairchem and mace-torch) and
JAX (used by GOMD) never share a Python process, a CUDA context or a GPU memory
pool. fairchem-core also pins its own PyTorch and numpy versions (torch ~= 2.13
for the fairchem versions used here), so the server usually runs from a
separate virtual environment, named with `--mlip-python`.

- The server imports nothing from `gomd` and needs only numpy, plus
  fairchem-core and ase for UMA.
- Client and server talk over stdin/stdout. Each message is a length-prefixed
  JSON header plus a raw float64 blob. The commands are `init` (atomic
  numbers, cell, periodic or not, charge, spin, positions), `eval` (positions
  in, energy and forces out) and `quit`.
- Anything a library prints to stdout is redirected to stderr, so it cannot
  corrupt the channel. A server error comes back with its traceback and is
  raised as `MLIPServerError`.
- The server sets `MPLBACKEND=Agg` (Colab exports a plotting backend the UMA
  environment does not have) and
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which reduces memory
  fragmentation on large systems. A value you export yourself is kept.
- **Don't let a run overflow the GPU's memory under WSL.** There the Windows
  driver lets ordinary allocations spill into shared system memory; expandable
  segments fail with "CUDA driver error: out of memory" instead, which is the
  safe outcome. MACE-MPA-0 medium on the 7,400-atom box needs 8.2 GiB, more
  than the 8 GB laptop GPU has. Runs that spilled twice crashed the laptop
  (bugcheck 0x20001, HYPERVISOR_ERROR, 2026-11-29), each time within a minute of
  OpenMM-ML starting that run. On the laptop, MLIP runs use the 2,002-atom
  cluster.
- `main_scan` sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` when an MLIP is on, so
  JAX does not reserve 75 % of the GPU that the MLIP server also uses.
- `mlip_md` sets `JAX_PLATFORMS=cpu` (unless already set): there JAX only does
  the thermostat arithmetic, and the GPU belongs to the MLIP.

### Elements, lone pairs and units

- APPLE&P-styled type labels are not element symbols, so `gomd/mlip/elements.py`
  takes each site's element from its mass (standard atomic weights, within
  0.05 amu). A mass that matches no element, or more than one, stops the run
  with a message to add it to `elements.py`.
- Lone-pair (dummy) sites have mass 0. They are never sent to the MLIP and get
  zero MLIP force.
- The model works in Å, eV and eV/Å. The client converts to the PFF's units:
  1 eV = 23.0605 kcal/mol (96.48533212 / 4.184). Energies are in kcal/mol,
  forces in kcal/mol/Å.
- UMA's `omol` task needs a total charge and a spin multiplicity. `main_scan`
  defaults to the rounded sum of the PFF charges (0 for `md-input`) and spin 1;
  `mlip_md` takes them from the XYZ file.

### Backends

| Backend | What it is |
|---------|------------|
| `uma` | fairchem's `pretrained_mlip.get_predict_unit(model, inference_settings, device)` wrapped in a `FAIRChemCalculator(predictor, task_name)`. One persistent `ase.Atoms` object holds the cell, the periodic flag and `info = {charge, spin}`; each call updates its positions. |
| `mace` | The raw mace-torch model (`mace_mp`, `mace_off`, `mace_omol` with `return_raw_model=True`, or a `.model` file), cast to the run's dtype and, with `cueq`, converted to cuEquivariance kernels. Each call builds the neighbor list, then calls the model on a prepared input dict with the total charge and spin MACE-OMOL reads, as OpenMM-ML 1.7 does. On CUDA the list is built on the GPU (`gpu_neighborhood`: clusters, and orthorhombic boxes with every length ≥ 2 × the cutoff); otherwise it is mace's CPU list (`get_neighborhood`), which OpenMM-ML always uses. `+cpunl` in `--mlip-settings` forces mace's list; `+ase` goes through mace's ASE calculator. The weights are public downloads (no login). |
| `mock` | A harmonic elastic network: springs of 10 eV/Å² over every pair closer than 1.9 Å in the first configuration it sees. It is conservative and numpy-only, for testing the GOMD–MLIP path without fairchem. |

Each `eval` reply also carries the backend's own time (`ms`), so a run can tell the
model's time from the pipe's and the driver's.

Because the mock builds its springs from the first frame it receives, it is a
different potential after every restart. Use UMA to test continuity across
restarts.

### Models, tasks and inference settings

- Models: `uma-s-1p2p1` (default), `uma-s-1p2`, `uma-s-1p1`, `uma-m-1p1`, or a
  checkpoint path. Any fairchem model name is passed through.
- Tasks (UMA output heads): `omol` (default), `omc`, `omat`, `odac`, `oc20`.
- Settings: any fairchem preset name is passed through, for example `default`
  (fairchem's "nitro" preset, TF32), `high-precision` (FP32, compiled) or
  `batch`. GOMD adds two of its own:
  - `lowmem`: FP32 (no TF32) with activation checkpointing on, merged MOLE
    expert weights (valid because composition, task, charge and spin stay
    fixed over a run) and no compilation;
  - `lowmem-fp64`: the same in float64.

  fairchem's presets turn activation checkpointing off, which is what makes
  large systems run out of memory. The two `lowmem` settings have not been run
  on fairchem yet.
- Device: `auto` (CUDA if PyTorch sees a GPU, else CPU), `cuda` or `cpu`.

The validated UMA runs used `uma-s-1p2p1`, `omol` and `high-precision`.
`default` (TF32) has not been compared with it for speed or energy noise.

MACE (`--mlip mace`):
- Models, by family: `mp:<name>` for the MACE-MP foundation models (`mp:medium-mpa-0`,
  the default `mp:medium`, `mp:small-omat-0`, `mp:medium-omat-0`, ...);
  `off:<size>` for MACE-OFF (`small`, `medium`, `large`; organic elements only, no
  Li); `omol:extra_large` for MACE-OMOL-0, trained on OMol25, the data of UMA's
  `omol` head. A path to a `.model` file is used as it is. MACE-OFF and MACE-OMOL
  are under the Academic Software License (no commercial use).
- Settings: `default` (float32), `fp64`, `cueq` (float32 with NVIDIA's
  cuEquivariance kernels) and `cueq-fp64`. `--mlip-task` is ignored.
- Two suffixes select a different route for checking, with the same weights. Measured on the
  2,002-atom cluster with `mp:medium-mpa-0`:

  | Route | ms/step |
  |---|---|
  | default (direct, GPU neighbor list) | 74.8–77.0 |
  | `+cpunl` (direct, mace's CPU neighbor list, OpenMM-ML's path) | 87.5–93.2 |
  | `+ase` (mace's `MACECalculator`, which rebuilds `AtomicData` and a `Batch` every call) | 95.5 |
- Without cuEquivariance, e3nn's tensor products store large per-edge tensors:
  MACE-MPA-0 medium on the 2,002-atom cluster does not fit in 8 GB. With `cueq`
  it takes 2.3 GB.
- In float32 the absolute MACE energy (−2.5×10⁵ kcal/mol on the cluster) moves
  in steps of about 0.03 kcal/mol, so a finite-difference force check needs
  `fp64` or `cueq-fp64`.

## Setting up UMA

### Hugging Face access

The UMA model files are gated on Hugging Face. You need a Hugging Face token
whose account has been granted access to `facebook/UMA`.

- **Colab:** store the token as the Colab secret `HF_TOKEN` (key icon in the
  left bar) and allow the notebook to read it. Cell 5 reads it and passes it to
  the MLIP server through the environment of cells 6 and 11.
- **Elsewhere:** export `HF_TOKEN` in the shell that starts GOMD. The server is
  started without a custom environment, so it inherits the driver's.

Never put the token in a file in the project, a command line or a log.

### Colab cell 5: the UMA environment

Cell 5 does nothing unless cell 4 has `MLIP = 'uma'`. Otherwise it:

1. reads `HF_TOKEN` and stops with a message if the secret is missing;
2. builds a virtual environment at `/content/uma_env` with `uv` (skipped when a
   working one exists): PyTorch ~= 2.13, from a CUDA 12 index (cu129, cu128,
   cu126) when the Colab driver is older than CUDA 13, then `fairchem-core`;
3. prints the torch, CUDA and fairchem versions, and warns if PyTorch in that
   environment cannot see the GPU (UMA would then run on the CPU);
4. downloads the model named in `MLIP_MODEL` (or finds it in the cache), which
   also checks that the token has access.

Cell 4 holds the UMA choices that cells 6 and 11 pass on: `MLIP_MODEL`,
`MLIP_TASK`, `MLIP_SETTINGS` (default `high-precision` there). Cell 4's `MLIP`
also switches cell 6 (`main_scan`) to run the MLIP alongside, so set it to
`'none'` for plain PFF runs.

### Model cache

Keep the model cache on the VM's local disk, which is cell 5's default
(`UMA_CACHE_ON_DRIVE = False`): the model is downloaded once per Colab session.
With `UMA_CACHE_ON_DRIVE = True` the cache goes to `My Drive/GOMD/fairchem_cache`
(through `FAIRCHEM_CACHE_DIR`). That failed in practice: the Hugging Face cache
uses symbolic links, which Google Drive stores as small text files, so the
model did not load (2026-11-18).

### Other machines

Any Python with `fairchem-core` (and ase) can serve UMA. Point GOMD at it with
`--mlip-python /path/to/env/bin/python`. Without `--mlip-python` the server runs
in the driver's own Python, which is fine for the mock.

UMA has not run on the laptop: it needs a Hugging Face login with access to
`facebook/UMA`, and WSL has none. To add one, run `hf auth login` yourself in
the environment that will serve UMA.

## Setting up MACE

On the laptop (WSL), MACE runs from its own environment, `mlip`, which also holds
OpenMM-ML for the comparison in [benchmarks/openmm](../benchmarks/openmm/README.md).
It was made on 2026-11-29 with:

```bash
micromamba create -n mlip -c conda-forge python=3.12 openmm-torch openmm-ml \
    "pytorch=*=cuda*" cuda-version=12.9 ase numpy scipy
~/micromamba/envs/mlip/bin/python -m pip install mace-torch cuequivariance-torch cuequivariance-ops-torch-cu12
```

- That gave PyTorch 2.12.1 (CUDA 12.9, with sm_120 for the RTX 5070), OpenMM 8.5.2,
  openmm-torch 1.5.1, openmm-ml 1.7, mace-torch 0.3.17 and cuEquivariance 0.14.0.
- OpenMM 8.6 is not possible here: its openmm-torch builds need CUDA 13, which
  driver 577.03 does not support. The `openmm` environment (8.6.1, no PyTorch)
  stays the one for the classical comparison.
- mace-torch downloads the weights on first use to `~/.cache/mace`.
- cuEquivariance prints that it cannot read the GPU through NVML under WSL and uses
  default tuning values; it runs anyway.

```bash
python -m gomd.mlip_md --input md-input2/sphere_2000.xyz --mlip mace \
    --mlip-model mp:medium-mpa-0 --mlip-settings cueq \
    --mlip-python ~/micromamba/envs/mlip/bin/python --steps 300 \
    --out md-output/mlip_md_mace.out
```

## PFF vs MLIP comparison (`main_scan --mlip`)

```bash
python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg \
    --steps 1000 --print-every 50 --polarizable --tolpol 1e-8 \
    --mlip uma --compare-every 50 --mlip-python /content/uma_env/bin/python \
    --mlip-settings high-precision --out md-output/md_scan.out
```

The PFF runs as usual, on the GPU in `lax.scan` chunks. The chunk length
becomes gcd(`--print-every`, `--compare-every`), so the trajectory is the same
as without the MLIP. At step 0, every `--compare-every` steps and at the last
step, the MLIP is evaluated at the same configuration and the agreement is
logged.

What is compared (real atoms only, `gomd/mlip/compare.py`):

- **Energy.** The two models have unrelated energy zeros, so the metric is the
  change of the difference since the first comparison:
  `dE_shift(t) = [E_mlip(t) − E_pff(t)] − [E_mlip(0) − E_pff(0)]`.
- **Forces.** `dF = F_mlip − F_pff`, in kcal/mol/Å. `F_pff` is the physical PFF
  force after the lone-pair forces have been passed on to their parent atoms,
  not the SHAKE-combined force, so both describe the same real atoms.

Differences between UMA and the PFF are differences between two models, not
errors of either.

### Comparison outputs

`<out>.compare.csv` (or `--compare-out`), one row per comparison:

| Column | Meaning |
|--------|---------|
| `step` | MD step (0 = the initial configuration) |
| `propagated` | `pff` or `mlip`: which engine drives the run |
| `E_pff`, `E_mlip` | energies, kcal/mol (the MLIP's is absolute, with the model's zero) |
| `dE_shift`, `dE_shift_per_atom` | change of E_mlip − E_pff since the first row, total and per real atom |
| `F_rmse`, `F_mae` | root-mean-square and mean absolute force difference over all components |
| `F_max_atom` | largest per-atom \|ΔF\| |
| `F_rel` | ‖ΔF‖ / ‖F_pff‖ |
| `cos` | cosine between the two force fields over all atoms |
| `F_rms_pff`, `F_rms_mlip` | rms of each force |
| `F_rmse_<El>` | force RMSE per element (one column per element present) |
| `mlip_s` | wall time of this comparison, seconds (the evaluation of the engine that is not driving) |

In the log, comparison lines start with `#`:

```text
# compare step <step>: dE_shift <kcal/mol> kcal/mol  F_rmse <x>  F_max <x> kcal/mol/A  F_rel <x>  cos <x>
```

At the end the driver prints the number of MLIP
evaluations and the mean time of each, a summary line (sd and range of
`dE_shift`, mean `F_rmse`, mean cosine) and the mean force RMSE per element.
The `ms/step` column counts MD time only; comparison time is reported
separately.

### MLIP options of `main_scan`

| Flag | Default | Meaning |
|------|---------|---------|
| `--mlip none\|uma\|mace\|mock` | `none` | ML potential to run alongside, or to propagate with |
| `--propagate pff\|mlip` | `pff` | which engine drives the dynamics |
| `--compare-every N` | `--print-every` when an MLIP is on | evaluate the other engine every N steps |
| `--compare-out PATH` | `<out>.compare.csv` | comparison table (`<out>` without its extension) |
| `--mlip-model` | `uma-s-1p2p1` (UMA), `mp:medium` (MACE) | fairchem model name or checkpoint path; for MACE `mp:<name>`, `off:<size>`, `omol:<name>` or a `.model` path |
| `--mlip-task` | `omol` | UMA task head |
| `--mlip-settings` | `default` | UMA: fairchem preset, or GOMD's `lowmem` / `lowmem-fp64`; MACE: `default`, `fp64`, `cueq`, `cueq-fp64`, each optionally `+cpunl` or `+ase` |
| `--mlip-device` | `auto` | `auto`, `cuda` or `cpu` |
| `--mlip-python` | this Python | interpreter that runs the MLIP server |
| `--charge` | sum of the PFF charges, rounded | total charge for UMA `omol` and MACE-OMOL |
| `--spin` | 1 | spin multiplicity for UMA `omol` |

The general `main_scan` options are in the [MD engine](md-engine.md) page.

## MLIP-driven dynamics in the PFF driver (`--propagate mlip`)

```bash
python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg \
    --steps 200 --print-every 10 --mlip mock --propagate mlip --compare-every 50
```

- The MLIP drives the dynamics, one host round trip per step: the jit-compiled
  first half of the step on the GPU, the MLIP call, then the jit-compiled
  second half.
- It is still the PFF driver's integrator: the time step and ensemble come
  from `mdrun.params` (or `--dt`, `--ensemble`), the force field's SHAKE bond
  constraints are applied, and lone-pair sites are placed geometrically but
  feel no force. For unconstrained MLIP dynamics use `gomd.mlip_md`.
- `PE` in the log is the MLIP energy.
- The comparison evaluates the PFF from scratch at each sampled configuration
  (fresh neighbor pairs, SCF from zero dipoles). If a PFF pair list overflows
  there, a `# WARNING` line says that comparison is wrong; raise
  `--nb-capacity` / `--cut-capacity`.
- Restarts work as in PFF runs (`--restart-dir`, `--restart-every`). The DCD
  trajectory (`--traj-every`) is written only when the PFF propagates.
- Validated only with the mock (see [Validation](#validation-and-limits)).

## MLIP-only MD (`python -m gomd.mlip_md`)

`gomd.mlip_md` runs MD with the MLIP alone on a lone-pair-free system read from
extended XYZ. There is no force field, no connectivity and no constraint.

```bash
python -m gomd.mlip_md --input md-input2/sphere_2000.xyz --mlip uma \
    --mlip-python /content/uma_env/bin/python --mlip-settings high-precision \
    --ensemble nve --dt 0.25 --steps 800 --out md-output/mlip_md_uma_nve.out
```

### Integrator

- Velocity Verlet in the PFF integrator's units (x in Å, v in m/s, dt in fs,
  F in kcal/mol/Å, m in g/mol): `v += dt/2 · 41.84 F/m`, `x += 1e-5 dt v`.
- Every bond is flexible, so keep dt ≤ 0.5 fs (default 0.5).
- The centre-of-mass momentum is removed at the start and, in NVT, after every
  step, as a uniform velocity shift. Degrees of freedom: ndof = 3N − 3.
- Periodic systems are wrapped into the box every step. A cluster
  (`pbc="F F F"` in the file) is not wrapped and has no minimum image; its box
  is only a frame.
- Masses come from the file's `mass` column, or standard atomic weights.

### NVT

- The same Nose–Hoover chain as `main_scan` (`gomd/thermostat.py`), run on the
  CPU in float64 and compiled once with `jax.jit`.
- The chain length defaults to 3 (`--nhc-chain`), not `mdrun.params`' 1: a
  single thermostat rings at its own period on a flexible cluster
  (sd(T) 24 K with 1 vs 5.9 K with 3, canonical 5.4 K; mock, 1 ps).
- The chain state is stored in the restart file. A restart whose chain has
  another length starts a fresh chain, and the log says so.

### Force check and energy probe

`--fd-check N` compares the forces with finite differences of the energy on N
random atoms × 3 components, at the start and at the end of the run. It uses a
4-point central stencil with step `--fd-h` (default 0.01 Å). Its error is
O(h⁴) plus about ε/h for an energy that is rough at the level ε. UMA in fp32 is
rough at about 1e-3 kcal/mol, which a 2-point stencil at 1e-3 Å turned into
about 0.5 kcal/mol/Å of noise. The log gives each component and the largest
relative and absolute differences.

Before each check an **energy probe** shows how finely the model resolves the
energy. It evaluates E twice at the same configuration, then moves the atom
with the largest force by 1e-4, 1e-3 and 1e-2 Å along that force and compares
ΔE with −|F|·s. This matters because UMA's `omol` head predicts absolute
energies (about 5.7×10⁷ kcal/mol in magnitude for the 2,002-atom cluster),
which an fp32 sum resolves only in coarse steps. If the probe shows such steps,
finite-difference and NVE energy checks are meaningless at the kcal/mol level;
try `--mlip-settings high-precision`. With `uma-s-1p2p1` and `high-precision`
the probe showed no steps: ΔE followed the force to about 1e-3 kcal/mol
(2026-11-18).

### Outputs

| File | Content |
|------|---------|
| `--out` (default `md-output/mlip_md.out`) | the log, also printed to the console |
| `<out>_restart.xyz` | positions, velocities, masses, `site`, charge, spin, `time_ps`, and in NVT the chain state; written at the end and every `--restart-every` steps |
| `<out>.traj.xyz` | with `--traj-every N`: positions every N steps, one extended-XYZ frame each (species and positions; step and `time_ps` in the comment line); the file is started anew by each run |

`<out>` is the `--out` path without its extension. Continue a run with
`--input <out>_restart.xyz`.

The log:

- header: atom count and composition, periodic box or cluster frame, charge,
  spin, ndof, dt, ensemble; the MLIP's info (model, device, GPU, versions,
  load time); the initial PE (also in eV per atom), KE, T, rms force and the
  net force;
- columns: NVE `step PE KE TE ms/step mlip_ms`; NVT
  `step PE KE TE T H_ext ms/step mlip_ms`. PE is the MLIP energy in kcal/mol,
  absolute (the model's zero). H_ext is the conserved energy of the
  thermostatted system. `ms/step` and `mlip_ms` are averages over the print
  interval;
- a closing summary over the last 90 % of the run: the drift of TE (NVE) or
  H_ext (NVT) from a linear fit, the sd about the fit, the mean minus the
  initial value, and the mean and sd of T;
- `=== done: ...` with the wall time per step, the MLIP time per step (the round
  trip to the server), how much of it was spent inside the model over the MD
  steps, and the number of evaluations, then the restart path.

### Options of `gomd.mlip_md`

| Flag | Default | Meaning |
|------|---------|---------|
| `--input` | required | extended XYZ: a lone-pair-free system or a restart |
| `--mlip uma\|mace\|mock` | required | backend |
| `--ensemble nve\|nvt` | `nve` | ensemble |
| `--dt` | 0.5 | time step, fs |
| `--steps` | 200 | MD steps |
| `--print-every` | 10 | log interval, steps |
| `--temp` | 296.15 | NVT set point, K |
| `--nhc-chain` | 3 | Nose–Hoover chain length |
| `--omega-q` | 0.01 | chain frequency, 1/fs |
| `--fd-check N` | 0 | finite-difference force check on N atoms (0 = off) |
| `--fd-h` | 0.01 | finite-difference step, Å |
| `--seed` | 0 | random choice of the checked atoms |
| `--out` | `md-output/mlip_md.out` | log file |
| `--restart-every` | 0 | also write the restart every N steps (0 = only at the end) |
| `--traj-every` | 0 | write positions to `<out>.traj.xyz` every N steps (0 = off) |
| `--mlip-model` | `uma-s-1p2p1` (UMA), `mp:medium` (MACE) | fairchem model name or checkpoint path; for MACE `mp:<name>`, `off:<size>`, `omol:<name>` or a `.model` path |
| `--mlip-task` | `omol` | UMA task head |
| `--mlip-settings` | `default` | UMA: fairchem preset, or `lowmem` / `lowmem-fp64`; MACE: `default`, `fp64`, `cueq`, `cueq-fp64`, each optionally `+cpunl` or `+ase` |
| `--mlip-device` | `auto` | `auto`, `cuda` or `cpu` |
| `--mlip-python` | this Python | interpreter that runs the MLIP server |
| `--charge` | from the file (`charge=`, else 0) | total charge |
| `--spin` | from the file (`spin=`, else 1) | spin multiplicity |
| `--mock-k` | 10.0 | mock spring constant, eV/Å² |
| `--mock-rbond` | 1.9 | mock bond cutoff, Å |

On Colab, cell 11 runs it: choose `MLIP_MD_BACKEND`, `MLIP_MD_INPUT`,
`MLIP_MD_ENSEMBLE`, `MLIP_MD_STEPS`, `MLIP_MD_DT` and `MLIP_MD_FD_CHECK`. It
copies `gomd/` to the VM, runs from there, and writes
`md-output/mlip_md_<backend>_<ensemble>_<timestamp>.out` and its restart on
Drive. To continue, set `MLIP_MD_INPUT` to that restart.

## Building lone-pair-free systems

### The whole box: `gomd.io.make_lp_free`

```bash
python -m gomd.io.make_lp_free --input-dir ./md-input --ref-dir ./pkg --out-dir ./md-input2
```

It loads the system the way every GOMD run does (the `pkg/` setup recognises
the lone-pair sites from the force field), drops every lone-pair site and
writes:

- `out-dir/system.xyz`: element symbols from the masses; positions wrapped into
  the box; velocities (m/s) and masses of the real atoms, unchanged and in the
  same order; `site`, the atom's index in the source system; the total charge
  of the source system (lone-pair charges included); spin multiplicity 1; the
  source time from `coords.inp`;
- `out-dir/README.txt`: provenance and composition.

It reads the file back and exits with code 1 if the round trip does not match.

| Flag | Default | Meaning |
|------|---------|---------|
| `--input-dir` | `./md-input` | source GOMD input directory |
| `--ref-dir` | `./pkg` | reference package |
| `--out-dir` | `./md-input2` | where `system.xyz` and `README.txt` go |
| `--spin` | 1 | spin multiplicity written to the file |

Notes:

- `README.txt` is overwritten, which also removes the sections that
  `make_subsystem` appended to it.
- The README's remark about the PFF's degrees of freedom (15,192, with 7,008
  SHAKE bonds) is fixed text that describes `md-input`.
- The full `md-input` box is 7,400 atoms. UMA did not fit it on the GPUs tried
  (see [Validation and limits](#validation-and-limits)).

### A smaller system of whole molecules: `gomd.io.make_subsystem`

```bash
python -m gomd.io.make_subsystem --input-dir md-input --ref-dir pkg \
    --shape sphere --natoms 2000 --out md-input2/sphere_2000.xyz
```

It cuts a test system of complete molecules out of a GOMD system and writes
only the real atoms:

1. Molecules are the connected parts of the bond graph over all sites, lone
   pairs included, so every molecule has an integer charge (Li⁺ +1, FSI⁻ −1,
   solvent 0 for `md-input`).
2. Each molecule is made whole across the periodic boundary and placed at the
   image of its centre of mass (COM) nearest the selection centre (default: the
   box centre).
3. Whole molecules are selected by COM:
   - `sphere`: every molecule with its COM within R, where R grows until the
     real-atom count reaches `--natoms`. It is written as a cluster in vacuum
     (`pbc="F F F"`; frame = extent + 2 × `--vacuum`). A cluster in vacuum is
     the setting UMA's `omol` head was trained for.
   - `cube`: every molecule with its COM inside a cube whose edge follows from
     `--natoms` and the density, written in a periodic box of that edge.
     Molecules that stick out wrap onto the opposite face, where they can land
     on other molecules: at 2,000 atoms the closest contact was 0.089 Å, so a
     cube is not usable as built.
4. While the net charge is not 0, the nearest unselected counter-ion is added
   (unless `--no-neutral`).
5. It reports the closest contact between atoms of different molecules and the
   kinetic temperature, appends a summary to `<out dir>/README.txt`, reads the
   file back and exits with code 1 on a mismatch.

| Flag | Default | Meaning |
|------|---------|---------|
| `--input-dir` | `md-input` | source GOMD input directory |
| `--ref-dir` | `pkg` | reference package |
| `--shape sphere\|cube` | `sphere` | selection shape |
| `--natoms` | 2000 | target number of real atoms |
| `--center x,y,z` | box centre | selection centre, Å |
| `--vacuum` | 15.0 | sphere only: vacuum on each side, Å |
| `--no-neutral` | off | do not add counter-ions |
| `--spin` | 1 | spin multiplicity written to the file |
| `--out` | required | output XYZ path |

The summary labels molecules as Li⁺, FSI⁻ or solvent, which fits `md-input`
only.

### `md-input2/`

| File | Content |
|------|---------|
| `system.xyz` | `md-input` without its 1,316 lone-pair sites: 7,400 atoms (H2880 Li36 C1920 N36 O784 F1672 S72), cubic box 46.9566 Å, periodic, charge 0, spin 1; the `coords.inp` state at t = 1.5 ps (344.7 K over 3N − 3 dof) |
| `sphere_2000.xyz` | the validation cluster: R 18.56 Å, 2,002 atoms (H774 Li11 C516 N11 O216 F452 S22) in 108 complete molecules (86 solvent, 11 Li⁺, 11 FSI⁻; 2 counter-ions added), neutral, cluster in vacuum in a 72.98 Å frame; closest contact between molecules 1.845 Å; 353.4 K over 6,003 dof |
| `README.txt` | provenance of both |

### Extended XYZ format (`gomd/io/xyz.py`)

One frame per file, readable by ASE:

```text
N
Lattice="Lx 0.0 0.0 0.0 Ly 0.0 0.0 0.0 Lz" Properties=species:S:1:pos:R:3:vel:R:3:mass:R:1:site:I:1 pbc="T T T" charge=0 spin=1 time_ps=1.5 ...
El  x y z  vx vy vz  mass  site
```

- Positions in Å; **velocities in m/s** (as in `coords.inp`, not ASE's units);
  masses in g/mol.
- `site` is the atom's index in the source system, lone-pair sites counted, so
  an atom can be traced back.
- `charge` and `spin` are what UMA's `omol` task needs. Other `key=value` pairs
  in the comment line are kept: `time_ps`, `velocity_units`, `source`, and in
  restarts the chain state `nhc_xlogs`, `nhc_vlogs`, `nhc_glogs`.
- Orthorhombic cells only. `pbc` must be all `T` (periodic) or all `F` (a
  cluster).
- Element symbols must be in the table of `gomd/mlip/elements.py`.
- `system.xyz`, subsystem files and `mlip_md` restarts are written to a
  temporary name and then renamed, so a stopped run never leaves half a file.

## Validation and limits

### Plumbing and mock potential (local runs, 2026-11-16 to 11-18)

| Check | Result |
|-------|--------|
| Server forces vs finite differences of its energy | 3e-9 relative; `gomd.selftest` repeats this check on every run |
| Units (stand-in calculator returning −1000 eV) | −23060.5478 kcal/mol, exact |
| `main_scan --propagate mlip`, NVE 60 steps | TE 7601.6–7603.8 kcal/mol, no drift |
| `main_scan --propagate mlip`, NVT 30 steps | H_ext within ±1 kcal/mol, no drift |
| PFF run with the MLIP alongside (chunks of 5 steps) | trajectory identical to the run without it |
| `mlip_md` NVE on the cluster | sd(TE) 0.020 / 0.080 kcal/mol at 0.25 / 0.5 fs (ratio 4.0, i.e. ∝ dt²); forces = −∇E to 7e-7 (4-point, 0.01 Å) |
| `mlip_md` NVT on the cluster (float64 thermostat) | H_ext drift ≤ 2e-5 kcal/mol/fs; sd 0.046 / 0.011 kcal/mol at 0.5 / 0.25 fs |

### UMA on the 2,002-atom cluster

Colab L4 (22 GB), `gomd.mlip_md` on `md-input2/sphere_2000.xyz`, `uma-s-1p2p1`,
`omol`, `high-precision`, 2026-11-18:

| Check | Result |
|-------|--------|
| Memory, speed | fits the L4; 583–613 ms per evaluation (about 70–74 ps per day at 0.5 fs) |
| Energy resolution (probe) | about 1e-3 kcal/mol at \|E\| = 5.7×10⁷ kcal/mol; the same configuration gives the same energy within a process |
| Forces vs −∇E (4-point, h = 0.01 Å) | max abs diff 0.044 / 0.088 kcal/mol/Å, the energy's noise (a 2-point stencil at 1e-3 Å gave up to 1.2) |
| NVE from 296 K, 200 fs at dt 0.5 / 0.25 fs | sd(TE) 0.0851 / 0.0214 kcal/mol, ratio 3.98 (∝ dt²); drift +2e-5 / −1e-5 kcal/mol/fs |
| NVT 296.15 K, 1 ps, chain 3 | T 295.02 K, sd 5.45 K (canonical 5.40 K); H_ext drift +2e-5 kcal/mol/fs |
| Restart continuity (4 hand-offs) | KE exact; PE within 1.2e-3 kcal/mol (UMA's noise from one process to the next) |

Full detail: [GOMD_DOCUMENTATION.md §4.22 and §5](../GOMD_DOCUMENTATION.md).

### MACE on the laptop

RTX 5070 Laptop (8 GB), WSL, the `mlip` environment, `gomd.mlip_md` on
`md-input2/sphere_2000.xyz`, 2026-11-29:

| Check | Result |
|-------|--------|
| Forces vs −∇E, MACE-MPA-0 medium, `cueq-fp64`, 4-point stencil, h = 0.01 Å, 9 components | max abs diff 4.2e-4 kcal/mol/Å at the start, 5.4e-4 after 4 steps; the same through the ASE route |
| GPU neighbor list vs mace's CPU list (`gomd/tests/check_mace_routes.py`) | the same edges and image shifts: 104,694 on the cluster; 164,760 on 2,000 random points in a periodic 28 Å box, also with 50 points a box length outside |
| Default route vs `+cpunl` and `+ase`, `cueq-fp64`, 3 configurations | vs `+cpunl`: forces within 1.6e-14 of their rms; vs `+ase`: energies within 1e-12 relative, forces within 1.3e-8 |
| GOMD vs OpenMM-ML with the same saved model (float32) | initial PE −250,860.23 to −250,860.45 kcal/mol in both codes (fp32 rounding); rms force 18.947 kcal/mol/Å in both |
| NVE, 300 steps at 0.5 fs, float32 | TE sd about the fit 0.16 kcal/mol, drift −1.5e-4 kcal/mol/fs; T rises from 353 to about 410 K as the PFF geometry relaxes |
| Speed, float32 with cuEquivariance, GPU neighbor list | MPA-0 medium 74.8–77.0 ms/step (2.3 GiB); OMAT-0 small 60.0–62.8 ms/step (1.7 GiB); with mace's CPU list 87.5–93.2 and 75.5–79.2; fp64 577 ms/step (GPU list) |
| Time outside the model (pipe, driver, numpy integrator) | 0.6–0.7 ms per step |
| Without cuEquivariance (float32) | MPA-0 medium runs out of memory on the cluster |

The comparison with OpenMM-ML is in
[Testing and performance](testing-and-performance.md#gomd-against-openmm-on-the-same-gpu).

### Limits

- **Memory.** UMA on the full 7,400-atom box ran out of GPU memory on a Colab
  L4 (`default`: 21 of 22 GB on the first force evaluation) and on a 40 GB
  A100 (`high-precision`: two evaluations, then out of memory at 37.2 GB on the
  third; `default`: out of memory at 38.7 GB on the first). Validation
  therefore used the 2,002-atom vacuum cluster `md-input2/sphere_2000.xyz`. The
  `lowmem` / `lowmem-fp64` settings, which turn activation checkpointing on, are
  untested. `main_scan --mlip uma` on `md-input` sends the same 7,400 atoms,
  so that combination has not run on these GPUs either.
- **Model scope.** UMA's `omol` head was trained on non-periodic molecules. The
  cluster in vacuum matches that; using it with periodic boundaries on a
  condensed-phase electrolyte is a modelling question, and `omc` has not been
  compared yet.
- **Start from a PFF state.** A system cut from a PFF run has its bonds at the
  PFF's constrained lengths with no bond velocity. Under UMA they relax within
  5 fs: PE falls about 370 kcal/mol and T rises from 353 to about 400 K.
  Equilibrate under the MLIP (NVT) before measuring anything.
- **Electrodes.** `main_scan` refuses an MLIP together with fixed or
  constant-potential electrodes.
- **Lone pairs.** The MLIP never sees lone-pair sites. In `main_scan` they are
  stripped before each call; for MLIP-only dynamics use a lone-pair-free system
  of whole molecules.

## See also

- [MD engine](md-engine.md): the general `main_scan` options, ensembles,
  restarts.
- [Polarization](polarization.md): the PFF that the MLIP is compared with.
- [Inputs and outputs](inputs-and-outputs.md): `md-input2` and every output
  file.
- [Testing and performance](testing-and-performance.md): `gomd.selftest`
  includes the mock-MLIP round trip.
- [Getting started](getting-started.md): Colab, WSL and SLURM environments.
- Development record: [GOMD_DOCUMENTATION.md §4.17](../GOMD_DOCUMENTATION.md)
  (provider), [§4.22](../GOMD_DOCUMENTATION.md) (MLIP-only systems and driver),
  [§5](../GOMD_DOCUMENTATION.md) (scorecard), [§6](../GOMD_DOCUMENTATION.md)
  (caveats). The dated history is in `PROJECT_STATUS.md`.
