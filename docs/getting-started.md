# Getting started

GOMD runs wherever JAX can see an NVIDIA GPU under Linux. This page covers the three environments
the project uses: the Windows laptop through WSL, Google Colab, and the OSC cluster through SLURM.
It then gives a pre-flight check, the first runs and what they should print. Use the laptop for
development and short runs, and Colab for long production segments or for runs in parallel.

All commands run from the **project root**, the folder that holds `gomd/`, `pkg/`, the
`md-input*/` folders and `md-output/`.

---

## Requirements

- **An NVIDIA GPU, seen from Linux.** The pair kernel runs in fp32. The polarization SCF, the
  Ewald sums and the bonded terms run in fp64, so fp64 throughput matters: A100 and H100 are fast,
  while T4 and L4 have only 1/32 to 1/64 of their fp32 rate. TPUs cannot run the fp64 terms.
  `--cpu` runs on the CPU, for debugging only.
- **Python 3.12** with a CUDA build of `jax` (`jax[cuda12]`, or `jax[cuda13]` on a CUDA 13 driver),
  plus `numpy`, `scipy` and `numba`. This is what the laptop environment and Colab use. The code
  keeps to Python 3.8 syntax so that it still parses in the older OSC environment.
- **Optional:** `cupy`. The reference setup in `pkg/` uses it for a GPU pair builder when it is
  installed and falls back to numba on the CPU when it is not.
- **For UMA only:** a separate Python environment with PyTorch and `fairchem-core`, and a Hugging
  Face token with access to `facebook/UMA`. See [MLIP](mlip.md).
- **The reference package `pkg/`** next to `gomd/`. GOMD needs it for the one-time setup of every
  run. See [inputs and outputs](inputs-and-outputs.md#the-reference-package-pkg).

| Environment | Hardware | Use it for |
|---|---|---|
| Laptop, WSL + `tools/wsl_run.sh` | RTX 5070 Laptop GPU, 8 GB | development, tests, short runs; long runs started directly in WSL |
| Google Colab, `GOMD_colab.ipynb` | A100 / H100 / L4 / T4 (what the session offers) | production segments, UMA, runs in parallel |
| OSC, `run_scan_md.slurm` | V100 | batch jobs in the older cluster environment |

---

## Windows laptop: WSL and `tools/wsl_run.sh`

On the laptop GOMD runs in WSL 2 (Ubuntu), in a micromamba environment named `gomd` (Python 3.12,
`jax[cuda12]`, numpy, scipy, numba). Every laptop timing in these docs comes from its RTX 5070
Laptop GPU.

**Native Windows Python is not supported for running GOMD.** JAX's CUDA builds are Linux-only. You
can edit the code on Windows, but run it in WSL.

### One-time setup

1. Install WSL 2 with an Ubuntu distribution. The script uses the distribution named `Ubuntu`;
   set `GOMD_WSL_DISTRO` to use another one.
2. The GPU comes from the Windows NVIDIA driver, which WSL 2 passes through. Nothing GPU-specific
   is installed in Ubuntu beyond the CUDA wheels that pip brings with `jax[cuda12]`.
3. Install micromamba with its root at `~/micromamba`, then create the environment. The script
   expects the interpreter at `~/micromamba/envs/gomd/bin/python`. One way to build it, inside
   WSL:

   ```bash
   micromamba create -n gomd -c conda-forge python=3.12
   micromamba run -n gomd pip install -U "jax[cuda12]" numpy scipy numba
   ```

4. Run the script from **Git Bash** on Windows. It needs `cygpath`, `robocopy` and `wsl.exe`.

### How the script works

Google Drive (`G:`) is not mounted inside WSL, so `tools/wsl_run.sh` works on a copy:

1. It mirrors `gomd/`, `pkg/`, `md-input/`, `md-input2/` and `md-input3/` into `~/gomd_run` in
   WSL. `__pycache__` folders are excluded from the mirror, so numba's cache in the WSL copy of
   `pkg/` survives and later setups are faster. Nothing is written into the Drive copy.
2. It runs the environment's Python with your arguments, from `~/gomd_run`. It sets
   `PYTHONUNBUFFERED=1` and `XLA_PYTHON_CLIENT_PREALLOCATE=false`. The laptop GPU is shared with
   Windows, which keeps about 1 GB of it in use, and WSL cannot get the 75 % block that XLA
   reserves by default. With this setting JAX allocates memory on demand.
3. When Python exits, it copies new and changed files in `~/gomd_run/md-output` back to
   `md-output/` on Drive. It then exits with Python's exit code.

```bash
# Git Bash, in the project root
tools/wsl_run.sh -m gomd.selftest --input-dir ./md-input --ref-dir ./pkg
tools/wsl_run.sh -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg --steps 200 \
    --print-every 50 --out md-output/md_scan.out
tools/wsl_run.sh -m gomd.profile_step --input-dir ./md-input --ref-dir ./pkg \
    --polarizable --tolpol 1e-8 --out md-output/profile_local.txt
```

Every other page shows commands as `python -m gomd.<module> ...`. On the laptop, put
`tools/wsl_run.sh -m gomd.<module> ...` in their place, with the same arguments.

Rules that follow from the copy:

- **Run it from the project root.** The script looks for the folders to mirror in the current
  directory and skips any it does not find.
- **No spaces inside an argument.** `wsl.exe` joins the arguments and splits them again.
- **Write every output under `md-output/`.** Relative paths resolve inside `~/gomd_run`, and only
  `md-output/` is copied back. A log written anywhere else stays in WSL.
- **Outputs reach Drive only when the run ends.** Until then they exist only in
  `~/gomd_run/md-output`.
- **Only the five folders above go into WSL.** A restart directory written by an earlier WSL run is
  already in `~/gomd_run/md-output`, so `--input-dir md-output/<name>_restart` works. A restart
  directory that exists only on Drive (one written on Colab, for example) has to be copied into
  `~/gomd_run/md-output` by hand first.
- **The mirror is exact.** A file deleted from `gomd/` on Drive is also deleted in the WSL copy.

### Long runs: start them directly in WSL

For a run of many hours, start the job yourself in a WSL shell rather than through the script. The
job then does not depend on Git Bash, or on Drive staying reachable for the final copy. A long run
once lost its copy-back because Git Bash lost the script on `G:` at the very end.

1. Mirror the current code with a short script call, for example
   `tools/wsl_run.sh -m gomd.main_scan --help`.
2. Open a WSL shell in its own terminal tab (`wsl.exe -d Ubuntu`) and start the run there, with the
   same environment the script sets:

   ```bash
   cd ~/gomd_run
   PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
       ~/micromamba/envs/gomd/bin/python -m gomd.main_scan --input-dir ./md-input3 --ref-dir ./pkg \
       ... --out md-output/RUN.out > md-output/RUN.console 2>&1
   ```

3. Keep that tab open until the run ends. **Its outputs stay in `~/gomd_run/md-output` and must be
   copied back to `md-output/` on Drive by hand.** From Windows, that folder is
   `\\wsl.localhost\Ubuntu\home\<user>\gomd_run\md-output`.

The restart directories of such a run are already in `~/gomd_run/md-output`, so the next segment can
start from them directly. Colab, however, looks for restarts in `md-output/` on Drive, so copy them
there before you continue a run on Colab.

---

## Google Colab: `GOMD_colab.ipynb`

1. Put the project folder at `My Drive/GOMD/code/GOMD`. Cell 1 looks for it there
   (`PROJECT_IN_DRIVE`, relative to My Drive).
2. Open `GOMD_colab.ipynb` and choose **Runtime → Change runtime type → GPU**.
3. Run the cells in order. Cells 1–3 check the setup, and cell 4 holds every run setting.

The notebook never imports JAX itself. Every GPU job runs in a subprocess, so the notebook does not
hold GPU memory that GOMD or UMA need.

| Cell | What it does |
|---|---|
| 1 | Mounts Drive and finds the project. |
| 2 | Checks the folder layout, that `pkg/` has its 20 modules, and that the torsion-force fix is in both `gomd/` and `pkg/`. Prints the ensemble, time step and temperature from `md-input/mdrun.params`. |
| 3 | Checks the GPU and that JAX sees it, in a subprocess. `INSTALL_JAX_CUDA` installs `jax[cuda12]` or `jax[cuda13]` to match the driver. `ALLOW_CPU` continues without a GPU, for testing the setup only. |
| 4 | Run settings (see below). |
| 5 | UMA only: builds a separate environment `/content/uma_env` with PyTorch and fairchem, reads `HF_TOKEN`, and downloads the model once. |
| 6 | Runs `gomd.main_scan`. The log is `md-output/gomd_<forcefield>_<ensemble>[_<mlip>-<propagate>]_<stamp>.out`, with a `.console` copy of the screen output next to it. It prints the restart folder to continue from. |
| 7 | Summary: ms/step, the drift of TE (NVE) or H_ext (NVT) from step 2 on, and T. It appends a row to `md-output/colab_runs.csv`. |
| 8 | Plots PE, KE, the conserved quantity and T, plus the PFF vs MLIP comparison when there is one. |
| 9 | Self-test on the CPU, about 2–4 minutes. Exit code 0 means every check passed. |
| 10 | Per-phase profile (`gomd.profile_step`), about 5–15 minutes. The report goes to `md-output/profile_<forcefield>_<gpu>_<stamp>.txt`. Needs cells 1 and 3 only. |
| 11 | MLIP-only MD on a lone-pair-free system (`gomd.mlip_md`). See [MLIP](mlip.md). |
| 12 | Electrode runs on `md-input3`: a 1,000-step benchmark or one production segment. See [constant potential](constant-potential.md). |

**Cell 4 settings.** The form keeps whatever values were last saved in the notebook, so check them
before you run. For a PFF-only run, set `MLIP = 'none'`.

| Setting | Passed as | Notes |
|---|---|---|
| `FORCE_FIELD` | `--polarizable` when `polarizable` | `classical` runs the fixed-charge force field |
| `ENSEMBLE` | `--ensemble` | `auto` takes it from `mdrun.params` |
| `STEPS`, `PRINT_EVERY`, `REBUILD_EVERY` | `--steps`, `--print-every`, `--rebuild-every` | |
| `INPUT_DIR` | `--input-dir` | `md-input`, or a restart folder `md-output/<log name>_restart` to continue a run |
| `RESTART_EVERY` | `--restart-every` | a restart is always written at the end too |
| `SHAKE_TOL` | `--shake-tol` | blank = the GOMD default, 1e-12 |
| `TOLPOL` | `--tolpol`, plus `--scf-max-iter 300` | blank = the `mdrun.params` value; use `1e-8` |
| `SCF_SOLVER`, `SCF_GUESS` | `--scf-solver`, `--scf-guess` | `pcg` + `predict` is the default |
| `MLIP`, `PROPAGATE`, `COMPARE_EVERY` | `--mlip`, `--propagate`, `--compare-every` | `uma` needs cell 5; `mock` is a built-in stand-in for testing |
| `MLIP_MODEL`, `MLIP_TASK`, `MLIP_SETTINGS` | `--mlip-model`, `--mlip-task`, `--mlip-settings` | UMA only |
| `EXTRA_ARGS` | appended as is, split on spaces | any other `main_scan` option |
| `RUN_LOCAL` | | copies the project, without `md-output/`, to `/content/gomd_run` first. Drive is slow for imports and for numba's cache. Logs are always written to `md-output/` on Drive. |

With `RUN_LOCAL`, `md-input` is read from the local copy. A restart folder is read from
`md-output/` on Drive, because the copy leaves `md-output/` out.

**UMA and `HF_TOKEN`.** Add a Colab secret named `HF_TOKEN` (key icon, left sidebar). Its value is a
Hugging Face token with access to `facebook/UMA`, and the notebook must be allowed to read it. Cell 5
stops with a message if the secret is missing. By default the model is downloaded into fairchem's
cache on the Colab VM, which is lost with the session. `UMA_CACHE_ON_DRIVE = True` keeps it in
`My Drive/GOMD/fairchem_cache` instead, so later sessions skip the download.

**GPU choice.** Polarizable runs need fp64. On T4 and L4 they are much slower than on an A100 or
H100, and cell 3 warns about this. Classical runs are less affected. The `md-input3` benchmark of
cell 12 (production settings, before the long-range dipole term became the slab default) recorded
80–82 ms/step on an L4 (`md-output/edl_benchmark_NVIDIA_L4_*.out`).

---

## OSC cluster: `run_scan_md.slurm`

The SLURM script requests one node with one GPU for one hour. It loads the cluster's miniconda and
CUDA 11.8 modules, activates a conda environment, changes to the submit directory and runs
`gomd.main_scan` on `md-input`.

1. Edit the header for your account: the `--account`, the `--mail-*` lines and the
   `conda activate` environment name.
2. Pick one of the two runs at the bottom: **(A)** classical or **(B)** polarizable. Comment out the
   other one.
3. Add `--tolpol 1e-8` to run (B). Without it the SCF uses the loose `mdrun.params` tolerance, and
   the driver warns about it (see [polarization](polarization.md)).
4. Submit from the project root: `sbatch run_scan_md.slurm`.

The job writes the scheduler's stdout and stderr to `gomd.out` and `gomd.err` in the submit
directory, and the GOMD log to the `--out` path under `md-output/`.

The timings in the script's comments (about 9 ms/step classical and 53–56 ms/step polarizable on
the V100) come from an earlier engine. They are kept as history in
[GOMD_DOCUMENTATION.md §7](../GOMD_DOCUMENTATION.md). The OSC environment is older than the laptop
and Colab ones: the development record names JAX 0.4.13 there.

---

## Pre-flight check

On Colab, cells 1–3 do this check. Elsewhere:

```bash
# in the project root (Git Bash on the laptop)
ls md-input/ff.dat pkg/input_parser.py     # inputs and the reference package are in place
ls pkg/*.py | wc -l                        # 20
```

```bash
# Linux, Colab or OSC (on the laptop: inside WSL, in ~/gomd_run, with the env's python)
python -c "import gomd, jax; print(gomd.__version__, gomd.__file__, jax.devices())"
```

`jax.devices()` must list a GPU device, for example `[CudaDevice(id=0)]`. If it lists only a
`CpuDevice`, JAX has no CUDA backend: install the CUDA build of jax. Every GOMD log repeats this in
its first line, `# GOMD scan log  devices=[...]  jax <version>`, so a wrong backend also shows
there.

On the laptop, `tools/wsl_run.sh -m gomd.main_scan --help` is a quick end-to-end check. It mirrors
the code, starts the WSL interpreter and prints the driver's options without loading JAX.

---

## First runs

### 1. Self-test

```bash
python -m gomd.selftest --input-dir ./md-input --ref-dir ./pkg
```

It runs on the CPU by default. Each check prints `[PASS]` or `[FAIL]` and a closing line
`N/M checks passed`. The exit code is 0 only if every check passed. A recorded run
(`md-output/test_selftest.txt`, JAX 0.12 on the CPU) passed 15/15 checks in 93 s. See
[testing and performance](testing-and-performance.md).

### 2. A short classical run

```bash
python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg \
    --steps 200 --print-every 50 --ensemble nve --out md-output/first_classical.out
```

`--ensemble nve` overrides the NVT setting in `md-input/mdrun.params`, so the TE column shows energy
conservation directly. With the default `--ensemble auto`, `md-input` runs NVT, and the table adds
the `T` and `H_ext` columns.

### 3. A short polarizable run

```bash
python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg --polarizable --tolpol 1e-8 \
    --steps 200 --print-every 50 --ensemble nve --out md-output/first_polarizable.out
```

Always pass `--tolpol 1e-8` with `md-input`. Its `mdrun.params` tolerance is 1e-4, which stops the
SCF before the polarization energy converges, and the driver prints a warning.

### 4. Optional: an electrode cell

The 17,544-site electrode cell `md-input3` has its own options and outputs. Start with the command in
[constant potential](constant-potential.md), or with Colab cell 12 in benchmark mode.

### Expected output

**Setup first.** The driver runs the reference setup once and prints
`loaded in <s>s  nat=... ndummy=...` on the console. Recorded setup times:

| System | Laptop (RTX 5070, WSL) | Colab |
|---|---|---|
| `md-input`, 8,716 sites | 23 s | about 100 s |
| `md-input3`, 17,544 sites | 100–120 s | 400–450 s (L4) |

These come from the `.console` files in `md-output/`. The first chunk of steps is then compiled
once. That warm-up is not counted in ms/step.

**Then the log.** For the classical NVE run on the laptop, the log begins like this (assembled from
the recorded laptop logs `md-output/nve_check_classical_recip.out` and `md-output/pd_cls_default.out`;
other lines sit between these):

```
# GOMD scan log  devices=[CudaDevice(id=0)]  jax 0.12.0.1
ensemble: NVE  ndof = 15192
k-space: alpha 0.23, SPME grid 48x48x48 (spacing 0.98/0.98/0.98 A), order 6 (--kspace explicit: the reference's explicit-k sum, kmax 7/7/7); 3D Ewald, tinfoil boundaries
SHAKE: 7008 constraints, tol 1e-12 (reference 1e-06), max 100 iterations
neighbor pairs: 3354520, padded capacity: 4193150
polarization: disabled (classical force field)
neighbor list: rlist 13 A (skin 1), rebuilt every 100 steps and whenever a site drifts > 0.49 A
Initial classical PE: 3314.5213 kcal/mol  (includes E_tail -105.0816)
Initial KE: 7601.9979 kcal/mol  T = 503.65 K
  step             PE           KE             TE    ms/step
    50  ...
```

What to check:

- **Initial energies** (`md-output/pd_*.out`, 2026-11-29; current defaults: smooth PME, the bulk
  dispersion tail, PCG with a predicted start, lone-pair damping on):

  | Run | `Initial ... PE`, kcal/mol |
  |---|---|
  | classical (default) | 3314.5213 (includes E_tail −105.0816) |
  | classical, `--kspace explicit` | 3309.3696 |
  | classical, `--reference-parity` (explicit-k, no tail: the reference's number) | 3414.4507 |
  | polarizable, `--tolpol 1e-8` (default) | −3735.0505 (SCF: 5 T·μ products, E_pol −7049.5723) |
  | polarizable, `--tolpol 1e-8 --kspace explicit` | −3735.6122 (E_pol −7044.9818) |

  PME and the explicit-k sum differ by the truncation of the input's kmax 7/7/7
  ([electrostatics](electrostatics.md#accuracy-and-cost)). The last digit can vary by about 5e-4
  with the fp32 summation order.
- **The initial temperature, 503.65 K, is expected.** It comes from the velocities stored in
  `md-input/coords.inp`. In NVT the thermostat takes several ps to bring it to the set point.
- **Energy conservation.** In the recorded 2,000-step classical NVE run, TE stayed between 11015.86
  and 11016.36 kcal/mol.
- **Speed on the laptop.** About 6.6 ms/step classical (`nve_check_classical_recip.out`). Polarizable
  at tolpol 1e-8: 21.6 ms/step without lone-pair damping (`bulk_nve_kspace_explicit.out`) and
  24.2 ms/step with it, the current default (`p6_lpdamp_bulk_nve.out`). The laptop GPU switches
  between clock states, up to ±50 %, so compare only runs made back to back.
- **`scf_it`** (polarizable runs) is about 2.3 T·μ products per step with PCG and the predicted
  start.
- **The end of the log.** It has `=== done: ...`, a `restart:` line naming the restart directory,
  and `#` summary lines for the neighbor list (and the SCF). Look there for missed pairs or
  overflows.

The full log format, and every file a run writes, is described in
[inputs and outputs](inputs-and-outputs.md).

### When something goes wrong

| Symptom | Cause and fix |
|---|---|
| The first log line shows `CpuDevice` | JAX has no CUDA backend. Install the CUDA build of jax (Colab: `INSTALL_JAX_CUDA` in cell 3). |
| `mdrun.params asks for NPT with Pfix ... GOMD's barostat takes one hydrostatic pressure` | The `mdrun.params` barostat line gives different pressures on the rescaled axes. Give `--pressure P` (and `--pcouple`), or run NVT. |
| `--ensemble npt is not available with ...` | NPT is for bulk runs: not with electrodes (EDL runs stay NVT), an MLIP, `--reference-parity` or `--no-drift-rebuild`; nor with `--dipole-lr on`. |
| `# ERROR: ... a box length is ... below twice the neighbor-list radius` | Under semi-isotropic or anisotropic coupling a liquid's box shape drifts. Use isotropic coupling, or fix that axis (`--pcouple-fixed`). |
| `--polarizable set but this system is not polarizable` | The force field has no polarizable sites. Drop `--polarizable`. |
| `initial neighbor list overflows ... raise --nb-capacity` | Raise `--nb-capacity` (see [MD engine](md-engine.md)). |
| `# ERROR: ...` in the log, exit code 2 | The run stopped itself: a list overflowed, the SCF hit its iteration cap, or a site moved more than the skin. No restart is written over the last good one. |
| GPU out of memory on the laptop | Run through `tools/wsl_run.sh`, or set `XLA_PYTHON_CLIENT_PREALLOCATE=false` yourself. |
| A log or output missing on Drive after a laptop run | It was written outside `md-output/`, or the run was started directly in WSL. Look in `~/gomd_run`. |

Configuration errors stop the driver with a message on stderr. Keep the console output: the log file
does not contain these messages.

---

## Environment variables

| Variable | Set by | Effect |
|---|---|---|
| `XLA_PYTHON_CLIENT_PREALLOCATE=false` | `tools/wsl_run.sh`; `main_scan` itself when `--mlip` is on; Colab cell 6 with an MLIP | JAX allocates GPU memory on demand instead of reserving 75 % of it |
| `JAX_PLATFORMS=cpu` | `--cpu` (`main_scan`, `profile_step`); `selftest` unless `--gpu` | CPU backend |
| `PYTHONUNBUFFERED=1` | `tools/wsl_run.sh`, the Colab cells | output appears line by line |
| `GOMD_WSL_DISTRO` | you | WSL distribution for `tools/wsl_run.sh` (default `Ubuntu`) |
| `GOMD_GPU_PAIR=0` | you | disables the GPU pair builder of the reference setup (on by default when cupy is available) |
| `GOMD_GPU_PAIR_VERIFY=1` | you | cross-checks that builder against the CPU path |
| `HF_TOKEN` | Colab cell 5 (from the secret), or your shell | Hugging Face access for UMA |
| `FAIRCHEM_CACHE_DIR` | Colab cell 5 when `UMA_CACHE_ON_DRIVE` is set | where the UMA model is cached |

---

## See also

- [README](../README.md): features, quick start and performance at a glance
- [Inputs and outputs](inputs-and-outputs.md): input files, the included systems, restarts, the log
  and every output file
- [MD engine](md-engine.md): the driver and its general options
- [Constant potential](constant-potential.md): electrode runs and the production workflow (Colab
  cell 12)
- [MLIP](mlip.md): UMA, the separate fairchem environment, `gomd.mlip_md`
- [Testing and performance](testing-and-performance.md): self-test, profiler, measured timings
- History: [GOMD_DOCUMENTATION.md §8](../GOMD_DOCUMENTATION.md) (how to run) and §7 (performance
  history)
