# GOMD vs OpenMM on the same GPU

A head-to-head of GOMD and OpenMM 8.6.1 on the RTX 5070 Laptop GPU (8 GB, WSL), on GOMD's own
systems: the bulk `md-input` and the `md-input3` electrode (EDL) cell. Measured 2026-11-29; the
results and their caveats are in [docs/testing-and-performance.md](../../docs/testing-and-performance.md#gomd-against-openmm-on-the-same-gpu).

## Files

| File | Runs in | What it does |
|---|---|---|
| `export_bulk.py` | the `gomd` env | exports a bulk input or restart directory to an `.npz`: positions, masses, charges, vdW tables, exclusions, constraints, bonds, angles, torsions, lone-pair geometry, polarizabilities, and GOMD's own PME energy and forces (fp64, the same grid and order as OpenMM's) |
| `export_edl.py` | the `gomd` env | the same for an electrode slab restart, with the two electrodes (first and last 1,792 atoms of `md-input3`) |
| `omm_port.py` | an `openmm` env | builds the OpenMM system from an export: `check` compares energy and forces with GOMD (Reference platform), `time` runs MD on CUDA and prints ms/step |
| `run_head_to_head.sh` | WSL | the batch that produced the published numbers (paths for this laptop: edit `B`, `G`, the Python paths) |
| `omm_ml_mace.py` | the `mlip` env | MLIP rows: MACE MD in OpenMM-ML (`PythonForce`) on a GOMD extended-XYZ file, with the model built, converted and saved exactly as GOMD's MLIP server uses it; prints the initial energy and forces (to compare with `gomd.mlip_md`), ms/step and the time inside the MACE callback |
| `mace_breakdown.py` | the `mlip` env | one MACE evaluation split into the CPU neighbor list, the model itself and the ASE calculator's data handling |

**The `.npz` exports hold force-field parameters derived from `ff.dat`.** `ff.dat` may not be
distributed, so keep the exports on the machine that made them (here WSL `~/omm_bench/data/`).
Do not commit, upload or share them.

## The port

`omm_port.py` reproduces GOMD's classical model term by term:
- `NonbondedForce` for the charges (PME with GOMD's α and grid, cutoff 12 Å). The charges are
  scaled by √(332.08/332.0637), because the input format's Coulomb constant differs from OpenMM's.
- `CustomNonbondedForce` for A exp(−B r) − C/r⁶ + D/r¹² per vdW type pair (no switch, no tail).
- `HarmonicBondForce` for the bonds that are not constrained, and `HarmonicAngleForce`.
- `PeriodicTorsionForce`, with k = −V_t/2 and phase 0.
- The constraints, and `LocalCoordinatesSite` lone pairs.
- Molecules are made whole first, because OpenMM's bonded terms and virtual sites use no
  minimum image.

On an equilibrated `md-input` state the OpenMM energy is within 0.007 kcal/mol (2e-5) of GOMD's,
and the atom forces agree to 3.5e-4 kcal/mol/Å rms (3e-5 of the rms force).

The polarizable variants are conversions, not the same model:
- `drude`: a Drude particle on every polarizable atom. k = 1000 kcal/mol/Å² and 0.4 amu; Thole
  a = 2.6 on the excluded polarizable pairs only; `DrudeLangevinIntegrator`.
- `amoeba`: `AmoebaMultipoleForce` with the same charges and polarizabilities (no permanent
  dipoles or quadrupoles), mutual induction to 1e-5, and AMOEBA's own Thole damping.
- `--cpm-dv V` (EDL export): `ConstantPotentialForce` with fixed electrodes, the matrix solver,
  Gaussian width 1/η, and ±V/2.

## Reproduce

```bash
# in WSL, gomd env, from the GOMD root (CPU is enough)
JAX_PLATFORMS=cpu python benchmarks/openmm/export_bulk.py md-output/n2_cls_strong_restart ~/omm_bench/data/mdinput_cls.npz
JAX_PLATFORMS=cpu python benchmarks/openmm/export_edl.py md-output/edl_lr_v2_seg001_restart ~/omm_bench/data/edl.npz
# openmm env: micromamba create -n openmm -c conda-forge python=3.12 "openmm>=8.4" cuda-version=12.9 numpy
python benchmarks/openmm/omm_port.py ~/omm_bench/data/mdinput_cls.npz check
python benchmarks/openmm/omm_port.py ~/omm_bench/data/mdinput_cls.npz time cls --steps 4000
```

OpenMM's standard suite comes from `examples/benchmarks/benchmark.py` of the OpenMM repository
(tag 8.6.1), with its PDB inputs.

## MLIP rows (MACE)

The MLIP comparison needs PyTorch, so it runs from a second environment, `mlip` (OpenMM 8.5.2,
openmm-torch, openmm-ml 1.7, PyTorch 2.12.1, mace-torch, cuEquivariance). How it was made is in
[docs/mlip.md](../../docs/mlip.md#setting-up-mace). OpenMM 8.6.1's openmm-torch builds need
CUDA 13, which this driver does not support.

```bash
# GOMD (gomd env drives, the mlip env serves the model)
python -m gomd.mlip_md --input md-input2/sphere_2000.xyz --mlip mace --mlip-model mp:medium-mpa-0 \
    --mlip-settings cueq --mlip-python ~/micromamba/envs/mlip/bin/python --steps 300
# OpenMM-ML, the same weights, dtype and kernels
~/micromamba/envs/mlip/bin/python benchmarks/openmm/omm_ml_mace.py md-input2/sphere_2000.xyz \
    --model mp:medium-mpa-0 --cueq --steps 300 --gomd-root .
~/micromamba/envs/mlip/bin/python benchmarks/openmm/mace_breakdown.py md-input2/sphere_2000.xyz \
    --model mp:medium-mpa-0 --cueq --gomd-root .
```

These use only public inputs (`md-input2` and public MACE weights), so nothing from `ff.dat`
is involved.

- On the 8 GB laptop GPU, use only the 2,002-atom cluster. MACE-MPA-0 medium needs 8.2 GiB on
  the 7,400-atom `md-input2/system.xyz`. Under WSL the excess spilled into shared memory, and two
  such OpenMM-ML runs crashed the laptop (bugcheck 0x20001). Both scripts now cap PyTorch at
  `--mem-fraction` (0.85 of the GPU) so a model that does not fit fails cleanly.
- GOMD's default MACE route builds the neighbor list on the GPU. `--mlip-settings cueq+cpunl`
  uses mace's CPU list instead, which is exactly OpenMM-ML 1.7's path.
- `python -m gomd.tests.check_mace_routes` (mlip env) checks the GPU list against mace's CPU
  list (the same edges), and the default route against `+cpunl` and mace's ASE calculator.
- The results are in [docs/testing-and-performance.md](../../docs/testing-and-performance.md#gomd-against-openmm-on-the-same-gpu).
