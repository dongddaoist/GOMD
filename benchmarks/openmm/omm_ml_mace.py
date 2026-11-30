#!/usr/bin/env python
"""
OpenMM-ML MACE MD timing on a GOMD extended-XYZ system (md-input2/sphere_2000.xyz), for
the MLIP rows of the GOMD vs OpenMM comparison. On the 8 GB laptop GPU do not run it on the
7,400-atom md-input2/system.xyz: MACE needs 8.2 GiB there, and the run spilled into shared
memory and crashed the laptop twice (bugcheck 0x20001). --mem-fraction now stops it first.

Runs in an env with openmm, openmm-torch, openmm-ml, mace-torch (and cuequivariance-torch
for --cueq): the `mlip` env of benchmarks/openmm/README.md.

    python omm_ml_mace.py ~/gomd_run/md-input2/sphere_2000.xyz --model mp:medium-mpa-0 --cueq

The model is built here, the same way GOMD's MLIP server builds it (gomd/mlip/server.py,
MACEBackend): the raw mace-torch model, converted to the run's dtype and, with --cueq, to
cuEquivariance kernels. It is saved once to --model-dir and loaded with
MLPotential('mace', modelPath=...), so OpenMM-ML runs the same weights and kernels as GOMD.

OpenMM-ML 1.7 evaluates MACE in an openmm.PythonForce: every step the positions come to
the host, mace builds the neighbor list on the CPU, and the model runs on the GPU. The
script also times that callback, so the step splits into callback and the rest.

Prints the total energy (returnEnergyType='energy', including the atomic reference
energies, as GOMD reports it) and the rms force at the start, in kcal/mol, to compare with
the first lines of a `gomd.mlip_md` log on the same file and model.
"""
from __future__ import annotations
import argparse
import os
import time

import numpy as np

KJ_PER_KCAL = 4.184


def build_model(spec, dtype, cueq, device, model_dir):
    import torch
    from mace.calculators import foundations_models as fm
    kind, _, name = spec.partition(':')
    tag = f"{kind}_{name}".replace('/', '_').replace(':', '_')
    path = os.path.join(model_dir, f"{tag}_{dtype}{'_cueq' if cueq else ''}.model")
    if os.path.exists(path):
        return path
    fn = {'mp': fm.mace_mp, 'off': fm.mace_off, 'omol': fm.mace_omol}[kind]
    model = fn(model=name, device=device, return_raw_model=True)
    model = model.to(torch.float32 if dtype == 'float32' else torch.float64)
    if cueq:
        from mace.cli.convert_e3nn_cueq import run as e3nn_to_cueq
        model = e3nn_to_cueq(model, device=device)
    model = model.to(device)
    os.makedirs(model_dir, exist_ok=True)
    torch.save(model, path)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('xyz')
    ap.add_argument('--model', default='mp:medium-mpa-0', help='mp:<name>, off:<size>, omol:<name>')
    ap.add_argument('--dtype', choices=['float32', 'float64'], default='float32')
    ap.add_argument('--cueq', action='store_true', help='cuEquivariance kernels (as GOMD --mlip-settings cueq)')
    ap.add_argument('--model-dir', default=os.path.expanduser('~/mlip_bench/models'))
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--dt', type=float, default=0.5, help='fs')
    ap.add_argument('--platform', default='CUDA')
    ap.add_argument('--charge', type=int, default=0)
    ap.add_argument('--multiplicity', type=int, default=1)
    ap.add_argument('--gomd-root', default='~/gomd_run', help='GOMD checkout (for its XYZ reader)')
    ap.add_argument('--mem-fraction', type=float, default=0.85,
                    help="cap on PyTorch's share of the GPU memory, so a model that does not fit "
                         "fails with out of memory instead of spilling into shared system memory "
                         "(under WSL such spills crashed the laptop twice)")
    args = ap.parse_args()

    import sys
    import torch
    import openmm
    import openmm.app as app
    import openmm.unit as u
    from openmmml import MLPotential
    import openmmml.models.macepotential as mp
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
    sys.path.insert(0, os.path.abspath(os.path.expanduser(args.gomd_root)))
    from gomd.io.xyz import read_extxyz        # numpy only; velocities in m/s

    S = read_extxyz(args.xyz)
    numbers = np.asarray(S['numbers'])
    n = numbers.size
    pbc = bool(S.get('pbc', True))
    top = app.Topology()
    res = top.addResidue('SYS', top.addChain())
    for z in numbers:
        el = app.Element.getByAtomicNumber(int(z))
        top.addAtom(el.symbol, el, res)
    if pbc:
        L = np.asarray(S['box'], dtype=float) * 0.1
        top.setPeriodicBoxVectors([openmm.Vec3(L[0], 0, 0), openmm.Vec3(0, L[1], 0),
                                   openmm.Vec3(0, 0, L[2])] * u.nanometer)

    t0 = time.time()
    path = build_model(args.model, args.dtype, args.cueq, 'cuda', args.model_dir)
    calls = {'n': 0, 's': 0.0}
    inner = mp._computeMACE

    def timed(*a, **k):                      # the PythonForce callback, timed
        t = time.perf_counter()
        out = inner(*a, **k)
        calls['s'] += time.perf_counter() - t
        calls['n'] += 1
        return out

    mp._computeMACE = timed                  # picked up by createSystem's partial()
    system = MLPotential('mace', modelPath=path).createSystem(
        top, returnEnergyType='energy', charge=args.charge, multiplicity=args.multiplicity)
    m = np.asarray(S['mass'], dtype=float)
    for i in range(n):
        system.setParticleMass(i, float(m[i]))
    integ = openmm.VerletIntegrator(args.dt * u.femtoseconds)
    plat = openmm.Platform.getPlatformByName(args.platform)
    sim = app.Simulation(top, system, integ, plat)
    sim.context.setPositions(np.asarray(S['x'], dtype=float) * 0.1 * u.nanometer)
    if S['v'] is not None:                   # m/s -> nm/ps, total momentum removed as GOMD does
        v = np.asarray(S['v'], dtype=float)
        v = v - (m[:, None] * v).sum(0) / m.sum()
        sim.context.setVelocities(v * 1e-3 * u.nanometer / u.picosecond)
    print(f"# OpenMM {openmm.__version__}, openmm-ml MACE via PythonForce, model {args.model} "
          f"({args.dtype}{', cuEquivariance' if args.cueq else ''}) from {path}; ready in "
          f"{time.time() - t0:.1f} s; torch {torch.__version__}, {torch.cuda.get_device_name(0)}")
    st = sim.context.getState(getEnergy=True, getForces=True)
    pe = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) / KJ_PER_KCAL
    f = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.angstrom) / KJ_PER_KCAL
    print(f"# {n} atoms, {'periodic' if pbc else 'cluster, no PBC'}; initial PE {pe:.4f} kcal/mol, "
          f"|F| rms {np.sqrt(np.mean(f * f)):.3f} kcal/mol/A, sum F {np.abs(f.sum(0)).max():.2e}")

    sim.step(args.warmup)
    sim.context.getState(getEnergy=True)
    calls.update(n=0, s=0.0)
    t = time.perf_counter()
    sim.step(args.steps)
    st = sim.context.getState(getEnergy=True)
    wall = time.perf_counter() - t
    ke = st.getKineticEnergy().value_in_unit(u.kilojoule_per_mole) / KJ_PER_KCAL
    pe = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) / KJ_PER_KCAL
    print(f"# after {args.warmup + args.steps} steps: PE {pe:.4f}  KE {ke:.4f}  TE {pe + ke:.4f} kcal/mol")
    ms = wall / args.steps * 1e3
    cb = calls['s'] / max(calls['n'], 1) * 1e3
    print(f"=== OpenMM-ML MACE: {args.steps} steps at {args.dt} fs: {ms:.1f} ms/step "
          f"({86400e3 / ms * args.dt * 1e-6:.3f} ns/day); MACE callback {cb:.1f} ms x "
          f"{calls['n'] / args.steps:.2f} per step; peak GPU memory "
          f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB ===")


if __name__ == '__main__':
    main()
