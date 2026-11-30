#!/usr/bin/env python
"""
Where a MACE evaluation's time goes, on one configuration (mlip env):
  - mace's CPU neighbor list (mace.data.neighborhood.get_neighborhood, as OpenMM-ML calls it)
  - the model itself, energy + forces, called with a prepared input dict (OpenMM-ML's path)
  - the whole ASE MACECalculator call (GOMD's MLIP server path: neighbor list, AtomicData,
    batching, model, copies back)

    python mace_breakdown.py ~/gomd_run/md-input2/sphere_2000.xyz --model mp:medium-mpa-0 --cueq
"""
from __future__ import annotations
import argparse
import os
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('xyz')
    ap.add_argument('--model', default='mp:medium-mpa-0')
    ap.add_argument('--cueq', action='store_true')
    ap.add_argument('--dtype', choices=['float32', 'float64'], default='float32')
    ap.add_argument('--reps', type=int, default=10, help='calls per stage and round')
    ap.add_argument('--rounds', type=int, default=4, help='interleaved rounds; the fastest is kept')
    ap.add_argument('--gomd-root', default='~/gomd_run')
    ap.add_argument('--mem-fraction', type=float, default=0.85,
                    help="cap on PyTorch's share of the GPU memory (no spills into system memory)")
    args = ap.parse_args()

    import torch
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
    from ase import Atoms
    from mace import calculators as mc
    from mace.data.neighborhood import get_neighborhood
    sys.path.insert(0, os.path.abspath(os.path.expanduser(args.gomd_root)))
    from gomd.io.xyz import read_extxyz

    S = read_extxyz(args.xyz)
    pbc = bool(S.get('pbc', True))
    x = np.asarray(S['x'], dtype=float)
    box = np.asarray(S['box'], dtype=float)
    kind, _, name = args.model.partition(':')
    fn = {'mp': mc.mace_mp, 'off': mc.mace_off, 'omol': mc.mace_omol}[kind]
    calc = fn(model=name, device='cuda', default_dtype=args.dtype, enable_cueq=args.cueq)
    at = Atoms(numbers=S['numbers'], positions=x, cell=np.diag(box), pbc=pbc)
    at.info.update(charge=0, spin=1)
    at.calc = calc
    model = calc.models[0]
    rmax = float(model.r_max)
    sync = torch.cuda.synchronize

    peaks = {}

    def timeit(f, reps, label):
        torch.cuda.reset_peak_memory_stats()
        f(); sync()
        t = time.perf_counter()
        for _ in range(reps):
            f()
        sync()
        peaks[label] = max(peaks.get(label, 0.0), torch.cuda.max_memory_allocated() / 2**30)
        return (time.perf_counter() - t) / reps * 1e3

    rng = np.random.default_rng(0)

    def ase_call():
        at.set_positions(x + 1e-4 * rng.standard_normal(x.shape), apply_constraint=False)
        at.get_potential_energy(); at.get_forces()

    cell = np.diag(box) if pbc else np.identity(3)
    nl = lambda: get_neighborhood(x, rmax, [pbc] * 3, cell)
    ei, shifts, _, _ = nl()
    dt = torch.float32 if args.dtype == 'float32' else torch.float64
    from mace.tools import utils, to_one_hot, atomic_numbers_to_indices
    zt = utils.AtomicNumberTable([int(z) for z in model.atomic_numbers])
    na = to_one_hot(torch.tensor(atomic_numbers_to_indices(S['numbers'], z_table=zt),
                                 dtype=torch.long, device='cuda').unsqueeze(-1), num_classes=len(zt)).to(dt)
    n = x.shape[0]
    d = {'ptr': torch.tensor([0, n], device='cuda'), 'node_attrs': na,
         'batch': torch.zeros(n, dtype=torch.long, device='cuda'),
         'pbc': torch.tensor([pbc] * 3, device='cuda'),
         'positions': torch.tensor(x, dtype=dt, device='cuda'),
         'edge_index': torch.tensor(ei, dtype=torch.long, device='cuda'),
         'shifts': torch.tensor(shifts, dtype=dt, device='cuda'),
         'cell': torch.tensor(cell, dtype=dt, device='cuda'),
         'total_charge': torch.zeros(1, dtype=dt, device='cuda'),
         'total_spin': torch.ones(1, dtype=dt, device='cuda')}

    def model_call():
        out = model(d, compute_force=True)
        out['forces'].detach().cpu().numpy()

    # The laptop GPU's clock changes during a run, so the stages are interleaved over
    # --rounds rounds and each stage's fastest round is reported.
    best = {}
    for _ in range(args.rounds):
        calc.compute_stress = False          # what GOMD's server sets
        for label, f in (('nl', nl), ('model', model_call), ('ase', ase_call)):
            best[label] = min(best.get(label, 1e9), timeit(f, args.reps, label))
        calc.compute_stress = True           # MACECalculator's default
        best['ase+stress'] = min(best.get('ase+stress', 1e9), timeit(ase_call, args.reps, 'ase+stress'))
    t_nl, t_model, t_ase, t_ase_s = best['nl'], best['model'], best['ase'], best['ase+stress']
    print(f"# {n} atoms, {'periodic' if pbc else 'cluster'}, {ei.shape[1]} directed edges within "
          f"{rmax} A; model {args.model} {args.dtype}{' cueq' if args.cueq else ''}; peak GPU "
          f"memory (GiB): model {peaks['model']:.2f}, ASE {peaks['ase']:.2f}, ASE with stress "
          f"{peaks['ase+stress']:.2f}")
    print(f"=== breakdown (ms): neighbor list on CPU {t_nl:.1f}; model (energy + forces, prepared "
          f"input) {t_model:.1f}; whole ASE calculator call {t_ase:.1f} without stress, "
          f"{t_ase_s:.1f} with (its default); ASE data handling {t_ase - t_nl - t_model:.1f} ===")


if __name__ == '__main__':
    main()
