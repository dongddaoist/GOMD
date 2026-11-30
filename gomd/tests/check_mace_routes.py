#!/usr/bin/env python
"""
MACE backend of the MLIP server, checked against mace's own code paths:
  1. the GPU neighbor list (server.gpu_neighborhood) = mace's CPU list (get_neighborhood):
     the same edges and shifts, on the input (a cluster) and on random points in a periodic
     box (minimum image, no model needed);
  2. the default route (raw model, GPU neighbor list) against "+cpunl" (raw model, mace's CPU
     list) and "+ase" (mace's ASE calculator), on the same configurations: energies and forces.

Run with the Python of an environment that has mace-torch (the `mlip` env), from the GOMD
root:
    ~/micromamba/envs/mlip/bin/python -m gomd.tests.check_mace_routes \
        --input md-input2/sphere_2000.xyz --model mp:medium-mpa-0 --settings cueq-fp64

In fp64 the routes should agree to rounding (the lists may give the edges in a different
order). Measured 2026-11-29, MACE-MPA-0 medium, cueq-fp64, RTX 5070 Laptop, 2,002-atom
cluster, default route vs ASE: energies 1e-12 relative, forces 1.3e-8 of their rms.
Use only the 2,002-atom cluster on the 8 GB laptop GPU (the 7,400-atom box does not fit).
"""
from __future__ import annotations
import argparse
import types

import numpy as np


def edge_set(ei, shifts, box=None):
    """{(i, j, Sx, Sy, Sz)} with integer image shifts S (0 for a cluster)."""
    ei = np.asarray(ei)
    shifts = np.asarray(shifts, dtype=float)
    S = np.rint(shifts / box).astype(np.int64) if box is not None else np.zeros_like(shifts, dtype=np.int64)
    return set(zip(ei[0].tolist(), ei[1].tolist(), *S.T.tolist()))


def check_lists(x, rmax, pbc, box, label, torch, gpu_neighborhood, get_neighborhood):
    cell = np.diag(box) if pbc else np.identity(3)
    ei_c, sh_c, _, _ = get_neighborhood(x, rmax, [pbc] * 3, cell)
    xt = torch.tensor(x, dtype=torch.float64, device='cuda')
    ei_g, sh_g = gpu_neighborhood(xt, rmax, pbc, box if pbc else None)
    a = edge_set(ei_c, sh_c, box if pbc else None)
    b = edge_set(ei_g.cpu().numpy(), sh_g.cpu().numpy(), box if pbc else None)
    ok = a == b
    print(f"neighbor list, {label}: mace CPU {len(a)} edges, GPU {len(b)} edges, "
          f"only CPU {len(a - b)}, only GPU {len(b - a)} -> {'same' if ok else 'DIFFERENT'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--input', default='md-input2/sphere_2000.xyz')
    ap.add_argument('--model', default='mp:medium-mpa-0')
    ap.add_argument('--settings', default='cueq-fp64',
                    help='base setting; +cpunl and +ase are added for the references')
    ap.add_argument('--frames', type=int, default=3, help='configurations: the input, then random displacements')
    ap.add_argument('--tol', type=float, default=1e-6,
                    help='pass: max |dF| / rms F. Measured in cueq-fp64 on the 2,002-atom cluster: '
                         '1.3e-8 (energies 1e-12), rounding in the backward pass with the edges in '
                         'a different order (2026-11-29); a wrong input dict gives O(1)')
    args = ap.parse_args()

    import torch
    if torch.cuda.is_available():                # fail rather than spill into system memory
        torch.cuda.set_per_process_memory_fraction(0.85)
    from mace.data.neighborhood import get_neighborhood
    from gomd.io.xyz import read_extxyz
    from gomd.mlip.server import MACEBackend, gpu_neighborhood
    S = read_extxyz(args.input)
    x0 = np.asarray(S['x'], dtype=float)
    pbc = bool(S.get('pbc', True))
    box = np.asarray(S['box'], dtype=float)
    rmax = 6.0
    ok = True

    # 1. neighbor lists
    if torch.cuda.is_available():
        ok &= check_lists(x0, rmax, pbc, box, f"{args.input} ({'periodic' if pbc else 'cluster'})",
                          torch, gpu_neighborhood, get_neighborhood)
        rng = np.random.default_rng(1)
        L = np.array([28.0, 28.0, 28.0])         # 2,000 points at ~0.09 / A^3, a liquid's density
        xr = rng.uniform(0.0, 1.0, (2000, 3)) * L
        ok &= check_lists(xr, rmax, True, L, "2,000 random points, periodic 28 A box",
                          torch, gpu_neighborhood, get_neighborhood)
        xr[:50] += L                             # some points outside the box: wrapped by the image
        ok &= check_lists(xr, rmax, True, L, "the same with 50 points one box length outside",
                          torch, gpu_neighborhood, get_neighborhood)

    # 2. routes
    kw = dict(numbers=np.asarray(S['numbers']), cell=box, pbc=pbc, charge=0, spin=1, pos=x0)
    mk = lambda s: MACEBackend(types.SimpleNamespace(device='auto', settings=s, model=args.model), **kw)
    routes = {'default': mk(args.settings), 'cpunl': mk(args.settings + '+cpunl'),
              'ase': mk(args.settings + '+ase')}
    print(f"default route neighbor list: {routes['default'].info['neighbor_list']}")
    rng = np.random.default_rng(0)
    worst = {k: 0.0 for k in ('cpunl', 'ase')}
    for k in range(args.frames):
        x = x0 if k == 0 else x0 + 0.05 * rng.standard_normal(x0.shape)
        e1, f1 = routes['default'].evaluate(x)
        for name in ('cpunl', 'ase'):
            e2, f2 = routes[name].evaluate(x)
            rms = float(np.sqrt(np.mean(f2 * f2)))
            df = float(np.abs(f1 - f2).max())
            worst[name] = max(worst[name], df / rms)
            print(f"frame {k}: default vs {name:5s}: E {e1:.10f} / {e2:.10f} eV, dE {e1 - e2:+.2e} eV "
                  f"({(e1 - e2) / abs(e2):+.1e} rel); max |dF| {df:.2e} eV/A (rms F {rms:.3f})")
    for name, w in worst.items():
        ok &= w <= args.tol
        print(f"default vs {name}: max |dF| / rms F = {w:.1e} (tol {args.tol:g})")
    print(f"=== MACE routes and neighbor lists ({args.model}, {args.settings}, "
          f"{'periodic' if pbc else 'cluster'}): {'PASS' if ok else 'FAIL'} ===")
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
