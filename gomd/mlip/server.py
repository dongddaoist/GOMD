#!/usr/bin/env python
"""
GOMD MLIP server: evaluates an ML potential for the GOMD driver.

Runs as its own process, started by gomd/mlip/client.py, so the MLIP stack
(PyTorch, fairchem) never shares a Python process with JAX: separate CUDA
contexts, separate GPU memory pools, and it can live in a separate virtual
environment (fairchem pins its own torch and numpy). This file imports
nothing from gomd and needs only numpy (plus fairchem + ase for UMA).

Protocol over stdin/stdout, every message = header + blob:
    uint64 little-endian length, UTF-8 JSON header,
    uint64 little-endian length, raw bytes
  client -> server
    {"cmd": "init", "numbers": [...], "cell": [a, b, c], "pbc": true,
     "charge": 0, "spin": 1}                    blob: positions float64 (n, 3)
    {"cmd": "eval"}                             blob: positions float64 (n, 3)
    {"cmd": "quit"}
  server -> client
    {"ok": true, "info": {...}}                 reply to init
    {"ok": true, "energy": E, "ms": t}          blob: forces float64 (n, 3)
                                                t: the backend's own time, ms
    {"ok": false, "error": "...", "traceback": "..."}
Units are the model's: Angstrom, eV, eV/Angstrom.

Backends
  uma   fairchem UMA through FAIRChemCalculator (needs fairchem-core, and a
        Hugging Face token with access to facebook/UMA)
  mace  MACE through mace-torch's ASE calculators (public weights, no login)
  mock  a harmonic elastic network over the bonded pairs of the first
        configuration (numpy only) — a conservative stand-in for testing the
        GOMD <-> MLIP path without fairchem
"""
from __future__ import annotations
import argparse
import atexit
import json
import os
import struct
import sys
import time
import traceback

import numpy as np


# ---------------------------------------------------------------- protocol
def _read_exact(f, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            raise EOFError
        buf += chunk
    return bytes(buf)


def read_msg(f):
    (lh,) = struct.unpack('<Q', _read_exact(f, 8))
    header = json.loads(_read_exact(f, lh).decode())
    (lb,) = struct.unpack('<Q', _read_exact(f, 8))
    blob = _read_exact(f, lb) if lb else b''
    return header, blob


def write_msg(f, header, blob=b''):
    h = json.dumps(header).encode()
    f.write(struct.pack('<Q', len(h)) + h + struct.pack('<Q', len(blob)))
    if blob:
        f.write(blob)
    f.flush()


# ---------------------------------------------------------------- backends
class UMABackend:
    def __init__(self, args, numbers, cell, pbc, charge, spin, pos):
        import torch
        from ase import Atoms
        from fairchem.core import pretrained_mlip, FAIRChemCalculator
        import fairchem.core as fc
        device = args.device
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        t0 = time.time()
        settings = args.settings
        if settings in LOWMEM_SETTINGS:
            # fairchem's presets turn activation checkpointing off ("default" = nitro,
            # "high-precision"); for ~10^4 atoms it is what fits the GPU. MOLE merging
            # is valid here (fixed composition, task, charge, spin over the run).
            # float64 avoids the fp32 resolution of an absolute energy of ~1e8 kcal/mol.
            from fairchem.core.units.mlip_unit.api.inference import InferenceSettings
            kw = dict(tf32=False, activation_checkpointing=True, merge_mole=True, compile=False)
            if settings == 'lowmem-fp64':
                kw['base_precision_dtype'] = torch.float64
            settings = InferenceSettings(**kw)
        predictor = pretrained_mlip.get_predict_unit(
            args.model, inference_settings=settings, device=device)
        self.calc = FAIRChemCalculator(predictor, task_name=args.task)
        self.atoms = Atoms(numbers=numbers, positions=pos,
                           cell=np.diag(cell) if np.ndim(cell) == 1 else cell, pbc=pbc)
        self.atoms.info['charge'] = int(charge)
        self.atoms.info['spin'] = int(spin)
        self.atoms.calc = self.calc
        gpu = torch.cuda.get_device_name(0) if device == 'cuda' else ''
        self.info = {'backend': 'uma', 'model': args.model, 'task': args.task,
                     'settings': args.settings, 'device': device, 'gpu': gpu,
                     'fairchem': getattr(fc, '__version__', ''),
                     'torch': torch.__version__, 'load_s': round(time.time() - t0, 1)}

    def evaluate(self, pos):
        self.atoms.set_positions(pos, apply_constraint=False)
        e = float(self.atoms.get_potential_energy())
        f = np.asarray(self.atoms.get_forces(), dtype=np.float64)
        return e, f


def gpu_neighborhood(x, rmax, pbc, box=None, chunk=2048):
    """All pairs closer than rmax, on the device of x (a torch tensor, (n, 3), float64).

    Returns (edge_index (2, E) long, shifts (E, 3)) in mace's convention: sender i =
    edge_index[0], receiver j = edge_index[1], edge vector x[j] - x[i] + shift. Brute force
    over row chunks (n^2 pairs: 4M for 2,002 atoms, well under a millisecond on the GPU).
    Periodic boxes must be orthorhombic with every length >= 2 rmax (one image per pair,
    the minimum image); gpu_neighborhood_ok() says whether a box qualifies.
    """
    import torch
    n = x.shape[0]
    r2 = rmax * rmax
    L = torch.as_tensor(box, dtype=x.dtype, device=x.device) if pbc else None
    snd, rcv, sh = [], [], []
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d = x[None, :, :] - x[s:e, None, :]                 # (c, n, 3): x_j - x_i, i = sender
        if pbc:
            shift = -torch.round(d / L) * L
            d = d + shift
        m = (d * d).sum(-1) < r2
        rows = torch.arange(s, e, device=x.device)
        m[rows - s, rows] = False                           # no self edges
        ci, j = m.nonzero(as_tuple=True)
        snd.append(ci + s)
        rcv.append(j)
        if pbc:
            sh.append(shift[ci, j])
    ei = torch.stack((torch.cat(snd), torch.cat(rcv)))
    shifts = torch.cat(sh) if pbc else torch.zeros((ei.shape[1], 3), dtype=x.dtype, device=x.device)
    return ei, shifts


def gpu_neighborhood_ok(pbc, cell, rmax):
    """The GPU list handles clusters, and orthorhombic boxes with every length >= 2 rmax."""
    if not pbc:
        return True
    cell = np.asarray(cell, dtype=float)
    return (np.allclose(cell, np.diag(np.diag(cell))) and bool(np.all(np.diag(cell) >= 2 * rmax)))


class MACEBackend:
    """MACE through mace-torch. No login: the weights are public.

    --model  mp:<name>    MACE-MP foundation models (mp:small, mp:medium, mp:medium-mpa-0, ...)
             off:<size>   MACE-OFF organic models (no Li)
             omol:<name>  MACE-OMOL (trained on OMol25, the data of UMA's omol task)
             a path       a .model file
    --settings  default (float32), fp64, cueq (float32 + cuEquivariance kernels, if installed),
                cueq-fp64; then optionally "+cpunl" (mace's CPU neighbor list instead of the
                GPU one) or "+ase" (mace's ASE calculator, which also uses the CPU list), for
                checking. Without cuEquivariance, e3nn's tensor products keep large per-edge
                tensors: MACE-MPA-0 medium on 2,002 atoms (105k edges) needs more than 8 GB.

    The default path calls the model directly on a prepared input dict, as OpenMM-ML does,
    with the neighbor list built on the GPU (gpu_neighborhood) when the device is CUDA and
    the cell qualifies; otherwise mace's own CPU list (get_neighborhood), as OpenMM-ML 1.7
    always does. The ASE calculator rebuilds AtomicData and a Batch on every call:
    MACE-MPA-0 medium on the 2,002-atom cluster takes 95.5 ms/step that way against
    90.3-93.2 direct with the CPU list (RTX 5070 Laptop, 2026-11-29). The routes agree to
    1e-12 in energy (gomd/tests/check_mace_routes.py).
    """

    def __init__(self, args, numbers, cell, pbc, charge, spin, pos):
        import torch
        import mace
        from mace.calculators import foundations_models as fm
        base, *opts = args.settings.split('+')
        if base not in MACE_SETTINGS or not set(opts) <= {'ase', 'cpunl'} or len(opts) > 1:
            raise ValueError(f"MACE --settings must be one of {', '.join(MACE_SETTINGS)}, "
                             f"optionally with +cpunl or +ase, not {args.settings!r}")
        route = 'ase' if 'ase' in opts else ''
        device = args.device
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        fp64 = base.endswith('fp64')
        cueq = base.startswith('cueq')
        t0 = time.time()
        model = args.model
        kind, _, name = model.partition(':') if ':' in model else ('', '', model)
        loaders = {'mp': fm.mace_mp, 'off': fm.mace_off, 'omol': fm.mace_omol}
        if kind not in loaders and not os.path.exists(model):
            raise ValueError(f"MACE --model {model!r}: use mp:<name>, off:<size>, omol:<name> "
                             f"or a path to a .model file")
        cell = np.diag(cell) if np.ndim(cell) == 1 else np.asarray(cell, dtype=float)
        self.route = route or 'direct'
        if self.route == 'ase':
            from ase import Atoms
            # compute_stress: MACECalculator's default is True; GOMD never asks for a stress
            kw = dict(device=device, compute_stress=False, enable_cueq=cueq,
                      default_dtype='float64' if fp64 else 'float32')
            from mace import calculators as mc
            self.calc = (loaders[kind](model=name, **kw) if kind in loaders
                         else mc.MACECalculator(model_paths=model, **kw))
            self.atoms = Atoms(numbers=numbers, positions=pos, cell=cell, pbc=pbc)
            # MACE-OMOL reads the total charge and spin multiplicity from atoms.info
            self.atoms.info.update(charge=int(charge), spin=int(spin))
            self.atoms.calc = self.calc
        else:
            from mace.tools import utils, to_one_hot, atomic_numbers_to_indices
            from mace.data.neighborhood import get_neighborhood
            dtype = torch.float64 if fp64 else torch.float32
            m = (loaders[kind](model=name, device=device, return_raw_model=True)
                 if kind in loaders else torch.load(model, map_location=device, weights_only=False))
            m = m.to(dtype)
            if cueq:
                from mace.cli.convert_e3nn_cueq import run as e3nn_to_cueq
                m = e3nn_to_cueq(m, device=device)
            m = m.to(device).eval()
            for p in m.parameters():
                p.requires_grad_(False)
            zt = utils.AtomicNumberTable([int(z) for z in m.atomic_numbers])
            idx = atomic_numbers_to_indices(np.asarray(numbers), z_table=zt)
            na = to_one_hot(torch.tensor(idx, dtype=torch.long, device=device).unsqueeze(-1),
                            num_classes=len(zt)).to(dtype)
            n = len(numbers)
            self.torch, self.model, self.dtype, self.device = torch, m, dtype, device
            self.neighborhood = get_neighborhood
            self.rmax = float(m.r_max)
            self.pbc = bool(pbc)
            # a cluster: mace builds its own frame; OpenMM-ML passes the identity the same way
            self.cell = cell if self.pbc else np.identity(3)
            self.gpu_nl = (device == 'cuda' and 'cpunl' not in opts
                           and gpu_neighborhood_ok(self.pbc, cell, self.rmax))
            self.box = np.diag(cell).copy() if self.pbc else None
            t = lambda a, dt=dtype: torch.tensor(a, dtype=dt, device=device)
            self.base = {'ptr': torch.tensor([0, n], dtype=torch.long, device=device),
                         'node_attrs': na,
                         'batch': torch.zeros(n, dtype=torch.long, device=device),
                         'pbc': torch.tensor([self.pbc] * 3, dtype=torch.bool, device=device),
                         'cell': t(self.cell),
                         'total_charge': t([float(charge)]),
                         'total_spin': t([float(spin)])}
        gpu = torch.cuda.get_device_name(0) if device == 'cuda' else ''
        self.info = {'backend': 'mace', 'model': model, 'settings': args.settings,
                     'route': self.route, 'device': device, 'gpu': gpu,
                     'neighbor_list': ('gpu' if getattr(self, 'gpu_nl', False) else 'cpu (mace)'),
                     'mace': getattr(mace, '__version__', ''), 'torch': torch.__version__,
                     'load_s': round(time.time() - t0, 1)}

    def evaluate(self, pos):
        if self.route == 'ase':
            self.atoms.set_positions(pos, apply_constraint=False)
            e = float(self.atoms.get_potential_energy())
            f = np.asarray(self.atoms.get_forces(), dtype=np.float64)
            return e, f
        torch = self.torch
        pos = np.asarray(pos, dtype=np.float64)
        d = dict(self.base)
        if self.gpu_nl:
            x = torch.tensor(pos, dtype=torch.float64, device=self.device)
            ei, shifts = gpu_neighborhood(x, self.rmax, self.pbc, self.box)
            d['positions'] = x.to(self.dtype)
            d['edge_index'] = ei
            d['shifts'] = shifts.to(self.dtype)
        else:
            ei, shifts, _, _ = self.neighborhood(pos, self.rmax, [self.pbc] * 3, self.cell)
            d['positions'] = torch.tensor(pos, dtype=self.dtype, device=self.device)
            d['edge_index'] = torch.tensor(ei, dtype=torch.long, device=self.device)
            d['shifts'] = torch.tensor(shifts, dtype=self.dtype, device=self.device)
        out = self.model(d, compute_force=True)
        e = float(out['energy'].detach())                  # eV, with the atomic reference energies
        f = out['forces'].detach().to(torch.float64).cpu().numpy()
        return e, f


class MockBackend:
    """E = sum_bonds k/2 (r - r0)^2 over pairs closer than rbond in the first frame."""

    def __init__(self, args, numbers, cell, pbc, charge, spin, pos):
        self.box = np.asarray(cell, dtype=float).reshape(-1)[:3] if np.ndim(cell) == 1 \
            else np.diag(np.asarray(cell, dtype=float))
        self.pbc = bool(pbc)                           # no minimum image for a cluster
        self.k = float(args.mock_k)
        pos = np.asarray(pos, dtype=float)
        n = pos.shape[0]
        ii, jj = [], []
        for s in range(0, n, 256):                     # chunked all-pairs, once
            d = pos[s:s + 256, None, :] - pos[None, :, :]
            if self.pbc:
                d -= self.box * np.round(d / self.box)
            r2 = np.einsum('abk,abk->ab', d, d)
            a, b = np.nonzero(r2 < args.mock_rbond ** 2)
            a = a + s
            keep = a < b
            ii.append(a[keep]); jj.append(b[keep])
        self.i = np.concatenate(ii); self.j = np.concatenate(jj)
        self.r0 = self._dist(pos)[1]
        self.info = {'backend': 'mock', 'pairs': int(self.i.size), 'k_eV_A2': self.k,
                     'rbond_A': float(args.mock_rbond), 'pbc': self.pbc}

    def _dist(self, pos):
        d = pos[self.i] - pos[self.j]
        if self.pbc:
            d -= self.box * np.round(d / self.box)
        return d, np.sqrt(np.einsum('ak,ak->a', d, d))

    def evaluate(self, pos):
        d, r = self._dist(np.asarray(pos, dtype=float))
        dr = r - self.r0
        e = 0.5 * self.k * float(np.sum(dr * dr))
        g = (self.k * dr / r)[:, None] * d             # dE/dx_i for each pair
        f = np.zeros_like(pos, dtype=float)
        np.add.at(f, self.i, -g)
        np.add.at(f, self.j, g)
        return e, f


BACKENDS = {'uma': UMABackend, 'mace': MACEBackend, 'mock': MockBackend}
# --settings values built here (fairchem InferenceSettings); anything else is passed to
# fairchem as a preset name ("default" = nitro, "high-precision", "batch", ...)
LOWMEM_SETTINGS = ('lowmem', 'lowmem-fp64')
MACE_SETTINGS = ('default', 'fp64', 'cueq', 'cueq-fp64')


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--backend', choices=sorted(BACKENDS), required=True)
    ap.add_argument('--model', default='uma-s-1p2p1',
                    help='uma: fairchem model name; mace: mp:<name>, off:<size>, omol:<name> or a path')
    ap.add_argument('--task', default='omol')
    ap.add_argument('--settings', default='default')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--mock-k', type=float, default=10.0, help='eV/A^2')
    ap.add_argument('--mock-rbond', type=float, default=1.9, help='A')
    args = ap.parse_args()

    # The server never plots. Jupyter / Colab export MPLBACKEND=module://matplotlib_inline...
    # to child processes; the MLIP environment lacks that package, so the first
    # `import matplotlib.pyplot` (fairchem's UMA backbone does one) fails. Use Agg.
    os.environ['MPLBACKEND'] = 'Agg'
    # Large systems run UMA close to the GPU's memory (7,400 atoms on a 40 GB A100:
    # 37 GB in use, a 2.75 GB request failing with 3 GB reserved but fragmented).
    # Expandable segments let PyTorch grow allocations instead of fragmenting.
    # Read when CUDA initialises, i.e. before the backend imports torch.
    # Keep them under WSL too. There the Windows driver lets ordinary allocations overflow
    # into shared system memory, and expandable ones fail with "CUDA driver error: out of
    # memory" instead. Fail is what we want: on the 8 GB laptop GPU, MACE runs that
    # overflowed (the 7,400-atom box, 8.2 GiB) twice took the host down with bugcheck
    # 0x20001 (HYPERVISOR_ERROR), each time when OpenMM-ML started such a run (2026-11-29).
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

    # Keep the protocol channel clean: anything a library prints to stdout
    # (fd 1) goes to stderr instead.
    proto_in = os.fdopen(os.dup(0), 'rb', buffering=0)
    proto_out = os.fdopen(os.dup(1), 'wb')
    atexit.register(proto_out.close)
    atexit.register(proto_in.close)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)

    backend = None
    n = None
    while True:
        try:
            header, blob = read_msg(proto_in)
        except EOFError:
            return 0
        cmd = header.get('cmd')
        try:
            if cmd == 'quit':
                write_msg(proto_out, {'ok': True})
                return 0
            if cmd == 'init':
                numbers = np.asarray(header['numbers'], dtype=np.int64)
                n = numbers.size
                pos = np.frombuffer(blob, dtype='<f8').reshape(n, 3)
                backend = BACKENDS[args.backend](
                    args, numbers, np.asarray(header['cell'], dtype=float),
                    bool(header.get('pbc', True)), int(header.get('charge', 0)),
                    int(header.get('spin', 1)), pos)
                write_msg(proto_out, {'ok': True, 'info': backend.info})
            elif cmd == 'eval':
                if backend is None:
                    raise RuntimeError('eval before init')
                pos = np.frombuffer(blob, dtype='<f8').reshape(n, 3)
                t0 = time.perf_counter()
                e, f = backend.evaluate(pos)
                ms = (time.perf_counter() - t0) * 1e3     # the model alone, without the pipe
                f = np.ascontiguousarray(f, dtype='<f8')
                if f.shape != (n, 3):
                    raise RuntimeError(f'forces have shape {f.shape}, expected {(n, 3)}')
                write_msg(proto_out, {'ok': True, 'energy': e, 'ms': ms}, f.tobytes())
            else:
                raise RuntimeError(f'unknown command {cmd!r}')
        except Exception as exc:                         # report, keep serving
            write_msg(proto_out, {'ok': False, 'error': f'{type(exc).__name__}: {exc}',
                                  'traceback': traceback.format_exc()})
            if cmd == 'init':
                return 1


if __name__ == '__main__':
    sys.exit(main())
