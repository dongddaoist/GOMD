"""
io/assembly_loader.py — Extract everything the GOMD engine needs.

The reference setup_system (numpy, one-time) builds spline tables, connectivity,
exclusions, constraints, dummy connectivity, and force-field tables. Rather than
re-port all of that setup, we run it once and extract a flat dict of JAX-ready
arrays. This is the clean numpy->JAX boundary for M2.

Returns a dict `D` with everything compute_all_forces + the integrator need.
All positions are stored (nat,3) row-major (transposed from reference (3,nat)).
"""
from __future__ import annotations
import sys
import os
from pathlib import Path
import numpy as np


def load_m2_system(input_dir, ref_pkg_dir):
    """Run the reference setup and extract JAX-ready arrays.

    Args:
        input_dir: directory with mdrun.params, ff.dat, connectivity.dat, coords.inp.
        ref_pkg_dir: path to the reference Python package (so we can import it).

    Returns:
        dict of numpy arrays (caller converts to jax).
    """
    ref_pkg_dir = os.path.abspath(str(ref_pkg_dir))
    input_dir = os.path.abspath(str(input_dir))
    if ref_pkg_dir not in sys.path:
        sys.path.insert(0, ref_pkg_dir)

    from input_parser import load_simulation
    import main as refmain

    cwd = os.getcwd()
    try:
        os.chdir(input_dir)
        state = load_simulation(input_dir)
        refmain.setup_system(state)
    finally:
        os.chdir(cwd)

    a = state.atoms; ff = state.ff; sp = state.splines
    c = state.constraints; ns = state.neighbors; p = state.params
    nat = a.nat; ndummy = a.ndummy
    atomtype = np.asarray(a.atomtype, dtype=np.int32)

    # ---- positions / velocities / masses ----
    x = np.asarray(a.x).T.copy()                  # (nat,3)
    v = np.asarray(a.v).T.copy() if a.v is not None else np.zeros((nat, 3))
    mass = np.asarray(a.mass).copy()
    massinv = np.asarray(a.massinv).copy()
    ldummy = np.asarray(a.ldummy, dtype=bool).copy()
    box = np.asarray(a.box).copy()

    # ---- charges per atom ----
    q_per_atom = np.asarray(ff.q)[atomtype].astype(np.float64)

    # ---- spline tables (M2.2) ----
    coefft = np.asarray(sp.coefft)
    coeffft = np.asarray(sp.coeffft)
    coeffee = np.asarray(sp.coeffee)
    # Moved-axis copies for the optimized splined-pair kernel: (npiece,ninter,6)
    # so one gather yields all 6 coeffs per pair (was 6 separate gathers).
    coefft_m = np.moveaxis(coefft, 0, -1).copy()
    coeffft_m = np.moveaxis(coeffft, 0, -1).copy()
    zs = np.asarray(sp.zs)
    deltainv = float(sp.deltainv)
    typee = np.asarray(ff.typee, dtype=np.int32)
    rcut = float(p.rcut)

    # ---- bonded connectivity (M2.3) ----
    conn = {
        'bonds': np.asarray(state.connectivity.bonds)[:, :state.connectivity.nbonds].astype(np.int32),
        'bends': np.asarray(state.connectivity.bends)[:, :state.connectivity.nbends].astype(np.int32),
        'torts': np.asarray(state.connectivity.torts)[:, :state.connectivity.ntorts].astype(np.int32),
        # out-of-plane terms (rows 0-3 atoms, 4 type). GOMD does not evaluate them;
        # carried so the driver can refuse a system where they act on mobile atoms
        'deforms': (np.asarray(state.connectivity.deforms)[:, :int(state.connectivity.ndeforms)]
                    .astype(np.int32) if int(getattr(state.connectivity, 'ndeforms', 0) or 0) > 0
                    else np.zeros((8, 0), np.int32)),
    }
    ffb = {
        'stretch': np.asarray(ff.stretch),
        'bend': np.asarray(ff.bend),
        'twist': np.asarray(ff.twist),
        'nprms': np.asarray(ff.nprms, dtype=np.int32),
    }
    max_torsion_terms = int(np.asarray(ff.nprms).max())

    # ---- exclusions (M2.1 + M2.4 correction) ----
    listex = np.asarray(ns.listex); listmex = np.asarray(ns.listmex)
    elec = np.asarray(ff.electrostatic)
    # exclusion set (i<j) for neighbor build
    excl_set = set()
    excl_i = []; excl_j = []; excl_qq = []
    for i in range(nat):
        for k in range(int(listmex[i])):
            j = int(listex[k, i])
            if j == i:
                continue
            lo, hi = (i, j) if i < j else (j, i)
            excl_set.add((lo, hi))
            # directed pairs with qq for the Ewald correction (match reference loop)
            itypee = typee[atomtype[i], atomtype[j]]
            excl_i.append(i); excl_j.append(j); excl_qq.append(elec[itypee, 0])
    excl_i = np.asarray(excl_i, dtype=np.int32)
    excl_j = np.asarray(excl_j, dtype=np.int32)
    excl_qq = np.asarray(excl_qq)

    # ---- Ewald params (M2.4) ----
    alpha = float(p.alphai)
    klimit = (int(p.klimitx), int(p.klimity), int(p.klimitz))

    # ---- constraints (M2.5) ----
    con = {
        'con_i': np.asarray(c.bondcon)[0, :c.nbcon].astype(np.int32),
        'con_j': np.asarray(c.bondcon)[1, :c.nbcon].astype(np.int32),
        'd2': np.asarray(c.d2)[:c.nbcon].copy(),
        'massred': np.asarray(c.massred)[:c.nbcon].copy(),
        'tol': float(c.tol),
        'nbcon': int(c.nbcon),
        'constrain': bool(p.constrain),
    }

    # ---- dummy connectivity (M2.6) ----
    if ndummy > 0 and a.jikdummy is not None:
        jik = np.asarray(a.jikdummy)[:, :ndummy].astype(np.int32)
    else:
        jik = np.zeros((5, 0), dtype=np.int32)
    dummy = {
        'jik': jik,
        'adummy': np.asarray(ff.adummy),
        'bdummy': np.asarray(ff.bdummy),
        'cdummy': np.asarray(ff.cdummy),
        'ndummy': int(ndummy),
    }

    # ---- polarization (M3) ----
    pol_data = None
    if bool(getattr(ff, 'lpolarizable', False)):
        import polarization as _P
        ps = state.pol_state
        if not ps.initialized:
            _P.init_polarization(state)
        el = np.asarray(a.el).copy()
        # directed 1-4 and exclusion pair lists (host-built once)
        ns = state.neighbors
        list14 = getattr(ns, 'list14', None)
        listm14 = getattr(ns, 'listm14', None)
        l14_i, l14_j = [], []
        if list14 is not None and listm14 is not None:
            for iat in range(nat):
                for k in range(int(listm14[iat])):
                    l14_i.append(iat); l14_j.append(int(list14[k, iat]))
        ex_i14, ex_j14 = [], []
        for iat in range(nat):
            for k in range(int(ns.listmex[iat])):
                ex_i14.append(iat); ex_j14.append(int(ns.listex[k, iat]))
        pol_data = {
            'pol': np.asarray(ff.pol).copy(),          # per-type polarizability
            'alpha_atom': np.asarray(ff.pol)[atomtype].astype(np.float64),
            'c1': np.asarray(ps.c1).copy(),
            'ncharge': int(ff.ncharge),
            'arf': float(ps.arf),
            'rtaper': float(p.rtaper), 'ro': float(p.rcut), 'tauden': float(ps.tauden),
            'tolpol': float(p.tolpol),
            'el': el,
            'l14_i': np.asarray(l14_i, dtype=np.int32),
            'l14_j': np.asarray(l14_j, dtype=np.int32),
            'ex_i': np.asarray(ex_i14, dtype=np.int32),
            'ex_j': np.asarray(ex_j14, dtype=np.int32),
            'lredQ_mu14': bool(p.lredQ_mu14),
            'redQmufactor': float(p.redQmufactor),
            'lredonefour': bool(p.lredonefour),
            'redfactor': float(p.redfactor),
            'lpolarizable': True,
        }

    # ---- ensemble / thermostat (mdrun.params + coords.inp restart state) ----
    th = state.thermostat
    nnos = int(p.nnos)
    ensemble = {
        'nve': bool(p.nve), 'nvt': bool(p.nvt), 'npt': bool(p.npt),
        # barostat line of mdrun.params: Pfix (atm, x y z), "Allow Box Rescaling?"
        # flags (read only when NPT is set), OmegaW (1/fs, the reference's MTK
        # barostat frequency), and the 4th flag of line 1 (labelled "Anisotropic")
        'Pfix': np.asarray(p.pfix, dtype=np.float64).copy(),
        'box_rescale': np.asarray(p.box_mult, dtype=bool).copy(),
        'OmegaW': float(p.wfreq), 'flag4': bool(getattr(p, 'lprofile', False)),
        'Tset': float(state.Tset), 'nnos': nnos, 'qfreq': float(p.qfreq),
        'ndof': int(state.ndof), 'natreal': int(a.natreal),
        'multibig': int(getattr(p, 'multibig', 1) or 1),
        'xlogs': np.asarray(th.xlogs, dtype=np.float64)[:nnos].copy(),
        'vlogs': np.asarray(th.vlogs, dtype=np.float64)[:nnos].copy(),
        'glogs': np.asarray(th.glogs, dtype=np.float64)[:nnos].copy(),
    }

    return {
        'nat': nat, 'ndummy': ndummy,
        'ensemble': ensemble,
        'atom_labels': [str(ff.atom_labels[t]) for t in range(len(ff.atom_labels))],
        'x': x, 'v': v, 'mass': mass, 'massinv': massinv,
        'ldummy': ldummy, 'box': box, 'q': q_per_atom, 'atomtype': atomtype,
        # splines
        'coefft': coefft, 'coeffft': coeffft, 'coeffee': coeffee,
        'coefft_m': coefft_m, 'coeffft_m': coeffft_m,
        'zs': zs, 'deltainv': deltainv, 'typee': typee, 'rcut': rcut,
        # bonded
        'conn': conn, 'ffb': ffb, 'max_torsion_terms': max_torsion_terms,
        # exclusions / ewald
        'excl_set': excl_set, 'excl_i': excl_i, 'excl_j': excl_j, 'excl_qq': excl_qq,
        'alpha': alpha, 'klimit': klimit,
        # constraints / dummy
        'con': con, 'dummy': dummy,
        # polarization (M3); None if classical force field
        'pol_data': pol_data,
        # control
        'dt': float(p.delt),
        # dispersion (P5 slab tail correction): vdW type per site and the -C/r^6
        # coefficient per vdW type pair (kcal/mol A^6), as the splines use them
        'vdw_type': np.asarray(ff.non_of_charge, dtype=np.int32)[atomtype],
        'vdw_C6': _c6_matrix(ff),
        # A and B of the same pair potential (task 4, N1: the tail check integrates it)
        'vdw_A': _nb_matrix(ff, 0), 'vdw_B': _nb_matrix(ff, 1),
        'c6_charge_pairs': _c6_charge_pairs(ff, atomtype),
    }


def _c6_matrix(ff):
    """C (kcal/mol A^6) of E = A exp(-B r) - C / r^6 for every vdW type pair."""
    return _nb_matrix(ff, 2)


def _nb_matrix(ff, row):
    """Row `row` (0: A, 1: B, 2: C) of the pair potential A exp(-B r) - C / r^6
    (+ 0.5e-4 (12/B)^12 / r^12; A / r^12 - C / r^6 when B < 1e-6, pkg/splines.funct)
    for every vdW type pair."""
    n = int(ff.num_nbtypes)
    tn = np.asarray(ff.typen)[:n, :n]
    return np.asarray(ff.nonbonded, dtype=np.float64)[row][tn]


def _c6_charge_pairs(ff, atomtype):
    """C per pair of the charge types present, by the route the splines take
    (typee -> map_types -> nonbonded), for checking _c6_matrix."""
    ts = np.unique(np.asarray(atomtype))
    te = np.asarray(ff.typee); mp = np.asarray(ff.map_types)
    return {(int(a), int(b)): float(np.asarray(ff.nonbonded)[2, mp[te[a, b]]]) for a in ts for b in ts}
