"""
tests/check_outputs_p6.py — P6-0 production outputs on md-input3 (slab 205 A,
classical, constant potential 2 V).

    python -m gomd.tests.check_outputs_p6 [--ref-dir pkg]

  1. molecules and species from the bond graph: 480 DME, 40 Zn2+, 80 OTf-,
     80 Pyr14+, 80 TFSI-; every mobile site (lone pairs included) in a
     molecule; integer net charges; the cell neutral;
  2. DCD + PDB round trip (gomd/io/trajectory.py): frames, cell, header;
     PDB coordinates in their columns;
  3. the scan's density accumulators after one step = a direct numpy
     histogram of that step's sites (per atom type) and molecular centres of
     mass (per species), linear assignment as in the step;
  4. profile sums: two copies summed (profiles_io.load_sums) give twice the
     sums and the same profiles and densities.
Exit code 0 when all pass.
"""
from __future__ import annotations
import argparse, os, sys, tempfile
import numpy as np


def cic(z, w, dz, nb):
    u = z / dz - 0.5
    k0 = np.floor(u).astype(int); w1 = u - k0
    out = np.zeros(nb)
    for k, ww in ((k0, w * (1 - w1)), (k0 + 1, w * w1)):
        m = (k >= 0) & (k < nb)
        np.add.at(out, k[m], ww[m])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref-dir', default='pkg')
    ap.add_argument('--input-dir', default='md-input3')
    args = ap.parse_args(argv)
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    from gomd.io.assembly_loader import load_m2_system
    from gomd.electrodes import prepare_electrodes
    from gomd.main_scan import build_Dj
    from gomd.forces.ewald import build_kvectors, self_energy
    from gomd.forces.neighbor import build_neighbor_pairs
    from gomd.forces.neighbor_ondevice import exclusions_to_flat
    from gomd.forces.pme import make_recip_pme
    from gomd.integrator_scan import make_md_step, make_runner
    from gomd.cpm import make_cpm
    from gomd.species import molecules, describe
    from gomd.io.trajectory import DCDWriter, read_dcd, write_pdb
    from gomd.profiles_io import save_sums, load_sums, write_profiles
    ok = True

    def check(name, cond, detail=''):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(': ' + detail) if detail else ''}", flush=True)

    D = load_m2_system(args.input_dir, args.ref_dir)
    info = prepare_electrodes(D, 'first:1792', 'last:1792', 'flat', 205.0, D['rcut'] + 1.0, emit=lambda s: None)
    frozen = D['frozen']

    # ---- 1 ----
    print("1. molecules and species")
    sp = molecules(D)
    print(f"     {describe(sp)}")
    want = {'DME': 480, 'Zn2+': 40, 'OTf-': 80, 'Pyr14+': 80, 'TFSI-': 80}
    got = dict(zip(sp['species'], sp['count']))
    q = np.asarray(D['q'])
    qm = np.bincount(sp['mol'][sp['mol'] >= 0], weights=q[sp['mol'] >= 0], minlength=sp['nmol'])
    mob = ~frozen
    check('species and counts', {k: int(v) for k, v in got.items()} == want,
          f"{ {k: int(v) for k, v in got.items()} }")
    for wmsg in sp['warnings']:
        print(f"     note: {wmsg}")
    check('every mobile site in a molecule', bool(np.all(sp['mol'][mob] >= 0)) and bool(np.all(sp['mol'][frozen] < 0)),
          f"{int(mob.sum())} mobile sites in {sp['nmol']} molecules "
          f"({int(np.asarray(D['ldummy'])[mob].sum())} lone pairs)")
    check('integer net charges, neutral cell', np.abs(qm - np.round(qm)).max() < 1e-6 and abs(qm.sum()) < 1e-6,
          f"max |q_mol - round| {np.abs(qm - np.round(qm)).max():.1e}, total {qm.sum():+.1e} e")

    # ---- 2 ----
    print("\n2. DCD + PDB round trip")
    tmp = tempfile.mkdtemp()
    rng = np.random.default_rng(0)
    xs = rng.uniform(0, 30, size=(3, D['nat'], 3))
    w = DCDWriter(os.path.join(tmp, 't.dcd'), D['nat'], 0.5, 100, istart=100)
    for f in xs:
        w.write(f, D['box'])
    w.close()
    fr, cells, h = read_dcd(os.path.join(tmp, 't.dcd'))
    check('frames, cell and header back', fr.shape == xs.shape and np.abs(fr - xs.astype(np.float32)).max() == 0
          and np.allclose(cells[:, [0, 2, 5]], D['box']) and h['nframes_header'] == 3 and h['nsavc'] == 100
          and abs(h['dt_fs'] - 0.5) < 1e-6,
          f"{fr.shape[0]} frames of {fr.shape[1]} sites, header {h}")
    write_pdb(os.path.join(tmp, 't.pdb'), xs[0], D['box'], ['C1'] * D['nat'], ['TFSI'] * D['nat'],
              np.arange(D['nat']), ['C'] * D['nat'])
    with open(os.path.join(tmp, 't.pdb')) as fh:
        at = [l for l in fh if l.startswith('ATOM')]
    xp = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in at[:50]])
    check('PDB coordinates in columns 31-54', np.abs(xp - xs[0][:50]).max() < 6e-4
          and at[0][17:21] == 'TFSI' and at[0][76:78].strip() == 'C' and len(at) == D['nat'],
          f"{len(at)} ATOM lines, resName '{at[0][17:21]}', element '{at[0][76:78].strip()}'")

    # ---- 3 ----
    print("\n3. density accumulators after one step vs numpy", flush=True)
    kx, ky, kz = build_kvectors(D['box'], *D['klimit'])
    recip = make_recip_pme(D['box'], D['q'], D['alpha'], spacing=1.0, order=6, slab=True)
    cpm = make_cpm(D, recip, info['lower_idx'], info['upper_idx'], -1.0, 1.0, emit=lambda s: None)
    ii0, jj0 = build_neighbor_pairs(np.asarray(D['x']), D['box'], D['rcut'], skin=1.0, exclusions=D['excl_set'])
    keep = ~(frozen[ii0] & frozen[jj0]); ii0, jj0 = ii0[keep], jj0[keep]
    is_e = np.zeros(D['nat'], bool); is_e[cpm['eidx']] = True
    xcap = int(np.sum(is_e[ii0] != is_e[jj0]) * 1.3) + 64
    tl = sp['type_label']; labels = sorted(set(tl[mob])); gi = {l: k for k, l in enumerate(labels)}
    groups = np.array([gi[tl[i]] if mob[i] else -1 for i in range(D['nat'])], np.int32)
    nbin = int(np.ceil(float(D['box'][2]) / 0.1)); dz = float(D['box'][2]) / nbin
    pcfg = {'every': 1, 'start': 1, 'dz': dz, 'nbin': nbin, 'groups': groups, 'ngroup': len(labels),
            'mol': sp['mol'], 'nmol': sp['nmol'], 'mol_species': sp['mol_species'],
            'nspecies': len(sp['species']), 'mass': np.asarray(D['mass'])}
    Dj = build_Dj(D)
    P = make_md_step(Dj, jnp.asarray(kx), jnp.asarray(ky), jnp.asarray(kz), self_energy(D['q'], D['alpha']),
                     exclusions_to_flat(D['excl_set'], D['nat']), int(ii0.size * 1.25), 0,
                     (D['rcut'] + 1.0) ** 2, recip=recip, frozen=frozen, cpm=cpm, cross_capacity=xcap,
                     poisson=pcfg)
    x0 = jax.jit(P['place_dummies'])(jnp.asarray(D['x']))
    ii, jj, cnt = P['rebuild'](x0)
    o = jax.jit(P['force_fn'])(x0, ii, jj)
    S0 = {'x': o[0], 'v': Dj['v'], 'f': o[2], 'nhc': (jnp.zeros(1),) * 3, 'step': jnp.array(1)}
    z3 = jnp.zeros((D['nat'], 3))
    carry = P['init_carry'](S0, o[0], ii, jj, cnt, (z3, z3, z3), o[1], o[2])
    c1, _ = make_runner(P['scan_body'])(carry, nsteps=1)
    pois = jax.device_get(c1['pois'])
    xz = np.asarray(c1['S']['x'])[:, 2]
    nt_ref = np.stack([cic(xz[groups == g], np.ones((groups == g).sum()), dz, nbin) for g in range(len(labels))])
    m = np.asarray(D['mass']); mol = sp['mol']
    msum = np.bincount(mol[mob], weights=m[mob], minlength=sp['nmol'])
    zcm = np.bincount(mol[mob], weights=(m * xz)[mob], minlength=sp['nmol']) / msum
    ns_ref = np.stack([cic(zcm[sp['mol_species'] == s], np.ones((sp['mol_species'] == s).sum()), dz, nbin)
                       for s in range(len(sp['species']))])
    e_nt = np.abs(pois['nt'] - nt_ref).max(); e_ns = np.abs(pois['ns'] - ns_ref).max()
    check('site and centre-of-mass histograms', e_nt < 1e-9 and e_ns < 1e-9 and int(pois['n']) == 1,
          f"max |difference| {e_nt:.1e} (sites, {len(labels)} types), {e_ns:.1e} (centres, "
          f"{len(sp['species'])} species); totals {pois['nt'].sum():.1f} sites, {pois['ns'].sum():.1f} molecules")

    # ---- 4 ----
    print("\n4. summing segments")
    meta = {'dz': dz, 'nbin': nbin, 'area': float(D['box'][0] * D['box'][1]), 'eta': 1.979,
            'ze': np.asarray(D['x'])[cpm['eidx']][:, 2], 'polarizable': False, 'dv': 2.0, 'every': 1,
            'dt_fs': D['dt'], 't_first': 0.0005, 't_last': 0.0005,
            'lower_layers_z': [r['z_final'] for r in info['layers']['lower']],
            'upper_layers_z': [r['z_final'] for r in info['layers']['upper']],
            'species': sp['species'], 'group_labels': labels}
    f1 = os.path.join(tmp, 'a_profiles.npz'); f2 = os.path.join(tmp, 'b_profiles.npz')
    save_sums(f1, pois, meta); save_sums(f2, pois, dict(meta, t_first=0.001, t_last=0.001))
    s2, m2 = load_sums([f1, f2])
    r1 = write_profiles(os.path.join(tmp, 'one'), {k: np.asarray(v, float) for k, v in pois.items()}, meta)
    r2 = write_profiles(os.path.join(tmp, 'two'), s2, m2)
    d1 = np.loadtxt(os.path.join(tmp, 'one_density.csv'), delimiter=',', skiprows=2)
    d2 = np.loadtxt(os.path.join(tmp, 'two_density.csv'), delimiter=',', skiprows=2)
    check('sums add, profiles unchanged', int(s2['n']) == 2 and np.allclose(s2['ns'], 2 * pois['ns'])
          and np.abs(r1['psi'] - r2['psi']).max() < 1e-12 and np.abs(d1 - d2).max() < 1e-15
          and abs(float(m2['t_last']) - 0.001) < 1e-12,
          f"drop across the cell {r1['drop_cell']:+.4f} V; vs bulk: lower {r1['drop_lower']:+.4f}, "
          f"upper {r1['drop_upper']:+.4f} V")
    print('\nALL PASS' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
