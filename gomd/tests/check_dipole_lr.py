"""
tests/check_dipole_lr.py — P7-2 checks of the engine's long-range dipole-dipole term
(APPLE&P short range + full dipole Ewald, doc 4.34) on md-input3 and md-input.

    python -m gomd.tests.check_dipole_lr [--input-dir md-output/edl_v0_seg002_restart]
                                         [--bulk-dir md-input] [--ref-dir pkg]

On the md-input3 slab (205 A box, PME 1 A / order 6, the 11.5-12 A taper on),
with dipoles set by hand (fp64):
  1. T_LR mu of the engine against the numpy reference (forces/ewald2d_ref.dipole_lr,
     taper-weighted; P7-0): 300 random polarizable sites, and the polarizable sites
     of 12 whole molecules (which exercises the excluded intramolecular pairs).
     Field and force differences, relative to the T_LR field and to the whole
     dipole field (APPLE&P + T_LR); these are the PME discretization error;
  2. the engine's whole dipole field (APPLE&P + T_LR) at beta 0.25 / 0.30 / 0.35:
     the model moves by ~1e-4 with beta (it drops T_erfc beyond rc and blends
     across the taper), and the engine's change equals the reference's up to PME;
  3. the operator the PCG uses (APPLE&P pairs + T_LR) is symmetric;
  4. bulk md-input (3D tinfoil, PME): E_pol and forces with the term on against
     off, reported (the change the term makes to the bulk model).
Forces against finite differences of the full energy: check_cpm_pol --dipole-lr on
(slab, constant potential) and check_polforce_fd --dipole-lr on (bulk).
Exit code 0 when all pass.
"""
from __future__ import annotations
import argparse, contextlib, io, sys, time
import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--input-dir', default='md-output/edl_v0_seg002_restart')
    ap.add_argument('--bulk-dir', default='md-input')
    ap.add_argument('--ref-dir', default='pkg')
    ap.add_argument('--beta', type=float, default=0.30)
    args = ap.parse_args(argv)
    sys.path.insert(0, args.ref_dir)
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    from gomd.io.assembly_loader import load_m2_system
    from gomd.forces.neighbor import build_neighbor_pairs
    from gomd.forces.ewald import build_kvectors
    from gomd.forces.pme import make_recip_pme
    from gomd.forces.polarization_full import make_polarization_parts
    from gomd.forces import ewald2d_ref as R
    from gomd.species import molecules
    ok = True

    def check(name, cond, detail=''):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(': ' + detail) if detail else ''}", flush=True)

    def rrms(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2) / np.mean(b ** 2)))

    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        D = load_m2_system(args.input_dir, args.ref_dir)
    box = np.asarray(D['box'], float)
    pd = D['pol_data']
    taper = (float(pd['rtaper']), float(pd['ro'])) if pd['rtaper'] < pd['ro'] else None
    rc = float(D['rcut'])
    kx, ky, kz = build_kvectors(D['box'], *D['klimit'])
    x = np.asarray(D['x'])
    ii, jj = build_neighbor_pairs(x, D['box'], D['rcut'], skin=1.0, exclusions=D['excl_set'])
    xj = jnp.asarray(x); ij = jnp.asarray(ii); jjj = jnp.asarray(jj)
    nat = D['nat']
    alpha_atom = np.asarray(pd['alpha_atom'])
    pol = np.flatnonzero(alpha_atom > 0)
    print(f"{args.input_dir}: {nat} sites ({pol.size} polarizable), box "
          f"{' x '.join(f'{b:.2f}' for b in box)} A, {ii.size} listed pairs, taper {taper}", flush=True)

    def build(beta, lr):
        recip = make_recip_pme(D['box'], D['q'], D['alpha'], spacing=1.0, order=6, slab=True,
                               dipole_beta=(beta if lr else None))
        return make_polarization_parts(D, kx, ky, kz, solver='pcg', recip=recip, dipole_lr=lr)

    off = build(None, False)
    on = build(args.beta, True)
    G_off = jax.jit(off['geometry'])(xj, ij, jjj)
    G_on = jax.jit(on['geometry'])(xj, ij, jjj)
    town_off = jax.jit(off['town']); town_on = jax.jit(on['town'])
    lr_on = jax.jit(on['lr_field'])
    flr_on = jax.jit(on['force_parts']['lr'])
    print(f"  {on['n_lr_excl']} excluded polarizable pairs; beta {args.beta}; "
          f"setup {time.time() - t0:.0f} s", flush=True)

    # ---- 1. against the numpy reference ----
    print("\n1. T_LR mu against the numpy reference (taper-weighted dipole_lr)")
    rng = np.random.default_rng(7)
    sp = molecules(D)
    molid = np.asarray(sp['mol'])
    mols = [m for m in np.unique(molid[pol]) if m >= 0]
    pick = rng.choice(mols, 12, replace=False)
    sets = {'300 random sites': np.sort(rng.choice(pol, 300, replace=False)),
            '12 whole molecules': np.sort(pol[np.isin(molid[pol], pick)])}
    for name, sub in sets.items():
        mu = np.zeros((nat, 3)); mu[sub] = rng.normal(0, 0.2, (len(sub), 3))
        muj = jnp.asarray(mu)
        T_lr = np.asarray(town_on(muj, G_on, ij, jjj) - town_off(muj, G_off, ij, jjj) + lr_on(muj, G_on))
        T_all = np.asarray(town_on(muj, G_on, ij, jjj) + lr_on(muj, G_on))
        xs = x[sub].copy(); xs[:, :2] = np.mod(xs[:, :2], box[:2])
        _, Eref, Fref = R.dipole_lr(xs, mu[sub], box, args.beta, rc, taper=taper)
        F_g = np.asarray(flr_on(xj, muj, G_on, ij, jjj))[sub]
        e_lr = rrms(T_lr[sub], Eref)
        e_all = float(np.sqrt(np.mean((T_lr[sub] - Eref) ** 2) / np.mean(T_all[sub] ** 2)))
        e_max = float(np.abs(T_lr[sub] - Eref).max() / np.abs(T_all[sub]).max())
        e_f = rrms(F_g, Fref)
        ss = set(sub.tolist())
        nex = sum(1 for (i, j) in D['excl_set'] if i in ss and j in ss)
        print(f"     {name}: {len(sub)} dipoles ({nex} excluded pairs among them); |T_LR| rms "
              f"{np.sqrt(np.mean(Eref ** 2)):.2e}, whole dipole field rms {np.sqrt(np.mean(T_all[sub] ** 2)):.2e} e/A^2")
        check(f'{name}: field', e_all < 5e-5 and e_max < 5e-4 and e_lr < 2e-3,
              f"diff rms {e_lr:.1e} of T_LR, {e_all:.1e} of the whole field (max {e_max:.1e})")
        check(f'{name}: T_LR forces', e_f < 2e-2, f"diff rms {e_f:.1e} of the T_LR force")

    # ---- 2. the engine's dipole field against beta ----
    print("\n2. the whole dipole field (APPLE&P + T_LR) at beta 0.25 / 0.30 / 0.35")
    sub = sets['300 random sites']
    mu = np.zeros((nat, 3)); mu[sub] = np.random.default_rng(11).normal(0, 0.2, (len(sub), 3))
    muj = jnp.asarray(mu)
    # The model itself moves a little with beta: it drops T_erfc(r >= rc) and blends
    # APPLE&P into T_erf across the taper. So the engine's change with beta is checked
    # against the reference's change (same dipoles), not against zero.
    fields = {}; refs = {}
    xs = x[sub].copy(); xs[:, :2] = np.mod(xs[:, :2], box[:2])
    for b in (0.25, 0.30, 0.35):
        p = on if b == args.beta else build(b, True)
        G = jax.jit(p['geometry'])(xj, ij, jjj)
        fields[b] = np.asarray(jax.jit(p['town'])(muj, G, ij, jjj) + jax.jit(p['lr_field'])(muj, G))[sub]
        refs[b] = R.dipole_lr(xs, mu[sub], box, b, rc, taper=taper)[1]
        del G
    # the engine's APPLE&P part is the same at every beta, so engine - reference at one beta
    # is that beta's PME error; the model's own change is reference(beta) - reference(0.30)
    norm = float(np.sqrt(np.mean(fields[0.30] ** 2)))
    pme = {b: float(np.sqrt(np.mean(((fields[b] - fields[0.30]) - (refs[b] - refs[0.30])) ** 2))) / norm
           for b in (0.25, 0.35)}
    for b in (0.25, 0.35):
        d = rrms(fields[b], fields[0.30])
        dref = float(np.sqrt(np.mean((refs[b] - refs[0.30]) ** 2))) / norm
        check(f'beta {b:.2f} vs 0.30: the engine follows the model', pme[b] < 1.5e-4,
              f"engine change {d:.1e}, model change {dref:.1e} of the field; difference {pme[b]:.1e} "
              f"(the PME errors of the two betas)")

    # ---- 3. symmetry ----
    print("\n3. symmetry of the operator")
    a = np.zeros((nat, 3)); a[pol] = rng.normal(0, 0.2, (pol.size, 3))
    b2 = np.zeros((nat, 3)); b2[pol] = rng.normal(0, 0.2, (pol.size, 3))
    aj, bj = jnp.asarray(a), jnp.asarray(b2)
    for name, op in (('T_LR alone', lambda v: lr_on(v, G_on)),
                     ('APPLE&P pairs + T_LR', lambda v: town_on(v, G_on, ij, jjj) + lr_on(v, G_on))):
        s1 = float(jnp.sum(bj * op(aj))); s2 = float(jnp.sum(aj * op(bj)))
        check(name, abs(s1 - s2) < 1e-12 * max(abs(s1), 1e-30) + 1e-14,
              f"<b,Ta> {s1:+.14e}, <a,Tb> {s2:+.14e}")
    del G_on, G_off

    # ---- 4. bulk ----
    print(f"\n4. bulk {args.bulk_dir} (3D tinfoil, PME): the term on against off (reported)")
    with contextlib.redirect_stdout(io.StringIO()):
        B = load_m2_system(args.bulk_dir, args.ref_dir)
    B['pol_data']['tolpol'] = 1e-12
    kxb, kyb, kzb = build_kvectors(B['box'], *B['klimit'])
    xb = jnp.asarray(B['x'])
    ib, jb = build_neighbor_pairs(np.asarray(B['x']), B['box'], B['rcut'], skin=1.0, exclusions=B['excl_set'])
    ib, jb = jnp.asarray(ib), jnp.asarray(jb)
    res = {}
    for lr in (False, True):
        rb = make_recip_pme(B['box'], B['q'], B['alpha'], spacing=1.0, order=6, slab=False,
                            dipole_beta=(args.beta if lr else None))
        pb = make_polarization_parts(B, kxb, kyb, kzb, solver='pcg', recip=rb, dipole_lr=lr, scf_max_iter=200)
        e, f, m_, st = jax.jit(pb['compute'])(xb, ib, jb)
        res[lr] = (float(e), np.asarray(f), np.asarray(m_), int(st['niter']))
    (e0, f0, m0, n0), (e1, f1, m1, n1) = res[False], res[True]
    df = f1 - f0
    print(f"     {B['nat']} sites, box {' x '.join(f'{v:.2f}' for v in np.asarray(B['box']))} A")
    print(f"     E_pol off {e0:+.4f}, on {e1:+.4f} kcal/mol (diff {e1 - e0:+.4f}, {(e1 - e0) / abs(e0) * 100:+.3f} %); "
          f"SCF {n0} / {n1} products")
    print(f"     polarization forces: diff rms {np.sqrt(np.mean(df ** 2)):.3e}, max {np.abs(df).max():.3e} "
          f"kcal/mol/A (force rms {np.sqrt(np.mean(f0 ** 2)):.3e}); dipoles diff rms "
          f"{np.sqrt(np.mean((m1 - m0) ** 2)):.2e} of rms {np.sqrt(np.mean(m0 ** 2)):.2e} e A")
    check('bulk: the term is a small correction there', abs(e1 - e0) < 0.01 * abs(e0),
          f"{(e1 - e0) / abs(e0) * 100:+.3f} % of E_pol")

    print(f"\n{time.time() - t0:.0f} s")
    print('\nALL PASS' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
