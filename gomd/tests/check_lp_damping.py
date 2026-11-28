"""
tests/check_lp_damping.py — Thole damping of lone-pair fields (lp_damping, P6),
on md-input3 (polarizable APPLE&P, 205 A slab, PME, electrodes frozen at zero
charge, tolpol 1e-12, fp64 pair kernel).

    python -m gomd.tests.check_lp_damping [--ref-dir pkg]

  1. the field correction equals a direct numpy sum over the listed (lone pair,
     polarizable) pairs: q_j r_ij exp(-c r^3) / r^3 with c = 0.2 / alpha_i;
  2. lp_damping=False is the reference field exactly; how much the damping
     changes the field, the dipoles and E_pol at this (normal) configuration;
  3. forces = -dE/dx by central differences with the dipoles re-solved, on the
     parents of lone pairs (a TFSI- N, a DME ether O) and an H next to a lone
     pair: the damping term is part of one consistent energy;
  4. the damped field of one lone pair on one polarizable site stays finite as
     the pair closes (direct formula), where the undamped one diverges.
Check 2 also tabulates the E_pol change for several damping constants a.
Exit code 0 when all pass.
"""
from __future__ import annotations
import argparse, sys
import numpy as np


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
    from gomd.forces.polarization_full import make_polarization_parts, A_THOLE, LP_DAMP_RANGE
    from gomd.integrator_scan import make_md_step
    ok = True

    def check(name, cond, detail=''):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(': ' + detail) if detail else ''}", flush=True)

    D = load_m2_system(args.input_dir, args.ref_dir)
    prepare_electrodes(D, 'first:1792', 'last:1792', 'flat', 205.0, D['rcut'] + 1.0, emit=lambda s: None)
    D['pol_data']['tolpol'] = 1e-12
    frozen = D['frozen']
    kx, ky, kz = build_kvectors(D['box'], *D['klimit'])
    recip = make_recip_pme(D['box'], D['q'], D['alpha'], spacing=1.0, order=6, slab=True)
    P0 = make_polarization_parts(D, kx, ky, kz, scf_max_iter=400, solver='pcg', recip=recip)
    P1 = make_polarization_parts(D, kx, ky, kz, scf_max_iter=400, solver='pcg', recip=recip, lp_damping=True)
    ii0, jj0 = build_neighbor_pairs(np.asarray(D['x']), D['box'], D['rcut'], skin=1.0, exclusions=D['excl_set'])
    keep = ~(frozen[ii0] & frozen[jj0]); ii0, jj0 = ii0[keep], jj0[keep]
    Dj = build_Dj(D); Dj['use_segsum_pair'] = False
    common = (Dj, jnp.asarray(kx), jnp.asarray(ky), jnp.asarray(kz), self_energy(D['q'], D['alpha']),
              exclusions_to_flat(D['excl_set'], D['nat']), int(ii0.size * 1.25), 0, (D['rcut'] + 1.0) ** 2)
    M1 = make_md_step(*common, polarization_fn=jax.jit(P1['compute']), recip=recip, frozen=frozen)
    x0 = jax.jit(M1['place_dummies'])(jnp.asarray(D['x']))
    ii, jj, _ = M1['rebuild'](x0)
    xs = np.asarray(x0); box = np.asarray(D['box'])
    q = np.asarray(D['q']); al = np.asarray(D['pol_data']['alpha_atom'])
    is_lp = np.asarray(D['ldummy']) & (np.abs(q) > 0); pol = al > 0
    print(f"md-input3: {D['nat']} sites, {int(is_lp.sum())} charged lone pairs, {int(pol.sum())} polarizable; "
          f"pair capacity {P1['lp_capacity']}, listed (lone pair, polarizable) pairs "
          f"{int(P1['lp_count'](ii, jj))}", flush=True)

    # ---- 1. correction vs numpy ----
    print("\n1. field correction vs a direct sum")
    rt = jax.jit(recip['tables'])(x0)
    E0 = np.asarray(jax.jit(P0['field'])(x0, ii, jj, rt)); E1 = np.asarray(jax.jit(P1['field'])(x0, ii, jj, rt))
    dE = E1 - E0
    a, b = np.asarray(ii), np.asarray(jj)
    m = (a != b) & ((is_lp[a] & pol[b]) | (is_lp[b] & pol[a]))
    a, b = a[m], b[m]
    d = xs[b] - xs[a]; d -= box * np.round(d / box); r = np.sqrt((d * d).sum(1))
    sel = r <= LP_DAMP_RANGE
    a, b, d, r = a[sel], b[sel], d[sel], r[sel]
    ref = np.zeros_like(dE)
    c = np.where(pol, A_THOLE / np.where(pol, al, 1.0), 0.0)
    la = is_lp[b] & pol[a]; lb = is_lp[a] & pol[b]
    np.add.at(ref, a[la], (q[b[la]] * np.exp(-c[a[la]] * r[la] ** 3) / r[la] ** 3)[:, None] * d[la])
    np.add.at(ref, b[lb], -(q[a[lb]] * np.exp(-c[b[lb]] * r[lb] ** 3) / r[lb] ** 3)[:, None] * d[lb])
    e1 = np.abs(dE - ref).max() / max(np.abs(ref).max(), 1e-30)
    check('jax correction = numpy', e1 < 1e-10,
          f"max relative difference {e1:.1e}; {int(sel.sum())} pairs within {LP_DAMP_RANGE:g} A, "
          f"max |dE| {np.abs(ref).max():.3e} e/A^2")

    # ---- 2. size of the change ----
    print("\n2. damping off = reference; size of the change at the start configuration")
    G = jax.jit(P0['geometry'])(x0, ii, jj)
    s0 = jax.jit(lambda E_: P0['scf'](E_, G, ii, jj, None))(jnp.asarray(E0))
    s1 = jax.jit(lambda E_: P1['scf'](E_, G, ii, jj, None))(jnp.asarray(E1))
    ep0 = float(P0['energy'](jnp.asarray(E0), s0[0], s0[2])); ep1 = float(P1['energy'](jnp.asarray(E1), s1[0], s1[2]))
    rel = np.abs(dE[pol]).max() / np.abs(E0[pol]).max()
    mu0 = np.asarray(s0[0]); mu1 = np.asarray(s1[0])
    # the reference field from the pieces lp_damping does not touch (GPU scatters are not
    # bitwise reproducible, so compare to round-off)
    fp = P0['field_parts']
    Eparts = np.asarray(jax.jit(lambda x_, i_, j_, r_: fp['real'](x_, i_, j_) + fp['real14'](x_) + fp['recip'](x_, r_)
                                + fp['excl'](x_) + fp['corr14'](x_))(x0, ii, jj, rt))
    check('lp_damping off = the reference field', np.abs(Eparts - E0).max() < 1e-12 * np.abs(E0).max(),
          f"max difference {np.abs(Eparts - E0).max():.1e} e/A^2")
    print(f"     a = 0.2: damping changes the field by up to {np.abs(dE).max():.3e} e/A^2 ({rel * 100:.1f} % of "
          f"the largest field), the dipoles by up to {np.abs(mu1 - mu0).max():.3e} e A, E_pol "
          f"{ep0:.4f} -> {ep1:.4f} kcal/mol ({ep1 - ep0:+.4f})")
    print("     the damping constant a (c = a/alpha): E_pol change and the field reduction of one lone pair")
    for a_ in (0.2, 0.5, 1.0, 2.5, 5.0):
        Pa = make_polarization_parts(D, kx, ky, kz, scf_max_iter=400, solver='pcg', recip=recip,
                                     lp_damping=True, lp_damping_a=a_)
        Ea = jax.jit(Pa['field'])(x0, ii, jj, rt)
        sa = jax.jit(lambda E_: Pa['scf'](E_, G, ii, jj, None))(Ea)
        epa = float(Pa['energy'](Ea, sa[0], sa[2]))
        red = {nm: [1 - (1 - np.exp(-a_ / alpha_ * rr_ ** 3)) for rr_ in (1.0, 1.4, 2.0, 2.5)]
               for nm, alpha_ in (('H', 0.35), ('O', 1.0))}
        print(f"       a {a_:4.1f}: E_pol change {epa - ep0:+9.3f} kcal/mol; field reduced at 1.0/1.4/2.0/2.5 A by "
              f"H " + "/".join(f"{v * 100:.1f}" for v in red['H']) + " %, O "
              + "/".join(f"{v * 100:.1f}" for v in red['O']) + " %", flush=True)

    # ---- 3. forces vs finite differences ----
    print("\n3. forces = -dE/dx with the damping (dipoles re-solved)", flush=True)
    ff = jax.jit(M1['force_fn'])
    _, pe, f, comps, _ = ff(x0, ii, jj); f = np.asarray(f)
    labels = list(D['atom_labels']); at = np.asarray(D['atomtype'])
    lab = np.array([labels[t].strip() for t in at])
    jik = np.asarray(D['dummy']['jik'])
    n_tfsi = int(jik[1][np.flatnonzero(np.char.startswith(lab[jik[3]], 'Lp 2'))[0]])
    o_eth = int(jik[1][np.flatnonzero(np.char.startswith(lab[jik[3]], 'Lp 1'))[0]])
    # an H of another molecule close to a lone pair
    lp_sites = np.flatnonzero(is_lp); hs = np.flatnonzero(np.char.startswith(lab, 'H') & ~frozen)
    dd = xs[hs][:, None, :] - xs[lp_sites][None, :, :]; dd -= box * np.round(dd / box)
    rr = np.sqrt((dd * dd).sum(-1)); h_near = int(hs[np.unravel_index(np.argmin(rr), rr.shape)[0]])
    h = 1e-4; worst = 0.0
    for at_ in (n_tfsi, o_eth, h_near):
        for k in range(3):
            W = []
            for s in (1, -1):
                xp = xs.copy(); xp[at_, k] += s * h
                W.append(float(ff(jnp.asarray(xp), ii, jj)[1]))
            fd = -(W[0] - W[1]) / (2 * h)
            worst = max(worst, abs(fd - f[at_, k]) / max(1.0, abs(f[at_, k])))
            print(f"     {lab[at_]:<5s} site {at_ + 1} {'xyz'[k]}: -dE/dx {fd:+.6f}  F {f[at_, k]:+.6f}", flush=True)
    # an SCF at 1e-12 leaves ~1e-8 kcal/mol of energy noise on 17,544 sites: 2e-4 is the
    # resolution of this difference quotient (as in check_cpm_pol)
    check('force = -dE/dx', worst < 2e-4, f"max relative difference {worst:.1e} (H {rr.min():.2f} A from a lone pair)")
    # the damping term alone at fixed dipoles: sum mu . correction, its gradient vs FD
    mu_f = jnp.asarray(mu1)
    s_fn = jax.jit(lambda y: jnp.sum(mu_f * P1['field_parts']['lp'](y, ii, jj)))
    g_fn = jax.jit(lambda y: P1['force_parts']['lp'](y, mu_f, ii, jj))
    g = np.asarray(g_fn(x0)); w2 = 0.0
    for at_ in (n_tfsi, o_eth, h_near):
        for k in range(3):
            xp = xs.copy(); xp[at_, k] += 1e-5; xm = xs.copy(); xm[at_, k] -= 1e-5
            fd = (float(s_fn(jnp.asarray(xp))) - float(s_fn(jnp.asarray(xm)))) / 2e-5
            w2 = max(w2, abs(fd - g[at_, k]) / max(1e-3, abs(g[at_, k])))
    check('damping term: gradient = finite differences (fixed dipoles, no SCF)', w2 < 1e-6,
          f"max relative difference {w2:.1e}")

    # ---- 4. one pair closing ----
    print("\n4. field of a -0.179 e lone pair on an alpha = 1.0 site (e/A^2), undamped vs damped")
    cc = A_THOLE / 1.0
    rs = np.array([2.0, 1.0, 0.5, 0.25, 0.1, 0.05])
    und = 0.179 / rs ** 2; dmp = und * (1 - np.exp(-cc * rs ** 3))
    print("     r     " + " ".join(f"{v:9.2f}" for v in rs))
    print("     bare  " + " ".join(f"{v:9.3g}" for v in und))
    print("     damped" + " ".join(f"{v:9.3g}" for v in dmp))
    check('damped field bounded as r -> 0', dmp.max() < 0.1 and dmp[-1] < dmp[0],
          f"max {dmp.max():.3f} e/A^2 (bare at 0.05 A: {und[-1]:.0f})")
    print('\nALL PASS' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
