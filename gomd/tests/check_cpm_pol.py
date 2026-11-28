"""
tests/check_cpm_pol.py — P3 checks: constant-potential electrodes coupled to induced
dipoles (gomd/cpm.coupled_solve), on md-input3 (polarizable APPLE&P, 205 A slab,
PME 1 A / order 6, dV = 2 V, tolpol 1e-12).

    python -m gomd.tests.check_cpm_pol [--ref-dir pkg]

  1. algebra: the coupled solve (PCG on the dipoles with the electrode response
     eliminated exactly) = a plain alternating solve (dipoles at fixed charges,
     then charges at fixed dipoles, repeated to convergence);
  2. the dipole equation holds with the field rebuilt independently of the
     coupling operator: a PME pass with the final charges + the real-space
     electrode Gaussian field (numpy) -> max |alpha (E_tot - A mu)|;
  3. forces = -dW/dx by central differences of the full step energy, with the
     charges and the dipoles re-solved at every displacement (the test that the
     polarization and the constant-potential parts are one consistent energy);
  4. Poisson profile with the dipoles' bound charge: the drop between the
     electrode interiors equals dV (and without the dipoles it does not).
--dipole-lr on (P7-2) runs all four with the long-range dipole-dipole term
(APPLE&P + full dipole Ewald, doc 4.34).
Exit code 0 when all pass.
"""
from __future__ import annotations
import argparse, sys
import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref-dir', default='pkg')
    ap.add_argument('--input-dir', default='md-input3')
    ap.add_argument('--dv', type=float, default=2.0)
    ap.add_argument('--dipole-lr', choices=['on', 'off'], default='off',
                    help='P7: run every check with the long-range dipole-dipole term (doc 4.34)')
    ap.add_argument('--dipole-beta', type=float, default=0.30)
    args = ap.parse_args(argv)
    lr = args.dipole_lr == 'on'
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
    from gomd.forces.polarization_full import make_polarization_parts
    from gomd.integrator_scan import make_md_step
    from gomd.cpm import make_cpm, coupled_solve, COULOMB
    from gomd.poisson import profile
    ok = True

    def check(name, cond, detail=''):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(': ' + detail) if detail else ''}", flush=True)

    D = load_m2_system(args.input_dir, args.ref_dir)
    info = prepare_electrodes(D, 'first:1792', 'last:1792', 'flat', 205.0, D['rcut'] + 1.0, emit=lambda s: None)
    D['pol_data']['tolpol'] = 1e-12
    frozen = D['frozen']
    kx, ky, kz = build_kvectors(D['box'], *D['klimit'])
    recip = make_recip_pme(D['box'], D['q'], D['alpha'], spacing=1.0, order=6, slab=True,
                           dipole_beta=(args.dipole_beta if lr else None))
    pol = make_polarization_parts(D, kx, ky, kz, scf_max_iter=400, solver='pcg', recip=recip,
                                  dipole_lr=lr)
    cpm = make_cpm(D, recip, info['lower_idx'], info['upper_idx'], -args.dv / 2, args.dv / 2,
                   emit=lambda s: None)
    ii0, jj0 = build_neighbor_pairs(np.asarray(D['x']), D['box'], D['rcut'], skin=1.0, exclusions=D['excl_set'])
    keep = ~(frozen[ii0] & frozen[jj0]); ii0, jj0 = ii0[keep], jj0[keep]
    is_e = np.zeros(D['nat'], bool); is_e[cpm['eidx']] = True
    xcap = int(np.sum(is_e[ii0] != is_e[jj0]) * 1.3) + 64
    Dj = build_Dj(D)
    # fp64 pair kernel: the default fp32 kernel sums its energy over 7.7M pairs in fp32,
    # so the energy moves in steps of ~5e-4 kcal/mol and central differences at
    # h = 1e-4 A are meaningless (its forces equal the fp64 ones)
    Dj['use_segsum_pair'] = False
    parts = make_md_step(Dj, jnp.asarray(kx), jnp.asarray(ky), jnp.asarray(kz),
                         self_energy(D['q'], D['alpha']), exclusions_to_flat(D['excl_set'], D['nat']),
                         int(ii0.size * 1.25), 0, (D['rcut'] + 1.0) ** 2,
                         polarization_fn=jax.jit(pol['compute']), recip=recip, frozen=frozen,
                         cpm=cpm, cross_capacity=xcap, pol_parts=pol)
    force_fn = jax.jit(parts['force_fn'])
    x0 = jax.jit(parts['place_dummies'])(jnp.asarray(D['x']))
    ii, jj, _ = parts['rebuild'](x0)
    print(f"md-input3: {D['nat']} sites, dV {args.dv} V, tolpol 1e-12, {recip['desc']}; dipole-dipole: "
          + (f"APPLE&P + full dipole Ewald (beta {args.dipole_beta:g})" if lr else "APPLE&P (real space)"),
          flush=True)

    # ---- the coupled solution, and the pieces for the checks ----
    rt0 = jax.jit(recip['tables'])(x0)
    ctx = jax.jit(lambda x_, i_, j_, p_: cpm['prep'](x_, i_, j_, xcap, p_))(x0, ii, jj, rt0['phi'])
    solve_c = jax.jit(lambda x_, i_, j_, c_, r_: coupled_solve(cpm, pol, x_, i_, j_, c_, r_, None))
    q_e, mu, niter, r, E_pol, G = solve_c(x0, ii, jj, ctx, rt0)
    q_e = np.asarray(q_e); mu = np.asarray(mu)
    q0 = np.asarray(cpm['solve'](ctx['b']))
    print(f"  coupled solve: {int(niter)} products; electrode charges {q_e[:1792].sum():+.5f} / "
          f"{q_e[1792:].sum():+.5f} e (without dipoles {q0[:1792].sum():+.5f} / {q0[1792:].sum():+.5f})")

    # ---- 1. alternating solve ----
    E_ff = jax.jit(pol['field'])(x0, ii, jj, rt0)
    C = jax.jit(lambda x_, c_, qe: cpm['cfield'](x_, c_, qe))
    Ct = jax.jit(lambda x_, c_, m: jax.vjp(lambda qe: cpm['cfield'](x_, c_, qe),
                                           jnp.zeros(len(q0)))[1](m)[0])
    scf = jax.jit(lambda E, G_, i_, j_: pol['scf'](E, G_, i_, j_, None)[0])
    qa = jnp.asarray(q0)
    for k in range(60):
        mua = scf(E_ff + C(x0, ctx, qa), G, ii, jj)
        qn = jnp.asarray(q0) + cpm['dq_from_phi'](Ct(x0, ctx, mua))
        dqk = float(jnp.max(jnp.abs(qn - qa))); qa = qn
        if dqk < 1e-12:
            break
    print("\n1. coupled solve vs alternating solve")
    # both solves stop at tolpol 1e-12, i.e. |alpha r| <= 1e-6: dipoles agree to ~1e-6
    check('same charges and dipoles', np.abs(np.asarray(qa) - q_e).max() < 1e-7
          and np.abs(np.asarray(mua) - mu).max() < 1e-5,
          f"{k + 1} alternations; max |dq| {np.abs(np.asarray(qa) - q_e).max():.1e} e, "
          f"max |dmu| {np.abs(np.asarray(mua) - mu).max():.1e} e A")

    # ---- 2. dipole equation with an independent field ----
    from scipy.special import erfc
    q_full = np.asarray(D['q']).copy(); q_full[cpm['eidx']] = q_e
    rtf = jax.jit(recip['tables'])(x0, jnp.asarray(q_full))
    Etot = np.array(jax.jit(pol['field'])(x0, ii, jj, rtf))          # FF real parts + k-space(all)
    xs = np.asarray(x0); box = np.asarray(D['box']); eta = 1.979; al = D['alpha']
    pols = np.flatnonzero(np.asarray(D['pol_data']['alpha_atom']) > 0)
    near = pols[np.abs(xs[pols, 2][:, None] - xs[cpm['eidx'], 2][None, :]).min(1) < D['rcut']]
    for c0 in range(0, len(near), 512):                               # real-space electrode field
        o = near[c0:c0 + 512]
        d = xs[o][:, None, :] - xs[cpm['eidx']][None, :, :]
        d -= box * np.round(d / box)
        rr = np.sqrt((d * d).sum(-1)); m = rr < D['rcut']; rr = np.where(m, rr, 1.0)
        v = (erfc(al * rr) - erfc(eta * rr)) / rr
        g = (-(2 * al / np.sqrt(np.pi)) * np.exp(-(al * rr) ** 2) + (2 * eta / np.sqrt(np.pi)) * np.exp(-(eta * rr) ** 2)) / rr
        dvr = np.where(m, (g - v / rr) / rr, 0.0)
        Etot[o] += (-(q_e[None, :] * dvr)[:, :, None] * d).sum(1)
    amu = np.asarray(jax.jit(pol['town'])(jnp.asarray(mu), G, ii, jj))
    if lr:                                   # the long-range dipole field (k-space, self, planar, excluded)
        amu = amu + np.asarray(jax.jit(pol['lr_field'])(jnp.asarray(mu), G))
    aa = np.asarray(D['pol_data']['alpha_atom'])
    res = (Etot - (mu / np.where(aa > 0, aa, 1.0)[:, None] - amu))[pols]
    jstep = np.max(np.abs(aa[pols][:, None] * res))
    print("\n2. dipole equation with an independently built field")
    check('alpha (E_tot - A mu) small', jstep < 1e-5, f"max {jstep:.1e} e A (tolpol 1e-12 -> 1e-6)")

    # ---- 3. forces vs finite differences of W ----
    print("\n3. forces = -dW/dx (central differences, charges and dipoles re-solved)", flush=True)
    xo, pe, f, comps, _ = force_fn(x0, ii, jj)
    f = np.asarray(f)
    mob = np.flatnonzero(~frozen & ~np.asarray(D['ldummy']))
    zl = info['lower_z'][1]
    cand = mob[np.argsort(np.abs(xs[mob, 2] - zl))[:2]].tolist() + [int(mob[len(mob) // 2])]
    h = 1e-4; worst = 0.0
    for a in cand:
        for k_ in range(3):
            W = []
            for s in (1, -1):
                xp = np.asarray(x0).copy(); xp[a, k_] += s * h
                W.append(float(force_fn(jnp.asarray(xp), ii, jj)[1]))
            fd = -(W[0] - W[1]) / (2 * h)
            worst = max(worst, abs(fd - f[a, k_]) / max(1.0, abs(f[a, k_])))
            print(f"     atom {a + 1} ({'xyz'[k_]}, {xs[a, 2] - zl:+.2f} A from the lower inner layer): "
                  f"-dW/dx {fd:+.6f}  F {f[a, k_]:+.6f} kcal/mol/A", flush=True)
    check('force = -dW/dx', worst < 2e-4, f"max relative diff {worst:.1e}")

    # ---- 4. Poisson drop with the dipoles ----
    area = box[0] * box[1]
    gm = np.zeros(D['nat'], bool); gm[cpm['eidx']] = True
    lz = sorted(rw['z_final'] for rw in info['layers']['lower'])
    uz = sorted(rw['z_final'] for rw in info['layers']['upper'])
    def drop(muz):
        zc, rho, E, psi = profile(xs[:, 2], q_full, area, gauss=gm, eta=eta, mu_z=muz)
        return psi[(zc >= uz[1]) & (zc <= uz[3])].mean() - psi[(zc >= lz[0]) & (zc <= lz[2])].mean()
    d_mu = drop(mu[:, 2]); d_nomu = drop(None)
    print("\n4. Poisson profile with the induced dipoles (one configuration)")
    check('drop between the electrodes = dV', abs(d_mu - args.dv) < 0.02 * args.dv,
          f"{d_mu:+.4f} V vs {args.dv:+.4f} V ({(d_mu / args.dv - 1) * 100:+.2f} %); "
          f"leaving the dipoles out of rho gives {d_nomu:+.4f} V")
    print('\nALL PASS' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
