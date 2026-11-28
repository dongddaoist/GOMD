"""
tests/check_cpm_p4.py — P4 checks for the constant-potential electrodes, on md-input3
(polarizable APPLE&P, 205 A slab, PME 1 A / order 6, dV = 2 V, tolpol 1e-12,
electrode charges and dipoles from the coupled solve).

    python -m gomd.tests.check_cpm_p4 [--ref-dir pkg]

  1. the restricted electrode-dipole coupling (electrode-only spread, field at the
     polarizable sites only, cpm.cfield) equals the full PME pass at every
     polarizable site, its transpose equals the full one, and the coupled solve
     gives the same charges, dipoles, energy and forces either way;
  2. voltage ramp: at fixed positions dW/ds = -Psi_full . q(s) (W = the step
     energy U - s Psi.q, minimised over q and mu; central differences in s), the
     identity behind the W_psi work term the driver logs;
  3. the per-layer electrode charges add up to the electrode totals;
  4. the scan's Poisson accumulator, after one step, gives the same profile as
     gomd/poisson.profile on that step's configuration, charges and dipoles;
  5. MD through a ramp (NVE, 0 -> 2 V over 40 steps of 0.5 fs, 80 steps): TE
     falls by the work the source does, TE + W_psi stays flat.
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
    from gomd.forces.polarization_full import make_polarization_parts
    from gomd.integrator_scan import make_md_step, make_runner
    from gomd.cpm import make_cpm, coupled_solve, KCAL_PER_VOLT
    from gomd.poisson import profile, profile_binned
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
    recip = make_recip_pme(D['box'], D['q'], D['alpha'], spacing=1.0, order=6, slab=True)
    pol = make_polarization_parts(D, kx, ky, kz, scf_max_iter=400, solver='pcg', recip=recip)
    psi_lo, psi_up = -args.dv / 2, args.dv / 2
    cpm = make_cpm(D, recip, info['lower_idx'], info['upper_idx'], psi_lo, psi_up, emit=lambda s: None)
    cpm_full = dict(cpm, prep_coupling=lambda x_, c_: c_)              # P3 form of C
    ii0, jj0 = build_neighbor_pairs(np.asarray(D['x']), D['box'], D['rcut'], skin=1.0, exclusions=D['excl_set'])
    keep = ~(frozen[ii0] & frozen[jj0]); ii0, jj0 = ii0[keep], jj0[keep]
    is_e = np.zeros(D['nat'], bool); is_e[cpm['eidx']] = True
    xcap = int(np.sum(is_e[ii0] != is_e[jj0]) * 1.3) + 64
    # layers bottom to top, as main_scan numbers them
    loc = {int(a): k for k, a in enumerate(cpm['eidx'])}
    rows = sorted([(r['z_final'], nm, r) for nm in ('lower', 'upper') for r in info['layers'][nm]],
                  key=lambda t: t[0])
    layer_id = np.zeros(len(cpm['eidx']), np.int32)
    for lid, (_, _, r) in enumerate(rows):
        for a in np.asarray(r['atoms']):
            layer_id[loc[int(a)]] = lid
    nbin = int(np.ceil(float(D['box'][2]) / 0.1)); dz = float(D['box'][2]) / nbin
    Dj = build_Dj(D)
    Dj['use_segsum_pair'] = False            # fp64 pair kernel: smooth energy for differences
    ramp = 40
    common = (Dj, jnp.asarray(kx), jnp.asarray(ky), jnp.asarray(kz), self_energy(D['q'], D['alpha']),
              exclusions_to_flat(D['excl_set'], D['nat']), int(ii0.size * 1.25), 0, (D['rcut'] + 1.0) ** 2)
    kw = dict(polarization_fn=jax.jit(pol['compute']), recip=recip, frozen=frozen, cross_capacity=xcap,
              pol_parts=pol, use_aspc=True, cpm_layer_id=layer_id, cpm_nlayer=len(rows))
    parts = make_md_step(*common, cpm=cpm, cpm_ramp_steps=ramp,
                         poisson={'every': 1, 'start': 1, 'dz': dz, 'nbin': nbin}, **kw)
    parts_f = make_md_step(*common, cpm=cpm_full, **kw)
    force_fn = jax.jit(parts['force_fn'])
    force_full = jax.jit(parts_f['force_fn'])
    x0 = jax.jit(parts['place_dummies'])(jnp.asarray(D['x']))
    ii, jj, cnt = parts['rebuild'](x0)
    print(f"md-input3: {D['nat']} sites ({cpm['info'].get('pol_sites')} polarizable), dV {args.dv} V, "
          f"tolpol 1e-12, {recip['desc']}", flush=True)

    # ---- 1. restricted coupling = full pass ----
    print("\n1. restricted electrode-dipole coupling vs the full PME pass")
    rt0 = jax.jit(recip['tables'])(x0)
    ctx = jax.jit(lambda x_, i_, j_, p_: cpm['prep'](x_, i_, j_, xcap, p_))(x0, ii, jj, rt0['phi'])
    ctx2 = jax.jit(cpm['prep_coupling'])(x0, ctx)
    rng = np.random.default_rng(1)
    qr = jnp.asarray(rng.normal(size=len(cpm['eidx'])))
    pm = np.asarray(D['pol_data']['alpha_atom']) > 0
    Cr = np.asarray(jax.jit(cpm['cfield'])(x0, ctx2, qr))
    Cf = np.asarray(jax.jit(cpm['cfield_full'])(x0, ctx, qr))
    e1 = np.abs(Cr[pm] - Cf[pm]).max() / np.abs(Cf[pm]).max()
    mr = jnp.asarray(np.where(pm[:, None], rng.normal(size=(D['nat'], 3)), 0.0))
    vt = lambda f, c: jax.jit(lambda m: jax.vjp(lambda q: f(x0, c, q), jnp.zeros(len(qr)))[1](m)[0])
    Ctr = np.asarray(vt(cpm['cfield'], ctx2)(mr)); Ctf = np.asarray(vt(cpm['cfield_full'], ctx)(mr))
    e2 = np.abs(Ctr - Ctf).max() / np.abs(Ctf).max()
    check('C q and C^T mu agree', e1 < 1e-12 and e2 < 1e-12,
          f"max relative difference {e1:.1e} (C q at polarizable sites), {e2:.1e} (C^T mu)")
    o_r = force_fn(x0, ii, jj); o_f = force_full(x0, ii, jj)
    dpe = abs(float(o_r[1]) - float(o_f[1])); dfm = float(jnp.max(jnp.abs(o_r[2] - o_f[2])))
    dq = float(jnp.max(jnp.abs(o_r[3]['q_e'] - o_f[3]['q_e'])))
    check('same step energy, forces and charges', dpe < 1e-7 and dfm < 1e-6 and dq < 1e-9,
          f"|dPE| {dpe:.1e} kcal/mol, max |dF| {dfm:.1e} kcal/mol/A, max |dq| {dq:.1e} e")

    # ---- 2. dW/ds = -Psi_full . q ----
    print("\n2. voltage ramp: dW/ds = -Psi_full . q(s) at fixed positions")
    psi_k = np.array([psi_lo, psi_up]) * KCAL_PER_VOLT
    worst = 0.0
    for s in (0.25, 0.75):
        h = 0.05
        Wp = float(force_fn(x0, ii, jj, None, s + h)[1]); Wm = float(force_fn(x0, ii, jj, None, s - h)[1])
        c = force_fn(x0, ii, jj, None, s)[3]
        pq = psi_k[0] * float(c['qlow']) + psi_k[1] * float(c['qup'])
        fd = (Wp - Wm) / (2 * h)
        worst = max(worst, abs(fd + pq) / abs(pq))
        print(f"     s {s}: dW/ds {fd:+.6f}, -Psi.q {-pq:+.6f} kcal/mol; Q_lower {float(c['qlow']):+.5f} e")
    check('dW/ds = -Psi.q', worst < 1e-6, f"max relative difference {worst:.1e}")

    # ---- 3. layer charges ----
    c1 = o_r[3]
    ql = np.asarray(c1['qlayer'])
    nlo = len(info['layers']['lower'])
    d3 = max(abs(ql[:nlo].sum() - float(c1['qlow'])), abs(ql[nlo:].sum() - float(c1['qup'])))
    print("\n3. per-layer electrode charges (bottom to top): " + " ".join(f"{v:+.4f}" for v in ql))
    check('layers add up to the electrode totals', d3 < 1e-12, f"max |difference| {d3:.1e} e")

    # ---- 4. Poisson accumulator after one step ----
    print("\n4. Poisson accumulator vs poisson.profile on the same configuration", flush=True)
    x0b, pe0, f0, comps0, mu0 = force_fn(x0, ii, jj, None, 0.0)
    S0 = {'x': x0b, 'v': Dj['v'], 'f': f0, 'nhc': (jnp.zeros(1),) * 3, 'step': jnp.array(1)}
    carry = parts['init_carry'](S0, x0b, ii, jj, cnt, (mu0, mu0, mu0), pe0, f0)
    run = make_runner(parts['scan_body'])
    carry1, h1 = run(carry, nsteps=1)
    P = jax.device_get(carry1['pois'])
    xs1 = np.asarray(carry1['S']['x']); mu1 = np.asarray(carry1['mu'][0])
    area = float(D['box'][0] * D['box'][1])
    ze = xs1[cpm['eidx'], 2]
    zc, rho_b, E_b, psi_b, _ = profile_binned(dz, P['q'], P['p'], ze, P['qe'], area)
    q_full = np.asarray(D['q']).copy(); q_full[cpm['eidx']] = P['qe']
    gm = np.zeros(D['nat'], bool); gm[cpm['eidx']] = True
    zc2, rho_d, E_d, psi_d = profile(xs1[:, 2], q_full, area, gauss=gm, mu_z=mu1[:, 2], zmin=0.0,
                                     zmax=float(D['box'][2]), dz=dz)
    n = min(len(zc), len(zc2))
    e4 = np.abs(psi_b[:n] - psi_d[:n]).max()
    check('same Psi(z)', int(P['n']) == 1 and e4 < 1e-9,
          f"{int(P['n'])} sample, max |dPsi| {e4:.1e} V over {n} bins; drop across the cell "
          f"{psi_b[-1] - psi_b[0]:+.4f} V at s = {float(h1['psi_scale'][0]):.3f}")

    # ---- 5. MD through the ramp ----
    print(f"\n5. NVE through a 0 -> {args.dv} V ramp over {ramp} steps", flush=True)
    carry2, h2 = run(carry1, nsteps=79)
    s = np.concatenate([[0.0], np.asarray(h1['psi_scale']), np.asarray(h2['psi_scale'])])
    ql_ = np.concatenate([[float(comps0['qlow'])], np.asarray(h1['qlow']), np.asarray(h2['qlow'])])
    qu_ = np.concatenate([[float(comps0['qup'])], np.asarray(h1['qup']), np.asarray(h2['qup'])])
    pe = np.concatenate([[float(pe0)], np.asarray(h1['pe']), np.asarray(h2['pe'])])
    ke0 = float(0.5 * jnp.sum(Dj['mass'][:, None] * Dj['v'] ** 2) / 4184000.0)
    ke = np.concatenate([[ke0], np.asarray(h1['ke']), np.asarray(h2['ke'])])
    te = pe + ke
    pq = psi_k[0] * ql_ + psi_k[1] * qu_
    W = np.concatenate([[0.0], np.cumsum(np.diff(s) * 0.5 * (pq[1:] + pq[:-1]))])
    H = te + W
    print(f"     s: {s[0]:.3f} -> {s[ramp]:.3f} (step {ramp}) -> {s[-1]:.3f}; Q_lower {ql_[0]:+.4f} -> "
          f"{ql_[-1]:+.4f} e")
    # TE fluctuates by ~+-1 kcal/mol step to step (the same band as without a ramp), so
    # compare 20-step means at the start and the end of the run
    dTE = te[-20:].mean() - te[:20].mean(); dH = H[-20:].mean() - H[:20].mean()
    print(f"     TE {te[0]:.4f} -> {te[-1]:.4f} kcal/mol; W_psi {W[-1]:+.4f}; 20-step means: TE "
          f"{dTE:+.4f}, TE + W_psi {dH:+.4f}; spread of TE + W_psi over the run "
          f"{H.max() - H.min():.4f}, of TE after the ramp {te[ramp:].max() - te[ramp:].min():.4f}")
    check('TE + W_psi conserved through the ramp',
          abs(dH) < 0.1 * abs(W[-1]) and abs(dTE) > 0.5 * abs(W[-1]) and abs(W[-1]) > 2.0,
          f"drift of the mean {dH:+.3f} vs W_psi {W[-1]:+.3f} kcal/mol (TE alone {dTE:+.3f})")
    print('\nALL PASS' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
