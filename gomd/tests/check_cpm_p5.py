"""
tests/check_cpm_p5.py — P5 checks on md-input3 (205 A slab, PME 1 A / order 6,
dV = 2 V): damped electrode charges (--cpm-rate) and the slab dispersion
correction (--slab-dispersion).

    python -m gomd.tests.check_cpm_p5 [--ref-dir pkg]

Damped charges (rate 0.3):
  1. the exact constant-potential solution is a fixed point of the damped update:
     classical, and polarizable (charges and dipoles from the coupled solve
     -> the same charges, dipoles, energy and forces back), with zero update
     work, dV_el = dV and no potential spread;
  2. the logged work of one update equals the step-energy change at fixed
     positions, W(q_new) - W(q_prev), given the previous state's external
     potential (exact: the energy is quadratic in q, dipole response included);
  3. classical NVE at rate 0.3, 200 steps: TE moves by W_q, TE - W_q stays flat,
     and the electrodes lag the applied dV.
Slab dispersion:
  4. the C6 table per vdW type pair = the coefficients the splines use per
     charge-type pair;
  5. the grid energy = the direct pair sum over all sites (no grid);
  6. force = -dE/dx (central differences);
  7. against WMI-MD's surftrunc (3,600 slices): same energy; how far its
     missing-pair force is from the exact gradient.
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
    ap.add_argument('--rate', type=float, default=0.3)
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
    from gomd.forces.slab_dispersion import make_slab_dispersion, reference_energy, surftrunc_energy_force
    from gomd.integrator_scan import make_md_step, make_runner
    from gomd.cpm import make_cpm, KCAL_PER_VOLT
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
    ii0, jj0 = build_neighbor_pairs(np.asarray(D['x']), D['box'], D['rcut'], skin=1.0, exclusions=D['excl_set'])
    keep = ~(frozen[ii0] & frozen[jj0]); ii0, jj0 = ii0[keep], jj0[keep]
    is_e = np.zeros(D['nat'], bool); is_e[cpm['eidx']] = True
    xcap = int(np.sum(is_e[ii0] != is_e[jj0]) * 1.3) + 64
    Dj = build_Dj(D)
    Dj['use_segsum_pair'] = False            # fp64 pair kernel: smooth energy for differences
    common = (Dj, jnp.asarray(kx), jnp.asarray(ky), jnp.asarray(kz), self_energy(D['q'], D['alpha']),
              exclusions_to_flat(D['excl_set'], D['nat']), int(ii0.size * 1.25), 0, (D['rcut'] + 1.0) ** 2)
    kw = dict(recip=recip, frozen=frozen, cpm=cpm, cross_capacity=xcap, cpm_rate=args.rate)
    P_cls = make_md_step(*common, **kw)
    P_pol = make_md_step(*common, polarization_fn=jax.jit(pol['compute']), pol_parts=pol, use_aspc=True, **kw)
    f_cls = jax.jit(P_cls['force_fn']); f_pol = jax.jit(P_pol['force_fn'])
    x0 = jax.jit(P_cls['place_dummies'])(jnp.asarray(D['x']))
    ii, jj, cnt = P_cls['rebuild'](x0)
    n_e = len(cpm['eidx']); nlo = cpm['n_lower']
    print(f"md-input3: {D['nat']} sites, dV {args.dv} V, rate {args.rate}, {recip['desc']}", flush=True)

    # ---- 1. exact solution = fixed point ----
    print("\n1. the exact constant-potential solution is a fixed point of the damped update")
    for lab, ff in (('classical', f_cls), ('polarizable', f_pol)):
        o_ex = ff(x0, ii, jj)                                   # q_prev None: exact solve
        q_ex = o_ex[3]['q_e']; mu_ex = o_ex[4]
        o_d = ff(x0, ii, jj, mu_ex, None, q_ex, mu_ex)          # damped step from the exact state
        dq = float(jnp.max(jnp.abs(o_d[3]['q_e'] - q_ex)))
        dpe = abs(float(o_d[1]) - float(o_ex[1])); dfm = float(jnp.max(jnp.abs(o_d[2] - o_ex[2])))
        dmu = float(jnp.max(jnp.abs(o_d[4] - mu_ex))) if mu_ex is not None else 0.0
        c = o_d[3]
        # polarizable: both solves stop at tolpol 1e-12 (|alpha r| <= 1e-6), and the
        # potentials see the dipoles through C^T: limits at that level
        cl = lab == 'classical'
        tol_q, tol_v = (1e-12, 1e-6) if cl else (1e-8, 1e-3)
        check(f'{lab}: same state back', dq < tol_q and dpe < 1e-5 and dfm < 1e-4 and dmu < 1e-5,
              f"max |dq| {dq:.1e} e, |dPE| {dpe:.1e} kcal/mol, max |dF| {dfm:.1e} kcal/mol/A"
              + (f", max |dmu| {dmu:.1e} e A" if mu_ex is not None else ""))
        check(f'{lab}: no update work, electrodes at dV',
              abs(float(c['dWq'])) < 1e-6 and abs(float(c['dv_el']) - args.dv) < tol_v
              and float(c['phi_rms']) < tol_v,
              f"dW_q {float(c['dWq']):+.1e} kcal/mol, dV_el {float(c['dv_el']):+.8f} V, "
              f"rms spread {float(c['phi_rms']) * 1e3:.1e} mV")

    # ---- 2. update work = energy change at fixed positions ----
    print("\n2. the logged update work = W(q_new) - W(q_prev) at fixed positions")
    r = args.rate
    for lab, ff in (('classical', f_cls), ('polarizable', f_pol)):
        o_ex = ff(x0, ii, jj); q_ex = o_ex[3]['q_e']; mu_ex = o_ex[4]
        rng = np.random.default_rng(3)
        pert = rng.normal(size=n_e); pert -= pert.mean()
        q_prev = q_ex + jnp.asarray(0.002 * pert)                 # charges off the minimum
        o1a = ff(x0, ii, jj, mu_ex, None, q_prev, mu_ex)           # finds the step's target
        q_tgt = (o1a[3]['q_e'] - (1 - r) * q_prev) / r             # q* (independent of q_prev)
        q_back = (q_prev - r * q_tgt) / (1 - r)                    # damps onto q_prev itself
        o0 = ff(x0, ii, jj, mu_ex, None, q_back, mu_ex)            # state at q_prev, dipoles relaxed
        # the update q_prev -> q_new, with the previous state's external potential
        o1 = ff(x0, ii, jj, mu_ex, None, q_prev, mu_ex, o0[3]['phi_ext'])
        dW = float(o1[1]) - float(o0[1]); wq = float(o1[3]['dWq'])
        wq_held = float(o1a[3]['dWq'])                               # dipoles held at mu(q_new)
        back = float(jnp.max(jnp.abs(o0[3]['q_e'] - q_prev)))
        rel = abs(dW - wq) / abs(dW)
        check(f'{lab}: dW_q = dW', rel < 1e-6 and back < 1e-10,
              f"W(q_new) - W(q_prev) {dW:+.6f}, logged {wq:+.6f} kcal/mol (relative {rel:.1e}; "
              f"{abs(dW - wq_held) / abs(dW):.1e} with the dipole potential of q_new only); update "
              f"moved the charges by {float(jnp.max(jnp.abs(o1[3]['q_e'] - q_prev))):.1e} e")

    # ---- 3. classical NVE at rate r ----
    print(f"\n3. classical NVE, rate {r}, 200 steps of {D['dt']} fs", flush=True)
    o_ex = f_cls(x0, ii, jj)
    S0 = {'x': o_ex[0], 'v': Dj['v'], 'f': o_ex[2], 'nhc': (jnp.zeros(1),) * 3, 'step': jnp.array(1)}
    carry = P_cls['init_carry'](S0, o_ex[0], ii, jj, cnt, (jnp.zeros((D['nat'], 3)),) * 3, o_ex[1], o_ex[2],
                                q_e=o_ex[3]['q_e'], phi_ext=o_ex[3]['phi_ext'])
    carry, h = make_runner(P_cls['scan_body'])(carry, nsteps=200)
    ke0 = float(0.5 * jnp.sum(Dj['mass'][:, None] * Dj['v'] ** 2) / 4184000.0)
    te = np.concatenate([[float(o_ex[1]) + ke0], np.asarray(h['pe']) + np.asarray(h['ke'])])
    Wq = np.concatenate([[0.0], np.cumsum(np.asarray(h['dWq']))])
    H = te - Wq
    dve = np.asarray(h['dv_el'])
    print(f"     TE {te[0]:.4f} -> {te[-1]:.4f}; W_q {Wq[-1]:+.4f}; TE - W_q spread {H.max() - H.min():.4f}, "
          f"TE spread {te.max() - te.min():.4f} kcal/mol; dV_el {dve.min():.4f}..{dve.max():.4f} V, "
          f"rms site spread up to {np.asarray(h['phi_rms']).max() * 1e3:.2f} mV")
    t = np.arange(len(H))
    sH = np.polyfit(t, H, 1)[0]; sW = np.polyfit(t, Wq, 1)[0]
    dH40 = H[-40:].mean() - H[:40].mean()
    print(f"     slopes: TE - W_q {sH:+.2e}, W_q {sW:+.2e} kcal/mol/step (ratio {sH / sW:+.2f})")
    check('TE - W_q conserved', (H.max() - H.min()) < 2.5 and abs(dH40) < 0.3 * abs(Wq[-1]),
          f"drift of the 40-step means {dH40:+.3f} vs W_q {Wq[-1]:+.3f} kcal/mol")
    check('the electrodes lag the applied dV', np.abs(dve - args.dv).max() > 1e-5,
          f"max |dV_el - dV| {np.abs(dve - args.dv).max() * 1e3:.3f} mV")

    # ---- 4-7. slab dispersion ----
    print("\n4. dispersion coefficients")
    vt_all = np.asarray(D['vdw_type']); C6 = np.asarray(D['vdw_C6']); at = np.asarray(D['atomtype'])
    worst = 0.0
    for (a, b), c in D['c6_charge_pairs'].items():
        ia = np.flatnonzero(at == a)[0]; ib = np.flatnonzero(at == b)[0]
        worst = max(worst, abs(C6[vt_all[ia], vt_all[ib]] - c))
    check('C6 per vdW type pair = the splines\' C per charge-type pair', worst == 0.0,
          f"{len(D['c6_charge_pairs'])} charge-type pairs, max |difference| {worst:.1e}")
    sd = make_slab_dispersion(D, dz=0.05)
    print(f"     {sd['desc']}")
    xs = np.asarray(x0); rc = float(D['rcut']); area = sd['info']['area']
    E_grid = float(jax.jit(sd['energy'])(x0))
    sel = vt_all >= 0
    E_dir = reference_energy(xs[:, 2], vt_all, C6, area, rc)
    print("\n5. grid energy vs the direct pair sum")
    check('E_disp(grid) = E_disp(direct)', abs(E_grid - E_dir) / abs(E_dir) < 1e-5,
          f"{E_grid:.6f} vs {E_dir:.6f} kcal/mol (relative {abs(E_grid - E_dir) / abs(E_dir):.1e})")
    print("\n6. force = -dE/dx")
    ef = jax.jit(sd['energy_force']); E0, F = ef(x0); F = np.asarray(F)
    mob = np.flatnonzero(~frozen & ~np.asarray(D['ldummy']))
    zl = info['lower_z'][1]
    cand = list(mob[np.argsort(np.abs(xs[mob, 2] - zl))[:2]]) + [int(mob[len(mob) // 2])]
    en = jax.jit(sd['energy']); hh = 1e-4; w6 = 0.0
    for a in cand:
        xp = np.asarray(x0).copy(); xp[a, 2] += hh; xm = np.asarray(x0).copy(); xm[a, 2] -= hh
        fd = -(float(en(jnp.asarray(xp))) - float(en(jnp.asarray(xm)))) / (2 * hh)
        w6 = max(w6, abs(fd - F[a, 2]) / max(abs(F[a, 2]), 1e-6))
        print(f"     atom {a + 1} ({xs[a, 2] - zl:+.2f} A from the lower inner layer): -dE/dz {fd:+.8f}, "
              f"F_z {F[a, 2]:+.8f} kcal/mol/A")
    check('force = -dE/dz', w6 < 1e-4 and np.abs(F[:, :2]).max() == 0.0,
          f"max relative difference {w6:.1e}; lateral components zero")
    print("\n7. against WMI-MD's surftrunc (histogram, 3,600 slices of the slab box)")
    E_st, F_st = surftrunc_energy_force(xs[:, 2], vt_all, C6, area, rc, float(D['box'][2]))
    check('same tail energy', abs(E_st - E_dir) / abs(E_dir) < 2e-3,
          f"surftrunc {E_st:.4f}, direct {E_dir:.4f} kcal/mol ({(E_st / E_dir - 1) * 100:+.3f} %)")
    m = mob
    dF = F_st[m] - F[m, 2]
    near = np.abs(xs[m, 2] - zl) < 6.0
    print(f"     z force on mobile sites: exact gradient rms {np.sqrt(np.mean(F[m, 2] ** 2)):.2e}, max "
          f"{np.abs(F[m, 2]).max():.2e}; surftrunc rms {np.sqrt(np.mean(F_st[m] ** 2)):.2e}, max "
          f"{np.abs(F_st[m]).max():.2e}; difference rms {np.sqrt(np.mean(dF ** 2)):.2e}, max "
          f"{np.abs(dF).max():.2e} kcal/mol/A (within 6 A of the lower electrode: rms "
          f"{np.sqrt(np.mean(dF[near] ** 2)):.2e})")
    print('\nALL PASS' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
