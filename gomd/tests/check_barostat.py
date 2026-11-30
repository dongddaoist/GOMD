"""
tests/check_barostat.py — N2 checks for the C-rescale barostat (task 4).

    python -m gomd.tests.check_barostat [--ref-dir pkg] [--input-dir md-input]
                                        [--skip-nb]

  1. The molecular scaling (virial 'scale') on md-input, alpha = 0.99 and 1.01:
     every site's offset from its molecular centre of mass (so every bond vector
     and lone-pair offset) is unchanged; the centres of mass move to alpha times
     their positions (minimum image in the new box); re-placing the lone pairs
     from the scaled atoms gives the scaled lone pairs; velocities relative to the
     centre of mass are unchanged; the centre-of-mass kinetic energy and the
     total momentum scale by 1 / alpha^2 and 1 / alpha.
  2. The Euler-Maruyama step of Eq. 5 (barostat.crescale_delta) on a toy with a
     known NPT distribution: A(V) = (V - Va)^2 / (2 kappa Va), so
     P_int = -(V - Va) / (kappa Va) and rho(V) ~ exp(-(A + P0 V) / kT) is Gaussian
     with mean Va (1 - kappa P0) and variance kT kappa Va. The volume is small
     (Va = 5, kT = 1, kappa = 0.1), so that a kT/V term in the drift (the V-form
     term that the change to eps = ln V cancels) would shift the mean by ~0.11,
     about 50 standard errors; the control run adds it and must fail. Three
     (tau_p, beta_T) pairs: the distribution must not depend on them. 2,000
     independent walkers, h = 0.001 (Euler-Maruyama bias ~ h / tau_V).
  2b. (N3) Coupled groups of axes, through barostat.make_crescale's own step: on
     A(L) = sum_a k (L_a - L0)^2 / 2 at P0 = 0 a group of n axes with the common
     length l has the exact density l^(n-1) exp(-n k (l - L0)^2 / 2kT) (the flat
     measure on the free lengths). Isotropic, semi-isotropic, anisotropic and
     isotropic with z fixed: each group's mean and variance, and the fixed axis stays.
  2c. (N3) Per-axis scaling alpha = (0.99, 1, 1.01): rigid molecules, centres of
     mass and their velocities per axis.
  4. (N3) PME with a changing box: tables(x, box=b) of the pass built for the input
     box equal a pass built for b (same grid); the molecular virial with PME equals
     central differences of the classical PE with PME (pairs inside rc - 0.02 A, so
     none crosses the cutoff); the PME and explicit-k virials are printed side by side
     (they differ by the explicit-k truncation at the input's kmax).
  3. The neighbor list under compression (classical md-input, zero velocities,
     dt = 0.001 fs so that only the barostat moves the sites): a forced move of
     d eps = -0.006 (linear 0.998) every step for 50 steps (linear 0.908 in all)
     with a scheduled rebuild at step 50, which counts the pairs inside rc that
     the stale list missed. With the compression term in the drift trigger the
     list is rebuilt once (1 - alpha_cum) rlist / 2 reaches the 0.49 A trigger
     (alpha_cum ~ 0.925) and nothing is missed; without it (baro_nb_bound=False)
     the build of step 1 is kept until step 50, when pairs from beyond
     rlist = 13 A sit at 0.908 x 13 = 11.8 A < rc, and are missed.
Exit code 0 when all pass. Results (RTX 5070, 2026-11-28): GOMD_DOCUMENTATION.md 4.41.
"""
from __future__ import annotations
import argparse, sys
import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref-dir', default='pkg')
    ap.add_argument('--input-dir', default='md-input')
    ap.add_argument('--skip-nb', action='store_true', help='skip check 3')
    ap.add_argument('--walkers', type=int, default=2000)
    ap.add_argument('--toy-steps', type=int, default=60000)
    args = ap.parse_args(argv)
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    from gomd.io.assembly_loader import load_m2_system
    from gomd.main_scan import build_Dj
    from gomd.forces.ewald import build_kvectors, self_energy
    from gomd.forces.neighbor import build_neighbor_pairs
    from gomd.forces.neighbor_ondevice import exclusions_to_flat
    from gomd.forces.recip_shared import make_recip
    from gomd.forces.dummy import update_dummy_coords
    from gomd.species import molecules
    from gomd.virial import make_virial
    from gomd.barostat import crescale_delta
    from gomd import thermostat as nhc_mod
    ok = True

    def check(name, cond, detail=''):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(': ' + detail) if detail else ''}", flush=True)

    D = load_m2_system(args.input_dir, args.ref_dir)
    box_np = np.asarray(D['box'], float)
    kx, ky, kz = build_kvectors(D['box'], *D['klimit'])
    recip = make_recip(D['box'], D['q'], kx, ky, kz, D['alpha'])
    Dj = build_Dj(D)
    mol = molecules(D)['mol']
    vir = make_virial(Dj, mol, recip, None)
    nat = D['nat']
    dm = Dj['dummy']
    box = jnp.asarray(box_np)
    print(f"md-input: {nat} sites, {vir['nmol']} molecules, box {box_np[0]:.4f} A, "
          f"backend {jax.default_backend()}")

    # ---------------- 1. molecular scaling ----------------
    print("1. molecular scaling (the barostat move)")
    x = update_dummy_coords(Dj['x'], dm['jik'], dm['adummy'], dm['bdummy'], dm['cdummy'], box, nat)
    v = Dj['v']
    ld = np.asarray(D['ldummy'], bool)
    m = np.where(ld, 0.0, np.asarray(D['mass']))
    molj = np.asarray(mol)
    M = np.bincount(molj, weights=m)

    def com_vel(vv):
        vv = np.where(ld[:, None], 0.0, np.asarray(vv))
        P = np.stack([np.bincount(molj, weights=m * vv[:, a]) for a in range(3)], 1)
        return P / M[:, None]

    off = jax.jit(vir['offsets'])
    scl = jax.jit(vir['scale'])
    for a in (0.99, 1.01):
        x2, v2, b2 = scl(x, v, box, a)
        d1 = np.asarray(off(x, box)); d2 = np.asarray(off(x2, b2))
        e_off = float(np.abs(d2 - d1).max())
        c1 = np.asarray(x - off(x, box)); c2 = np.asarray(x2 - off(x2, b2))
        dc = c2 - a * c1
        dc -= np.asarray(b2) * np.round(dc / np.asarray(b2))
        e_com = float(np.abs(dc).max())
        xr = update_dummy_coords(x2, dm['jik'], dm['adummy'], dm['bdummy'], dm['cdummy'], b2, nat)
        dl = np.asarray(xr - x2)[ld]
        dl -= np.asarray(b2) * np.round(dl / np.asarray(b2))
        e_lp = float(np.abs(dl).max()) if dl.size else 0.0
        V1 = com_vel(v); V2 = com_vel(v2)
        u1 = np.asarray(v)[~ld] - V1[molj[~ld]]; u2 = np.asarray(v2)[~ld] - V2[molj[~ld]]
        e_int = float(np.abs(u2 - u1).max()) / float(np.abs(u1).max())
        K1 = float(np.sum(vir['kinetic'](v))); K2 = float(np.sum(vir['kinetic'](v2)))
        P1 = (m[:, None] * np.asarray(v)).sum(0); P2 = (m[:, None] * np.asarray(v2)).sum(0)
        e_K = abs(K2 * a * a / K1 - 1.0)
        # the total momentum is ~0 (removed in NVT): measure against sum m |v|
        e_P = float(np.abs(P2 * a - P1).max() / (m[:, None] * np.abs(np.asarray(v))).sum(0).max())
        e_box = float(np.abs(np.asarray(b2) - a * box_np).max())
        check(f"alpha {a}: offsets, centres of mass, lone pairs, box",
              e_off < 1e-9 and e_com < 1e-9 and e_lp < 1e-6 and e_box < 1e-12,
              f"max offset change {e_off:.1e} A, centre-of-mass error {e_com:.1e} A, lone pairs "
              f"re-placed from the scaled atoms differ by {e_lp:.1e} A, box {e_box:.1e} A")
        check(f"alpha {a}: velocities", e_int < 1e-12 and e_K < 1e-12 and e_P < 1e-9,
              f"internal velocities rel. change {e_int:.1e}; K_com x alpha^2 / K_com - 1 = {e_K:.1e}; "
              f"total momentum x alpha rel. error {e_P:.1e}")

    # ---------------- 2. toy SDE stationary distribution ----------------
    print("2. Eq. 5 on a toy with a known NPT distribution (Gaussian in V)")
    kT, Va, kappa, P0 = 1.0, 5.0, 0.1, 1.0
    mean_ex = Va * (1.0 - kappa * P0); var_ex = kT * kappa * Va
    h = 1e-3
    nW, nS = int(args.walkers), int(args.toy_steps)

    def run_toy(tau, beta, spurious=False, seed=0):
        tau_V = tau * kappa / beta
        n_dis = int(10 * tau_V / h)                   # drop 10 relaxation times

        def step(c, inp):
            eps, s1, s2 = c
            k, key = inp
            V = jnp.exp(eps)
            P_int = -(V - Va) / (kappa * Va) + (kT / V if spurious else 0.0)
            R = jax.random.normal(key, eps.shape, jnp.float64)
            w = k >= n_dis
            return (eps + crescale_delta(P0, P_int, V, beta, tau, h, kT, R),
                    s1 + jnp.where(w, V, 0.0), s2 + jnp.where(w, V * V, 0.0)), None

        @jax.jit
        def go(key):
            keys = jax.random.split(key, nS)
            z = jnp.zeros((nW,))
            (_, s1, s2), _ = jax.lax.scan(step, (jnp.full((nW,), jnp.log(mean_ex)), z, z),
                                          (jnp.arange(nS), keys))
            return s1, s2
        s1, s2 = (np.asarray(a) for a in go(jax.random.PRNGKey(seed)))
        n = nS - n_dis
        mw = s1 / n
        mu = float(mw.mean())
        # variance about the mean of all walkers: a walker's variance about its own
        # mean is short by about 2 tau_V / (its sampling time)
        vw = s2 / n - 2.0 * mw * mu + mu * mu
        return (mu, float(mw.std(ddof=1) / np.sqrt(nW)),
                float(vw.mean()), float(vw.std(ddof=1) / np.sqrt(nW)), tau_V)

    for tau, beta in ((1.0, kappa), (0.25, kappa), (1.0, 3 * kappa)):
        mu, se_mu, var, se_var, tau_V = run_toy(tau, beta)
        zm = (mu - mean_ex) / se_mu; zv = (var - var_ex) / se_var
        # Euler-Maruyama on a linear (OU) drift widens the variance by about h / (2 tau_V)
        bias = var_ex * h / (2 * tau_V)
        check(f"tau_p {tau:g}, beta_T {beta:g} (tau_V {tau_V:.3g}): mean and variance of V",
              abs(zm) < 4 and abs(var - var_ex) < 4 * se_var + 2 * bias,
              f"<V> {mu:.5f} +- {se_mu:.5f} (exact {mean_ex:g}, z {zm:+.1f}); var {var:.5f} +- "
              f"{se_var:.5f} (exact {var_ex:g}, z {zv:+.1f}; time-step bias ~ +{bias:.4f})")
    mu, se_mu, var, se_var, _ = run_toy(1.0, kappa, spurious=True)
    zm = (mu - mean_ex) / se_mu
    check("control: a kT/V term in the drift (the V form's) is detected", abs(zm) > 10,
          f"<V> {mu:.5f} +- {se_mu:.5f}, z {zm:+.1f} against the exact {mean_ex:g}")

    # ---------------- 2b. groups of axes (N3) ----------------
    print("2b. coupled groups of axes (make_crescale, N3) on a toy with a known distribution")
    from gomd.barostat import make_crescale
    from gomd.thermostat import GASK_KCAL
    from gomd.virial import ATM_PER_KCAL_MOL_A3 as ATMc
    L0, kk = 2.0, 10.0                       # A(L) = sum_a kk (L_a - L0)^2 / 2, P0 = 0, kT = 1
    nW2, nS2, nD2 = int(args.walkers), int(args.toy_steps), 10000
    # exact: a group of n axes with the common length l has density
    # l^(n-1) exp(-n kk (l - L0)^2 / 2) (the flat measure on the free lengths)
    lg = np.linspace(1e-6, 2 * L0, 200001)

    def exact(nn):
        w = lg ** (nn - 1) * np.exp(-nn * kk * (lg - L0) ** 2 / 2.0)
        w /= w.sum()
        m = float((w * lg).sum())
        return m, float((w * (lg - m) ** 2).sum())

    for mode, fixed in (('isotropic', ''), ('semiisotropic', ''), ('anisotropic', ''),
                        ('isotropic', 'z')):
        bst = make_crescale(0.0, 0.3 / ATMc, 1.0, 1, 1.0, 1.0 / GASK_KCAL, seed=3,
                            coupling=mode, fixed=fixed)
        Gt = jnp.asarray(bst['groups']); ngt = jnp.asarray(bst['ng']); free = jnp.asarray(
            bst['groups'].sum(axis=0) > 0)
        dlt = jax.vmap(bst['delta'], in_axes=(0, 0, 0))

        def step2(c, k):
            lnL, s1, s2 = c
            L = jnp.exp(lnL)                                          # (nW, 3)
            V = jnp.prod(L, axis=1)
            Paa = -(L / V[:, None]) * kk * (L - L0)                   # W_aa / V, no kinetic part
            Pg = (Paa @ Gt.T) / ngt                                   # mean over each group
            d = dlt(Pg, V, jnp.arange(nW2) * 1000003 + k)             # independent walkers
            lnL = lnL + (d / ngt) @ Gt                                # each axis: d eps_g / n_g
            w = k >= nD2
            return (lnL, s1 + jnp.where(w, L, 0.0), s2 + jnp.where(w, L * L, 0.0)), None

        @jax.jit
        def go2():
            z3 = jnp.zeros((nW2, 3))
            (_, s1, s2), _ = jax.lax.scan(step2, (jnp.full((nW2, 3), np.log(L0)), z3, z3),
                                          jnp.arange(nS2))
            return s1, s2
        s1, s2 = (np.asarray(a) / (nS2 - nD2) for a in go2())
        msg = []; okm = True
        for g, lab in enumerate(bst['labels']):
            a0 = 'xyz'.index(lab[0])
            m_ex, v_ex = exact(int(bst['ng'][g]))
            mw = s1[:, a0]; mt = float(mw.mean()); se = float(mw.std(ddof=1) / np.sqrt(nW2))
            vt = float(np.mean(s2[:, a0] - 2 * mw * mt + mt * mt))
            okm &= abs(mt - m_ex) < 4 * se + 1e-4 and abs(vt / v_ex - 1) < 0.03
            msg.append(f"{lab}: <L> {mt:.5f} +- {se:.5f} (exact {m_ex:.5f}), var {vt:.5f} (exact {v_ex:.5f})")
        fixed_ok = bool(np.all(np.abs(s1[:, ~np.asarray(free)] - L0) < 1e-12)) if fixed else True
        check(f"{mode}" + (f", {fixed} fixed" if fixed else "") + ": each group's length samples "
              f"its exact distribution", okm and fixed_ok, "; ".join(msg)
              + ("; the fixed axis stays put" if fixed else ""))

    # ---------------- 2c. per-axis scaling (N3) ----------------
    a3 = jnp.asarray([0.99, 1.0, 1.01])
    x2, v2, b2 = scl(x, v, box, a3)
    d1 = np.asarray(off(x, box)); d2 = np.asarray(off(x2, b2))
    c1 = np.asarray(x - off(x, box)); c2 = np.asarray(x2 - off(x2, b2))
    dc = c2 - np.asarray(a3) * c1
    dc -= np.asarray(b2) * np.round(dc / np.asarray(b2))
    V1 = com_vel(v); V2 = com_vel(v2)
    e_v = float(np.abs(V2 * np.asarray(a3) - V1).max() / np.abs(V1).max())
    check("per-axis scaling alpha = (0.99, 1, 1.01): rigid molecules, centres and velocities per axis",
          float(np.abs(d2 - d1).max()) < 1e-9 and float(np.abs(dc).max()) < 1e-9 and e_v < 1e-12,
          f"offsets {np.abs(d2 - d1).max():.1e} A, centres of mass {np.abs(dc).max():.1e} A, "
          f"centre-of-mass velocities x alpha {e_v:.1e}")

    # ---------------- 4. PME with a changing box (N3) ----------------
    print("4. PME with a changing box (classical md-input)")
    from gomd.forces.pme import make_recip_pme
    from gomd.forces.all_forces import compute_all_forces
    Rp = make_recip_pme(D['box'], D['q'], D['alpha'], spacing=1.0, order=6)
    bs = box * jnp.asarray([1.012, 0.995, 1.004])
    xs = x * (bs / box)
    Rq = make_recip_pme(np.asarray(bs), D['q'], D['alpha'], grid=Rp['grid'], order=6)
    t1 = jax.jit(lambda y, b: Rp['tables'](y, box=b))(xs, bs); t2 = jax.jit(Rq['tables'])(xs)
    e1, e2 = float(Rp['energy'](t1)), float(Rq['energy'](t2))
    df = float(jnp.max(jnp.abs(Rp['force'](t1) - Rq['force'](t2))) / jnp.max(jnp.abs(Rq['force'](t2))))
    check("PME tables at a traced box = a PME pass built for that box (same grid)",
          abs(e1 - e2) < 1e-9 * abs(e2) and df < 1e-10,
          f"E {e1:.8f} vs {e2:.8f} kcal/mol, force rel {df:.1e}")
    # the molecular virial with PME against central differences of the classical PE
    Dv = dict(Dj); Dv['use_segsum_pair'] = False
    vir_p = make_virial(Dv, mol, Rp, None)
    xn = np.asarray(x)
    ii0, jj0 = build_neighbor_pairs(xn, D['box'], D['rcut'], skin=1.0, exclusions=D['excl_set'])
    dd = xn[jj0] - xn[ii0]; dd -= box_np * np.round(dd / box_np)
    inner = np.sum(dd * dd, axis=1) <= (D['rcut'] - 0.02) ** 2
    i2, j2 = jnp.asarray(ii0[inner]), jnp.asarray(jj0[inner])
    Wp = np.asarray(jax.jit(lambda: vir_p['virial'](x, box, None, i2, j2, 'molecular'))())
    Wx = np.asarray(jax.jit(lambda: vir['virial'](x, box, None, i2, j2, 'molecular'))())
    anchor = x - off(x, box)
    ews = self_energy(D['q'], D['alpha'])
    kxj, kyj, kzj = jnp.asarray(kx), jnp.asarray(ky), jnp.asarray(kz)

    @jax.jit
    def pe_s(s):
        b = box * (1.0 + s)
        xq = update_dummy_coords(x + anchor * s, dm['jik'], dm['adummy'], dm['bdummy'], dm['cdummy'], b, nat)
        rts = Rp['tables'](xq, box=b)
        return compute_all_forces(xq, Dv, i2, j2, kxj, kyj, kzj, ews,
                                  recip_ef=(Rp['energy'](rts), Rp['force'](rts)), box=b)[0]
    dl = 1e-6
    fd = np.array([-(float(pe_s(jnp.asarray(np.eye(3)[a] * dl))) - float(pe_s(jnp.asarray(-np.eye(3)[a] * dl))))
                   / (2 * dl) for a in range(3)])
    err = float(np.max(np.abs(fd - Wp.sum(axis=0))))
    check("molecular virial with PME = central differences of the classical PE with PME",
          err < 1e-6 * float(np.abs(Wp).max()),
          f"W_aa {Wp.sum(axis=0).round(4)} vs {fd.round(4)} kcal/mol, max diff {err:.1e} "
          f"({err / float(np.abs(Wp).max()):.1e} of the largest term)")
    ir = vir['names'].index('recip')
    drr = float(np.max(np.abs(Wp[ir] - Wx[ir])))
    dtot = float(np.max(np.abs(Wp.sum(0) - Wx.sum(0))))
    Vb = float(np.prod(box_np))
    # information only: the explicit-k sum stops at the input's kmax (7/7/7 on md-input,
    # exp(-k^2 / 4 alpha^2) ~ 0.016 at the cutoff), PME (1 A grid) goes much further
    print(f"     note: reciprocal virial {Wp[ir].round(3)} (PME) vs {Wx[ir].round(3)} (explicit-k, "
          f"kmax {'/'.join(str(k) for k in D['klimit'])}) kcal/mol; the total differs by "
          f"{dtot:.3f} kcal/mol = {dtot / Vb * ATMc:.2f} atm (the explicit-k truncation)")

    # ---------------- 3. neighbor list under compression ----------------
    if not args.skip_nb:
        print("3. neighbor list under forced compression (linear 0.998 per step, 50 steps)")
        from gomd.integrator_scan import make_md_step, make_runner
        Dn = dict(Dj); Dn['dt'] = 0.001
        Dn['v'] = jnp.zeros_like(Dj['v'])
        ii0, jj0 = build_neighbor_pairs(np.asarray(D['x']), D['box'], D['rcut'], skin=1.0,
                                        exclusions=D['excl_set'])
        capacity = int(ii0.size * 1.6)
        rlist2 = float((D['rcut'] + 1.0) ** 2)
        excl_flat = exclusions_to_flat(D['excl_set'], nat)
        E = D['ensemble']
        nhc_p = nhc_mod.make_nhc_params(E['Tset'], E['ndof'], E['nnos'], E['qfreq'], Dn['dt'])
        fake = {'every': 1, 'P0': 0.0, 'check': False,
                'delta': lambda P, V, n: jnp.asarray(-0.006, jnp.float64)}
        ewself = self_energy(D['q'], D['alpha'])
        res = {}
        for bound in (True, False):
            parts = make_md_step(Dn, jnp.asarray(kx), jnp.asarray(ky), jnp.asarray(kz), ewself,
                                 excl_flat, capacity, 50, rlist2, nhc_params=nhc_p,
                                 natreal=E['natreal'], recip=recip, dynamic_box=True,
                                 virial=vir, barostat=fake, baro_nb_bound=bound)
            x0 = parts['place_dummies'](Dn['x'])
            ii, jj, cnt = parts['rebuild'](x0)
            _, pe0, f0, _, _ = parts['force_fn'](x0, ii, jj)
            S0 = {'x': x0, 'v': Dn['v'], 'f': f0, 'step': jnp.array(1),
                  'nhc': (jnp.asarray(E['xlogs']), jnp.asarray(E['vlogs']), jnp.asarray(E['glogs']))}
            z = jnp.zeros((nat, 3))
            c0 = parts['init_carry'](S0, x0, ii, jj, cnt, (z, z, z), pe0, f0)
            c1, hist = make_runner(parts['scan_body'])(c0, nsteps=50)
            nb = jax.device_get(c1['nb'])
            res[bound] = (int(nb['missed']), int(nb['nbuild']), int(nb['nextra']),
                          float(np.asarray(hist['vol'])[-1]) / float(np.prod(box_np)),
                          int(nb['overflow']))
            print(f"     compression term {'on ' if bound else 'off'}: {res[bound][1]} rebuilds "
                  f"({res[bound][2]} on the drift trigger), V/V0 at the end {res[bound][3]:.4f}, "
                  f"pairs missed {res[bound][0]}, overflows {res[bound][4]}")
        check("with the compression term the list is rebuilt in time (nothing missed)",
              res[True][0] == 0 and res[True][2] >= 1 and res[True][4] == 0,
              f"{res[True][2]} drift-trigger rebuilds, {res[True][0]} pairs missed")
        check("control: without it the stale list misses pairs", res[False][0] > 0,
              f"{res[False][0]} pairs inside rc missing at the step-50 rebuild")

    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
