"""
selftest.py — GOMD self-test, building its reference on the fly from pkg/.

    python -m gomd.selftest --input-dir ./md-input --ref-dir ./pkg

Checks (each prints PASS / FAIL):
  1. every classical force term is the exact negative gradient of its energy
     (analytic F vs JAX autodiff, fp64) — matching the reference alone did not
     catch the torsion sign bug, this does
  2. lone-pair force redistribution = exact chain rule of the site placement
  3. torsion energy and force: GOMD vs the reference pkg
  4. Nose-Hoover chain half step: GOMD vs the reference nhc_integrate
  5. MLIP plumbing: mock MLIP server round trip, forces vs finite differences
     of its energy, eV -> kcal/mol conversion, zero force on lone-pair sites
  6. SCF solvers (polarizable force fields): PCG and Jacobi reach the same
     dipoles at a tight tolerance, and PCG warm-started from a 1%-biased guess
     returns to the converged energy (the case that defeats the Jacobi
     step-change test)
  7. on-device neighbor build = host cell-list build (pairs within fp32
     rounding of rlist excepted), (i,j)-ordered, padded with (0,0)
  8. the shared k-space pass (recip_shared) = the separate ones: classical
     reciprocal energy and force, SCF field, and the k-space Q-mu force in
     closed form vs autodiff
     (8b: smooth PME = a converged explicit-k sum; 8c, task 4: PME at a traced,
     changed box = a PME pass built for that box)
  9. virial (task 4): the molecular virial = central differences of the
     classical potential energy under molecular scaling, and its reciprocal
     term under affine scaling = the reference's analytic Ewald tensor
 10. barostat (task 4): the molecular scaling keeps the molecules rigid and
     scales their centres of mass and the centre-of-mass kinetic energy, and the
     C-rescale step samples the known NPT distribution of a toy (Gaussian in V)

Runs on the CPU by default (it is a correctness test, not a benchmark);
--gpu runs it on the default JAX backend instead.
Exit code 0 only if every check passes.
"""
from __future__ import annotations
import argparse, copy, os, sys, time


def main(argv=None):
    ap = argparse.ArgumentParser(description='GOMD self-test')
    ap.add_argument('--input-dir', default='./md-input')
    ap.add_argument('--ref-dir', default='./pkg')
    ap.add_argument('--gpu', action='store_true', help='use the default JAX backend, not the CPU')
    ap.add_argument('--skip-mlip', action='store_true')
    ap.add_argument('--skip-pol', action='store_true', help='skip the SCF solver check (6)')
    args = ap.parse_args(argv)
    args.input_dir = os.path.abspath(args.input_dir)
    args.ref_dir = os.path.abspath(args.ref_dir)
    if not args.gpu:
        os.environ['JAX_PLATFORMS'] = 'cpu'
    from jax import config
    config.update('jax_enable_x64', True)
    import jax, jax.numpy as jnp
    import numpy as np

    from gomd.io.assembly_loader import load_m2_system
    from gomd.forces.neighbor import build_neighbor_pairs
    from gomd.forces.pair_splined import splined_pair_energy_force
    from gomd.forces.bonded import bond_energy_force, bend_energy_force, torsion_energy_force
    from gomd.forces.ewald import build_kvectors, reciprocal_energy_force, exclusion_correction
    from gomd.forces.dummy import update_dummy_coords, dummy_force_redistribution
    from gomd import thermostat as T

    results = []
    def report(name, ok, detail):
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    t0 = time.time()
    D = load_m2_system(args.input_dir, args.ref_dir)
    print(f"system loaded in {time.time()-t0:.0f}s: nat={D['nat']} ndummy={D['ndummy']}  "
          f"jax {jax.__version__} on {jax.devices()[0].platform}", flush=True)
    J = jnp.asarray
    nat = D['nat']; box = J(D['box'])
    dm = D['dummy']; jik, ad, bd, cd = J(dm['jik']), J(dm['adummy']), J(dm['bdummy']), J(dm['cdummy'])
    x = update_dummy_coords(J(D['x']), jik, ad, bd, cd, box, nat)
    real = ~np.asarray(D['ldummy'])
    ii, jj = build_neighbor_pairs(np.asarray(x), D['box'], D['rcut'], skin=1.0, exclusions=D['excl_set'])
    ii, jj = J(ii), J(jj)
    kx, ky, kz = [J(a) for a in build_kvectors(D['box'], *D['klimit'])]
    rc2 = D['rcut'] ** 2

    # ---- 1. analytic force vs autodiff, per term ----
    terms = {
        'pair (vdW + real-space elec)': lambda y: splined_pair_energy_force(
            y, ii, jj, J(D['atomtype']), J(D['typee']), J(D['coefft_m']), J(D['coeffft_m']),
            J(D['zs']), D['deltainv'], rc2, box, nat),
        'bond': lambda y: bond_energy_force(y, J(D['conn']['bonds']), J(D['ffb']['stretch']), box, nat),
        'bend': lambda y: bend_energy_force(y, J(D['conn']['bends']), J(D['ffb']['bend']), box, nat),
        'torsion': lambda y: torsion_energy_force(y, J(D['conn']['torts']), J(D['ffb']['twist']),
                                                  J(D['ffb']['nprms']), box, nat, D['max_torsion_terms']),
        'Ewald reciprocal': lambda y: reciprocal_energy_force(y, J(D['q']), box, kx, ky, kz, D['alpha']),
        'Ewald exclusion correction': lambda y: exclusion_correction(
            y, J(D['excl_qq']), J(D['excl_i']), J(D['excl_j']), box, D['alpha'], nat),
    }
    # The exclusion-correction energy uses the reference's Abramowitz-Stegun erfc
    # polynomial (|error| ~1e-7) while its force uses the exact derivative, so
    # it agrees with -grad E to ~1e-5 only; every other term is exact.
    limit = {'Ewald exclusion correction': 1e-4}
    f_sites = jnp.zeros((nat, 3))
    for name, fn in terms.items():
        e, f = fn(x)
        g = jax.grad(lambda y: fn(y)[0])(x)
        rel = float(jnp.max(jnp.abs(f + g)) / jnp.maximum(jnp.max(jnp.abs(g)), 1e-300))
        f_sites = f_sites + f
        tol = limit.get(name, 1e-8)
        report(f"force = -dE/dx, {name}", rel < tol, f"max rel diff {rel:.1e} (limit {tol:g})")

    # ---- 2. lone-pair redistribution vs chain rule ----
    place = lambda y: update_dummy_coords(y, jik, ad, bd, cd, box, nat)
    exact = -jax.grad(lambda y: -jnp.sum(jax.lax.stop_gradient(f_sites) * place(y)))(x)
    red = dummy_force_redistribution(f_sites, x, jik, ad, bd, cd, box, nat)
    rel = float(jnp.max(jnp.abs((red - exact)[real])) / jnp.max(jnp.abs(exact[real])))
    report("lone-pair force redistribution = chain rule", rel < 1e-10, f"max rel diff {rel:.1e}")

    # ---- 3. torsion vs reference pkg ----
    import forces as ref_forces                      # pkg/ (on sys.path via the loader)
    torts = np.asarray(D['conn']['torts'])
    e_g, f_g = terms['torsion'](x)
    e_r, f_r = ref_forces.compute_torsion_forces(
        np.ascontiguousarray(np.asarray(x).T), torts, int(torts.shape[1]),
        np.asarray(D['ffb']['twist']), np.asarray(D['ffb']['nprms']), np.asarray(D['box']),
        np.asarray(D['box']) * 0.5, np.zeros((3, nat)))
    rel = float(np.max(np.abs(f_r.T - np.asarray(f_g))) / np.max(np.abs(np.asarray(f_g))))
    de = abs(float(e_g) - float(e_r))
    report("torsion GOMD vs reference", rel < 1e-10 and de < 1e-8,
           f"force max rel diff {rel:.1e}, energy diff {de:.1e} kcal/mol")

    # ---- 4. NHC half step vs reference ----
    import input_parser, integrator as RI
    import main as refmain
    cwd = os.getcwd()
    try:
        os.chdir(args.input_dir)
        st0 = input_parser.load_simulation(args.input_dir)
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            refmain.setup_system(st0)
    finally:
        os.chdir(cwd)
    worst = 0.0
    for nnos in (1, 3):
        st = copy.deepcopy(st0)
        st.params.nnos = nnos
        for a in (st.thermostat.xlogs, st.thermostat.vlogs, st.thermostat.glogs):
            a[1:] = 0.0
        if nnos == 3:
            st.thermostat.vlogs[1] = 3e-3; st.thermostat.vlogs[2] = -2e-3
        RI.init_thermostat(st); RI.init_integration(st)
        P = T.make_nhc_params(st.Tset, st.ndof, nnos, st.params.qfreq, st.params.delt)
        mass = J(st.atoms.mass); nd = J(~st.atoms.ldummy)[:, None]
        v = J(st.atoms.v.T.copy())
        s = tuple(J(a[:nnos].copy()) for a in (st.thermostat.xlogs, st.thermostat.vlogs, st.thermostat.glogs))
        half = jax.jit(lambda v, s: T.nhc_half(v, mass, nd, s, P))
        m = ~st.atoms.ldummy
        for _ in range(3):
            RI.nhc_integrate(st)
            v, s = half(v, s)
            vr = st.atoms.v.T
            worst = max(worst, float(np.max(np.abs(np.asarray(v)[m] - vr[m])) / np.max(np.abs(vr[m]))))
            for a, b in zip(s, (st.thermostat.xlogs, st.thermostat.vlogs)):
                b = b[:nnos]
                worst = max(worst, float(np.max(np.abs(np.asarray(a) - b) / np.maximum(np.abs(b), 1e-300))))
    report("Nose-Hoover chain half step vs reference (chain 1 and 3)", worst < 1e-12,
           f"max rel diff {worst:.1e}")

    # ---- 5. MLIP plumbing (mock server) ----
    if not args.skip_mlip:
        from gomd.mlip.client import MLIPProvider, EV_TO_KCAL
        from gomd.mlip.elements import numbers_from_masses, formula
        numbers = numbers_from_masses(D['mass'], D['ldummy'])
        xs = np.asarray(x)
        p = MLIPProvider.start('mock', numbers, D['box'], xs)
        rng = np.random.default_rng(1)
        xt = xs.copy(); xt[real] += rng.normal(0, 0.02, (int(real.sum()), 3))
        e, f = p(xt)
        h = 1e-5; worst = 0.0
        for i in rng.choice(np.flatnonzero(real), 6, replace=False):
            for k in range(3):
                xp = xt.copy(); xp[i, k] += h; xm = xt.copy(); xm[i, k] -= h
                fd = -(p(xp)[0] - p(xm)[0]) / (2 * h)
                worst = max(worst, abs(fd - f[i, k]) / max(abs(f[i, k]), 1e-6))
        lp_zero = bool(np.all(f[~real] == 0))
        p.close()
        report("MLIP server round trip (mock): force vs finite difference",
               worst < 1e-5 and lp_zero,
               f"max rel diff {worst:.1e}; lone-pair sites zero force: {lp_zero}; "
               f"elements {formula(numbers)}")

    # ---- 7. on-device neighbor build vs the host cell-list build ----
    from gomd.forces.neighbor_ondevice import exclusions_to_flat, build_neighbor_ondevice_count
    rl = D['rcut'] + 1.0
    cap = int(ii.shape[0] * 1.25)
    di, dj, dn = build_neighbor_ondevice_count(x, box, rl * rl, exclusions_to_flat(D['excl_set'], nat),
                                               nat=nat, capacity=cap)
    dn = int(dn)
    kd = np.asarray(di[:dn]).astype(np.int64) * nat + np.asarray(dj[:dn])
    kh = np.asarray(ii).astype(np.int64) * nat + np.asarray(jj)
    diff = np.setxor1d(kd, kh)
    xs = np.asarray(x)
    dv = xs[diff % nat] - xs[diff // nat]
    dv -= D['box'] * np.round(dv / D['box'])
    edge = np.abs(np.sqrt(np.sum(dv * dv, axis=1)) - rl)
    pad = bool(np.all(np.asarray(di[dn:]) == 0) and np.all(np.asarray(dj[dn:]) == 0))
    report("on-device neighbor build = host build", bool(np.all(edge < 1e-4)) and pad and
           bool(np.all(np.diff(kd) > 0)),
           f"{dn} vs {kh.size} pairs; {diff.size} differ, all within {edge.max() if diff.size else 0:.1e} A "
           f"of rlist (fp32 test); (i,j)-ordered, padding (0,0): {pad}")

    # ---- 8. shared k-space pass vs the separate ones ----
    from gomd.forces.recip_shared import make_recip
    from gomd.forces.pol_field import _recip_field
    R = make_recip(D['box'], D['q'], kx, ky, kz, D['alpha'])
    qj = J(D['q'])
    rt = R['tables'](x)
    e_ref, f_ref = reciprocal_energy_force(x, qj, box, kx, ky, kz, D['alpha'])
    E_ref = _recip_field(x, qj, box, kx, ky, kz, D['alpha'])
    mu_t = J(np.random.default_rng(3).normal(0.0, 0.05, (nat, 3)))
    g_ref = jax.grad(lambda y: jnp.sum(mu_t * _recip_field(y, qj, box, kx, ky, kz, D['alpha'])))(x)
    relm = lambda a, b: float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))
    d = {'energy': abs(float(R['energy'](rt)) - float(e_ref)) / abs(float(e_ref)),
         'force': relm(R['force'](rt), f_ref), 'field': relm(rt['field'], E_ref),
         'Q-mu force': relm(R['qmu_grad'](rt, mu_t), g_ref)}
    report("shared k-space pass = separate passes", max(d.values()) < 1e-10,
           ', '.join(f"{k} {v:.1e}" for k, v in d.items()))

    # ---- 8b. smooth PME vs a converged explicit-k sum (2026-11-18) ----
    from gomd.forces.pme import make_recip_pme
    kc = [J(a) for a in build_kvectors(D['box'], 14, 14, 14)]          # exp(-k^2/4a^2) ~ 6e-8 at the cut
    Rc = make_recip(D['box'], D['q'], *kc, D['alpha'])
    Pm = make_recip_pme(D['box'], D['q'], D['alpha'], spacing=1.0, order=8)
    rc_, rp_ = Rc['tables'](x), Pm['tables'](x)
    d = {'energy': abs(float(Pm['energy'](rp_)) - float(Rc['energy'](rc_))) / abs(float(Rc['energy'](rc_))),
         'force': relm(Pm['force'](rp_), Rc['force'](rc_)), 'field': relm(rp_['field'], rc_['field']),
         'Q-mu force': relm(Pm['qmu_grad'](rp_, mu_t), Rc['qmu_grad'](rc_, mu_t))}
    report(f"smooth PME ({Pm['desc']}) = explicit-k 14/14/14", max(d.values()) < 1e-5,
           ', '.join(f"{k} {v:.1e}" for k, v in d.items()))
    # 8c (task 4, N3): PME at a traced box = a PME pass built for that box (same grid);
    # every site scales with the box, as the NPT barostat's lengths do
    bt = box * J([1.012, 0.995, 1.004])
    xt = x * (bt / box)
    Pt = make_recip_pme(np.asarray(bt), D['q'], D['alpha'], grid=Pm['grid'], order=8)
    ra, rb = Pm['tables'](xt, box=bt), Pt['tables'](xt)
    d8c = {'energy': abs(float(Pm['energy'](ra)) - float(Pt['energy'](rb))) / abs(float(Pt['energy'](rb))),
           'force': relm(Pm['force'](ra), Pt['force'](rb)),
           'Q-mu force': relm(Pm['qmu_grad'](ra, mu_t), Pt['qmu_grad'](rb, mu_t))}
    report("PME at a changed box (traced) = a PME pass built for that box", max(d8c.values()) < 1e-12,
           ', '.join(f"{k} {v:.1e}" for k, v in d8c.items()))

    # ---- 9. virial (task 4, N1) ----
    from gomd.main_scan import build_Dj
    from gomd.virial import make_virial
    from gomd.species import molecules
    from gomd.forces.all_forces import compute_all_forces
    from gomd.forces.ewald import self_energy
    Dv = build_Dj(D); Dv['use_segsum_pair'] = False           # fp64 pair kernel
    vir = make_virial(Dv, molecules(D)['mol'], R)
    # pairs listed only inside rc - 0.02 A: no pair crosses rc at the strains below
    xn = np.asarray(x); i_n, j_n = np.asarray(ii), np.asarray(jj)
    dd = xn[j_n] - xn[i_n]; dd -= D['box'] * np.round(dd / D['box'])
    inner = np.sum(dd * dd, axis=1) <= (D['rcut'] - 0.02) ** 2
    i2, j2 = J(i_n[inner]), J(j_n[inner])
    Wm = np.asarray(jax.jit(lambda: vir['virial'](x, box, None, i2, j2, 'molecular'))())
    anchor = x - vir['offsets'](x, box)
    ews = self_energy(D['q'], D['alpha'])

    @jax.jit
    def pe_strained(s):
        bs = box * (1.0 + s)
        xs = update_dummy_coords(x + anchor * s, jik, ad, bd, cd, bs, nat)
        rts = R['tables'](xs, box=bs)
        return compute_all_forces(xs, Dv, i2, j2, kx, ky, kz, ews,
                                  recip_ef=(R['energy'](rts), R['force'](rts)), box=bs)[0]
    dl = 1e-6
    fd = np.array([-(float(pe_strained(J(np.eye(3)[a] * dl))) - float(pe_strained(J(-np.eye(3)[a] * dl))))
                   / (2 * dl) for a in range(3)])
    err = float(np.max(np.abs(fd - Wm.sum(axis=0))))
    report("virial: molecular strain derivative = central differences of the classical PE",
           err < 1e-6 * float(np.abs(Wm).max()),
           f"W_aa {Wm.sum(axis=0).round(4)} vs {fd.round(4)} kcal/mol, max diff {err:.1e} "
           f"({err / float(np.abs(Wm).max()):.1e} of the largest term)")
    sys.path.insert(0, args.ref_dir)
    import ewald as ref_ewald
    _, _, vt_ref = ref_ewald._reciprocal_space(
        np.ascontiguousarray(xn.T), nat, np.arange(nat, dtype=np.int64), np.asarray(D['q'], float),
        float(D['alpha']), np.asarray(D['box'], float).copy(), int(D['klimit'][0]),
        int(D['klimit'][1]), int(D['klimit'][2]), True)
    Wa = np.asarray(jax.jit(lambda: vir['virial'](x, box, None, ii, jj, 'affine'))())
    wr = Wa[vir['names'].index('recip')]
    dr = float(np.max(np.abs(wr - np.diag(vt_ref))) / np.max(np.abs(wr)))
    report("virial: reciprocal term (affine strain) = the reference's analytic Ewald tensor", dr < 1e-10,
           f"{wr.round(4)} vs {np.diag(vt_ref).round(4)} kcal/mol, rel {dr:.1e}")

    # ---- 10. barostat (task 4, N2) ----
    from gomd.barostat import crescale_delta
    a_s = 0.99
    v_in = J(D['v'])
    x2, v2, b2 = jax.jit(vir['scale'])(x, v_in, box, a_s)
    d1 = np.asarray(vir['offsets'](x, box)); d2 = np.asarray(vir['offsets'](x2, b2))
    c1 = np.asarray(x) - d1; c2 = np.asarray(x2) - d2
    dc = c2 - a_s * c1; dc -= np.asarray(b2) * np.round(dc / np.asarray(b2))
    K1 = float(jnp.sum(vir['kinetic'](v_in))); K2 = float(jnp.sum(vir['kinetic'](v2)))
    e_s = max(float(np.abs(d2 - d1).max()), float(np.abs(dc).max()))
    report("barostat: molecular scaling keeps the molecules rigid and scales their centres",
           e_s < 1e-9 and abs(K2 * a_s ** 2 / K1 - 1) < 1e-12,
           f"alpha {a_s}: offsets and centre-of-mass positions within {e_s:.1e} A; "
           f"K_com x alpha^2 / K_com - 1 = {K2 * a_s ** 2 / K1 - 1:.1e}")
    # Eq. 5 on a toy with a Gaussian NPT distribution in V (mean Va (1 - kappa P0),
    # variance kT kappa Va); 500 walkers, h = 1e-3, tau_V = 1/3; a kT/V drift term
    # would move the mean by ~0.11 (about 25 standard errors)
    kT_, Va_, kap_, P0_, tau_, beta_, h_ = 1.0, 5.0, 0.1, 1.0, 1.0, 0.3, 1e-3
    nW_, nS_, nD_ = 500, 40000, 4000

    def _toy_step(c, inp):
        eps, s1, s2 = c
        k, key = inp
        V = jnp.exp(eps)
        P_int = -(V - Va_) / (kap_ * Va_)
        R = jax.random.normal(key, eps.shape, jnp.float64)
        w = k >= nD_
        return (eps + crescale_delta(P0_, P_int, V, beta_, tau_, h_, kT_, R),
                s1 + jnp.where(w, V, 0.0), s2 + jnp.where(w, V * V, 0.0)), None
    zt = jnp.zeros((nW_,))
    (_, s1t, s2t), _ = jax.jit(lambda ks: jax.lax.scan(
        _toy_step, (jnp.full((nW_,), np.log(4.5)), zt, zt), (jnp.arange(nS_), ks)))(
        jax.random.split(jax.random.PRNGKey(7), nS_))
    mw = np.asarray(s1t) / (nS_ - nD_); mt = float(mw.mean())
    vt_ = float(np.mean(np.asarray(s2t) / (nS_ - nD_) - 2 * mw * mt + mt * mt))
    se_m = float(mw.std(ddof=1) / np.sqrt(nW_))
    m_ex, v_ex = Va_ * (1 - kap_ * P0_), kT_ * kap_ * Va_
    report("barostat: C-rescale step (Eq. 5) samples a known NPT distribution",
           abs(mt - m_ex) < 4 * se_m and abs(vt_ / v_ex - 1) < 0.03,
           f"<V> {mt:.4f} +- {se_m:.4f} (exact {m_ex:g}), var {vt_:.4f} (exact {v_ex:g})")

    # ---- 6. SCF solvers: PCG vs Jacobi ----
    if not args.skip_pol and D.get('pol_data') is not None:
        from gomd.forces.polarization_full import make_polarization_parts
        from gomd.forces.polarization import solve_scf, solve_scf_pcg, COULOMB_CONST
        pp = make_polarization_parts(D, kx, ky, kz, scf_max_iter=200, solver='pcg')
        G = jax.jit(pp['geometry'])(x, ii, jj)
        Ef = jax.jit(pp['field'])(x, ii, jj)
        al, arf = pp['alpha_atom'], pp['arf']
        fac = (G['rx'], G['ry'], G['rz'], G['tfact'], G['three_zf_l5'])
        e_std = lambda m: float(-0.5 * COULOMB_CONST * jnp.sum(Ef * m))
        mu_j, n_j = solve_scf(Ef, al, ii, jj, *fac, jnp.zeros((nat, 3)), arf, 1e-24, nat, 200, 0)
        mu_p, n_p, _ = solve_scf_pcg(Ef, al, ii, jj, *fac, None, arf, 1e-24, nat, 200, 0)
        scale = float(jnp.max(jnp.abs(mu_j)))
        dmu = float(jnp.max(jnp.abs(mu_p - mu_j))) / scale
        e_ref = e_std(mu_j)
        de = abs(e_std(mu_p) - e_ref)
        report("SCF: PCG = Jacobi at tight tolerance", dmu < 1e-8 and de < 1e-6,
               f"max rel dipole diff {dmu:.1e}, E_pol diff {de:.1e} kcal/mol "
               f"(E_pol {e_ref:.4f}; {int(n_p)} vs {int(n_j)} T.mu products)")
        mu_b = 1.01 * mu_j
        mw, nw, rw = solve_scf_pcg(Ef, al, ii, jj, *fac, mu_b, arf, 1e-8, nat, 200, 0)
        e_w = e_std(mw) - 0.5 * COULOMB_CONST * float(jnp.sum(mw * rw))
        mjw, njw = solve_scf(Ef, al, ii, jj, *fac, mu_b, arf, 1e-8, nat, 200, 0)
        report("SCF: PCG warm start from a 1%-biased guess, tolpol 1e-8", abs(e_w - e_ref) < 0.1,
               f"energy error {e_w - e_ref:+.5f} kcal/mol after {int(nw)} products "
               f"(Jacobi from the same guess: {e_std(mjw) - e_ref:+.4f} after {int(njw)})")

        # ---- 6b. mixed-precision pair kernels and the strided pair order (2026-11-29) ----
        from gomd.forces.neighbor_ondevice import compact_pairs, round_capacity
        rc2_ = (float(D['rcut']) + 0.05) ** 2
        cap_ = round_capacity(int(ii.size), 32)
        c1i, c1j, n1 = compact_pairs(x, ii, jj, D['box'], rc2_, cap_)
        c3i, c3j, n3 = compact_pairs(x, ii, jj, D['box'], rc2_, cap_, stride=32)
        key = lambda a, b: np.sort(np.asarray(a, np.int64) * nat + np.asarray(b, np.int64))
        same = int(n1) == int(n3) and np.array_equal(key(c1i, c1j), key(c3i, c3j))
        tp0 = D['pol_data']['tolpol']; D['pol_data']['tolpol'] = 1e-12
        p64 = make_polarization_parts(D, kx, ky, kz, scf_max_iter=200, solver='pcg', lp_damping=True)
        p32 = make_polarization_parts(D, kx, ky, kz, scf_max_iter=200, solver='pcg', lp_damping=True,
                                      precision='mixed')
        D['pol_data']['tolpol'] = tp0
        e64, f64_, m64, _ = jax.jit(p64['compute'])(x, c3i, c3j)
        e32, f32_, m32, _ = jax.jit(p32['compute'])(x, c3i, c3j)
        df = float(jnp.max(jnp.abs(f32_ - f64_))) / float(jnp.max(jnp.abs(f64_)))
        dm = float(jnp.max(jnp.abs(m32 - m64))) / float(jnp.max(jnp.abs(m64)))
        dE = abs(float(e32) - float(e64))
        report("polarization: fp32 pair kernels with fp64 sums = fp64; strided pair order = list order",
               same and df < 1e-5 and dm < 1e-5 and dE < 1e-3,
               f"same {int(n3)} pairs in both orders: {same}; mixed vs fp64 (tolpol 1e-12, lone-pair "
               f"damping on): forces {df:.1e}, dipoles {dm:.1e} of their max, E_pol {dE:.1e} kcal/mol "
               f"(of {float(e64):.2f})")

    n_ok = sum(results)
    print(f"\n{n_ok}/{len(results)} checks passed ({time.time()-t0:.0f}s)")
    return 0 if n_ok == len(results) else 1


if __name__ == '__main__':
    sys.exit(main())
