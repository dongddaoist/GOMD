"""
tests/check_virial.py — N1 checks for the virial, the pressure and the bulk
dispersion tail (task 4), on md-input (8,716 sites, LiFSI in F5DEE), classical
and polarizable (PCG, tolpol 1e-12, lone-pair damping on as in the driver).

    python -m gomd.tests.check_virial [--ref-dir pkg] [--input-dir md-input]
                                      [--skip-pol] [--timing]

  1. molecular virial against central differences of the step's own potential
     energy under molecular scaling (fp64 pair kernel, tabulated erfc, the SCF
     re-solved at every strain), per axis, at two step sizes; the pairs inside
     the cutoff are counted at +-delta (a pair crossing rc makes the energy jump).
     Target: 1e-6 of the largest virial component (classical); 1e-5 polarizable,
     where the production energy's tabulated erfc (linear interpolation) has a
     derivative off by ~5e-6 of the largest component (1b separates it).
  1b. (polarizable) the same with the exact erfc in the SCF field. Target 1e-6.
  2. the same at fixed dipoles on the virial's own energy function, with the pairs
     listed only inside rc - 0.02 A (autodiff against differences of one function).
  3. the identity W_mol = W_at,pot - sum_i d_i F_i: exact with F = -dU/dx of the
     same function (autodiff); with the step's own forces (hand-written) to their
     consistency with the energy (the Ewald exclusion force takes the analytic
     derivative of erf where the energy uses the A&S polynomial).
  4. affine strain (every site scales, lone pairs too): the pair virial against
     r (x) f with the force spline (the force spline is the exact derivative of
     the energy spline); the reciprocal virial against the reference's analytic
     Ewald tensor (pkg/ewald._reciprocal_space).
  5. the dispersion tail against a numerical integral of the full pair potential
     A exp(-B r) - C r^-6 + 0.5e-4 (12/B)^12 r^-12 beyond rc.
  6. (--timing) the cost of one virial evaluation, three diagonal components and
     the trace only, against one force evaluation (no pair compaction here).
Exit code 0 when all pass. Results (RTX 5070, 2026-11-28): GOMD_DOCUMENTATION.md 4.40.
"""
from __future__ import annotations
import argparse, os, sys, time
import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref-dir', default='pkg')
    ap.add_argument('--input-dir', default='md-input')
    ap.add_argument('--skip-pol', action='store_true')
    ap.add_argument('--timing', action='store_true')
    ap.add_argument('--deltas', default='1e-8,3e-8')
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
    from gomd.forces.polarization_full import make_polarization_parts
    from gomd.integrator_scan import make_md_step
    from gomd.species import molecules
    from gomd.virial import (make_virial, dispersion_tail, ATM_PER_KCAL_MOL_A3, KE_UNIT)
    ok = True

    def check(name, cond, detail=''):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(': ' + detail) if detail else ''}", flush=True)

    D = load_m2_system(args.input_dir, args.ref_dir)
    D['pol_data']['tolpol'] = 1e-12
    box_np = np.asarray(D['box'], float); V = float(np.prod(box_np))
    kx, ky, kz = build_kvectors(D['box'], *D['klimit'])
    recip = make_recip(D['box'], D['q'], kx, ky, kz, D['alpha'])
    Dj = build_Dj(D)
    Dj['use_segsum_pair'] = False            # fp64 pair kernel: smooth energy for differences
    ewself = self_energy(D['q'], D['alpha'])
    ii0, jj0 = build_neighbor_pairs(np.asarray(D['x']), D['box'], D['rcut'], skin=1.0,
                                    exclusions=D['excl_set'])
    capacity = int(ii0.size * 1.25)
    rlist2 = float((D['rcut'] + 1.0) ** 2)
    rcut2 = float(D['rcut']) ** 2
    excl_flat = exclusions_to_flat(D['excl_set'], D['nat'])
    mol = molecules(D)['mol']
    box = jnp.asarray(box_np)
    print(f"md-input: {D['nat']} sites, {int(mol.max()) + 1} molecules, box {box_np[0]:.4f} A, "
          f"V {V:.1f} A^3, rc {D['rcut']} A, backend {jax.default_backend()}")

    # ---------------- 5. dispersion tail (no force field evaluation needed) ----------------
    print("5. dispersion tail against quadrature of the full pair potential beyond rc")
    tail = dispersion_tail(D)
    vt = np.asarray(D['vdw_type']); n = np.bincount(vt, minlength=D['vdw_C6'].shape[0]).astype(float)
    A = np.asarray(D['vdw_A']); B = np.asarray(D['vdw_B']); C = np.asarray(D['vdw_C6'])
    rc = float(D['rcut'])
    tg, wg = np.polynomial.legendre.leggauss(400)
    t = 0.5 / rc * (tg + 1.0); wt = 0.5 / rc * wg            # t = 1/r on (0, 1/rc)
    r = 1.0 / t
    E_q = 0.0; W_q = 0.0; e_short = 0.0
    for a in range(len(n)):
        for b in range(len(n)):
            npair = n[a] * n[b] - (n[a] if a == b else 0.0)
            if npair == 0 or (A[a, b] == 0 and C[a, b] == 0):
                continue
            if B[a, b] < 1e-6:
                u = A[a, b] / r ** 12 - C[a, b] / r ** 6
                du = -12 * A[a, b] / r ** 13 + 6 * C[a, b] / r ** 7
                us = A[a, b] / r ** 12
            else:
                aa = 0.5e-4 * (12.0 / B[a, b]) ** 12
                u = A[a, b] * np.exp(-B[a, b] * r) - C[a, b] / r ** 6 + aa / r ** 12
                du = (-A[a, b] * B[a, b] * np.exp(-B[a, b] * r) + 6 * C[a, b] / r ** 7
                      - 12 * aa / r ** 13)
                us = A[a, b] * np.exp(-B[a, b] * r) + aa / r ** 12
            jac = wt / t ** 2                                  # dr = dt / t^2
            E_q += npair * 2.0 * np.pi / V * np.sum(r ** 2 * u * jac)
            W_q += -npair * 2.0 * np.pi / (3.0 * V) * np.sum(r ** 3 * du * jac)
            e_short += npair * 2.0 * np.pi / V * np.sum(r ** 2 * us * jac)
    Et = tail['energy'](V); Wt = tail['virial'](V)
    check('E_tail = -(2 pi / 3 V rc^3) sum C', abs(E_q - Et) < 1e-6 * abs(Et),
          f"formula {Et:.6f}, quadrature {E_q:.6f} kcal/mol (repulsive parts beyond rc {e_short:.2e})")
    check('W_tail,aa = 2 E_tail (virial route)', abs(W_q - Wt) < 1e-6 * abs(Wt),
          f"formula {Wt:.6f}, quadrature {W_q:.6f} kcal/mol; P_tail "
          f"{tail['pressure'](V) * ATM_PER_KCAL_MOL_A3:.3f} atm")

    variants = [('classical', False)] + ([] if args.skip_pol else [('polarizable', True)])
    for label, pol in variants:
        print(f"=== {label} ===", flush=True)
        pol_parts = polfn = None
        if pol:
            pol_parts = make_polarization_parts(D, kx, ky, kz, scf_max_iter=400, solver='pcg',
                                                recip=recip, lp_damping=True, lp_damping_a=2.5)
            polfn = jax.jit(pol_parts['compute'])
        parts = make_md_step(Dj, jnp.asarray(kx), jnp.asarray(ky), jnp.asarray(kz), ewself,
                             excl_flat, capacity, 0, rlist2, polarization_fn=polfn, recip=recip,
                             natreal=D['ensemble']['natreal'])
        force = jax.jit(lambda x, i, j, m, b: parts['force_fn'](x, i, j, m, box_now=b))
        vir = make_virial(Dj, mol, recip, pol_parts)
        names = vir['names']
        vjit = jax.jit(vir['virial'], static_argnames=('mode', 'diag'))
        terms = jax.jit(vir['strained_terms'], static_argnames=('mode',))
        offs = jax.jit(vir['offsets'])

        x0 = jax.jit(parts['place_dummies'])(Dj['x'])
        ii, jj, cnt = jax.jit(parts['rebuild'])(x0)
        x0, pe0, f0, comps0, mu0 = force(x0, ii, jj, None, box)
        mu0 = mu0 if pol else None
        W = np.asarray(vjit(x0, box, mu0, ii, jj, mode='molecular'))        # (ncomp, 3)
        Wsum = W.sum(axis=0)
        scale = np.abs(W).max()
        print("   molecular virial W_aa (kcal/mol):")
        for k, nm in enumerate(names):
            print(f"     {nm:>7}: {W[k, 0]:+14.6f} {W[k, 1]:+14.6f} {W[k, 2]:+14.6f}")
        print(f"     {'total':>7}: {Wsum[0]:+14.6f} {Wsum[1]:+14.6f} {Wsum[2]:+14.6f}")
        K = np.asarray(jax.jit(lambda v: vir['kinetic'](v, 'molecular'))(Dj['v']))
        Pd = (K + Wsum + Wt) / V * ATM_PER_KCAL_MOL_A3
        print(f"   input configuration and velocities: P {Pd.mean():+.2f} atm (xx {Pd[0]:+.2f}, yy "
              f"{Pd[1]:+.2f}, zz {Pd[2]:+.2f}); kinetic {K.mean() / V * ATM_PER_KCAL_MOL_A3:+.2f}, "
              + ", ".join(f"{nm} {W[k].mean() / V * ATM_PER_KCAL_MOL_A3:+.2f}" for k, nm in enumerate(names))
              + f", tail {Wt / V * ATM_PER_KCAL_MOL_A3:+.2f} atm")

        # ---------------- 1. central differences of the step energy ----------------
        # the production energy tabulates erfc for the SCF field (linear interpolation); its
        # derivative differs from the analytic one by ~1e-5 of the polarization virial (1b separates it)
        tol1 = 1e-5 if pol else 1e-6
        print(f"1. molecular virial against -dU/d eps (central differences of the step energy, SCF "
              f"re-solved; target {tol1:g} of the largest component)")
        d0 = offs(x0, box)
        anchor = x0 - d0
        xi_, xj_ = np.asarray(ii), np.asarray(jj)

        def incut(x, b):
            dd = np.asarray(x)[xj_] - np.asarray(x)[xi_]
            bb = np.asarray(b)
            dd -= bb * np.round(dd / bb)
            return (np.sum(dd * dd, axis=1) <= rcut2) & (xi_ != xj_)
        m0 = incut(x0, box)
        for delta in [float(s) for s in args.deltas.split(',')]:
            for a in range(3):
                e = np.zeros(3); e[a] = delta
                vals = []; ncross = 0
                for sgn in (1.0, -1.0):
                    s = jnp.asarray(sgn * e)
                    xs = x0 + anchor * s
                    bs = box * (1.0 + s)
                    ncross += int(np.sum(incut(xs, bs) != m0))
                    vals.append(float(force(xs, ii, jj, mu0, bs)[1]))
                fd = -(vals[0] - vals[1]) / (2.0 * delta)
                err = abs(fd - Wsum[a])
                check(f"axis {'xyz'[a]}, delta {delta:g}", (err < tol1 * scale) or ncross > 0,
                      f"virial {Wsum[a]:+.6f}, differences {fd:+.6f} kcal/mol, |diff| {err:.2e} "
                      f"({err / scale:.1e} of the largest component; {err / V * ATM_PER_KCAL_MOL_A3:.1e} atm)"
                      + (f"; {ncross} pairs crossed rc (not judged)" if ncross else ""))

        # ---------------- 2. fixed dipoles, the virial's own energy ----------------
        print("2. the same at fixed dipoles on the virial's energy function (pairs listed only "
              "inside rc - 0.02 A, so that none crosses rc at delta 1e-6)")
        delta = 1e-6
        dxa = np.asarray(x0)[xj_] - np.asarray(x0)[xi_]
        dxa -= box_np * np.round(dxa / box_np)
        inner = (np.sum(dxa * dxa, axis=1) <= (float(D['rcut']) - 0.02) ** 2) & (xi_ != xj_)
        i2 = jnp.asarray(xi_[inner]); j2 = jnp.asarray(xj_[inner])
        W2 = np.asarray(vjit(x0, box, mu0, i2, j2, mode='molecular'))
        for a in range(3):
            e = np.zeros(3); e[a] = delta
            up = np.asarray(terms(jnp.asarray(e), x0, box, mu0, i2, j2, mode='molecular'))
            dn = np.asarray(terms(jnp.asarray(-e), x0, box, mu0, i2, j2, mode='molecular'))
            fd = -(up - dn) / (2.0 * delta)
            err = np.abs(fd - W2[:, a]).max()
            check(f"axis {'xyz'[a]} per component (delta {delta:g})", err < 1e-6 * np.abs(W2).max(),
                  f"max |diff| {err:.2e} kcal/mol ({err / np.abs(W2).max():.1e} of the largest)")

        # ---------------- 1b. polarizable: the same energy with the exact erfc ----------------
        if pol:
            print("1b. polarizable, central differences of the step energy with the exact erfc in the "
                  "SCF field (SCF re-solved): separates the table interpolation from the virial")
            pp = pol_parts

            @jax.jit
            def pe_exact(xs, bs):
                xp = parts['place_dummies'](xs, bs)
                rt = recip['tables'](xp, box=bs)
                from gomd.forces.all_forces import compute_all_forces
                pe_c, _, _ = compute_all_forces(xp, Dj, ii, jj, kx, ky, kz, ewself,
                                                recip_ef=(recip['energy'](rt), recip['force'](rt)),
                                                box=bs)
                G = pp['geometry'](xp, ii, jj, bs)
                E0 = pp['field_exact'](xp, ii, jj, rt, bs)
                mu, _, rr = pp['scf'](E0, G, ii, jj, mu0)
                return pe_c + pp['energy'](E0, mu, rr)
            for delta in [float(s) for s in args.deltas.split(',')]:
                for a in range(3):
                    e = np.zeros(3); e[a] = delta
                    vals = []; ncross = 0
                    for sgn in (1.0, -1.0):
                        s = jnp.asarray(sgn * e)
                        xs = x0 + anchor * s; bs = box * (1.0 + s)
                        ncross += int(np.sum(incut(xs, bs) != m0))
                        vals.append(float(pe_exact(xs, bs)))
                    fd = -(vals[0] - vals[1]) / (2.0 * delta)
                    err = abs(fd - Wsum[a])
                    check(f"axis {'xyz'[a]}, delta {delta:g}", (err < 1e-6 * scale) or ncross > 0,
                          f"virial {Wsum[a]:+.6f}, differences {fd:+.6f} kcal/mol, |diff| {err:.2e} "
                          f"({err / scale:.1e} of the largest component)"
                          + (f"; {ncross} pairs crossed rc (not judged)" if ncross else ""))

        # ---------------- 3. exact identity molecular / atomic ----------------
        print("3. W_mol = W_at,pot - sum_i d_i F_i")
        Wat = np.asarray(vjit(x0, box, mu0, ii, jj, mode='atomic'))
        sc_at = np.abs(Wat).max()
        # F from autodiff of the same energy function: exact
        g = jax.jit(jax.grad(lambda y: jnp.sum(vir['strained_terms'](
            jnp.zeros(3), y, box, mu0, ii, jj, mode='atomic'))))(x0)
        F_ad = -g
        rhs = Wat.sum(axis=0) - np.asarray(jnp.sum(d0 * F_ad, axis=0))
        err = np.abs(rhs - Wsum)
        check("identity with F = -dU/dx of the same function (autodiff)", err.max() < 1e-9 * sc_at,
              f"max |diff| {err.max():.2e} kcal/mol ({err.max() / sc_at:.1e} of the largest atomic component)")
        # with the step's own forces (force spline, tabulated erfc)
        rhs2 = Wat.sum(axis=0) - np.asarray(jnp.sum(d0 * f0, axis=0))
        err2 = np.abs(rhs2 - Wsum)
        dfr = float(jnp.sqrt(jnp.mean(jnp.sum((F_ad - f0) ** 2, axis=1)))
                    / jnp.sqrt(jnp.mean(jnp.sum(f0 ** 2, axis=1))))
        check("identity with the step's forces (force spline, tabulated erfc)", err2.max() < 1e-5 * sc_at,
              f"W_mol {Wsum.round(4)}, W_at,pot - sum d F {rhs2.round(4)}, max |diff| {err2.max():.2e} "
              f"kcal/mol ({err2.max() / sc_at:.1e}); the step's forces differ from -dU/dx by "
              f"{dfr:.1e} (rms, relative)")
        print("   atomic virial W_aa (kcal/mol): " + "; ".join(
            f"{nm} {Wat[k].round(3)}" for k, nm in enumerate(names)))

        # ---------------- 4. pair and Ewald tensors ----------------
        print("4. affine strain (every site, lone pairs too): pair virial against r (x) f (force "
              "spline); reciprocal against the reference's analytic tensor")
        Wat = np.asarray(vjit(x0, box, mu0, ii, jj, mode='affine'))
        xn = np.asarray(x0)
        dx = xn[xj_] - xn[xi_]; dx -= box_np * np.round(dx / box_np)
        z = np.sum(dx * dx, axis=1)
        sel = (z <= rcut2) & (xi_ != xj_)
        zs = np.asarray(D['zs']); cf = np.asarray(D['coeffft_m'])
        zc = np.maximum(z[sel], zs[0])
        ip = np.clip(np.floor((zc - zs[0]) * D['deltainv']).astype(int) + 1, 1, len(zs) - 2)
        zp = zc - zs[ip - 1]
        at = np.asarray(D['atomtype']); te = np.asarray(D['typee'])
        c = cf[ip, te[at[xi_[sel]], at[xj_[sel]]]]
        ff = c[:, 1] + zp * (c[:, 2] + zp * (c[:, 3] + zp * (c[:, 4] + zp * c[:, 5])))
        Wrf = -np.sum(ff[:, None] * dx[sel] ** 2, axis=0)
        kp = names.index('pair')
        err = np.abs(Wrf - Wat[kp])
        check("pair: d(energy spline)/d eps = -sum ff dx_a^2", err.max() < 1e-5 * np.abs(Wrf).max(),
              f"autodiff {Wat[kp].round(4)}, r (x) f {Wrf.round(4)}, rel {err.max() / np.abs(Wrf).max():.1e} "
              f"(the force spline is the derivative of the energy spline)")
        sys.path.insert(0, os.path.abspath(args.ref_dir))
        import ewald as ref_ewald
        er, _, vt_ref = ref_ewald._reciprocal_space(
            np.ascontiguousarray(xn.T), D['nat'], np.arange(D['nat'], dtype=np.int64),
            np.asarray(D['q'], float), float(D['alpha']), box_np.copy(),
            int(D['klimit'][0]), int(D['klimit'][1]), int(D['klimit'][2]), True)
        kr = names.index('recip')
        err = np.abs(np.diag(vt_ref) - Wat[kr])
        e_g = float(recip['energy'](recip['tables'](x0)))
        check("reciprocal: autodiff = reference analytic Ewald tensor (diagonal)",
              err.max() < 1e-9 * np.abs(Wat[kr]).max(),
              f"autodiff {Wat[kr].round(6)}, reference {np.diag(vt_ref).round(6)}, rel "
              f"{err.max() / np.abs(Wat[kr]).max():.1e}; energies {e_g:.6f} / {er:.6f}; reference "
              f"off-diagonal max {np.abs(vt_ref - np.diag(np.diag(vt_ref))).max():.3f}")

        # ---------------- 6. timing ----------------
        if args.timing:
            print("6. cost of one evaluation")
            ftime = jax.jit(lambda x, i, j, m: parts['force_fn'](x, i, j, m)[1:3])

            def tm(fn, *a, n=5):
                r = fn(*a); jax.block_until_ready(r)
                t0 = time.perf_counter()
                for _ in range(n):
                    r = fn(*a)
                jax.block_until_ready(r)
                return (time.perf_counter() - t0) / n * 1000
            t_f = tm(ftime, x0, ii, jj, mu0)
            vd = jax.jit(lambda x, m, i, j: vir['virial'](x, box, m, i, j, 'molecular', True))
            vtr = jax.jit(lambda x, m, i, j: vir['virial'](x, box, m, i, j, 'molecular', False))
            t_d = tm(vd, x0, mu0, ii, jj); t_t = tm(vtr, x0, mu0, ii, jj)
            wtr = np.asarray(vtr(x0, mu0, ii, jj))
            check("trace-only virial = sum of the diagonal", abs(wtr.sum() - Wsum.sum()) < 1e-8 * scale,
                  f"{wtr.sum():.6f} / {Wsum.sum():.6f}")
            print(f"   force evaluation (fp64 pair kernel here) {t_f:.1f} ms; virial: diagonal "
                  f"{t_d:.1f} ms, trace only {t_t:.1f} ms")

    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
