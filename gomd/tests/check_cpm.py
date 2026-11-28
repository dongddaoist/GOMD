"""
tests/check_cpm.py — P2 checks of the constant-potential electrodes (gomd/cpm.py).

    python -m gomd.tests.check_cpm [--skip-md-input3]

Small cell (12 x 13 A, box 70 A tall): two electrodes of two Gaussian layers each
(6 x 6 sites, eta 1.979 1/A) around 12 point charges; the GPU path uses
rcut 5 A and PME 0.25 A / order 8 with alpha 0.9. The reference is the exact 2D Ewald sum
(forces/ewald2d_ref, alpha 0.4, independent splitting and Gaussian k-space form).
  1. constant potential: with the charges solved by the GPU path at dV = 1 V, the
     reference potential at every electrode site equals that electrode's Psi up to
     one common constant (the neutral-cell gauge);
  2. gauge: Psi = (-0.5, +0.5) V and (0, 1) V give the same charges;
  3. forces on the point charges: GPU pieces (PME with all charges + real space +
     electrode-electrolyte term) = reference forces at those charges;
  4. Hellmann-Feynman: -dW/dz of W = U - Psi.q with q re-solved at every
     displacement (finite differences, reference energy) = the force at fixed q.
md-input3 electrodes (205 A slab, alpha 0.23, PME 1 A / order 6, rcut 12 A):
  5. empty capacitor at dV = 1 V: Q = A dV / (4 pi d), d = distance between the
     inner layers; the charge sits on the inner layers;
  6. one +1 e charge between grounded electrodes (dV = 0): the induced charge splits
     as the image solution for two plates, Q_lower = -(d - z)/d, Q_upper = -z/d.
Exit code 0 when all pass.
"""
from __future__ import annotations
import argparse, sys
import numpy as np

KV = 23.0605                # kcal/mol/e per V
COUL = 332.08
# V per (e/A) in the model's units. APPLE&P's Coulomb constant 332.08 is 5.1e-5 above
# CODATA's 332.0637, so the physical 14.399645 would put a 5e-5 V spread across 1 V
# that is a units mismatch, not a constant-potential error.
VPER = COUL / KV


def small_cell(seed=7):
    rng = np.random.default_rng(seed)
    Lx, Ly, Lz = 12.0, 13.0, 70.0
    gx, gy = np.meshgrid(np.arange(6) * 2.0, np.arange(6) * Ly / 6, indexing='ij')
    lay = np.stack([gx.ravel(), gy.ravel()], 1)
    xs = []
    for z0, sh in ((20.0, 0.0), (23.4, 1.0), (43.4, 0.5), (46.8, 1.5)):
        xs.append(np.column_stack([(lay[:, 0] + sh) % Lx, (lay[:, 1] + sh) % Ly, np.full(36, z0)]))
    npt = 12
    p = np.column_stack([rng.uniform(0, Lx, npt), rng.uniform(0, Ly, npt), rng.uniform(26.5, 40.5, npt)])
    x = np.concatenate(xs + [p])
    q = np.zeros(len(x)); qp = rng.uniform(-0.8, 0.8, npt); qp -= qp.mean(); q[-npt:] = qp
    lower = np.arange(0, 72); upper = np.arange(72, 144)
    return x, q, (Lx, Ly, Lz), lower, upper


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-md-input3', action='store_true')
    ap.add_argument('--ref-dir', default='pkg')
    args = ap.parse_args(argv)
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    from scipy.special import erfc
    from gomd.forces.pme import make_recip_pme
    from gomd.forces import ewald2d_ref as R
    from gomd.cpm import make_cpm
    ok = True

    def check(name, cond, detail=''):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(': ' + detail) if detail else ''}", flush=True)

    # ---------------- small cell ----------------
    x, q, box, lower, upper = small_cell()
    n = len(x); eidx = np.concatenate([lower, upper]); pts = np.arange(144, n)
    # alpha rcut = 4.5 (erfc 2e-10): the GPU path's own real-space cutoff error is far below
    # the tolerances (at alpha 0.7, rcut 5 it alone spread phi - Psi by 5e-5 V)
    alpha, rcut, eta = 0.9, 5.0, 1.979
    D = {'nat': n, 'x': x, 'q': q, 'box': np.asarray(box), 'alpha': alpha, 'rcut': rcut}
    rec = make_recip_pme(box, q, alpha, spacing=0.25, order=8, slab=True)
    ii, jj = np.triu_indices(n, 1)
    ii, jj = jnp.asarray(ii, jnp.int32), jnp.asarray(jj, jnp.int32)
    cap = int(ii.size)
    xj = jnp.asarray(x)

    def solve_at(xx, psi_lo, psi_up, cp=None):
        cp = cp or make_cpm(D, rec, lower, upper, psi_lo, psi_up, eta=eta, emit=lambda s: None)
        xx = jnp.asarray(xx)
        phi_ff = rec['tables'](xx)['phi']
        q_e, q_full, e_x, F_x, _ = cp['step'](xx, ii, jj, cap, phi_ff)
        return cp, np.asarray(q_e), np.asarray(q_full), float(e_x), np.asarray(F_x)

    print(f"small cell: {n} sites (144 Gaussian, 12 point), box {box}; GPU alpha {alpha}, rcut {rcut} A, "
          f"{rec['desc']}")
    cp, q_e, q_full, e_x, F_x = solve_at(x, -0.5, 0.5)
    print(f"  A: eigenvalues {cp['info']['A_eig'][0]:.2f}..{cp['info']['A_eig'][1]:.1f} kcal/mol/e^2; "
          f"charges lower {q_e[:72].sum():+.6f}, upper {q_e[72:].sum():+.6f} e")
    etas = np.where(np.isin(np.arange(n), eidx), eta, np.inf)
    a_ref = 0.4
    kref = tuple(int(np.ceil(11 * a_ref * L / (2 * np.pi))) for L in box[:2])
    Uref, phiref, Fref = R.ewald2d_exact(x, q_full, etas, box[:2], a_ref, 7 / a_ref, kref)
    psi = np.where(np.arange(144) < 72, -0.5, 0.5)
    dev = phiref[eidx] * VPER - psi
    print("\n1. constant potential under the exact 2D reference")
    check('reference potential = Psi + const on every electrode site', np.ptp(dev) < 2e-5,
          f"spread of phi - Psi {np.ptp(dev):.1e} V (const {dev.mean():+.5f} V)")

    _, q2, _, _, _ = solve_at(x, 0.0, 1.0)
    print("\n2. gauge")
    check('(-0.5, +0.5) V and (0, 1) V give the same charges', np.abs(q2 - q_e).max() < 1e-10,
          f"max diff {np.abs(q2 - q_e).max():.1e} e")

    # GPU force on the point charges: PME (all charges) + real point-point + electrode term
    rtf = rec['tables'](xj, jnp.asarray(q_full))
    Fk = np.asarray(rec['force'](rtf))
    Fr = np.zeros((n, 3))
    for a in pts:
        for b in pts:
            if a == b:
                continue
            d = x[a] - x[b]; d[:2] -= np.asarray(box[:2]) * np.round(d[:2] / np.asarray(box[:2]))
            r = np.linalg.norm(d)
            if r < rcut:
                dv = -(2 * alpha / np.sqrt(np.pi)) * np.exp(-(alpha * r) ** 2) / r - erfc(alpha * r) / r ** 2
                Fr[a] += -COUL * q[a] * q[b] * dv * d / r
    Fg = (Fk + Fr + F_x)[pts]
    print("\n3. forces on the point charges at the solved charges")
    check('GPU = exact reference', np.abs(Fg - COUL * Fref[pts]).max() < 1e-4,
          f"max diff {np.abs(Fg - COUL * Fref[pts]).max():.1e} kcal/mol/A (max |F| {np.abs(Fg).max():.2f})")

    print("\n4. Hellmann-Feynman (finite differences of W = U - Psi.q, q re-solved)")
    h = 1e-4
    worst = 0.0
    for a in pts[:4]:
        Wpm = []
        for s in (+1, -1):
            xs_ = x.copy(); xs_[a, 2] += s * h
            _, qe_s, qf_s, _, _ = solve_at(xs_, -0.5, 0.5, cp)
            U_s = R.ewald2d_exact(xs_, qf_s, etas, box[:2], a_ref, 7 / a_ref, kref)[0]
            Wpm.append(COUL * U_s - KV * psi @ qe_s)
        fd = -(Wpm[0] - Wpm[1]) / (2 * h)
        worst = max(worst, abs(fd - COUL * Fref[a, 2]))
        print(f"     site {a}: -dW/dz {fd:+.6f}, force {COUL * Fref[a, 2]:+.6f} kcal/mol/A")
    check('force = -dW/dx at constant potential', worst < 2e-4, f"max diff {worst:.1e} kcal/mol/A")

    if not args.skip_md_input3:
        from gomd.io.assembly_loader import load_m2_system
        from gomd.electrodes import prepare_electrodes
        print("\nmd-input3 electrodes (loading...)", flush=True)
        D3 = load_m2_system('md-input3', args.ref_dir)
        info = prepare_electrodes(D3, 'first:1792', 'last:1792', 'flat', 205.0, 13.0, emit=lambda s: None)
        lo, up = info['lower_idx'], info['upper_idx']
        z_in_lo = info['lower_z'][1]; z_in_up = info['upper_z'][0]; d = z_in_up - z_in_lo
        area = D3['box'][0] * D3['box'][1]
        q_ff3 = np.asarray(D3['q']).copy()
        q0 = np.zeros(D3['nat'])
        D3['q'] = q0
        rec3 = make_recip_pme(D3['box'], q0, D3['alpha'], spacing=1.0, order=6, slab=True)
        cp3 = make_cpm(D3, rec3, lo, up, -0.5, 0.5, eta=eta, emit=lambda s: None)
        q_e3 = np.asarray(cp3['solve'](jnp.zeros(len(cp3['eidx']))))
        Qth = area * (1.0 / VPER) / (4 * np.pi * d)
        Ql, Qu = q_e3[:1792].sum(), q_e3[1792:].sum()
        layer_q = [q_e3[k * 448:(k + 1) * 448].sum() for k in range(8)]
        print(f"  A: {cp3['info']['n_e']} sites, eigenvalues {cp3['info']['A_eig'][0]:.2f}.."
              f"{cp3['info']['A_eig'][1]:.1f}, built in {cp3['info']['setup_s']:.0f} s")
        print("\n5. empty capacitor, dV = 1 V")
        print(f"     layer charges (lower outer -> inner, upper inner -> outer): "
              + ' '.join(f'{v:+.5f}' for v in layer_q))
        check('Q = A dV / (4 pi d)', abs(Qu - Qth) / Qth < 0.01 and abs(Ql + Qu) < 1e-10,
              f"Q_upper {Qu:+.6f} e, theory {Qth:.6f} e (d {d:.3f} A, A {area:.1f} A^2): "
              f"{(Qu / Qth - 1) * 100:+.2f} %; Q_lower {Ql:+.6f}")
        # metallic screening: the inner layer carries the electrode's charge (plus a few %),
        # the layers behind it alternate in sign with fast-decaying magnitude (Siepmann &
        # Sprik 1995, Table II; Reed et al. 2007: 3 layers -2e-4, -1.3e-2, +0.697 e)
        lowr = [layer_q[3], layer_q[2], layer_q[1], layer_q[0]]       # lower: inner -> outer
        alt = all(np.sign(lowr[k]) == -np.sign(lowr[k + 1]) for k in range(3))
        dec = all(abs(lowr[k]) > abs(lowr[k + 1]) for k in range(3))
        frac_in = lowr[0] / Ql
        check('charge on the inner layer, alternating and decaying behind it',
              0.95 < frac_in < 1.15 and alt and dec,
              f"inner layer {frac_in * 100:.1f} % of the electrode charge; behind it "
              + ', '.join(f'{v / Ql * 100:+.2f} %' for v in lowr[1:]))

        print("\n6. a +1 e charge between grounded electrodes")
        for frac in (0.25, 0.5):
            k = int(np.flatnonzero(~D3['frozen'] & ~np.asarray(D3['ldummy']))[0])
            x3 = np.asarray(D3['x']).copy()
            x3[k] = [D3['box'][0] / 2, D3['box'][1] / 2, z_in_lo + frac * d]
            q3 = np.zeros(D3['nat']); q3[k] = 1.0
            D3b = dict(D3, x=x3, q=q3)
            rec3b = make_recip_pme(D3['box'], q3, D3['alpha'], spacing=1.0, order=6, slab=True)
            cp3b = make_cpm(D3b, rec3b, lo, up, 0.0, 0.0, eta=eta, emit=lambda s: None)
            eid = cp3b['eidx']
            pi_ = jnp.asarray(np.full(len(eid), k), jnp.int32); pj = jnp.asarray(eid, jnp.int32)
            q_eb, *_ = cp3b['step'](jnp.asarray(x3), pi_, pj, len(eid), rec3b['tables'](jnp.asarray(x3))['phi'])
            q_eb = np.asarray(q_eb)
            Ql, Qu = q_eb[:1792].sum(), q_eb[1792:].sum()
            check(f'charge at z = {frac:g} d: image split', abs(Ql + (1 - frac)) < 0.01 and abs(Qu + frac) < 0.01,
                  f"Q_lower {Ql:+.4f} (theory {-(1 - frac):+.4f}), Q_upper {Qu:+.4f} (theory {-frac:+.4f})")

        print("\n7. Poisson profile, md-input3 with its electrolyte at dV = 2 V (one configuration)")
        from gomd.poisson import profile
        dv = 2.0
        D3c = dict(D3, q=q_ff3)
        rec3c = make_recip_pme(D3['box'], q_ff3, D3['alpha'], spacing=1.0, order=6, slab=True)
        cp3c = make_cpm(D3c, rec3c, lo, up, -dv / 2, dv / 2, eta=eta, emit=lambda s: None)
        x3 = np.asarray(D3['x']); eid = cp3c['eidx']
        others = np.flatnonzero(~np.isin(np.arange(D3['nat']), eid))
        pi_l, pj_l = [], []
        for e0 in range(0, len(eid), 256):                 # electrode-electrolyte pairs within rcut
            dd = x3[others][None, :, :] - x3[eid[e0:e0 + 256]][:, None, :]
            dd -= D3['box'] * np.round(dd / D3['box'])
            a, b = np.nonzero((dd ** 2).sum(-1) < D3['rcut'] ** 2)
            pi_l.append(eid[e0:e0 + 256][a]); pj_l.append(others[b])
        pi_ = jnp.asarray(np.concatenate(pi_l), jnp.int32); pj = jnp.asarray(np.concatenate(pj_l), jnp.int32)
        q_ec, q_fc, *_ = cp3c['step'](jnp.asarray(x3), pi_, pj, int(pi_.size),
                                      rec3c['tables'](jnp.asarray(x3))['phi'])
        q_fc = np.asarray(q_fc)
        gm = np.zeros(D3['nat'], bool); gm[eid] = True
        zc, rho, E, psi = profile(x3[:, 2], q_fc, area, gauss=gm, eta=eta)
        lz = sorted(r['z_final'] for r in info['layers']['lower'])
        uz = sorted(r['z_final'] for r in info['layers']['upper'])
        p_lo = psi[(zc >= lz[0]) & (zc <= lz[2])].mean()           # inside the electrodes, behind
        p_up = psi[(zc >= uz[1]) & (zc <= uz[3])].mean()           # the inner layer
        flat = max(np.ptp(psi[(zc >= lz[0]) & (zc <= lz[2])]), np.ptp(psi[(zc >= uz[1]) & (zc <= uz[3])]))
        Qe = np.asarray(q_ec)
        print(f"     electrode charges {Qe[:1792].sum():+.4f} / {Qe[1792:].sum():+.4f} e; Psi inside lower "
              f"{p_lo:+.4f} V, upper {p_up:+.4f} V; variation inside an electrode {flat:.4f} V")
        check('Poisson drop between the electrodes = dV', abs((p_up - p_lo) - dv) < 0.02 * dv,
              f"{p_up - p_lo:+.4f} V vs {dv:+.4f} V ({((p_up - p_lo) / dv - 1) * 100:+.2f} %)")
    print('\nALL PASS' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
