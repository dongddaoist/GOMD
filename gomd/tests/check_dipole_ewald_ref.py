"""
tests/check_dipole_ewald_ref.py — P7-0 checks of the numpy dipolar Ewald reference.

    python -m gomd.tests.check_dipole_ewald_ref

The reference (forces/ewald2d_ref.py: dipole_ewald, dipole_lr,
dipole_2d_from_charges) is what the GOMD long-range dipole term (P7-1) will be
checked against, so it is checked here on its own, numpy only, fp64, in
Gaussian units (mu in e*A, field in e/A^2, energy in e^2/A):

  1. kernels: B_1, B_2 in closed form, dB_l/dr = -r B_{l+1}, the bare limit;
  2. gradients: F = -dU/dx and E = -dU/dmu by finite differences, for the
     full sum (slab) and for the long-range term T_LR alone;
  3. the slab sum (EW3DC: real + k-space + self + planar) does not depend on
     beta: energy, field and forces at beta 0.30 / 0.40 / 0.50;
  4. the same for 3D tinfoil (real space with z images, no planar term);
  5. the slab sum equals the exact 2D Ewald sum of the dipoles as +-q pairs
     (the P1-validated charge routine, extrapolated in d): an independent
     route that shares no dipole code;
  6. the APPLE&P split: the bare short range within rc (excluded pairs left
     out) plus T_LR is the full sum minus the excluded pairs minus
     T_erfc(r >= rc), to round-off; the size of that remainder against beta
     (the choice of the dipole beta for P7-1);
  7. physics: a uniformly polarized cubic-lattice slab. Deep inside, the full
     sum gives the Lorentz value E_z = -(8 pi / 3) P (P = mu / a^3). The
     truncated APPLE&P sum (12 A sphere) gives 0, i.e. it misses the
     depolarization field (doc 4.32). APPLE&P + T_LR gives -(8 pi / 3) P.
Exit code 0 when all pass.
"""
from __future__ import annotations
import sys, time
import numpy as np


def random_dipoles(n, box, zlo, zhi, seed, rmin=2.5, scale=0.2, periodic_z=False):
    """n dipoles at least rmin apart (minimum image laterally, and in z with
    periodic_z), z in [zlo, zhi]; Gaussian components with sd `scale`."""
    rng = np.random.default_rng(seed)
    L = np.asarray(box, float)
    pts = []
    while len(pts) < n:
        p = np.array([rng.uniform(0, L[0]), rng.uniform(0, L[1]), rng.uniform(zlo, zhi)])
        ok = True
        for o in pts:
            d = p - o
            d[:2] -= L[:2] * np.round(d[:2] / L[:2])
            if periodic_z:
                d[2] -= L[2] * np.round(d[2] / L[2])
            if np.sqrt(d @ d) < rmin:
                ok = False
                break
        if ok:
            pts.append(p)
    return np.array(pts), rng.normal(0.0, scale, (n, 3))


def rel(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def main():
    from gomd.forces import ewald2d_ref as R
    ok = True

    def check(name, cond, detail=''):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(': ' + detail) if detail else ''}")

    t0 = time.time()
    # ---- 1. kernels ----
    print("1. kernels")
    r = np.linspace(1.0, 10.0, 37); b = 0.37
    B0, B1, B2, B3, B4 = R.dipole_B(r, b, 4)
    from scipy.special import erfc
    ex = np.exp(-(b * r) ** 2)
    B1c = (erfc(b * r) + 2 * b * r / np.sqrt(np.pi) * ex) / r ** 3
    B2c = (3 * erfc(b * r) + 2 * b * r / np.sqrt(np.pi) * (3 + 2 * (b * r) ** 2) * ex) / r ** 5
    check('B_1, B_2 closed forms', max(rel(B1, B1c), rel(B2, B2c)) < 1e-14,
          f"{max(rel(B1, B1c), rel(B2, B2c)):.1e}")
    h = 1e-5
    fd = [rel(-(R.dipole_B(r + h, b, 4)[l] - R.dipole_B(r - h, b, 4)[l]) / (2 * h * r), R.dipole_B(r, b, 4)[l + 1])
          for l in range(3)]
    check('dB_l/dr = -r B_{l+1}', max(fd) < 1e-8, ' '.join(f"{v:.1e}" for v in fd))
    bare = R.dipole_B(r, 0.0, 3)
    check('beta = 0 is bare', max(rel(bare[1], r ** -3.0), rel(bare[2], 3 * r ** -5.0), rel(bare[3], 15 * r ** -7.0)) < 1e-15)

    # ---- the slab system ----
    box = (26.0, 27.0, 100.0)
    x, mu = random_dipoles(24, box, 45.0, 55.0, seed=3)
    print(f"\nslab: {len(x)} dipoles, cell {box[0]} x {box[1]} A, box height {box[2]} A, "
          f"z {x[:, 2].min():.1f}..{x[:, 2].max():.1f} A, |mu| rms {np.sqrt((mu * mu).sum(1).mean()):.3f} e A")

    # ---- 2. gradients ----
    print("\n2. gradients by central differences (h = 1e-5 A / e A)")
    beta = 0.40
    U0, E0, F0 = R.dipole_ewald(x, mu, box, beta)
    Ul, El, Fl = R.dipole_lr(x, mu, box, beta, 12.0)
    picks = [(0, 0), (5, 2), (11, 1), (17, 2), (23, 0)]
    Ult, Elt, Flt = R.dipole_lr(x, mu, box, beta, 12.0, taper=(11.5, 12.0))
    for name, fn, Fr, Er in (('full sum', lambda y, m: R.dipole_ewald(y, m, box, beta)[0], F0, E0),
                             ('T_LR', lambda y, m: R.dipole_lr(y, m, box, beta, 12.0)[0], Fl, El),
                             ('T_LR, taper 11.5-12 A', lambda y, m: R.dipole_lr(y, m, box, beta, 12.0,
                                                                               taper=(11.5, 12.0))[0], Flt, Elt)):
        ef = ee = 0.0
        for i, a in picks:
            xp = x.copy(); xp[i, a] += h; xm = x.copy(); xm[i, a] -= h
            ef = max(ef, abs(-(fn(xp, mu) - fn(xm, mu)) / (2 * h) - Fr[i, a]))
            mp = mu.copy(); mp[i, a] += h; mm = mu.copy(); mm[i, a] -= h
            ee = max(ee, abs(-(fn(x, mp) - fn(x, mm)) / (2 * h) - Er[i, a]))
        check(f'{name}: F = -dU/dx, E = -dU/dmu', ef < 1e-7 * np.abs(Fr).max() + 1e-12
              and ee < 1e-7 * np.abs(Er).max() + 1e-12,
              f"max |dF| {ef:.1e} (|F| {np.abs(Fr).max():.2e}), max |dE| {ee:.1e} (|E| {np.abs(Er).max():.2e})")

    # ---- 3. beta independence, slab ----
    print("\n3. slab (EW3DC: real + k-space + self + planar): independent of beta")
    res = {b_: R.dipole_ewald(x, mu, box, b_) for b_ in (0.30, 0.40, 0.50)}
    ref = res[0.40]
    for b_ in (0.30, 0.50):
        dU, dE, dF = abs(res[b_][0] - ref[0]) / abs(ref[0]), rel(res[b_][1], ref[1]), rel(res[b_][2], ref[2])
        check(f'beta {b_:.2f} vs 0.40', max(dU, dE, dF) < 1e-10, f"U {dU:.1e}, E {dE:.1e}, F {dF:.1e}")
    print(f"     U = {ref[0]:+.10f} e^2/A; the planar term alone {R.dipole_planar(mu, box)[0]:+.3e}")

    # ---- 4. beta independence, 3D tinfoil ----
    print("\n4. 3D tinfoil (z images, no planar term): independent of beta")
    box3 = (20.0, 20.0, 20.0)
    x3, mu3 = random_dipoles(12, box3, 0.0, 20.0, seed=5, periodic_z=True)
    res3 = {b_: R.dipole_ewald(x3, mu3, box3, b_, slab=False) for b_ in (0.30, 0.40, 0.50)}
    ref3 = res3[0.40]
    for b_ in (0.30, 0.50):
        dU, dE, dF = abs(res3[b_][0] - ref3[0]) / abs(ref3[0]), rel(res3[b_][1], ref3[1]), rel(res3[b_][2], ref3[2])
        check(f'beta {b_:.2f} vs 0.40', max(dU, dE, dF) < 1e-10, f"U {dU:.1e}, E {dE:.1e}, F {dF:.1e}")

    # ---- 5. against the direct lateral lattice sum ----
    print("\n5. slab sum vs the direct 2D lattice sum (bare tensor over lateral images + continuum tail)")
    t5 = time.time()
    dr = {Rm: R.dipole_direct_lateral(x, mu, box[:2], Rm) for Rm in (3000.0, 6000.0)}
    for Rm, dd in dr.items():
        dU, dE, dF = abs(dd[0] - ref[0]) / abs(ref[0]), rel(dd[1], ref[1]), rel(dd[2], ref[2])
        print(f"     rmax {Rm:6.0f} A: U {dU:.1e}, E {dE:.1e}, F {dF:.1e}")
    check('EW3DC dipole sum = direct 2D sum', max(dU, dE, dF) < 1e-7,
          f"at rmax 6000 A ({time.time() - t5:.0f} s)")

    # ---- 6. the APPLE&P split ----
    print("\n6. APPLE&P split: bare T within rc (excluded pairs out) + T_LR = full - excluded - T_erfc(r >= rc)")
    rc = 12.0
    dmin = x[:, None, :] - x[None, :, :]
    dmin[..., :2] -= np.asarray(box[:2]) * np.round(dmin[..., :2] / np.asarray(box[:2]))
    rr = np.sqrt((dmin ** 2).sum(-1))
    excl = (rr < 4.0) & ~np.eye(len(x), dtype=bool)
    keep = ~excl                                              # diagonal True: self images (none within rc)
    Usr, Esr, Fsr = R.dipole_real(x, mu, box, 0.0, rc, pair_mask=keep)
    Uex, Eex, Fex = R.dipole_real(x, mu, box, 0.0, rc, pair_mask=excl)
    print(f"     {int(excl.sum()) // 2} excluded pairs (r < 4 A), rc {rc} A")
    print("     beta   identity (U, E, F)            remainder T_erfc(r >= rc): |E| max / |E_full| max   rms ratio")
    worst = 0.0; rem = {}
    for b_ in (0.23, 0.30, 0.35, 0.40):
        rcut = 6.5 / b_
        Uf, Ef, Ff = R.dipole_ewald(x, mu, box, b_, rcut=rcut)
        Ul_, El_, Fl_ = R.dipole_lr(x, mu, box, b_, rc)
        Ut, Et, Ft = R.dipole_real(x, mu, box, b_, rcut, rmin=rc)
        lhsU, lhsE, lhsF = Usr + Ul_, Esr + El_, Fsr + Fl_
        rhsU, rhsE, rhsF = Uf - Uex - Ut, Ef - Eex - Et, Ff - Fex - Ft
        idn = max(abs(lhsU - rhsU) / abs(rhsU), rel(lhsE, rhsE), rel(lhsF, rhsF))
        worst = max(worst, idn)
        rem[b_] = float(np.abs(Et).max() / np.abs(Ef).max())
        rms = float(np.sqrt((Et ** 2).mean() / (Ef ** 2).mean()))
        print(f"     {b_:.2f}   {idn:.1e}                         {rem[b_]:.1e}                            {rms:.1e}")
    check('split identity to round-off', worst < 1e-11, f"worst {worst:.1e}")
    # with APPLE&P's taper (11.5-12 A, md-input3): the short range is tau T_bare and T_LR
    # subtracts tau T_erf, so the total is full - excluded - T_erfc(r >= rc) - (1 - tau) T_erfc(r < rc)
    tp = (11.5, rc); b_ = 0.30; rcut = 6.5 / b_
    Uf, Ef, Ff = R.dipole_ewald(x, mu, box, b_, rcut=rcut)
    Ust, Est, Fst = R.dipole_real(x, mu, box, 0.0, rc, pair_mask=keep, taper=tp)
    Uxt, Ext, Fxt = R.dipole_real(x, mu, box, 0.0, rc, pair_mask=excl, taper=tp)
    Ult, Elt, Flt = R.dipole_lr(x, mu, box, b_, rc, taper=tp)
    Ut, Et, Ft = R.dipole_real(x, mu, box, b_, rcut, rmin=rc)
    Uca, Eca, Fca = R.dipole_real(x, mu, box, b_, rc)
    Uct, Ect, Fct = R.dipole_real(x, mu, box, b_, rc, taper=tp)
    idn = max(abs((Ust + Ult) - (Uf - Uxt - Ut - (Uca - Uct))) / abs(Uf),
              rel(Est + Elt, Ef - Ext - Et - (Eca - Ect)), rel(Fst + Flt, Ff - Fxt - Ft - (Fca - Fct)))
    check('split identity with the 11.5-12 A taper', idn < 1e-11, f"{idn:.1e}")
    # continuity at rc: two dipoles across the cutoff, APPLE&P (tapered) + T_LR
    bx2 = (60.0, 60.0, 120.0)
    mu2 = np.array([[0.20, -0.10, 0.25], [0.15, 0.20, -0.10]])
    def total(r, tap_lr):
        x2 = np.array([[10.0, 10.0, 60.0], [10.0 + r, 10.0, 60.0]])
        us = R.dipole_real(x2, mu2, bx2, 0.0, rc, taper=tp)[0]
        return us + R.dipole_lr(x2, mu2, bx2, b_, rc, taper=(tp if tap_lr else None))[0]
    e = 1e-7
    scale = abs(R.dipole_real(np.array([[0, 0, 60.0], [rc, 0, 60.0]]), mu2, bx2, 0.0, rc + 1)[0])
    j_tap = abs(total(rc + e, True) - total(rc - e, True)) / scale
    j_plain = abs(total(rc + e, False) - total(rc - e, False)) / scale
    print(f"     jump of the pair energy at rc, relative to the bare energy there: "
          f"erf subtraction weighted by tau {j_tap:.1e}; unweighted {j_plain:.1e}")
    check('no jump at rc with the taper-weighted subtraction', j_tap < 1e-5 and j_plain > 0.5,
          f"{j_tap:.1e} (unweighted: {j_plain:.2f}, the bug avoided)")

    # ---- 7. the depolarization field of a polarized lattice slab ----
    print("\n7. uniformly polarized simple-cubic slab (a = 3.1 A, 8 x 8 x 11, mu = 0.1 z)")
    a = 3.1; nl = 8; nz = 11
    gx, gy, gz = np.meshgrid(np.arange(nl), np.arange(nl), np.arange(nz), indexing='ij')
    xl = np.stack([gx.ravel() * a + 0.3, gy.ravel() * a + 0.2, gz.ravel() * a + 60.0], 1)
    mul = np.zeros_like(xl); mul[:, 2] = 0.1
    boxl = (nl * a, nl * a, 150.0)
    mid = gz.ravel() == nz // 2
    P = 0.1 / a ** 3
    lor = -(8 * np.pi / 3) * P
    b_ = 0.35
    t7 = time.time()
    _, Efl, _ = R.dipole_ewald(xl, mul, boxl, b_)
    _, Eap, _ = R.dipole_real(xl, mul, boxl, 0.0, rc)
    _, Elr, _ = R.dipole_lr(xl, mul, boxl, b_, rc)
    ez_full = Efl[mid, 2].mean(); ez_ap = Eap[mid, 2].mean(); ez_fix = (Eap + Elr)[mid, 2].mean()
    print(f"     middle layer (15.5 A from both faces), P/eps0-units 4 pi P = {4 * np.pi * P:.6f} e/A^2 "
          f"({time.time() - t7:.0f} s)")
    print(f"     E_z full Ewald   {ez_full:+.8f}   (-(8 pi/3) P = {lor:+.8f})")
    print(f"     E_z APPLE&P      {ez_ap:+.8f}   (12 A sphere)")
    print(f"     E_z APPLE&P+T_LR {ez_fix:+.8f}")
    check('full sum: Lorentz field -(8 pi/3) P', abs(ez_full / lor - 1) < 1e-8, f"ratio {ez_full / lor:.10f}")
    check('APPLE&P alone: no depolarization (0)', abs(ez_ap) < 1e-6 * abs(lor),
          f"E_z / |(8 pi/3) P| = {ez_ap / abs(lor):+.1e}")
    check('APPLE&P + T_LR: -(8 pi/3) P', abs(ez_fix / lor - 1) < 1e-4, f"ratio {ez_fix / lor:.8f}")
    check('lateral field zero, layer uniform', np.abs(Efl[mid, :2]).max() < 1e-10
          and np.ptp(Efl[mid, 2]) < 1e-8 * abs(lor),
          f"max |E_xy| {np.abs(Efl[mid, :2]).max():.1e}, spread {np.ptp(Efl[mid, 2]):.1e}")

    print(f"\n{time.time() - t0:.0f} s")
    print('\nALL PASS' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
