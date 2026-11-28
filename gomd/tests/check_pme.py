"""
tests/check_pme.py — smooth PME (forces/pme.py) against the explicit-k sum.

    python -m gomd.tests.check_pme

Random neutral point charges (300 sites, |q| <= 1) in a 20 x 22 A cell:
  slab: z 15..45 A in a 60 A box (planar term on), and bulk: a 21 x 23 x 25 A box.
  1. PME (fine grid, order 8) = explicit-k (forces/ewald2d_ref.recip3d, converged
     k-set): energy, field and site potential, slab and bulk;
  2. coarser grids / lower orders: the error falls with spacing and order;
  3. force = -dE/dx exactly (jax.grad of the SPME energy);
  4. qmu_grad (autodiff of sum mu.E through the SPME pipeline) = the analytic
     k-space charge-dipole gradient of recip_shared on a converged k-set.
Exit code 0 when all pass.
"""
from __future__ import annotations
import sys
import numpy as np


def main():
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    from gomd.forces.pme import make_recip_pme
    from gomd.forces.recip_shared import make_recip, COULOMB_CONST
    from gomd.forces.ewald import build_kvectors
    from gomd.forces.ewald2d_ref import recip3d, kgrid
    ok = True

    def check(name, cond, detail=''):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(': ' + detail) if detail else ''}")

    rng = np.random.default_rng(3)
    n = 300
    q = rng.uniform(-1, 1, n); q -= q.mean()
    alpha = 0.3
    cases = {
        'slab': (np.array([20.0, 22.0, 60.0]),
                 np.column_stack([rng.uniform(0, 20, n), rng.uniform(0, 22, n), rng.uniform(15, 45, n)]), True),
        'bulk': (np.array([21.0, 23.0, 25.0]),
                 np.column_stack([rng.uniform(0, 21, n), rng.uniform(0, 23, n), rng.uniform(0, 25, n)]), False),
    }
    for name, (box, x, slab) in cases.items():
        kmax = tuple(int(np.ceil(12 * alpha * L / (2 * np.pi))) for L in box)   # exp(-36) at the cut
        Ur, pr, Fr, Er = recip3d(x, q, np.full(n, np.inf), box, alpha, kgrid(kmax), 1.0, slab)
        print(f"\n{name}: box {' x '.join(f'{b:g}' for b in box)} A, alpha {alpha}, reference k-grid "
              f"{'/'.join(map(str, kmax))} ({len(kgrid(kmax))} vectors); U_recip {Ur:.10f} e^2/A")
        xj = jnp.asarray(x)
        rows = []
        for sp, order in ((0.5, 8), (1.0, 8), (1.0, 6), (1.5, 6), (2.0, 6), (1.0, 4)):
            pme = make_recip_pme(box, q, alpha, spacing=sp, order=order, slab=slab)
            rt = pme['tables'](xj)
            U = float(pme['energy'](rt)) / COULOMB_CONST
            E = np.asarray(rt['field']); phi = np.asarray(rt['phi'])
            rows.append((sp, order, abs(U - Ur), np.abs(E - Er).max(), np.abs(phi - pr).max(), pme))
            print(f"     spacing {sp:3.1f} A, order {order}: {pme['desc']:<46} |dU| {abs(U - Ur):.1e}  "
                  f"|dE| {np.abs(E - Er).max():.1e}  |dphi| {np.abs(phi - pr).max():.1e}")
        fine = rows[0]
        check(f'{name}: PME (0.5 A, order 8) = explicit-k', fine[2] < 1e-8 and fine[3] < 1e-7 and fine[4] < 1e-7,
              f"dU {fine[2]:.1e}, dE {fine[3]:.1e}, dphi {fine[4]:.1e}")
        check(f'{name}: error falls with spacing (order 6)', rows[2][3] < rows[3][3] < rows[4][3])
        check(f'{name}: error falls with order (1 A)', rows[1][3] < rows[2][3] < rows[5][3])

        # force = -dE/dx, and qmu_grad vs the analytic explicit-k gradient
        pme = rows[2][5]
        rt = pme['tables'](xj)
        gE = -np.asarray(jax.grad(lambda y: pme['energy'](pme['tables'](y)))(xj))
        Fp = np.asarray(pme['force'](rt))
        check(f'{name}: PME force = -dE/dx', np.abs(gE - Fp).max() < 1e-10 * max(1, np.abs(Fp).max()),
              f"max diff {np.abs(gE - Fp).max():.1e} kcal/mol/A")
        kx, ky, kz = build_kvectors(box, *kmax)
        rec = make_recip(box, q, kx, ky, kz, alpha, slab=slab)
        mu = jnp.asarray(rng.normal(0, 0.3, (n, 3)))
        gx = np.asarray(rec['qmu_grad'](rec['tables'](xj), mu))
        fine_pme = rows[0][5]
        gp = np.asarray(fine_pme['qmu_grad'](fine_pme['tables'](xj), mu))
        check(f'{name}: PME qmu_grad = explicit-k analytic', np.abs(gp - gx).max() < 1e-7,
              f"max diff {np.abs(gp - gx).max():.1e} (max |g| {np.abs(gx).max():.2f})")
    print('\nALL PASS' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
