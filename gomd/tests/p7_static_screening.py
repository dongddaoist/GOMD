"""
tests/p7_static_screening.py — P7-3 static check: on one configuration, which field do
the induced dipoles answer, with and without the long-range dipole-dipole term?

    python -m gomd.tests.p7_static_screening [--input-dir md-output/edl_v0_seg002_restart]
                                             [--dv 0.0] [--beta 0.30]

The electrode charges and dipoles come from the coupled constant-potential solve
(tolpol 1e-12) at the frozen positions, once with APPLE&P alone and once with
APPLE&P + full dipole Ewald. In 5 A slabs (and over the bulk window) it prints, in
V/A: the mean field the dipoles feel E_felt = sum mu_z / sum alpha, the field of the
free charges (electrodes + permanent charges) E_free, P/eps0 and E_tot = E_free -
P/eps0. Correct electrostatics with eps_inf ~ 2 gives P/eps0 ~ 0.5 E_free; APPLE&P
alone in this slab gave ~1.03 on the time averages (doc 4.32).
"""
from __future__ import annotations
import argparse, contextlib, io, sys
import numpy as np

COUL = 14.399645
FAC = 4 * np.pi * COUL


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--input-dir', default='md-output/edl_v0_seg002_restart')
    ap.add_argument('--ref-dir', default='pkg')
    ap.add_argument('--dv', type=float, default=0.0)
    ap.add_argument('--beta', type=float, default=0.30)
    ap.add_argument('--zmin', type=float, default=60.0)
    ap.add_argument('--zmax', type=float, default=150.0)
    args = ap.parse_args(argv)
    sys.path.insert(0, args.ref_dir)
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    from gomd.io.assembly_loader import load_m2_system
    from gomd.electrodes import prepare_electrodes
    from gomd.forces.ewald import build_kvectors
    from gomd.forces.neighbor import build_neighbor_pairs
    from gomd.forces.pme import make_recip_pme
    from gomd.forces.polarization_full import make_polarization_parts
    from gomd.cpm import make_cpm, coupled_solve

    with contextlib.redirect_stdout(io.StringIO()):
        D = load_m2_system(args.input_dir, args.ref_dir)
    info = prepare_electrodes(D, 'first:1792', 'last:1792', 'flat', 205.0, D['rcut'] + 1.0, emit=lambda s: None)
    D['pol_data']['tolpol'] = 1e-12
    frozen = D['frozen']
    box = np.asarray(D['box'], float); A = box[0] * box[1]
    kx, ky, kz = build_kvectors(D['box'], *D['klimit'])
    ii, jj = build_neighbor_pairs(np.asarray(D['x']), D['box'], D['rcut'], skin=1.0, exclusions=D['excl_set'])
    keep = ~(frozen[ii] & frozen[jj]); ii, jj = jnp.asarray(ii[keep]), jnp.asarray(jj[keep])
    x = jnp.asarray(D['x']); xs = np.asarray(D['x'])
    q = np.asarray(D['q'], float)
    alpha = np.asarray(D['pol_data']['alpha_atom'], float)
    z = xs[:, 2]
    print(f"{args.input_dir}: {D['nat']} sites, dV {args.dv} V, tolpol 1e-12; bulk window "
          f"{args.zmin:g}-{args.zmax:g} A", flush=True)
    res = {}
    for lr in (False, True):
        recip = make_recip_pme(D['box'], D['q'], D['alpha'], spacing=1.0, order=6, slab=True,
                               dipole_beta=(args.beta if lr else None))
        pol = make_polarization_parts(D, kx, ky, kz, scf_max_iter=400, solver='pcg', recip=recip,
                                      dipole_lr=lr)
        cpm = make_cpm(D, recip, info['lower_idx'], info['upper_idx'], -args.dv / 2, args.dv / 2,
                       emit=lambda s: None)
        is_e = np.zeros(D['nat'], bool); is_e[cpm['eidx']] = True
        xcap = int(np.sum(is_e[np.asarray(ii)] != is_e[np.asarray(jj)]) * 1.3) + 64
        rt0 = jax.jit(recip['tables'])(x)
        ctx = jax.jit(lambda x_, i_, j_, p_: cpm['prep'](x_, i_, j_, xcap, p_))(x, ii, jj, rt0['phi'])
        q_e, mu, niter, r, E_pol, G = jax.jit(
            lambda x_, i_, j_, c_, r_: coupled_solve(cpm, pol, x_, i_, j_, c_, r_, None))(x, ii, jj, ctx, rt0)
        qf = q.copy(); qf[cpm['eidx']] = np.asarray(q_e)
        mu = np.asarray(mu)
        res[lr] = (qf, mu, float(E_pol), int(niter), float(np.asarray(q_e)[:cpm['n_lower']].sum()))
        del G, ctx, rt0

    dz = 0.1
    edges = np.arange(0.0, box[2] + dz, dz)
    zc = 0.5 * (edges[1:] + edges[:-1])
    asum = np.histogram(z, edges, weights=alpha)[0]
    zmid = 0.5 * (args.zmin + args.zmax)
    mob = ~frozen
    for lr in (False, True):
        qf, mu, E_pol, niter, ql = res[lr]
        cum_free = np.cumsum(np.histogram(z, edges, weights=qf)[0])      # e below each bin's top
        musum = np.histogram(z, edges, weights=mu[:, 2])[0]               # sum mu_z per bin, e A
        E_free = FAC * cum_free / A                                       # V/A
        P_eps = FAC * (musum / dz) / A                                    # P/eps0, V/A
        E_tot = E_free - P_eps
        Mp = float(np.sum(q[mob] * (z[mob] - zmid))); Mi = float(mu[:, 2].sum())
        print(f"\n{'APPLE&P + full dipole Ewald' if lr else 'APPLE&P alone'}: E_pol {E_pol:+.2f} kcal/mol, "
              f"{niter} SCF products, Q_lower {ql:+.4f} e; M_z permanent {Mp:+.1f}, induced {Mi:+.1f} e A")
        print("     z      E_felt    E_free   P/eps0    E_tot   (V/A, 10 A slabs)")
        for lo in np.arange(args.zmin, args.zmax, 10.0):
            m = (zc >= lo) & (zc < lo + 10)
            ef = musum[m].sum() / asum[m].sum() * COUL
            print(f"  {lo:6.0f}  {ef:+8.3f}  {E_free[m].mean():+8.3f} {P_eps[m].mean():+8.3f} {E_tot[m].mean():+8.3f}")
        m = (zc >= args.zmin) & (zc < args.zmax)
        ef = musum[m].sum() / asum[m].sum() * COUL
        print(f"  bulk: E_felt {ef:+.3f}, E_free {E_free[m].mean():+.3f}, P/eps0 {P_eps[m].mean():+.3f}, "
              f"E_tot {E_tot[m].mean():+.3f} V/A;  P/eps0 / E_free = {P_eps[m].mean() / E_free[m].mean():.3f}, "
              f"E_free / E_tot = {E_free[m].mean() / E_tot[m].mean():+.2f}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
