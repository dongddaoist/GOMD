"""
tests/kspace_bulk.py — k-space accuracy in the periodic bulk box: the explicit-k
sum (mdrun.params kmax, the bulk default) and smooth PME settings against a
converged reference (PME 0.5 A spacing, order 8, by default).

    python -m gomd.tests.kspace_bulk --input-dir ./md-input --ref-dir ./pkg \
        [--sets 'explicit;pme:1.0,6;pme:1.2,6;pme:1.5,8'] [--out md-output/kspace_bulk.txt]

A setting is 'explicit' (mdrun.params kmax), 'explicit:kx,ky,kz' or
'pme:spacing,order'. Per setting, on the input configuration, against the reference:
  charges  reciprocal energy (kcal/mol); k-space force per site, rms / max of
           |dF| (kcal/mol/A); field at the sites, rms / max of |dE| over the
           reference field's rms
  induced  E_pol (kcal/mol); dipoles, rms / max of |dmu| over their rms; induced
           force, rms / max of |dF| (kcal/mol/A); SCF from a cold start to tolpol
           1e-12, so the SCF error is far below the k-space error
  total    k-space + induced force, rms / max of |dF|: the real-space terms do not
           depend on the k-space setting, so this is the error of the whole force
Lone-pair field damping is off here (it does not involve k-space). The selftest (8b)
checks PME 1.0 A / order 8 against explicit k 14/14/14 to 1e-7.
"""
from __future__ import annotations
import argparse, os, sys, time


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--input-dir', default='./md-input')
    ap.add_argument('--ref-dir', default='./pkg')
    ap.add_argument('--sets', default='explicit;pme:1.0,6;pme:1.2,6;pme:1.5,6;pme:1.5,8')
    ap.add_argument('--reference', default='pme:0.5,8')
    ap.add_argument('--pol-precision', choices=['fp64', 'mixed'], default='fp64')
    ap.add_argument('--tolpol', type=float, default=1e-12)
    ap.add_argument('--no-pol', action='store_true', help='charges only')
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--out', default=None)
    args = ap.parse_args(argv)
    if args.cpu:
        os.environ['JAX_PLATFORMS'] = 'cpu'
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    import numpy as np
    from gomd.io.assembly_loader import load_m2_system
    from gomd.forces.neighbor import build_neighbor_pairs
    from gomd.forces.ewald import build_kvectors
    from gomd.forces.dummy import update_dummy_coords
    from gomd.forces.recip_shared import make_recip
    from gomd.forces.pme import make_recip_pme
    from gomd.forces.polarization_full import make_polarization_parts

    lines = []
    def emit(s=''):
        print(s, flush=True); lines.append(s)

    t0 = time.time()
    D = load_m2_system(args.input_dir, args.ref_dir)
    J = jnp.asarray
    nat = D['nat']; box = J(D['box'])
    dm = D['dummy']
    x = update_dummy_coords(J(D['x']), J(dm['jik']), J(dm['adummy']), J(dm['bdummy']),
                            J(dm['cdummy']), box, nat)
    ii, jj = build_neighbor_pairs(np.asarray(x), D['box'], D['rcut'], skin=1.0,
                                  exclusions=D['excl_set'])
    ii, jj = J(ii), J(jj)
    kx, ky, kz = [J(a) for a in build_kvectors(D['box'], *D['klimit'])]
    pol = (not args.no_pol) and D.get('pol_data') is not None
    if pol:
        D['pol_data']['tolpol'] = float(args.tolpol)
    emit(f"# k-space accuracy in the bulk box  {time.strftime('%Y-%m-%d %H:%M:%S')}  jax "
         f"{jax.__version__} on {jax.devices()[0].device_kind}")
    emit(f"# {args.input_dir}: {nat} sites, box {'/'.join(f'{b:.3f}' for b in D['box'])} A, "
         f"Ewald alpha {D['alpha']:g} 1/A, rcut {D['rcut']:g} A, mdrun.params kmax "
         f"{'/'.join(str(k) for k in D['klimit'])}"
         + (f"; induced dipoles to tolpol {args.tolpol:g}, pair kernels {args.pol_precision}"
            if pol else '; charges only'))

    def build(spec):
        if spec.startswith('explicit'):
            kl = (tuple(D['klimit']) if spec == 'explicit'
                  else tuple(int(t) for t in spec.split(':')[1].split(',')))
            kv = build_kvectors(D['box'], *kl)
            R = make_recip(D['box'], D['q'], *kv, D['alpha'])
            return R, f"explicit k {'/'.join(str(k) for k in kl)} ({R['nk']} vectors)"
        if spec.startswith('pme:'):
            s, o = spec.split(':')[1].split(',')
            R = make_recip_pme(D['box'], D['q'], D['alpha'], spacing=float(s), order=int(o))
            return R, f"PME {float(s):g} A, order {int(o)}: {R['desc']}"
        raise SystemExit(f'unknown k-space setting {spec!r}')

    def evaluate(spec):
        R, desc = build(spec)
        t = time.time()
        rt = jax.jit(R['tables'])(x)
        res = {'desc': desc, 'E': float(R['energy'](rt)), 'f': np.asarray(R['force'](rt)),
               'field': np.asarray(rt['field'])}
        if pol:
            P = make_polarization_parts(D, kx, ky, kz, scf_max_iter=400, solver='pcg', recip=R,
                                        precision=args.pol_precision)
            e, f, mu, info = jax.jit(P['compute'])(x, ii, jj, rt=rt)
            res.update(Epol=float(e), fpol=np.asarray(f), mu=np.asarray(mu),
                       niter=int(np.asarray(info['niter'])))
        res['sec'] = time.time() - t
        return res

    def nrm(a):
        return np.linalg.norm(a, axis=1)

    def rm(a):
        n = nrm(a)
        return float(np.sqrt(np.mean(n * n))), float(n.max())

    ref = evaluate(args.reference)
    emit(f"# reference: {ref['desc']}; E_recip {ref['E']:.4f} kcal/mol"
         + (f", E_pol {ref['Epol']:.4f} kcal/mol ({ref['niter']} SCF iterations)" if pol else '')
         + f" ({ref['sec']:.0f} s)")
    fs_rms = rm(ref['field'])[0]
    if pol:
        mu_rms = rm(ref['mu'])[0]
        ft_rms = rm(ref['f'] + ref['fpol'])[0]
        emit(f"# scales: k-space force rms {rm(ref['f'])[0]:.3f}, induced force rms "
             f"{rm(ref['fpol'])[0]:.3f}, their sum {ft_rms:.3f} kcal/mol/A; dipole rms "
             f"{mu_rms:.4f} e A")
    emit()
    hdr = (f"{'setting':58s} {'dE_rec':>9s} {'dF_rec rms/max':>17s} {'dField rel rms/max':>19s}")
    if pol:
        hdr += (f" {'dE_pol':>9s} {'dmu rel rms/max':>17s} {'dF_pol rms/max':>17s}"
                f" {'dF_total rms/max':>17s}")
    emit(hdr)
    for spec in [s for s in args.sets.split(';') if s.strip()]:
        r = evaluate(spec.strip())
        a, b = rm(r['f'] - ref['f'])
        c, d = rm(r['field'] - ref['field'])
        row = (f"{r['desc'][:58]:58s} {r['E'] - ref['E']:+9.4f} {a:8.4f}/{b:8.4f} "
               f"{c / fs_rms:9.2e}/{d / fs_rms:9.2e}")
        if pol:
            e1, e2 = rm(r['mu'] - ref['mu'])
            g1, g2 = rm(r['fpol'] - ref['fpol'])
            h1, h2 = rm(r['f'] + r['fpol'] - ref['f'] - ref['fpol'])
            row += (f" {r['Epol'] - ref['Epol']:+9.4f} {e1 / mu_rms:8.2e}/{e2 / mu_rms:8.2e}"
                    f" {g1:8.4f}/{g2:8.4f} {h1:8.4f}/{h2:8.4f}")
        emit(row)
    emit(f"# done in {time.time() - t0:.0f} s")
    if args.out:
        with open(args.out, 'w') as fh:
            fh.write('\n'.join(lines) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
