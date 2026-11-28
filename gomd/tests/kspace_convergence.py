"""
tests/kspace_convergence.py — how converged is the k-space sum on the slab cell?

    python -m gomd.tests.kspace_convergence --input-dir md-input3 --ref-dir pkg \
        --slab-height 205 [--gpu-timing] [--out md-output/kspace_convergence.txt]

The cell is prepared as in a run (fixed flat electrodes, slab box, planar term).
For each k-limit set the k-space part (forces/ewald2d_ref.recip3d, numpy, chunked)
is compared with a tightly converged reference (kmax 11/11/66 by default) at the
same alpha:
    dE      reciprocal energy difference, kcal/mol
    F       force error on the mobile atoms, rms / max, kcal/mol/A
    E-field field error at the polarizable sites (drives the SCF), rms / max, V/A
    phi_el  potential error at the electrode sites (what a constant-potential
            electrode sees), rms / max, V; compared up to the mean, since only
            differences enter
--gpu-timing also times GOMD's shared k-space pass (tables + energy + force +
qmu_grad, jitted) on the device for each set, or reports that it does not fit.
"""
from __future__ import annotations
import argparse, os, sys, time
import numpy as np

KCAL_PER_EV = 23.0605


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--input-dir', default='md-input3')
    ap.add_argument('--ref-dir', default='pkg')
    ap.add_argument('--lower', default='first:1792')
    ap.add_argument('--upper', default='last:1792')
    ap.add_argument('--slab-height', type=float, default=205.0)
    ap.add_argument('--sets', default='7,7,25;8,8,35;9,9,45;9,9,55;10,10,60')
    ap.add_argument('--reference', default='11,11,66')
    ap.add_argument('--pme-sets', default='',
                    help="smooth PME settings 'spacing,order;...' scored the same way, e.g. "
                         "'1.0,6;1.5,6;2.0,8'")
    ap.add_argument('--alpha', type=float, default=None, help='default: mdrun.params')
    ap.add_argument('--gpu-timing', action='store_true')
    ap.add_argument('--cache', default=None,
                    help='npz of the prepared cell and the reference: written on the first run, '
                         'read on later ones (one setting per process fits the 7 GB WSL VM)')
    ap.add_argument('--out', default=None)
    args = ap.parse_args(argv)
    if not args.gpu_timing:
        os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    import jax
    jax.config.update('jax_enable_x64', True)
    from gomd.io.assembly_loader import load_m2_system
    from gomd.electrodes import prepare_electrodes
    from gomd.forces.ewald import build_kvectors
    from gomd.forces.ewald2d_ref import recip3d, COULOMB

    lines = []
    def emit(s=''):
        print(s, flush=True); lines.append(s)

    kref = tuple(int(t) for t in args.reference.split(','))
    if args.cache and os.path.exists(args.cache):
        z = np.load(args.cache)
        x, q, box, frozen, ld, pol = z['x'], z['q'], z['box'], z['frozen'], z['ld'], z['pol']
        alpha = float(z['alpha']); rcut = float(z['rcut'])
        nref, Uref, pref, Fref, Eref, tref = int(z['nref']), float(z['Uref']), z['pref'], z['Fref'], z['Eref'], 0.0
    else:
        D = load_m2_system(args.input_dir, args.ref_dir)
        prepare_electrodes(D, args.lower, args.upper, geometry='flat', slab_height=args.slab_height,
                           rlist=D['rcut'] + 1.0, emit=lambda s: None)
        x = np.asarray(D['x']); q = np.asarray(D['q']); box = np.asarray(D['box'])
        alpha = float(args.alpha if args.alpha is not None else D['alpha']); rcut = float(D['rcut'])
        frozen = np.asarray(D['frozen']); ld = np.asarray(D['ldummy'])
        pol = (np.asarray(D['pol_data']['alpha_atom']) > 0 if D.get('pol_data') else ~frozen & ~ld)
        del D
    mob = ~frozen & ~ld
    pts = np.full(len(q), np.inf)
    V_PER = COULOMB / KCAL_PER_EV                # e/A -> V
    emit(f"# k-space convergence, {args.input_dir}: {len(q)} sites, box "
         + ' x '.join(f'{b:.2f}' for b in box) + f" A (slab, planar term), alpha {alpha}")
    emit(f"# real-space cutoff {rcut} A: erfc(alpha rcut) = "
         f"{__import__('scipy.special', fromlist=['erfc']).erfc(alpha * rcut):.1e} (unchanged by kmax)")

    def run(kset):
        kx, ky, kz = build_kvectors(box, *kset)
        t0 = time.time()
        U, phi, F, E = recip3d(x, q, pts, box, alpha, np.stack([kx, ky, kz], 1), weight=2.0,
                               planar=True, chunk=192)
        return kx.size, COULOMB * U, phi, COULOMB * F, E, time.time() - t0

    if not (args.cache and os.path.exists(args.cache)):
        nref, Uref, pref, Fref, Eref, tref = run(kref)
        if args.cache:
            np.savez(args.cache, x=x, q=q, box=box, frozen=frozen, ld=ld, pol=pol, alpha=alpha,
                     rcut=rcut, nref=nref, Uref=Uref, pref=pref, Fref=Fref, Eref=Eref)
    emit(f"# reference kmax {'/'.join(map(str, kref))}: {nref} k-vectors ({tref:.0f} s on the CPU), "
         f"E_recip {Uref:.4f} kcal/mol; force rms {np.sqrt((Fref[mob] ** 2).mean()):.3f} kcal/mol/A")
    emit()
    emit(f"{'kmax':>10} {'nk':>6} {'exp(-kc^2/4a^2)':>15} {'dE kcal/mol':>12} "
         f"{'F rms':>8} {'F max':>8} {'Efld rms':>9} {'Efld max':>9} {'phi_el rms':>10} {'phi_el max':>10}"
         + (f" {'GPU ms':>7}" if args.gpu_timing else ''))
    emit(f"{'':>10} {'':>6} {'':>15} {'':>12} {'kcal/mol/A':>17} {'V/A':>19} {'V':>21}")
    for spec in [s for s in args.sets.split(';') if s.strip()]:
        kset = tuple(int(t) for t in spec.split(','))
        n, U, phi, F, E, _ = run(kset)
        kc = min(2 * np.pi * kset[a] / box[a] for a in range(3))
        dF = np.sqrt(((F - Fref)[mob] ** 2).sum(1))
        dE = np.sqrt(((E - Eref)[pol] ** 2).sum(1)) * V_PER
        dp = (phi - pref)[frozen]; dp = (dp - dp.mean()) * V_PER
        row = (f"{'/'.join(map(str, kset)):>10} {n:6d} {np.exp(-kc * kc / (4 * alpha * alpha)):15.1e} "
               f"{U - Uref:12.4f} {np.sqrt((dF ** 2).mean()):8.4f} {dF.max():8.4f} "
               f"{np.sqrt((dE ** 2).mean()):9.2e} {dE.max():9.2e} {np.sqrt((dp ** 2).mean()):10.2e} "
               f"{np.abs(dp).max():10.2e}")
        if args.gpu_timing:
            row += f" {gpu_ms(lambda: explicit_pass(box, q, kset, alpha), x):>7}"
        emit(row)
        _release()
    if args.pme_sets:
        import jax.numpy as jnp
        from gomd.forces.pme import make_recip_pme
        emit()
        emit(f"{'PME':>10} {'grid':>12} {'':>9} {'dE kcal/mol':>12} {'F rms':>8} {'F max':>8} "
             f"{'Efld rms':>9} {'Efld max':>9} {'phi_el rms':>10} {'phi_el max':>10}"
             + (f" {'GPU ms':>7}" if args.gpu_timing else ''))
        for spec in args.pme_sets.split(';'):
            sp, order = float(spec.split(',')[0]), int(spec.split(',')[1])
            rec = make_recip_pme(box, q, alpha, spacing=sp, order=order, slab=True)
            rt = rec['tables'](jnp.asarray(x))
            U = float(rec['energy'](rt)); F = np.asarray(rec['force'](rt))
            E = np.asarray(rt['field']); phi = np.asarray(rt['phi'])
            dF = np.sqrt(((F - Fref)[mob] ** 2).sum(1))
            dE = np.sqrt(((E - Eref)[pol] ** 2).sum(1)) * V_PER
            dp = (phi - pref)[frozen]; dp = (dp - dp.mean()) * V_PER
            g = 'x'.join(map(str, rec['grid']))
            row = (f"{f'{sp:g} A, p{order}':>10} {g:>12} {'':>9} {U - Uref:12.4f} "
                   f"{np.sqrt((dF ** 2).mean()):8.4f} {dF.max():8.4f} {np.sqrt((dE ** 2).mean()):9.2e} "
                   f"{dE.max():9.2e} {np.sqrt((dp ** 2).mean()):10.2e} {np.abs(dp).max():10.2e}")
            del rec, rt
            if args.gpu_timing:
                row += f" {gpu_ms(lambda: make_recip_pme(box, q, alpha, spacing=sp, order=order, slab=True), x):>7}"
            emit(row)
            _release()
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            f.write('\n'.join(lines) + '\n')
    return 0


def _release():
    """Free device buffers and compiled functions between settings: several large
    passes in one process otherwise exhaust the 8 GB GPU without a catchable error."""
    import gc, jax
    gc.collect()
    jax.clear_caches()
    gc.collect()


def explicit_pass(box, q, kset, alpha):
    from gomd.forces.ewald import build_kvectors
    from gomd.forces.recip_shared import make_recip
    kx, ky, kz = build_kvectors(box, *kset)
    return make_recip(box, q, kx, ky, kz, alpha, slab=True)


def gpu_ms(build, x):
    """Device time of one jitted tables + energy + force + qmu_grad call (mean of 5)."""
    import jax, jax.numpy as jnp
    try:
        rec = build()
        mu = jnp.asarray(np.random.default_rng(0).normal(0, 0.1, (len(x), 3)))
        @jax.jit
        def step(y):
            rt = rec['tables'](y)
            return rec['energy'](rt), rec['force'](rt), rec['qmu_grad'](rt, mu)
        xj = jnp.asarray(x)
        jax.block_until_ready(step(xj))
        t0 = time.perf_counter()
        for _ in range(5):
            jax.block_until_ready(step(xj))
        return f"{(time.perf_counter() - t0) / 5 * 1e3:.1f}"
    except Exception as exc:                       # out of device memory
        return 'OOM' if 'RESOURCE_EXHAUSTED' in str(exc) or 'memory' in str(exc).lower() else 'err'


if __name__ == '__main__':
    sys.exit(main())
