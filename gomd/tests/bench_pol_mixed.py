"""
The benchmark behind speed-ups 3 and 4 (2026-11-29): the polarization pair
kernels in fp64 against fp32 per-pair variants, in i-sorted and strided pair
order, on md-input's per-step compacted pair list. Accuracy relative to fp64,
wall ms per call, and with --profile the kernel time (gomd.tests.kernel_prof).

    python -m gomd.tests.bench_pol_mixed --input-dir ./md-input --ref-dir ./pkg [--profile]

Variants (the fp32 ones are written out here; precision='mixed' in
forces/polarization_full.py is the chosen one: fp32 from fp64 differences,
fp64 sums, strided order)
  geometry : fp64 (polarization_full) | fp32 from fp64 differences | fp32 positions
  T.mu     : fp64 town_product | fp32 math + fp32 scatter | fp32 math + fp64 scatter |
             fp32 segment_sum
  forces   : fp64 pol_forces (tables) | fp32 from precomputed pair coefficients,
             fp32 or fp64 scatter
Wall time per call includes ~1 ms of Python dispatch; judge by --profile.
"""
from __future__ import annotations
import argparse, statistics, sys, time


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--input-dir', default='./md-input')
    ap.add_argument('--ref-dir', default='./pkg')
    ap.add_argument('--reps', type=int, default=20)
    ap.add_argument('--profile', action='store_true', help='also list the kernels of each variant')
    args = ap.parse_args(argv)
    from jax import config as jc
    jc.update('jax_enable_x64', True)
    import jax, jax.numpy as jnp
    import numpy as np
    from gomd.main_scan import build_Dj
    from gomd.io.assembly_loader import load_m2_system
    from gomd.forces.neighbor import build_neighbor_pairs
    from gomd.forces.neighbor_ondevice import (exclusions_to_flat, build_neighbor_ondevice_count,
                                               compact_pairs)
    from gomd.forces.ewald import build_kvectors
    from gomd.forces.dummy import update_dummy_coords
    from gomd.forces.polarization_full import make_polarization_parts
    from gomd.forces.pol_field import _min_image_ref
    from gomd.forces.polarization import COULOMB_CONST
    f32 = jnp.float32

    def block(o):
        for leaf in jax.tree_util.tree_leaves(o):
            leaf.block_until_ready()
        return o

    def bench(fn, *a):
        out = block(fn(*a)); ts = []
        for _ in range(args.reps):
            t0 = time.perf_counter(); block(fn(*a)); ts.append(time.perf_counter() - t0)
        return out, statistics.median(ts) * 1e3

    def rel(a, b):
        a = np.asarray(a, float); b = np.asarray(b, float)
        return float(np.max(np.abs(a - b)) / np.max(np.abs(b))), float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2)))

    D = load_m2_system(args.input_dir, args.ref_dir)
    nat = D['nat']; Dj = build_Dj(D); box = Dj['box']; dm = Dj['dummy']
    x = update_dummy_coords(Dj['x'], dm['jik'], dm['adummy'], dm['bdummy'], dm['cdummy'], box, nat)
    rcut = float(D['rcut'])
    ii_h, _ = build_neighbor_pairs(np.asarray(D['x']), D['box'], rcut, skin=1.0, exclusions=D['excl_set'])
    ii, jj, _ = build_neighbor_ondevice_count(x, box, (rcut + 1.0) ** 2,
                                              exclusions_to_flat(D['excl_set'], nat),
                                              nat=nat, capacity=int(ii_h.size * 1.25))
    from gomd.forces.neighbor_ondevice import count_pairs_within
    ncut0 = int(count_pairs_within(x, ii, jj, box, float((rcut + 0.05) ** 2)))
    ci, cj, nc = compact_pairs(x, ii, jj, box, (rcut + 0.05) ** 2, int(ncut0 * 1.10))   # as main_scan
    print(f"device {jax.devices()[0]}  {int(nc)} pairs in the compacted list ({ci.size} slots)", flush=True)
    kx, ky, kz = [jnp.asarray(a) for a in build_kvectors(D['box'], *D['klimit'])]
    D['pol_data']['tolpol'] = 1e-10
    pp = make_polarization_parts(D, kx, ky, kz, scf_max_iter=300, solver='pcg')
    pd = D['pol_data']
    q = jnp.asarray(D['q']); q32 = q.astype(f32)
    alpha = float(D['alpha'])
    atomtype = jnp.asarray(D['atomtype']); ncharge = pd['ncharge']
    c1_32 = jnp.asarray(pd['c1']).astype(f32)
    el = jnp.asarray(pd['el'])
    arf = float(pd['arf'])
    assert float(pd['rtaper']) >= float(pd['ro']), 'this bench assumes the taper is off'

    G64, t_g64 = bench(jax.jit(pp['geometry']), x, ci, cj)
    E64 = jax.jit(pp['field'])(x, ci, cj)
    mu = block(jax.jit(pp['scf'])(E64, G64, ci, cj)[0])
    ER64, t_er64 = bench(jax.jit(pp['field_parts']['real']), x, ci, cj)

    # ---------------- geometry + real-space field, fp32 ----------------
    def geom32(xx, a, b, from64=True):
        if from64:
            d = _min_image_ref(xx[b] - xx[a], box, el).astype(f32)
        else:
            x32 = xx.astype(f32)
            d = _min_image_ref(x32[b] - x32[a], box.astype(f32), el.astype(f32))
        z = jnp.sum(d * d, axis=1)
        good = (z <= f32(rcut * rcut)) & (z > f32(1e-10)) & (a != b)
        zc = jnp.where(good, z, f32(1.0))
        rinv = jax.lax.rsqrt(zc); r = zc * rinv
        zinv = rinv * rinv; r3inv = zinv * rinv; r5inv = r3inv * zinv
        ti = atomtype[a]; tj = atomtype[b]
        both = (ti < ncharge) & (tj < ncharge)
        c1ij = jnp.where(both, c1_32[jnp.minimum(ti, ncharge - 1), jnp.minimum(tj, ncharge - 1)], f32(1e6))
        c1r3 = c1ij * r * zc
        e = jnp.where(both, jnp.exp(-c1r3), f32(0.0))
        l3 = 1.0 - e; l5 = 1.0 - e * (1.0 + c1r3)
        t3 = 3.0 * c1ij * zc * e                       # dlamda3
        dl5 = t3 * c1r3                                # dlamda5
        tfact = jnp.where(good, f32(arf) - r3inv * l3, 0.0)
        Dc = jnp.where(good, 3.0 * r5inv * l5, 0.0)    # three_zf_l5
        A = jnp.where(good, r5inv * zinv * (15.0 * l5) - 3.0 * r5inv * rinv * dl5, 0.0)
        B = jnp.where(good, -3.0 * r5inv * l3 + r3inv * rinv * t3, 0.0)
        ar = f32(alpha) * r
        erfc_v = jax.scipy.special.erfc(ar); ex = jnp.exp(-ar * ar)
        ee1 = erfc_v * r3inv; ee2 = zinv * f32(2.0 * alpha / np.sqrt(np.pi)) * ex
        ee3 = ee2 * (3.0 + 2.0 * ar * ar)
        C = jnp.where(good, zinv * (3.0 * ee1 + ee3), 0.0)
        e6 = jnp.where(good, ee1 + ee2, 0.0)
        return {'d': d, 'tfact': tfact, 'D': Dc, 'A': A, 'B': B, 'C': C, 'e6': e6, 'good': good}

    def field32(Gm, a, b, acc=f32):
        e6 = Gm['e6']; d = Gm['d']
        v = a != b
        ia = jnp.where(v, a, nat); ib = jnp.where(v, b, nat)
        E = jnp.zeros((nat, 3), acc)
        E = E.at[ia].add((-(e6 * q32[b])[:, None] * d).astype(acc), mode='drop')
        E = E.at[ib].add(((e6 * q32[a])[:, None] * d).astype(acc), mode='drop')
        return E.astype(jnp.float64)

    G32a, t_g32a = bench(jax.jit(lambda xx, a, b: geom32(xx, a, b, True)), x, ci, cj)
    G32b, t_g32b = bench(jax.jit(lambda xx, a, b: geom32(xx, a, b, False)), x, ci, cj)
    ER32, t_er32 = bench(jax.jit(lambda Gm, a, b: field32(Gm, a, b)), G32a, ci, cj)
    ER32d, t_er32d = bench(jax.jit(lambda Gm, a, b: field32(Gm, a, b, jnp.float64)), G32a, ci, cj)
    ER32b = jax.jit(lambda Gm, a, b: field32(Gm, a, b))(G32b, ci, cj)
    fused = jax.jit(lambda xx, a, b: (lambda g: (g, field32(g, a, b)))(geom32(xx, a, b, True)))
    _, t_fused = bench(fused, x, ci, cj)
    print("\n## geometry and real-space charge field (ms per call; field error rel. to fp64, max / rms)")
    print(f"  fp64 geometry                         {t_g64:7.3f}")
    print(f"  fp64 real-space field (tables)        {t_er64:7.3f}")
    print(f"  fp32 geometry + coefficients, fp64 d  {t_g32a:7.3f}")
    print(f"  fp32 geometry + coefficients, fp32 x  {t_g32b:7.3f}")
    print(f"  fp32 field from coefficients, fp32 acc {t_er32:7.3f}  err {rel(ER32, ER64)}")
    print(f"  fp32 field from coefficients, fp64 acc {t_er32d:7.3f}  err {rel(ER32d, ER64)}")
    print(f"  (fp32 x geometry: field err {rel(ER32b, ER64)})")
    print(f"  fp32 geometry + field in one jit      {t_fused:7.3f}")

    # ---------------- T.mu ----------------
    T64, t_t64 = bench(jax.jit(pp['town']), mu, G64, ci, cj)

    def town32(m, Gm, a, b, acc=f32, seg=False):
        m32 = m.astype(f32); mi = m32[a]; mj = m32[b]; d = Gm['d']
        mjr = jnp.sum(mj * d, axis=1); mir = jnp.sum(mi * d, axis=1)
        ca = (Gm['D'] * mjr)[:, None] * d + Gm['tfact'][:, None] * mj
        cb = (Gm['D'] * mir)[:, None] * d + Gm['tfact'][:, None] * mi
        v = a != b
        ia = jnp.where(v, a, nat); ib = jnp.where(v, b, nat)
        if seg:
            t = jax.ops.segment_sum(jnp.concatenate([ca, cb]), jnp.concatenate([ia, ib]), num_segments=nat)
        else:
            t = jnp.zeros((nat, 3), acc).at[ia].add(ca.astype(acc), mode='drop').at[ib].add(cb.astype(acc), mode='drop')
        return t.astype(jnp.float64)

    T32, t_t32 = bench(jax.jit(lambda m, Gm, a, b: town32(m, Gm, a, b)), mu, G32a, ci, cj)
    T32d, t_t32d = bench(jax.jit(lambda m, Gm, a, b: town32(m, Gm, a, b, jnp.float64)), mu, G32a, ci, cj)
    T32s, t_t32s = bench(jax.jit(lambda m, Gm, a, b: town32(m, Gm, a, b, seg=True)), mu, G32a, ci, cj)
    print("\n## one T.mu product (ms; error rel. to fp64, max / rms)")
    print(f"  fp64 town_product                     {t_t64:7.3f}")
    print(f"  fp32 math, fp32 scatter               {t_t32:7.3f}  err {rel(T32, T64)}")
    print(f"  fp32 math, fp64 scatter               {t_t32d:7.3f}  err {rel(T32d, T64)}")
    print(f"  fp32 math, fp32 segment_sum           {t_t32s:7.3f}  err {rel(T32s, T64)}")

    # ---------------- induced forces (main pair term) ----------------
    F64, t_f64 = bench(jax.jit(pp['force_parts']['main']), x, mu, G64, ci, cj)

    def force32(m, Gm, a, b, acc=f32):
        m32 = m.astype(f32); mi = m32[a]; mj = m32[b]; d = Gm['d']
        qi = q32[a]; qj = q32[b]
        pir = jnp.sum(mi * d, axis=1); pjr = jnp.sum(mj * d, axis=1); pp_ = jnp.sum(mi * mj, axis=1)
        f1 = Gm['A'] * pjr * pir + Gm['B'] * pp_ + Gm['C'] * (qi * pjr - qj * pir)
        f2 = -(Gm['e6'] * qi + Gm['D'] * pir)
        f3 = Gm['e6'] * qj - Gm['D'] * pjr
        ff = f1[:, None] * d + f2[:, None] * mj + f3[:, None] * mi
        v = a != b
        ia = jnp.where(v, a, nat); ib = jnp.where(v, b, nat)
        f = jnp.zeros((nat, 3), acc).at[ia].add(ff.astype(acc), mode='drop').at[ib].add((-ff).astype(acc), mode='drop')
        return f.astype(jnp.float64)

    F32, t_f32 = bench(jax.jit(lambda m, Gm, a, b: force32(m, Gm, a, b)), mu, G32a, ci, cj)
    F32d, t_f32d = bench(jax.jit(lambda m, Gm, a, b: force32(m, Gm, a, b, jnp.float64)), mu, G32a, ci, cj)
    F32b = jax.jit(lambda m, Gm, a, b: force32(m, Gm, a, b))(mu, G32b, ci, cj)
    print("\n## induced forces, main pair term (ms; error rel. to fp64, max / rms)")
    print(f"  fp64 pol_forces (tables)              {t_f64:7.3f}")
    print(f"  fp32 coefficients, fp32 scatter       {t_f32:7.3f}  err {rel(F32, F64)}")
    print(f"  fp32 coefficients, fp64 scatter       {t_f32d:7.3f}  err {rel(F32d, F64)}")
    print(f"  (fp32 x geometry: err {rel(F32b, F64)})")
    e64 = float(-0.5 * COULOMB_CONST * jnp.sum((E64) * mu))
    E32 = E64 - ER64 + ER32
    e32 = float(-0.5 * COULOMB_CONST * jnp.sum(E32 * mu))
    print(f"\nE_pol at fixed mu: fp64 {e64:.6f}, fp32 real-space field {e32:.6f} kcal/mol (diff {e32 - e64:.2e})")

    # ---------------- pair order: i-sorted list vs strided (32 lanes from 32 list regions) ------
    cap = ci.size; W = 32; cap32 = -(-cap // W) * W
    ci2 = jnp.concatenate([ci, jnp.zeros(cap32 - cap, ci.dtype)])
    cj2 = jnp.concatenate([cj, jnp.zeros(cap32 - cap, cj.dtype)])
    k = jnp.arange(cap32)
    perm = (k % W) * (cap32 // W) + k // W
    cip, cjp = ci2[perm], cj2[perm]
    ai = np.asarray(ci[:int(nc)])
    print(f"\n## pair order (i-sorted list: {np.mean(np.diff(ai) >= 0):.4f} of steps non-decreasing in i)")
    Gp64, t_gp64 = bench(jax.jit(pp['geometry']), x, cip, cjp)
    _, t_erp64 = bench(jax.jit(pp['field_parts']['real']), x, cip, cjp)
    Tp64, t_tp64 = bench(jax.jit(pp['town']), mu, Gp64, cip, cjp)
    Fp64, t_fp64 = bench(jax.jit(pp['force_parts']['main']), x, mu, Gp64, cip, cjp)
    Gp32, t_gp32 = bench(jax.jit(lambda xx, a, b: geom32(xx, a, b, True)), x, cip, cjp)
    ERp32d, t_erp32d = bench(jax.jit(lambda Gm, a, b: field32(Gm, a, b, jnp.float64)), Gp32, cip, cjp)
    ERp32, t_erp32 = bench(jax.jit(lambda Gm, a, b: field32(Gm, a, b)), Gp32, cip, cjp)
    Tp32, t_tp32 = bench(jax.jit(lambda m, Gm, a, b: town32(m, Gm, a, b)), mu, Gp32, cip, cjp)
    Tp32d, t_tp32d = bench(jax.jit(lambda m, Gm, a, b: town32(m, Gm, a, b, jnp.float64)), mu, Gp32, cip, cjp)
    Fp32, t_fp32 = bench(jax.jit(lambda m, Gm, a, b: force32(m, Gm, a, b)), mu, Gp32, cip, cjp)
    Fp32d, t_fp32d = bench(jax.jit(lambda m, Gm, a, b: force32(m, Gm, a, b, jnp.float64)), mu, Gp32, cip, cjp)
    print(f"  {'':34} {'i-sorted':>9} {'strided':>9}")
    for name, a_, b_, err in (('fp64 geometry', t_g64, t_gp64, None),
                              ('fp64 real-space field', t_er64, t_erp64, None),
                              ('fp64 T.mu', t_t64, t_tp64, rel(Tp64, T64)),
                              ('fp64 forces', t_f64, t_fp64, rel(Fp64, F64)),
                              ('fp32 geometry', t_g32a, t_gp32, None),
                              ('fp32 field, fp64 acc', t_er32d, t_erp32d, rel(ERp32d, ER64)),
                              ('fp32 field, fp32 acc', t_er32, t_erp32, rel(ERp32, ER64)),
                              ('fp32 T.mu, fp32 scatter', t_t32, t_tp32, rel(Tp32, T64)),
                              ('fp32 T.mu, fp64 scatter', t_t32d, t_tp32d, rel(Tp32d, T64)),
                              ('fp32 forces, fp32 scatter', t_f32, t_fp32, rel(Fp32, F64)),
                              ('fp32 forces, fp64 scatter', t_f32d, t_fp32d, rel(Fp32d, F64))):
        print(f"  {name:<34} {a_:9.3f} {b_:9.3f}" + (f"  err {err[0]:.1e} / {err[1]:.1e}" if err else ''))
    if args.profile:
        from gomd.tests.kernel_prof import rounds
        t32 = jax.jit(lambda m, Gm, a, b: town32(m, Gm, a, b))
        t32d = jax.jit(lambda m, Gm, a, b: town32(m, Gm, a, b, jnp.float64))
        f32_ = jax.jit(lambda m, Gm, a, b: force32(m, Gm, a, b))
        f32d = jax.jit(lambda m, Gm, a, b: force32(m, Gm, a, b, jnp.float64))
        fl32 = jax.jit(lambda Gm, a, b: field32(Gm, a, b))
        fl32d = jax.jit(lambda Gm, a, b: field32(Gm, a, b, jnp.float64))
        g32 = jax.jit(lambda xx, a, b: geom32(xx, a, b, True))
        cases = []
        for lab, a_, b_, G6, G3 in (('sorted', ci, cj, G64, G32a), ('strided', cip, cjp, Gp64, Gp32)):
            cases += [(f'{lab} fp64 geometry', jax.jit(pp['geometry']), (x, a_, b_)),
                      (f'{lab} fp64 real-space field', jax.jit(pp['field_parts']['real']), (x, a_, b_)),
                      (f'{lab} fp64 T.mu', jax.jit(pp['town']), (mu, G6, a_, b_)),
                      (f'{lab} fp64 forces', jax.jit(pp['force_parts']['main']), (x, mu, G6, a_, b_)),
                      (f'{lab} fp32 geometry', g32, (x, a_, b_)),
                      (f'{lab} fp32 field, fp32 acc', fl32, (G3, a_, b_)),
                      (f'{lab} fp32 field, fp64 acc', fl32d, (G3, a_, b_)),
                      (f'{lab} fp32 T.mu, fp32 acc', t32, (mu, G3, a_, b_)),
                      (f'{lab} fp32 T.mu, fp64 acc', t32d, (mu, G3, a_, b_)),
                      (f'{lab} fp32 forces, fp32 acc', f32_, (mu, G3, a_, b_)),
                      (f'{lab} fp32 forces, fp64 acc', f32d, (mu, G3, a_, b_))]
        print("\n## kernel time per call, 3 interleaved rounds (min, max; top kernels of the fastest)")
        rounds(cases, 3)
    return 0


if __name__ == '__main__':
    sys.exit(main())
