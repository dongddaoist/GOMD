"""Scratch (P7-2): rebuild the pre-P7 pme.py and polarization_full.py from the current
files by removing the P7 additions (every removal asserted), into DEST/gomd/forces.
Usage: python p72_mkpre.py SRC_GOMD DEST_GOMD"""
import sys, re, shutil, os
src, dst = sys.argv[1], sys.argv[2]
if os.path.exists(dst):
    shutil.rmtree(dst)
shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))


def cut(t, start, end, repl='', incl_end=True):
    a = t.index(start)
    b = t.index(end, a) + (len(end) if incl_end else 0)
    return t[:a] + repl + t[b:]


# ---------------- polarization_full.py ----------------
p = os.path.join(dst, 'forces', 'polarization_full.py')
t = open(p).read()
t = cut(t, 'def _erf_kernels(r, beta):', "        Needs the pcg solver, the PME k-space and arf = 0.\n",
        "def make_polarization_parts(D, kx, ky, kz, scf_max_iter=50, scf_min_iter=0,\n"
        "                            recip_qmu_force=True, solver='jacobi', recip=None,\n"
        "                            lp_damping=False, lp_damping_a=A_THOLE):\n"
        "    \"\"\"The polarizable term as separate (un-jit'd) stages; see the module doc.\n")
t = cut(t, "\n\n    # ---------------- 0. long-range dipole-dipole setup", "        n_lr_excl = 0")
t = cut(t, "        if dipole_lr:\n            # T_LR takes tau(r) times",
        "            E = E - _pair_field(p, lx_i, lx_j, G['ex_d'], G['ex_B1'], G['ex_B2'], nat)\n        return E\n",
        "        # zero factors on masked pairs so they don't contribute to T.mu\n"
        "        tfact = jnp.where(good, tfact, 0.0)\n"
        "        three_zf_l5 = jnp.where(good, three_zf_l5, 0.0)\n"
        "        return {'rx': rx, 'ry': ry, 'rz': rz, 'r': r, 'rinv': rinv, 'good': good,\n"
        "                'c1ij': c1ij, 'expc1r3': expc1r3, 'tau': tau, 'dtau': dtau,\n"
        "                'tfact': tfact, 'three_zf_l5': three_zf_l5}\n")
t = cut(t, "        if dipole_lr:\n            user_op = extra_op\n",
        "                extra_op = lambda p: lr_field(p, G) + user_op(p)\n")
t = cut(t, "    def force_lr(x, mu, G, idx_i, idx_j):", "        return f - jax.grad(uk)(x)\n\n")
t = cut(t, "        if dipole_lr:\n            f_pol = f_pol + force_lr(x, mu, G, idx_i, idx_j)\n",
        "f_pol = f_pol + force_lr(x, mu, G, idx_i, idx_j)\n")
t = cut(t, "    if dipole_lr:\n        force_parts['lr'] = force_lr", "T_LR force term\n")
t = cut(t, "        'dipole_lr': bool(dipole_lr), 'n_lr_excl': n_lr_excl,\n",
        "# (p, G) -> T_LR p minus listed pairs' erf\n")
t = t.replace("lp_damping_a=A_THOLE, dipole_lr=False):", "lp_damping_a=A_THOLE):")
t = t.replace("lp_damping_a=lp_damping_a, dipole_lr=dipole_lr)", "lp_damping_a=lp_damping_a)")
assert 'dipole_lr' not in t and 'lr_field' not in t and '_erf_kernels' not in t, 'P7 left in polarization_full'
open(p, 'w').write(t)
print('polarization_full.py lines', t.count('\n'))

# ---------------- pme.py ----------------
p = os.path.join(dst, 'forces', 'pme.py')
t = open(p).read()
t = cut(t, "def make_recip_pme(box, q, alpha, spacing=1.0, order=6, slab=False, grid=None,\n",
        "(Gaussian units; no self or planar term here).\"\"\"",
        "def make_recip_pme(box, q, alpha, spacing=1.0, order=6, slab=False, grid=None):\n"
        "    \"\"\"Build the SPME pass (module docstring). grid: (K1, K2, K3) or None to use\n"
        "    the smallest FFT-friendly sizes with spacing <= `spacing` A.\"\"\"")
t = cut(t, "    def _influence(a):\n", "if dipole_beta is not None else None\n",
        "    with np.errstate(divide='ignore'):\n"
        "        C = np.where(m2 > 0, np.exp(-PI * PI * m2 / (alpha * alpha)) / (PI * V * np.where(m2 > 0, m2, 1.0)), 0.0)\n"
        "    B = (_bspline_moduli(K[0], order)[:, None, None] * _bspline_moduli(K[1], order)[None, :, None]\n"
        "         * _bspline_moduli(K[2], order)[None, None, :])\n"
        "    BC = jnp.asarray(B * C)\n")
t = cut(t, "    def spread_dipoles(st, mu):", "    def field_from_grid(st, phig):", "    def field_from_grid(st, phig):")
t = t.replace("    out = {'tables': tables,", "    return {'tables': tables,")
t = cut(t, "\n    if dipole_beta is not None:\n        out.update(", "    return out\n", "\n")
assert 'dipole_beta' not in t and 'spread_dipoles' not in t, 'P7 left in pme'
open(p, 'w').write(t)
print('pme.py lines', t.count('\n'))
