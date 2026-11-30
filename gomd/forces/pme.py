"""
forces/pme.py — smooth particle-mesh Ewald (SPME), drop-in for recip_shared.

Constant-potential task, 2026-11-18. The explicit-k pass (recip_shared) costs
O(N n_k) time and keeps (N x n_k) tables: on the md-input3 slab (17,544 sites,
205 A tall) a converged k-set (8/8/35, 4,645 vectors) does not fit an 8 GB GPU
in a polarizable step. SPME (Essmann et al., JCP 103, 8577 (1995)) spreads the
charges on a grid with cardinal B-splines and does the k-space convolution
with FFTs: O(N p^3 + G log G) time and O(N p^3 + G) memory.

    make_recip_pme(box, q, alpha, spacing=1.0, order=6, slab=False, grid=None)

returns the same dict of pure, jit-able functions as recip_shared.make_recip,
so the classical force, the SCF field and the charge-dipole force use it
unchanged:
    tables(x, q=None) -> rt   {'field' (nat,3) e/A^2, 'phi' (nat,) e/A,
                               'erec' e^2/A, 'Mz', 'x', 'q'}
    energy(rt)   reciprocal (+ planar) energy, kcal/mol (COULOMB applied)
    force(rt)    q E COULOMB, kcal/mol/A: exactly -dE/dx of the SPME energy
    qmu_grad(rt, mu)  d/dx sum_i mu_i . E_i(x) at fixed mu (no COULOMB), by
                 automatic differentiation of the same discrete field, so it is
                 the exact gradient of what the SCF used
'phi' is the reciprocal (+ planar) potential at every site, dE/dq_i, which the
constant-potential electrodes need (P2); q can be passed per call for the same
reason (electrode charges change every step). Gaussian electrode charges enter
as points: their width is a short-ranged real-space correction (exact; checked
in the P1 notes).

Method. u = K x / L (scaled fractional coordinates), Q(k) = sum_i q_i
M_n(u_i - k) (periodic, per axis), E = 1/2 sum_m B(m) C(m) |FFT(Q)(m)|^2 with
C(m) = exp(-pi^2 m^2 / alpha^2) / (pi V m^2), C(0) = 0, and the Euler
exponential-spline moduli B(m) = prod |b_a(m_a)|^2. The potential grid
phi_g = N_grid IFFT(B C FFT(Q)) gives E = 1/2 sum_k Q phi_g, phi_i = sum_k
theta_i(k) phi_g(k) and E_i = -sum_k grad theta_i(k) phi_g(k). Slab: the planar
dipole term as in recip_shared (2 pi M_z^2 / V, field -4 pi M_z / V in z).
"""
from __future__ import annotations
import numpy as np
import jax
import jax.numpy as jnp

COULOMB_CONST = 332.08
PI = np.pi


def nice_size(n):
    """Smallest integer >= n whose prime factors are 2, 3 and 5 (fast FFT sizes)."""
    n = max(int(n), 1)
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def _bspline_at_integers(order):
    """M_n(1), ..., M_n(n-1) (numpy), by the recursion on the integer points."""
    def M(nn, x):
        if nn == 2:
            return max(0.0, 1.0 - abs(x - 1.0))
        return (x * M(nn - 1, x) + (nn - x) * M(nn - 1, x - 1.0)) / (nn - 1)
    return np.array([M(order, float(k)) for k in range(1, order)])


def _bspline_moduli(K, order):
    """|b(m)|^2, m = 0..K-1 (Essmann eq. 4.4); a zero denominator (odd orders at
    m = K/2) is replaced by the mean of its neighbours."""
    Mv = _bspline_at_integers(order)                       # M_n(k+1), k = 0..n-2
    m = np.arange(K)
    den = np.abs((Mv[None, :] * np.exp(2j * PI * np.outer(m, np.arange(order - 1)) / K)).sum(1)) ** 2
    bad = den < 1e-10
    if bad.any():
        for i in np.flatnonzero(bad):
            den[i] = 0.5 * (den[(i - 1) % K] + den[(i + 1) % K])
    return 1.0 / den


def _weights(w, order):
    """B-spline weights M_n(w + j) and derivatives M_n'(w + j), j = 0..n-1, for
    fractional parts w (...,) in [0, 1). The weight of grid point floor(u) - j."""
    j = jnp.arange(order, dtype=w.dtype)
    x = w[..., None] + j
    A = jnp.where(j == 0, w[..., None], jnp.where(j == 1, 1.0 - w[..., None], 0.0))   # M_2
    prev = A
    for k in range(3, order + 1):
        prev = A
        sh = jnp.concatenate([jnp.zeros_like(A[..., :1]), A[..., :-1]], axis=-1)    # M_{k-1}(x-1)
        A = (x * A + (k - x) * sh) / (k - 1)
    if order == 2:
        prev = jnp.where(j == 0, 1.0, 0.0) * jnp.ones_like(A)
    dA = prev - jnp.concatenate([jnp.zeros_like(prev[..., :1]), prev[..., :-1]], axis=-1)
    return A, dA


def make_recip_pme(box, q, alpha, spacing=1.0, order=6, slab=False, grid=None,
                   dipole_beta=None):
    """Build the SPME pass (module docstring). grid: (K1, K2, K3) or None to use
    the smallest FFT-friendly sizes with spacing <= `spacing` A.

    dipole_beta (P7, 2026-11-24): also build the k-space pass for point dipoles
    (the long-range dipole-dipole term, polarization_full dipole_lr) with its
    own Ewald parameter on the same grid:
        spread_dipoles(st, mu)  Q(g) = sum_i mu_i . grad theta_i(g), the B-spline
                                form of the dipoles' charge density -mu.grad delta
        potential_grid_dip(Q)   N_grid IFFT(B C_beta FFT(Q))
    The field of the dipoles at the stencils' sites is then field_from_grid(st,
    potential_grid_dip(spread_dipoles(st, mu))) and their k-space energy
    1/2 sum Q phi_g (Gaussian units; no self or planar term here)."""
    box_np = np.asarray(box, dtype=np.float64)
    if grid is None:
        grid = tuple(nice_size(np.ceil(L / spacing)) for L in box_np)
    K = tuple(int(k) for k in grid)
    if min(K) < order:
        raise ValueError(f"PME grid {K} is smaller than the spline order {order}")
    V = float(np.prod(box_np))
    twopifact = 2.0 * PI / V
    elfact = 2.0 * twopifact
    # B(m) C(m) on the full FFT grid
    ms = [np.fft.fftfreq(k, d=1.0 / k) / L for k, L in zip(K, box_np)]   # m_a / L_a, 1/A
    m2 = (ms[0][:, None, None] ** 2 + ms[1][None, :, None] ** 2 + ms[2][None, None, :] ** 2)
    def _influence(a):
        with np.errstate(divide='ignore'):
            return np.where(m2 > 0, np.exp(-PI * PI * m2 / (a * a)) / (PI * V * np.where(m2 > 0, m2, 1.0)), 0.0)
    C = _influence(alpha)
    B = (_bspline_moduli(K[0], order)[:, None, None] * _bspline_moduli(K[1], order)[None, :, None]
         * _bspline_moduli(K[2], order)[None, None, :])
    BC = jnp.asarray(B * C)
    BC_dip = jnp.asarray(B * _influence(float(dipole_beta))) if dipole_beta is not None else None
    Ntot = K[0] * K[1] * K[2]
    Kf = jnp.asarray(np.array(K, dtype=np.float64))
    Lj = jnp.asarray(box_np)
    q0 = jnp.asarray(q, dtype=jnp.float64)
    jr = jnp.arange(order, dtype=jnp.int32)
    n3 = order ** 3
    Bj = jnp.asarray(B)
    mint = [jnp.asarray(np.fft.fftfreq(k, d=1.0 / k)) for k in K]        # integer m_a

    # the box-dependent factors (task 4, N3): the built-in box, or a traced one.
    # The grid sizes K and the moduli B do not depend on the box; u = K x / L, the
    # gradient factors K / L, the influence function C(m) and V do.
    F0 = {'KL': Kf / Lj, 'BC': BC, 'twopifact': twopifact, 'elfact': elfact, 'box': Lj}

    def factors(b):
        b = jnp.asarray(b, jnp.float64)
        vol = b[0] * b[1] * b[2]
        mm2 = ((mint[0] / b[0])[:, None, None] ** 2 + (mint[1] / b[1])[None, :, None] ** 2
               + (mint[2] / b[2])[None, None, :] ** 2)
        pos = mm2 > 0
        Cb = jnp.where(pos, jnp.exp(-PI * PI * mm2 / (alpha * alpha))
                       / (PI * vol * jnp.where(pos, mm2, 1.0)), 0.0)
        tp = 2.0 * PI / vol
        return {'KL': Kf / b, 'BC': Bj * Cb, 'twopifact': tp, 'elfact': 2.0 * tp, 'box': b}

    def _stencil(x, F=None):
        """flat grid indices (nat, n^3), weights theta and their x/y/z gradients
        (F: box factors; None = the built-in box)."""
        KL = (F0 if F is None else F)['KL']
        u = x * KL
        fl = jnp.floor(u)
        w = u - fl
        fl = fl.astype(jnp.int32)
        Ma, dMa = _weights(w, order)                         # (nat, 3, n)
        idx = jnp.mod(fl[:, :, None] - jr[None, None, :], jnp.asarray(K, dtype=jnp.int32)[None, :, None])
        Mx, My, Mz = Ma[:, 0], Ma[:, 1], Ma[:, 2]
        dx_, dy_, dz_ = dMa[:, 0] * KL[0], dMa[:, 1] * KL[1], dMa[:, 2] * KL[2]
        flat = ((idx[:, 0, :, None, None] * K[1] + idx[:, 1, None, :, None]) * K[2]
                + idx[:, 2, None, None, :]).reshape(-1, n3)
        th = (Mx[:, :, None, None] * My[:, None, :, None] * Mz[:, None, None, :]).reshape(-1, n3)
        gx = (dx_[:, :, None, None] * My[:, None, :, None] * Mz[:, None, None, :]).reshape(-1, n3)
        gy = (Mx[:, :, None, None] * dy_[:, None, :, None] * Mz[:, None, None, :]).reshape(-1, n3)
        gz = (Mx[:, :, None, None] * My[:, None, :, None] * dz_[:, None, None, :]).reshape(-1, n3)
        return flat, th, gx, gy, gz

    def spread(st, qq):
        """Charge grid Q (flat) from stencils st = _stencil(x) and charges qq."""
        flat, th = st[0], st[1]
        return jnp.zeros((Ntot,), th.dtype).at[flat.reshape(-1)].add((qq[:, None] * th).reshape(-1))

    def potential_grid(Q, F=None):
        """phi_g = N_grid IFFT(B C FFT(Q)) (flat): reciprocal potential on the grid."""
        BCb = (F0 if F is None else F)['BC']
        return (jnp.real(jnp.fft.ifftn(BCb * jnp.fft.fftn(Q.reshape(K)))) * Ntot).reshape(-1)

    def spread_dipoles(st, mu):
        """Dipole grid Q (flat): sum_i mu_i . grad theta_i, stencils st = _stencil(x)."""
        flat, gx, gy, gz = st[0], st[2], st[3], st[4]
        w = mu[:, 0:1] * gx + mu[:, 1:2] * gy + mu[:, 2:3] * gz
        return jnp.zeros((Ntot,), gx.dtype).at[flat.reshape(-1)].add(w.reshape(-1))

    def potential_grid_dip(Q):
        """phi_g of a dipole grid with the dipole Ewald parameter (dipole_beta)."""
        return (jnp.real(jnp.fft.ifftn(BC_dip * jnp.fft.fftn(Q.reshape(K)))) * Ntot).reshape(-1)

    def field_from_grid(st, phig):
        """Reciprocal field (n,3) at the stencils' sites, planar term not included."""
        flat, th, gx, gy, gz = st
        pa = phig[flat]
        return -jnp.stack([jnp.sum(gx * pa, 1), jnp.sum(gy * pa, 1), jnp.sum(gz * pa, 1)], axis=1)

    def _solve(x, qq, F=None):
        F = F0 if F is None else F
        flat, th, gx, gy, gz = _stencil(x, F)
        Q = jnp.zeros((Ntot,), x.dtype).at[flat.reshape(-1)].add((qq[:, None] * th).reshape(-1))
        phig = potential_grid(Q, F)
        erec = 0.5 * jnp.sum(Q * phig)
        pa = phig[flat]                                       # (nat, n^3)
        phi = jnp.sum(th * pa, axis=1)
        field = -jnp.stack([jnp.sum(gx * pa, 1), jnp.sum(gy * pa, 1), jnp.sum(gz * pa, 1)], axis=1)
        if slab:
            Mz = qq @ x[:, 2]
            field = field.at[:, 2].add(-F['elfact'] * Mz)
            phi = phi + F['elfact'] * Mz * x[:, 2]
        else:
            Mz = jnp.zeros((), x.dtype)
        return erec, phi, field, Mz

    def tables(x, q=None, box=None):
        """box (task 4, N3): a traced box; the box-dependent factors are then
        computed from it and travel in rt, so energy, force and qmu_grad follow."""
        qq = q0 if q is None else q
        F = None if box is None else factors(box)
        erec, phi, field, Mz = _solve(x, qq, F)
        rt = {'erec': erec, 'phi': phi, 'field': field, 'Mz': Mz, 'x': x, 'q': qq}
        if F is not None:
            rt['fac'] = F
        return rt

    def energy(rt):
        e = rt['erec']
        if slab:
            e = e + rt.get('fac', F0)['twopifact'] * rt['Mz'] ** 2
        return e * COULOMB_CONST

    def force(rt):
        return rt['field'] * (rt['q'][:, None] * COULOMB_CONST)

    def qmu_grad(rt, mu):
        mu = jax.lax.stop_gradient(mu)
        qq = jax.lax.stop_gradient(rt['q'])
        F = rt.get('fac')
        if F is not None:
            F = jax.lax.stop_gradient(F)
        return jax.grad(lambda y: jnp.sum(mu * _solve(y, qq, F)[2]))(rt['x'])

    out = {'tables': tables, 'energy': energy, 'force': force, 'qmu_grad': qmu_grad,
            'factors': factors,
            # pieces for a pass restricted to some sources and targets (cpm.cfield);
            # they use the built-in box unless given factors(box):
            'stencil': _stencil, 'spread': spread, 'potential_grid': potential_grid,
            'field_from_grid': field_from_grid, 'elfact': elfact,
            'nk': Ntot, 'slab': bool(slab), 'kind': 'pme', 'grid': K, 'order': int(order),
            'desc': f"SPME grid {K[0]}x{K[1]}x{K[2]} (spacing "
                    f"{'/'.join(f'{L / k:.2f}' for L, k in zip(box_np, K))} A), order {order}"}
    if dipole_beta is not None:
        out.update(spread_dipoles=spread_dipoles, potential_grid_dip=potential_grid_dip,
                   dipole_beta=float(dipole_beta))
    return out
