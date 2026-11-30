"""
forces/polarization_full.py — self-contained polarizable contribution (M3).

Wires the validated pieces into ONE on-device function:
    compute_polarization(x, idx_i, idx_j, mu_init=None)
        -> (E_pol, f_pol, mu, stats)          stats = {'niter': int32}

  1. per-pair SCF/force factors from positions (geometry)
  2. the total charge field                    (pol_field kernels)
  3. the induced-dipole SCF                    (polarization.solve_scf, Jacobi,
                                                or solve_scf_pcg)
  4. energy  E_pol = -1/2 COULOMB sum(E.mu)    (polarization.pol_energy)
                     [- 1/2 COULOMB sum(mu.r)  with PCG: variational form]
  5. forces  = COULOMB*(main + excl + 1-4 + k-space Q-mu)

make_polarization_parts() returns each stage as a separate function (the
profiler times them one by one); make_polarization_fn() returns the jit'd whole.

Validated end-to-end against the reference on the 8,716-atom system (Jacobi):
    field 1.4e-15, dipoles 2.8e-15, E_pol 1.2e-11, force 8.0e-9 (rel).

The pair factors are recomputed each call from the neighbor pairs (positions
move every step), using the reference single-shift min image and the rcut mask.
tau=1 on this system (rtaper 14.5 > ro 12), matching the reference; the general
tau/dtau forms are kept inline so a tapered system would only need them filled.
"""
from __future__ import annotations
import numpy as np
import jax
import jax.numpy as jnp
from functools import partial

from .pol_field import (build_ewald_tables, _min_image_ref, _field_pairs_tab,
                        _field_pairs_exact, _field_correction, _recip_field)
from .polarization import (solve_scf, solve_scf_pcg, town_product, pol_energy,
                           pol_forces, COULOMB_CONST)
from .pol_corrections import qmu_exclusion_correction, qmu_14_correction
from .recip_shared import make_recip

SOLVERS = ('jacobi', 'pcg')
PRECISIONS = ('fp64', 'mixed')


A_THOLE = 0.20          # the reference's a_thole (params.h)
LP_DAMP_RANGE = 6.0     # A: exp(-c r^3) < 1e-11 beyond this for every alpha <= 1.7 A^3


def lp_pair_capacity(D):
    """Slots for the compacted (lone pair, polarizable site) pair list of
    lp_damping: the pairs within rcut + 1 A at the start configuration, padded
    by 30 % + 4096. The step reports the count ('nlp'); more than this means
    pairs were dropped, and the driver stops."""
    from scipy.spatial import cKDTree
    pol = np.asarray(D['pol_data']['alpha_atom'], float) > 0
    is_lp = np.asarray(D['ldummy'], bool) & (np.abs(np.asarray(D['q'], float)) > 0)
    box = np.asarray(D['box'], float)
    x0 = np.mod(np.asarray(D['x'], float), box)
    tree = cKDTree(x0, boxsize=box)
    nb = tree.query_ball_point(x0[np.flatnonzero(is_lp)], float(D['rcut']) + 1.0)
    n0 = int(sum(int(pol[np.asarray(l, int)].sum()) for l in nb))
    return int(1.3 * n0) + 4096


def _erf_kernels(r, beta):
    """The erf parts B_l,erf = B_l,bare - B_l,erfc(beta) of the dipole kernels
    (l = 1, 2, 3; forces/ewald2d_ref.dipole_B), in the cancellation-safe form
        B1 r^3 = erf - (2 b r / sqrt pi) e,
        B2 r^5 = 3 erf - (2 b r / sqrt pi)(3 + 2 b^2 r^2) e,
        B3 r^7 = 15 erf - (2 b r / sqrt pi)(15 + 10 b^2 r^2 + 4 b^4 r^4) e,
    e = exp(-b^2 r^2). Field of mu_j at i: B2 (mu_j.d) d - B1 mu_j."""
    br = beta * r
    er = jax.scipy.special.erf(br)
    g = (2.0 / np.sqrt(np.pi)) * br * jnp.exp(-br * br)
    b2r2 = br * br
    r2 = r * r
    r3 = r2 * r
    B1 = (er - g) / r3
    B2 = (3.0 * er - g * (3.0 + 2.0 * b2r2)) / (r3 * r2)
    B3 = (15.0 * er - g * (15.0 + 10.0 * b2r2 + 4.0 * b2r2 * b2r2)) / (r3 * r2 * r2)
    return B1, B2, B3


def _pair_field(mu, i, j, d, B1, B2, nat):
    """Field (nat,3) of the pairs (i, j), kernel B1/B2, both directions
    (the tensor is even in d)."""
    mjd = jnp.sum(mu[j] * d, axis=1); mid = jnp.sum(mu[i] * d, axis=1)
    ei = (B2 * mjd)[:, None] * d - B1[:, None] * mu[j]
    ej = (B2 * mid)[:, None] * d - B1[:, None] * mu[i]
    return jnp.zeros((nat, 3), mu.dtype).at[i].add(ei, mode='drop').at[j].add(ej, mode='drop')


def _pair_force(mu, i, j, d, B2, B3, nat):
    """Forces (nat,3) of the pair energies u_ij = B1 mu_i.mu_j - B2 (mu_i.d)(mu_j.d)
    with d = x_i - x_j: f_i = B2 [(mu_i.mu_j) d + mu_i (mu_j.d) + mu_j (mu_i.d)]
    - B3 (mu_i.d)(mu_j.d) d, f_j = -f_i."""
    mi, mj = mu[i], mu[j]
    mid = jnp.sum(mi * d, axis=1); mjd = jnp.sum(mj * d, axis=1); mm = jnp.sum(mi * mj, axis=1)
    f = ((B2 * mm - B3 * mid * mjd)[:, None] * d + (B2 * mjd)[:, None] * mi
         + (B2 * mid)[:, None] * mj)
    return jnp.zeros((nat, 3), mu.dtype).at[i].add(f, mode='drop').at[j].add(-f, mode='drop')


def make_polarization_parts(D, kx, ky, kz, scf_max_iter=50, scf_min_iter=0,
                            recip_qmu_force=True, solver='jacobi', recip=None,
                            lp_damping=False, lp_damping_a=A_THOLE, dipole_lr=False,
                            precision='fp64'):
    """The polarizable term as separate (un-jit'd) stages; see the module doc.

    precision (speed-ups 3 and 4, 2026-11-29): 'fp64' is the reference path
        (validated against the reference package term by term). 'mixed' does the
        per-pair work of the main pair list in fp32 and the sums in fp64:
          * geometry computes x_j - x_i in fp64, then everything per pair in
            fp32: the SCF factors, the real-space charge-field factor
            (exact fp32 erfc/exp instead of the 16,384-knot tables) and the
            induced-force coefficients A, B, C, D (below), stored once per step;
          * the real-space field, every T.mu product and the induced-force pass
            read those fp32 factors and fp32 copies of the dipoles, and
            scatter-add into fp64 per-site arrays;
          * the dipoles, the PCG vectors and dot products, the energy and every
            other part (k-space, exclusion and 1-4 corrections, lone-pair
            damping, the long-range dipole term's k-space) stay fp64.
        The induced-force pass then needs no table lookups or Thole factors:
        with p_i = mu_i.d, p_j = mu_j.d, m = mu_i.mu_j, d = x_j - x_i,
            f = [A p_i p_j + B m + C (q_i p_j - q_j p_i)] d
                - (e6 q_i + D p_i) mu_j + (e6 q_j - D p_j) mu_i      on i (-f on j),
        e6 the real-space field factor, D = 3 tau lamda5 / r^5 (the SCF factor).
        Relative to fp64 on md-input: field, T.mu and forces 3e-7 rms, 3e-6 max.

    dipole_lr (P7, 2026-11-24): add the long-range dipole-dipole term of the
        full-Ewald model, keeping the APPLE&P short range (doc 4.33):
            T_LR = T_kspace(beta) + T_self + T_planar - sum_(pairs r < rc) tau(r) T_erf,
        beta = recip['dipole_beta'] (the PME pass must be built with it).
        tau T_erf comes off the listed pairs inside rc (folded into the per-pair
        factors of `geometry`, so the PCG product costs nothing more there);
        tau is APPLE&P's dipole-dipole taper, so across rtaper..ro the total
        goes over smoothly from APPLE&P's T to T_erf (with an unweighted
        subtraction it would fall to 0 at rc and jump). The full T_erf comes
        off the polarizable pairs the neighbour list excludes (D's excl_set,
        which APPLE&P leaves out; all well inside rtaper). The k-space, self and planar
        (slab) parts act on the polarizable sites through one restricted PME
        pass per product, composed with any caller's extra_op (the CPM Schur
        term). The force is the exact gradient of -1/2 mu.T_LR.mu at fixed mu:
        closed form on the pairs, jax.grad through the stencils for k-space.
        Needs the pcg solver, the PME k-space and arf = 0.

    lp_damping (P6, 2026-11-19): Thole-damp the field of lone-pair charges on
        the induced dipoles. In the reference (and the Fortran) a pair with a
        non-polarizable site gets c1 = 1e6, i.e. no damping, and lone-pair
        sites have no repulsion, so a lone pair can fall onto a polarizable
        atom: the charge-induced-dipole attraction has no floor (md-input3: a
        TFSI- nitrogen lone pair collapsing onto its own Zn-bound sulfonyl O,
        every ~4-11 ps). With lp_damping the field at polarizable site i from
        lone-pair charge q_j becomes q_j r_ij lambda3 / r^3, lambda3 = 1 -
        exp(-c r^3), c = lp_damping_a / alpha_i (default a_thole = 0.2: the dipole-dipole damping with the
        polarizable partner's alpha on both sides). Implemented as the
        short-ranged correction -bare field * exp(-c r^3) on the listed pairs
        (weight 1) and the 1-4 pairs (weight -redQ, as their field is scaled),
        over pairs within LP_DAMP_RANGE; the force is jax.grad of
        mu . correction, so it stays the exact gradient. Default False: the
        reference force field.

    scf_min_iter: minimum SCF iterations (floor). 0 suits cold starts.
    recip_qmu_force: include the reciprocal-space charge-dipole force
        F = COULOMB * d/dx [ sum_i mu_i . E0_recip,i(x) ]  (mu fixed: at the SCF
        solution E_pol is stationary in mu). E_pol contains the k-space charge
        field, so this term is part of -dE_pol/dx; the reference pkg leaves it
        out (compute_recipQmu is a TODO there), which makes its polarizable
        forces non-conservative: about +0.1 kcal/mol/fs of NVE drift on the
        8,716-site system. False reproduces the reference forces.
    solver: 'jacobi' (the reference iteration, validated bit-for-bit) or
        'pcg' (preconditioned conjugate gradient with a residual test, safe to
        warm-start). With 'pcg' the energy is the variational
        -1/2 E.mu - 1/2 mu.r, which equals -1/2 E.mu at convergence and is
        accurate to second order in the dipole error before it.
    recip: the shared k-space pass (recip_shared.make_recip); None builds one.
        The reciprocal field and the k-space Q-mu force come from its tables
        (the Q-mu force in closed form, formerly jax.grad of the field pass);
        compute(..., rt=tables) reuses tables the caller already built for
        the classical reciprocal force.

    Returns a dict:
        geometry(x, idx_i, idx_j) -> G       per-pair factors (dict)
        field(x, idx_i, idx_j) -> E          total charge field (nat,3)
        field_parts: real(x,i,j), real14(x), recip(x), excl(x), corr14(x)
        town(mu, G, idx_i, idx_j) -> T.mu    one SCF matrix-vector product
        scf(E, G, idx_i, idx_j, mu_init=None) -> (mu, niter, r or None)
        energy(E, mu, r) -> E_pol
        forces(x, mu, G, idx_i, idx_j) -> f_pol (COULOMB applied)
        force_parts: main(x,mu,G,i,j), excl(x,mu), c14(x,mu), recip_qmu(x,mu)
                     (unscaled, as summed inside forces)
        compute(x, idx_i, idx_j, mu_init=None, rt=None) -> (E_pol, f_pol, mu, stats)
        has14, solver, tolpol, alpha_atom, arf, nat, recip
    """
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    mixed = precision == 'mixed'
    pd = D['pol_data']
    nat = D['nat']
    box = jnp.asarray(D['box'])
    el = jnp.asarray(pd['el'])
    alpha = float(D['alpha'])
    rcut2 = float(D['rcut']) ** 2
    ncharge = pd['ncharge']
    arf = float(pd['arf'])
    tolpol = float(pd['tolpol'])
    redQ = float(pd['redQmufactor'])
    has14 = bool(pd['lredQ_mu14'])

    q = jnp.asarray(D['q'])
    atomtype = jnp.asarray(D['atomtype'])
    alpha_atom = jnp.asarray(pd['alpha_atom'])
    c1 = jnp.asarray(pd['c1'])
    l14_i = jnp.asarray(pd['l14_i']); l14_j = jnp.asarray(pd['l14_j'])
    ex_i = jnp.asarray(pd['ex_i']); ex_j = jnp.asarray(pd['ex_j'])

    erfc_tab, exp_tab, dx_inv = build_ewald_tables()
    c1_big = 1.0e6
    rtaper = float(pd['rtaper']); ro = float(pd['ro'])
    taper_on = rtaper < ro
    tauden = (ro - rtaper) ** 3 / 6.0 if taper_on else 1.0
    if recip is None:
        recip = make_recip(D['box'], D['q'], kx, ky, kz, alpha)
    tables = recip['tables']
    f32 = jnp.float32
    q32 = q.astype(f32)
    c1_32 = c1.astype(f32)
    twoalphapi = float(2.0 * alpha / np.sqrt(np.pi))

    # ---------------- 0. long-range dipole-dipole setup (dipole_lr, P7) ----------------
    if dipole_lr:
        if solver != 'pcg':
            raise ValueError("dipole_lr needs the pcg solver")
        if recip.get('kind') != 'pme' or 'potential_grid_dip' not in recip:
            raise ValueError("dipole_lr needs the PME pass built with dipole_beta")
        if arf != 0.0:
            raise ValueError(f"dipole_lr with a reaction field (arf = {arf}) is not defined")
        beta_d = float(recip['dipole_beta'])
        pol_np = np.asarray(pd['alpha_atom'], float) > 0
        pol_idx = jnp.asarray(np.flatnonzero(pol_np).astype(np.int32))
        c_self = 4.0 * beta_d ** 3 / (3.0 * np.sqrt(np.pi))
        elfact_d = float(recip['elfact']); slab_d = bool(recip['slab'])
        ex = np.array(sorted((i, j) for (i, j) in D['excl_set'] if pol_np[i] and pol_np[j]),
                      dtype=np.int32).reshape(-1, 2)
        lx_i = jnp.asarray(ex[:, 0]); lx_j = jnp.asarray(ex[:, 1])
        n_lr_excl = int(len(ex))
    else:
        n_lr_excl = 0

    # cell (task 4, N0): an optional traced box; every box-dependent stage takes it
    # and uses (cell, cell / 2) for its single-shift minimum image. None: the box
    # built in here, exactly as before.
    def _be(cell):
        if cell is None:
            return box, el
        cell = jnp.asarray(cell)
        return cell, 0.5 * cell

    def _tab(x, cell):
        return tables(x) if cell is None else tables(x, box=cell)

    # ---------------- 1. charge field (pairs passed as arguments) ----------------
    def field_real(x, idx_i, idx_j, cell=None, G=None):
        """Real-space charge field of the main pair list. mixed: from the fp32
        factor e6 of G (geometry; built here if not given)."""
        if mixed:
            if G is None:
                G = geometry(x, idx_i, idx_j, cell)
            d = G['d']; e6 = G['e6']
            v = idx_i != idx_j                      # padded (0,0) slots: dropped
            ia = jnp.where(v, idx_i, nat); ib = jnp.where(v, idx_j, nat)
            E = jnp.zeros((nat, 3), jnp.float64)
            E = E.at[ia].add((-(e6 * q32[idx_j])[:, None] * d).astype(jnp.float64), mode='drop')
            return E.at[ib].add(((e6 * q32[idx_i])[:, None] * d).astype(jnp.float64), mode='drop')
        b_, e_ = _be(cell)
        return _field_pairs_tab(x, q, idx_i, idx_j, b_, e_, alpha, rcut2,
                                erfc_tab, exp_tab, dx_inv, 1.0, True, nat)

    def field_real14(x, cell=None):
        b_, e_ = _be(cell)
        return _field_pairs_tab(x, q, l14_i, l14_j, b_, e_, alpha, rcut2,
                                erfc_tab, exp_tab, dx_inv, -redQ, False, nat)

    def field_recip(x, rt=None, cell=None):
        return (_tab(x, cell) if rt is None else rt)['field']

    def field_excl(x, cell=None):
        b_, e_ = _be(cell)
        return _field_correction(x, q, ex_i, ex_j, b_, e_, alpha, 1.0, True, nat)

    def field_corr14(x, cell=None):
        b_, e_ = _be(cell)
        return _field_correction(x, q, l14_i, l14_j, b_, e_, alpha, redQ, False, nat)

    # ---------------- 1b. lone-pair field damping (lp_damping) ----------------
    if lp_damping:
        ld = np.asarray(D['ldummy'], bool)
        a_np = np.asarray(pd['alpha_atom'], float)
        is_lp_np = ld & (np.abs(np.asarray(D['q'], float)) > 0)
        pol_np = a_np > 0
        is_lp = jnp.asarray(is_lp_np); polm = jnp.asarray(pol_np)
        c_site = jnp.asarray(np.where(pol_np, float(lp_damping_a) / np.where(pol_np, a_np, 1.0), 0.0))
        rlp2 = LP_DAMP_RANGE ** 2
        lp_capacity = lp_pair_capacity(D)
        l14_lp = np.flatnonzero((is_lp_np[np.asarray(pd['l14_i'])] & pol_np[np.asarray(pd['l14_j'])])
                                | (is_lp_np[np.asarray(pd['l14_j'])] & pol_np[np.asarray(pd['l14_i'])]))
        l14a = jnp.asarray(np.asarray(pd['l14_i'])[l14_lp]); l14b = jnp.asarray(np.asarray(pd['l14_j'])[l14_lp])
    else:
        lp_capacity = 0

    def lp_pairs(idx_i, idx_j):
        """Listed pairs joining a lone pair and a polarizable site, compacted into
        lp_capacity slots (unused: index nat). Returns (a, b, count)."""
        m = (is_lp[idx_i] & polm[idx_j]) | (is_lp[idx_j] & polm[idx_i])
        m = m & (idx_i != idx_j)
        pos = jnp.cumsum(m, dtype=jnp.int32) - 1
        dest = jnp.where(m & (pos < lp_capacity), pos, lp_capacity + 1)
        a = jnp.full((lp_capacity,), nat, jnp.int32).at[dest].set(idx_i.astype(jnp.int32), mode='drop')
        b = jnp.full((lp_capacity,), nat, jnp.int32).at[dest].set(idx_j.astype(jnp.int32), mode='drop')
        return a, b, jnp.sum(m, dtype=jnp.int64)

    def _lp_corr(x, a, b, w, cell=None):
        """Field correction (nat,3) at the polarizable sites of pairs (a, b):
        -(bare field of the lone-pair charge) * exp(-c r^3), c = a_thole/alpha."""
        b_, e_ = _be(cell)
        xa = x.at[a].get(mode='fill', fill_value=0.0); xb = x.at[b].get(mode='fill', fill_value=0.0)
        d = _min_image_ref(xb - xa, b_, e_)                      # same image as the field
        z = jnp.sum(d * d, axis=1)
        ok = (a < nat) & (b < nat) & (z <= rlp2) & (z > 1e-10)
        zc = jnp.where(ok, z, 1.0); r = jnp.sqrt(zc); r3 = r * zc
        la = is_lp.at[b].get(mode='fill', fill_value=False) & polm.at[a].get(mode='fill', fill_value=False) & ok
        lb = is_lp.at[a].get(mode='fill', fill_value=False) & polm.at[b].get(mode='fill', fill_value=False) & ok
        qa = q.at[a].get(mode='fill', fill_value=0.0); qb = q.at[b].get(mode='fill', fill_value=0.0)
        ca = c_site.at[a].get(mode='fill', fill_value=0.0); cb = c_site.at[b].get(mode='fill', fill_value=0.0)
        # bare field at a from q_b is -q_b d / r^3 (d = x_b - x_a): add +q_b d e^{-c r^3} / r^3
        ea = jnp.where(la, w * qb * jnp.exp(-ca * r3) / r3, 0.0)
        eb = jnp.where(lb, w * qa * jnp.exp(-cb * r3) / r3, 0.0)
        ia = jnp.where(la, a, nat); ib = jnp.where(lb, b, nat)
        E = jnp.zeros((nat, 3), x.dtype).at[ia].add(ea[:, None] * d, mode='drop')
        return E.at[ib].add(-eb[:, None] * d, mode='drop')

    def field_lp(x, idx_i, idx_j, cell=None):
        a, b, _ = lp_pairs(idx_i, idx_j)
        E = _lp_corr(x, a, b, 1.0, cell)
        if has14:
            E = E + _lp_corr(x, l14a, l14b, -redQ, cell)
        return E

    def lp_count(idx_i, idx_j):
        return lp_pairs(idx_i, idx_j)[2] if lp_damping else jnp.zeros((), jnp.int64)

    def build_field(x, idx_i, idx_j, rt=None, cell=None, G=None):
        """G: this step's geometry (used by the mixed path; ignored by fp64)."""
        E = field_real(x, idx_i, idx_j, cell, G)
        if has14:
            E = E + field_real14(x, cell)
        E = E + field_recip(x, rt, cell)
        E = E + field_excl(x, cell)
        if has14:
            E = E + field_corr14(x, cell)
        if lp_damping:
            E = E + field_lp(x, idx_i, idx_j, cell)
        return E

    def build_field_exact(x, idx_i, idx_j, rt=None, cell=None):
        """build_field with the exact erfc/exp in the real-space and 1-4 fold-in parts
        instead of the tables (task 4, N1: the virial differentiates it; see
        pol_field._field_pairs_exact). The other parts are analytic already."""
        b_, e_ = _be(cell)
        E = _field_pairs_exact(x, q, idx_i, idx_j, b_, e_, alpha, rcut2, 1.0, True, nat)
        if has14:
            E = E + _field_pairs_exact(x, q, l14_i, l14_j, b_, e_, alpha, rcut2, -redQ, False, nat)
        E = E + field_recip(x, rt, cell)
        E = E + field_excl(x, cell)
        if has14:
            E = E + field_corr14(x, cell)
        if lp_damping:
            E = E + field_lp(x, idx_i, idx_j, cell)
        return E

    # ---------------- 2. pair geometry + Thole factors ----------------
    def geometry64(x, idx_i, idx_j, cell=None):
        b_, e_ = _be(cell)
        # single-shift min image, rcut + padding mask
        d = _min_image_ref(x[idx_j] - x[idx_i], b_, e_)
        rx, ry, rz = d[:, 0], d[:, 1], d[:, 2]
        z = rx*rx + ry*ry + rz*rz
        good = (z <= rcut2) & (z > 1e-10) & (idx_i != idx_j)
        zc = jnp.where(good, z, 1.0)
        r = jnp.sqrt(zc)
        rinv = 1.0 / r
        zinv = rinv * rinv

        ti = atomtype[idx_i]; tj = atomtype[idx_j]
        both = (ti < ncharge) & (tj < ncharge)
        c1ij = jnp.where(both, c1[jnp.minimum(ti, ncharge-1), jnp.minimum(tj, ncharge-1)], c1_big)
        expc1r3 = jnp.where(both, jnp.exp(-c1ij * r**3), 0.0)
        c1r3 = c1ij * r**3
        lamda3 = 1.0 - expc1r3
        lamda5 = 1.0 - expc1r3 * (1.0 + c1r3)
        # dipole-dipole taper (reference tau_func): 1 below rtaper, a cubic
        # switch to 0 at ro, tauden = (ro - rtaper)^3 / 6. Off when rtaper >= ro
        # (this input: 14.5 > 12, so the mu-mu terms are cut hard at ro).
        # dtau is the true derivative (r - rtaper)(r - ro)/tauden; the
        # reference dtau_func has an extra factor (r - rtaper), which is not
        # the derivative of its own tau_func.
        if taper_on:
            w = r - rtaper
            mid = (r > rtaper) & (r < ro)
            tau = jnp.where(r <= rtaper, 1.0,
                            jnp.where(r >= ro, 0.0,
                                      1.0 + w * w * (w / 3.0 + 0.5 * (rtaper - ro)) / tauden))
            dtau = jnp.where(mid, w * (r - ro) / tauden, 0.0)
        else:
            tau = jnp.ones_like(r)
            dtau = jnp.zeros_like(r)
        fact = rinv * zinv * tau
        tfact = arf - fact * lamda3
        three_zf_l5 = 3.0 * zinv * fact * lamda5
        if dipole_lr:
            # T_LR takes tau(r) times the erf part off every listed pair inside rc
            # (tau: APPLE&P's taper, so the total goes over smoothly from APPLE&P's T to
            # T_erf across rtaper..ro instead of dropping to 0 at rc and jumping); fold it
            # into the factors (field of mu_j: three_zf_l5 (mu_j.r) r + tfact mu_j)
            B1e, B2e, _ = _erf_kernels(r, beta_d)
            tfact = tfact + tau * B1e
            three_zf_l5 = three_zf_l5 - tau * B2e
        # zero factors on masked pairs so they don't contribute to T.mu
        tfact = jnp.where(good, tfact, 0.0)
        three_zf_l5 = jnp.where(good, three_zf_l5, 0.0)
        G = {'rx': rx, 'ry': ry, 'rz': rz, 'r': r, 'rinv': rinv, 'good': good,
             'c1ij': c1ij, 'expc1r3': expc1r3, 'tau': tau, 'dtau': dtau,
             'tfact': tfact, 'three_zf_l5': three_zf_l5}
        return _geometry_lr(G, x, cell)

    def geometry_mixed(x, idx_i, idx_j, cell=None):
        """fp32 per-pair factors (precision='mixed'): from the fp64 minimum-image
        difference, the SCF factors, the field factor e6 and the induced-force
        coefficients fA..fD (make_polarization_parts doc), all zero on masked pairs.
        Also rx, ry, rz, r, tau, dtau, good for the long-range dipole term."""
        b_, e_ = _be(cell)
        d = _min_image_ref(x[idx_j] - x[idx_i], b_, e_).astype(f32)
        z = jnp.sum(d * d, axis=1)
        good = (z <= f32(rcut2)) & (z > f32(1e-10)) & (idx_i != idx_j)
        zc = jnp.where(good, z, f32(1.0))
        r = jnp.sqrt(zc)
        rinv = 1.0 / r
        zinv = rinv * rinv
        r3inv = zinv * rinv
        r5inv = r3inv * zinv
        ti = atomtype[idx_i]; tj = atomtype[idx_j]
        both = (ti < ncharge) & (tj < ncharge)
        c1ij = jnp.where(both, c1_32[jnp.minimum(ti, ncharge - 1), jnp.minimum(tj, ncharge - 1)],
                         f32(c1_big))
        c1r3 = c1ij * (zc * r)
        ex3 = jnp.where(both, jnp.exp(-c1r3), f32(0.0))
        l3 = 1.0 - ex3
        l5 = 1.0 - ex3 * (1.0 + c1r3)
        dl3 = 3.0 * c1ij * zc * ex3                   # d lamda3 / dr
        dl5 = dl3 * c1r3                              # d lamda5 / dr
        if taper_on:
            w = r - rtaper
            mid = (r > rtaper) & (r < ro)
            tau = jnp.where(r <= rtaper, f32(1.0),
                            jnp.where(r >= ro, f32(0.0),
                                      1.0 + w * w * (w / 3.0 + 0.5 * (rtaper - ro)) / tauden))
            dtau = jnp.where(mid, w * (r - ro) / tauden, f32(0.0))
        else:
            tau = jnp.ones_like(r)
            dtau = jnp.zeros_like(r)
        tfact = arf - r3inv * tau * l3
        fD = 3.0 * r5inv * tau * l5                   # = three_zf_l5 of the fp64 path
        fA = 15.0 * r5inv * zinv * tau * l5 - 3.0 * r5inv * rinv * (dtau * l5 + tau * dl5)
        fB = -3.0 * r5inv * tau * l3 + r3inv * rinv * (dtau * l3 + tau * dl3)
        ar = f32(alpha) * r
        ee1 = jax.scipy.special.erfc(ar) * r3inv
        ee2 = zinv * f32(twoalphapi) * jnp.exp(-ar * ar)
        fC = zinv * (3.0 * ee1 + ee2 * (3.0 + 2.0 * ar * ar))
        e6 = ee1 + ee2                                # real-space field factor
        three_zf_l5 = fD
        if dipole_lr:
            B1e, B2e, _ = _erf_kernels(r, beta_d)
            tfact = tfact + tau * B1e
            three_zf_l5 = three_zf_l5 - tau * B2e
        m = lambda a: jnp.where(good, a, 0.0).astype(f32)
        G = {'d': d, 'good': good, 'tfact': m(tfact), 'three_zf_l5': m(three_zf_l5),
             'fA': m(fA), 'fB': m(fB), 'fC': m(fC), 'fD': m(fD), 'e6': m(e6),
             'rx': d[:, 0], 'ry': d[:, 1], 'rz': d[:, 2], 'r': r, 'tau': tau, 'dtau': dtau}
        return _geometry_lr(G, x, cell)

    def _geometry_lr(G, x, cell):
        """The long-range dipole term's per-step extras (dipole_lr), both precisions."""
        if dipole_lr:
            b_, e_ = _be(cell)
            G['st_pol'] = recip['stencil'](x[pol_idx])            # once per step, outside the PCG
            if n_lr_excl:
                de = _min_image_ref(x[lx_j] - x[lx_i], b_, e_)
                ze = jnp.sum(de * de, axis=1)
                oke = (ze <= rcut2) & (ze > 1e-10)
                Bx1, Bx2, Bx3 = _erf_kernels(jnp.sqrt(jnp.where(oke, ze, 1.0)), beta_d)
                G.update(ex_d=de, ex_B1=jnp.where(oke, Bx1, 0.0), ex_B2=jnp.where(oke, Bx2, 0.0),
                         ex_B3=jnp.where(oke, Bx3, 0.0))
        return G

    geometry = geometry_mixed if mixed else geometry64

    # ---------------- 2b. long-range dipole field T_LR.mu (dipole_lr) ----------------
    def lr_field(p, G):
        """T_LR p (nat,3): k-space + self (+ planar) at the polarizable sites, minus
        the erf part of the excluded polarizable pairs. The listed pairs' erf part
        is already in G's pair factors (town)."""
        pp = p[pol_idx]
        phig = recip['potential_grid_dip'](recip['spread_dipoles'](G['st_pol'], pp))
        Ep = recip['field_from_grid'](G['st_pol'], phig) + c_self * pp
        if slab_d:
            Ep = Ep.at[:, 2].add(-elfact_d * jnp.sum(pp[:, 2]))
        E = jnp.zeros((nat, 3), p.dtype).at[pol_idx].set(Ep)
        if n_lr_excl:
            E = E - _pair_field(p, lx_i, lx_j, G['ex_d'], G['ex_B1'], G['ex_B2'], nat)
        return E

    # ---------------- 3. SCF ----------------
    def town_mixed(mu, G, idx_i, idx_j):
        """T.mu from G's fp32 factors and fp32 dipoles, summed into fp64."""
        m = mu.astype(f32)
        mi = m[idx_i]; mj = m[idx_j]; d = G['d']
        D_ = G['three_zf_l5']; t_ = G['tfact']
        ca = (D_ * jnp.sum(mj * d, axis=1))[:, None] * d + t_[:, None] * mj     # at i from mu_j
        cb = (D_ * jnp.sum(mi * d, axis=1))[:, None] * d + t_[:, None] * mi     # at j from mu_i
        v = idx_i != idx_j
        t = jnp.zeros((nat, 3), jnp.float64)
        t = t.at[jnp.where(v, idx_i, nat)].add(ca.astype(jnp.float64), mode='drop')
        return t.at[jnp.where(v, idx_j, nat)].add(cb.astype(jnp.float64), mode='drop')

    def town(mu, G, idx_i, idx_j):
        if mixed:
            return town_mixed(mu, G, idx_i, idx_j)
        return town_product(mu, idx_i, idx_j, G['rx'], G['ry'], G['rz'],
                            G['tfact'], G['three_zf_l5'], nat)

    def scf(E, G, idx_i, idx_j, mu_init=None, extra_op=None):
        if dipole_lr:
            user_op = extra_op
            if user_op is None:
                extra_op = lambda p: lr_field(p, G)
            else:
                extra_op = lambda p: lr_field(p, G) + user_op(p)
        tf = (lambda p: town_mixed(p, G, idx_i, idx_j)) if mixed else None
        fa = (None,) * 5 if mixed else (G['rx'], G['ry'], G['rz'], G['tfact'], G['three_zf_l5'])
        if solver == 'pcg':
            return solve_scf_pcg(E, alpha_atom, idx_i, idx_j, *fa, mu_init,
                                 arf, tolpol, nat, scf_max_iter, scf_min_iter,
                                 extra_op=extra_op, town_fn=tf)
        if extra_op is not None:
            raise ValueError('the coupled constant-potential solve needs the pcg solver')
        mu0 = jnp.zeros((nat, 3)) if mu_init is None else mu_init
        mu, niter = solve_scf(E, alpha_atom, idx_i, idx_j, *fa, mu0,
                              arf, tolpol, nat, scf_max_iter, scf_min_iter, town_fn=tf)
        return mu, niter, None

    # ---------------- 4. energy ----------------
    def energy(E, mu, r=None):
        e = pol_energy(E, mu)
        if r is not None:
            e = e - 0.5 * COULOMB_CONST * jnp.sum(mu * r)
        return e

    # ---------------- 5. forces: main (phase 5) + corrections (6, 7, 8) ----------------
    def force_main_mixed(mu, G, idx_i, idx_j):
        """The main pair term from G's fp32 coefficients (make_polarization_parts
        doc), summed into fp64; unscaled, as pol_forces."""
        m = mu.astype(f32)
        mi = m[idx_i]; mj = m[idx_j]; d = G['d']
        qi = q32[idx_i]; qj = q32[idx_j]
        pir = jnp.sum(mi * d, axis=1); pjr = jnp.sum(mj * d, axis=1); mm = jnp.sum(mi * mj, axis=1)
        e6 = G['e6']; fD = G['fD']
        f1 = G['fA'] * pir * pjr + G['fB'] * mm + G['fC'] * (qi * pjr - qj * pir)
        f2 = -(e6 * qi + fD * pir)
        f3 = e6 * qj - fD * pjr
        ff = (f1[:, None] * d + f2[:, None] * mj + f3[:, None] * mi).astype(jnp.float64)
        v = idx_i != idx_j
        f = jnp.zeros((nat, 3), jnp.float64)
        f = f.at[jnp.where(v, idx_i, nat)].add(ff, mode='drop')
        return f.at[jnp.where(v, idx_j, nat)].add(-ff, mode='drop')

    def force_main(x, mu, G, idx_i, idx_j):
        if mixed:
            return force_main_mixed(mu, G, idx_i, idx_j)
        # pol_forces runs over ALL supplied pairs; the neighbor list carries
        # rcut+skin pairs, but the reference polarization force is rcut-only.
        # Zero every per-pair input on masked (skin/padded) pairs so phase 5
        # contributes exactly nothing there: charges seen as 0 kills the
        # charge-dipole ee terms, and r set to a safe value avoids 1/0.
        good = G['good']
        q_i_masked = jnp.where(good, q[idx_i], 0.0)
        q_j_masked = jnp.where(good, q[idx_j], 0.0)
        rxm = jnp.where(good, G['rx'], 0.0)
        rym = jnp.where(good, G['ry'], 0.0)
        rzm = jnp.where(good, G['rz'], 0.0)
        f5, _vir = pol_forces(mu, q, alpha, idx_i, idx_j, rxm, rym, rzm, G['r'], G['rinv'],
                              jnp.where(good, G['c1ij'], 0.0),
                              jnp.where(good, G['expc1r3'], 0.0),
                              G['tau'], G['dtau'], nat,
                              q_i_override=q_i_masked, q_j_override=q_j_masked,
                              erfc_tab=erfc_tab, exp_tab=exp_tab, dx_inv=dx_inv)
        return f5

    def force_excl(x, mu, cell=None):
        b_, e_ = _be(cell)
        return qmu_exclusion_correction(mu, q, ex_i, ex_j, x, b_, e_, alpha, nat)

    def force_c14(x, mu, cell=None):
        b_, e_ = _be(cell)
        return qmu_14_correction(mu, q, l14_i, l14_j, x, b_, e_, alpha, redQ, nat)

    def force_recip_qmu(x, mu, rt=None, cell=None):
        # closed form on the shared k-space tables; equals jax.grad of
        # sum(mu . _recip_field) at fixed mu to 1.4e-15 (tests/bench_recip.py)
        return recip['qmu_grad'](_tab(x, cell) if rt is None else rt, mu)

    def force_lp(x, mu, idx_i, idx_j, cell=None):
        """d/dx sum mu . (lone-pair field correction) at fixed mu (unscaled, as the
        other parts): the exact gradient of the damping term."""
        a, b, _ = lp_pairs(idx_i, idx_j)
        mu = jax.lax.stop_gradient(mu)

        def s(y):
            E = _lp_corr(y, a, b, 1.0, cell)
            if has14:
                E = E + _lp_corr(y, l14a, l14b, -redQ, cell)
            return jnp.sum(mu * E)
        return jax.grad(s)(x)

    def force_lr(x, mu, G, idx_i, idx_j):
        """Gradient of the T_LR energy -1/2 mu.T_LR.mu at fixed mu (unscaled):
        minus the erf pair forces of the listed pairs inside rc and of the
        excluded pairs (closed form), minus d/dx of the dipoles' k-space energy
        (jax.grad through the B-spline stencils). Self and planar parts do not
        depend on x."""
        mu = jax.lax.stop_gradient(mu)
        good = G['good']; r = G['r']; tau = G['tau']
        B1e, B2e, B3e = _erf_kernels(r, beta_d)
        dpr = jnp.stack([G['rx'], G['ry'], G['rz']], axis=1)          # x_j - x_i
        si = jnp.where(good, idx_i, nat); sj = jnp.where(good, idx_j, nat)
        # pair energy -tau u_erf: force on i = -tau f_i(x_i - x_j) + u tau' (x_i - x_j)/r
        #                                    = tau f_i(dpr) - u tau' dpr / r
        f = _pair_force(mu, si, sj, dpr, jnp.where(good, tau * B2e, 0.0),
                        jnp.where(good, tau * B3e, 0.0), nat)
        if taper_on:
            mi = mu[idx_i]; mj = mu[idx_j]
            u = (B1e * jnp.sum(mi * mj, axis=1)
                 - B2e * jnp.sum(mi * dpr, axis=1) * jnp.sum(mj * dpr, axis=1))
            g = jnp.where(good, -u * G['dtau'] / r, 0.0)[:, None] * dpr
            f = f.at[si].add(g, mode='drop').at[sj].add(-g, mode='drop')
        if n_lr_excl:
            f = f + _pair_force(mu, lx_i, lx_j, G['ex_d'], G['ex_B2'], G['ex_B3'], nat)

        def uk(y):
            st = recip['stencil'](y[pol_idx])
            Q = recip['spread_dipoles'](st, mu[pol_idx])
            return 0.5 * jnp.sum(Q * recip['potential_grid_dip'](Q))
        return f - jax.grad(uk)(x)

    def forces(x, mu, G, idx_i, idx_j, rt=None, cell=None):
        f_pol = force_main(x, mu, G, idx_i, idx_j) + force_excl(x, mu, cell)
        if has14:
            f_pol = f_pol + force_c14(x, mu, cell)
        if recip_qmu_force:
            f_pol = f_pol + force_recip_qmu(x, mu, rt, cell)
        if lp_damping:
            f_pol = f_pol + force_lp(x, mu, idx_i, idx_j, cell)
        if dipole_lr:
            if cell is not None:
                raise ValueError('a traced box with the long-range dipole term (PME) is not supported')
            f_pol = f_pol + force_lr(x, mu, G, idx_i, idx_j)
        return COULOMB_CONST * f_pol

    # ---------------- all together ----------------
    def compute(x, idx_i, idx_j, mu_init=None, rt=None, box=None):
        """box: optional traced box (task 4); None = the box built in."""
        # gomd_* named scopes label the stages in profiler traces (no run-time cost)
        cell = box
        if rt is None:
            with jax.named_scope('gomd_kspace'):
                rt = _tab(x, cell)
        with jax.named_scope('gomd_pol_geometry'):
            G = geometry(x, idx_i, idx_j, cell)
        with jax.named_scope('gomd_pol_field'):
            E = build_field(x, idx_i, idx_j, rt, cell, G)
        with jax.named_scope('gomd_pol_scf'):
            mu, niter, r = scf(E, G, idx_i, idx_j, mu_init)
            E_pol = energy(E, mu, r)
        with jax.named_scope('gomd_pol_forces'):
            f_pol = forces(x, mu, G, idx_i, idx_j, rt, cell)
        stats = {'niter': jnp.asarray(niter).astype(jnp.int32)}
        if lp_damping:
            stats['nlp'] = lp_count(idx_i, idx_j)
        return E_pol, f_pol, mu, stats

    field_parts = {'real': field_real, 'real14': field_real14, 'recip': field_recip,
                   'excl': field_excl, 'corr14': field_corr14}
    force_parts = {'main': force_main, 'excl': force_excl, 'c14': force_c14,
                   'recip_qmu': force_recip_qmu}
    if lp_damping:
        field_parts['lp'] = field_lp            # (x, idx_i, idx_j): the damping correction
        force_parts['lp'] = force_lp            # (x, mu, idx_i, idx_j): its gradient term
    if dipole_lr:
        force_parts['lr'] = force_lr            # (x, mu, G, idx_i, idx_j): T_LR force term
    return {
        'dipole_lr': bool(dipole_lr), 'n_lr_excl': n_lr_excl,
        'dipole_beta': (beta_d if dipole_lr else None),
        'lr_field': (lr_field if dipole_lr else None),   # (p, G) -> T_LR p minus listed pairs' erf
        'geometry': geometry, 'field': build_field,
        'field_exact': build_field_exact,       # (x, idx_i, idx_j, rt=None, cell=None): for the virial
        'field_parts': field_parts,
        'town': town, 'scf': scf, 'energy': energy, 'forces': forces,
        'force_parts': force_parts,
        'compute': compute,
        'has14': has14, 'solver': solver, 'tolpol': tolpol, 'precision': precision,
        'alpha_atom': alpha_atom, 'arf': arf, 'nat': nat, 'recip': recip,
        'lp_damping': bool(lp_damping), 'lp_count': lp_count, 'lp_capacity': lp_capacity,
    }


def make_polarization_fn(D, kx, ky, kz, scf_max_iter=50, scf_min_iter=0,
                         recip_qmu_force=True, solver='jacobi', recip=None, lp_damping=False,
                         lp_damping_a=A_THOLE, dipole_lr=False, precision='fp64'):
    """jit'd compute_polarization(x, idx_i, idx_j, mu_init=None, rt=None)
    -> (E_pol, f_pol, mu, {'niter'[, 'nlp']}). Arguments: see make_polarization_parts."""
    parts = make_polarization_parts(D, kx, ky, kz, scf_max_iter=scf_max_iter,
                                    scf_min_iter=scf_min_iter,
                                    recip_qmu_force=recip_qmu_force, solver=solver,
                                    recip=recip, lp_damping=lp_damping,
                                    lp_damping_a=lp_damping_a, dipole_lr=dipole_lr,
                                    precision=precision)
    return jax.jit(parts['compute'])
