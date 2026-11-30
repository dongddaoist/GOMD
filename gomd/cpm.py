"""
cpm.py — constant-potential electrodes (constant-potential task, P2, 2026-11-18).

Model (Siepmann & Sprik, JCP 102, 511 (1995); Reed, Lanning & Madden, JCP 126,
084704 (2007)). Every electrode site carries a Gaussian charge
rho(r) = q (eta/sqrt(pi))^3 exp(-eta^2 r^2) whose magnitude q is chosen each step
so that the potential dU/dq at every site of an electrode equals that electrode's
preset value Psi (lower and upper electrode), with the total electrode charge
fixed (neutral cell). U is quadratic in q:

    U(q) = 1/2 q.A.q + q.b(R) + U_rest(R)

  A    electrode-electrode interaction (constant: the electrodes are frozen),
       built once by build_A: real-space Gaussian-Gaussian pairs
       [erf(eta r/sqrt 2) - erf(alpha r)]/r within rcut, the self terms
       2 (eta/sqrt(2 pi) - alpha/sqrt(pi)), and the k-space response of the
       very PME pass the dynamics uses (unit charges, batched), planar term
       included. Using the same PME makes the solve exactly consistent with
       the forces.
  b    potential at the electrode sites from everything else: the PME
       potential of the force-field charges (electrodes at zero) plus the
       short-ranged real-space part [erfc(alpha r) - erfc(eta r)]/r of the
       electrode-electrolyte pairs. (Gaussian charges enter k-space as points;
       their width is that real-space correction, exactly.)

The constant-potential charges minimise U - Psi.q subject to sum q = Q:
    q = A^-1 (Psi - b) - A^-1 1 * (1.A^-1(Psi - b) - Q) / (1.A^-1 1)
with A^-1 precomputed (Cholesky). The forces are then Hellmann-Feynman: the
Coulomb forces at fixed q, and the conserved energy is U - Psi.q (Reed eq. 5),
which the MD step reports as the potential energy.

Units: kcal/mol, e, A; Psi in kcal/mol/e (1 V = 23.0605 kcal/mol/e). The force
field's Coulomb constant is APPLE&P's 332.08 (CODATA: 332.0637), so in e/A one
"volt" here is 23.0605/332.08 = 1/14.40038, 5.1e-5 off the physical 1/14.399645.
Compare potentials in the model's units.
"""
from __future__ import annotations
import numpy as np
import jax
import jax.numpy as jnp

COULOMB = 332.08
KCAL_PER_VOLT = 23.0605
SQPI = np.sqrt(np.pi)


def build_A(x_e, box, alpha, eta, rcut, tables, batch=64, emit=print):
    """Electrode-electrode matrix A (n_e x n_e, kcal/mol/e^2) and its real-space +
    self part A_real. x_e: electrode sites; tables: the PME pass's tables(x, q)."""
    from scipy.special import erf
    x_e = np.asarray(x_e, np.float64)
    n = len(x_e)
    L = np.asarray(box, np.float64)
    A_real = np.zeros((n, n))
    for i0 in range(0, n, 512):
        d = x_e[i0:i0 + 512, None, :] - x_e[None, :, :]
        d[..., :2] -= L[:2] * np.round(d[..., :2] / L[:2])            # lateral images only
        r = np.sqrt((d * d).sum(-1))
        m = (r < rcut) & (r > 0)
        rr = np.where(m, r, 1.0)
        A_real[i0:i0 + 512] = np.where(m, (erf(eta * rr / np.sqrt(2.0)) - erf(alpha * rr)) / rr, 0.0)
    A_real[np.diag_indices(n)] = 2.0 * (eta / np.sqrt(2.0 * np.pi) - alpha / SQPI)
    A_real *= COULOMB
    # k-space (+ planar) response: phi at all sites from a unit charge at each site
    xj = jnp.asarray(x_e)
    resp = jax.jit(jax.vmap(lambda qv: tables(xj, qv)['phi']))
    A_k = np.zeros((n, n))
    eye = np.eye(n)
    for j0 in range(0, n, batch):
        A_k[j0:j0 + batch] = np.asarray(resp(jnp.asarray(eye[j0:j0 + batch])))
    A_k = 0.5 * (A_k + A_k.T) * COULOMB
    A = A_real + A_k
    return A, A_real


def make_cpm(D, recip, lower, upper, psi_lower, psi_upper, eta=1.979, emit=print):
    """Set up the constant-potential electrodes. lower / upper: 0-based site indices;
    psi_*: electrode potentials in V. Returns a dict of jit-able pieces (see
    step) and setup information."""
    import time
    t0 = time.time()
    nat = int(D['nat'])
    x = np.asarray(D['x'], np.float64)
    eidx = np.concatenate([np.asarray(lower), np.asarray(upper)]).astype(np.int64)
    n_lo = len(lower)
    n_e = len(eidx)
    alpha = float(D['alpha']); rcut = float(D['rcut'])
    if recip.get('kind') != 'pme':
        raise SystemExit('constant potential needs the PME k-space (--kspace pme)')
    A, A_real = build_A(x[eidx], D['box'], alpha, eta, rcut, recip['tables'], emit=emit)
    import scipy.linalg as sl
    c = sl.cho_factor(A, lower=True)
    Ainv = sl.cho_solve(c, np.eye(n_e))
    Ainv = 0.5 * (Ainv + Ainv.T)
    Ainv1 = Ainv.sum(1)
    s1 = float(Ainv1.sum())
    ev = np.linalg.eigvalsh(A)
    psi = np.concatenate([np.full(n_lo, psi_lower), np.full(n_e - n_lo, psi_upper)]) * KCAL_PER_VOLT
    q_ff = np.asarray(D['q'], np.float64)
    if np.abs(q_ff[eidx]).max() > 0:
        raise SystemExit('the electrode sites carry force-field charges; constant potential '
                         'expects them at zero')
    Q = -float(q_ff.sum())                                     # electrode total: neutral cell
    loc = np.full(nat, n_e, np.int64); loc[eidx] = np.arange(n_e)
    is_e = np.zeros(nat, bool); is_e[eidx] = True
    info = {'n_e': n_e, 'n_lower': n_lo, 'eta': eta, 'psi_V': (psi_lower, psi_upper), 'Q': Q,
            'A_eig': (float(ev[0]), float(ev[-1])), 'setup_s': time.time() - t0}

    J = jnp.asarray
    Ainv_j, Ainv1_j, A_real_j, psi_j = J(Ainv), J(Ainv1), J(A_real), J(psi)
    eidx_j, loc_j, is_e_j, q_ff_j = J(eidx), J(loc), J(is_e), J(q_ff)
    box_j = J(np.asarray(D['box'], np.float64))
    rc2 = rcut * rcut

    def solve(b, scale=1.0):
        """Electrode charges for the potentials b (n_e,) of everything else, with the
        electrode potentials scale * Psi (scale < 1 during a voltage ramp)."""
        r = scale * psi_j - b
        y = Ainv_j @ r
        return y - Ainv1_j * ((Ainv1_j @ r - Q) / s1)

    def cross_pairs(idx_i, idx_j, capacity):
        """The listed pairs with exactly one electrode site, compacted into `capacity`
        slots: (electrode site, other site, valid, count). Unused slots hold the
        out-of-range index nat, so every scatter over the pairs drops them (padding
        sent to one real row serializes the scatter on the GPU)."""
        m = is_e_j[idx_i] != is_e_j[idx_j]
        e = jnp.where(is_e_j[idx_i], idx_i, idx_j)
        o = jnp.where(is_e_j[idx_i], idx_j, idx_i)
        pos = jnp.cumsum(m, dtype=jnp.int32) - 1
        dest = jnp.where(m & (pos < capacity), pos, capacity + 1)
        ce = jnp.full((capacity,), nat, jnp.int32).at[dest].set(e.astype(jnp.int32), mode='drop')
        co = jnp.full((capacity,), nat, jnp.int32).at[dest].set(o.astype(jnp.int32), mode='drop')
        n = jnp.sum(m, dtype=jnp.int64)
        valid = jnp.arange(capacity) < jnp.minimum(n, capacity)
        return ce, co, valid, n

    def _qe_at(q_e, le):
        """q_e per cross pair; 0 on unused slots (le = n_e). The fill-mode gather
        transposes to a scatter that drops those slots."""
        return q_e.at[le].get(mode="fill", fill_value=0.0)

    def real_kernel(x, ce, co, valid):
        """v(r) = [erfc(alpha r) - erfc(eta r)]/r and dv/dr * (1/r) per cross pair."""
        d = x[co] - x[ce]
        d = d - box_j * jnp.round(d / box_j)
        r2 = jnp.sum(d * d, axis=1)
        ok = valid & (r2 < rc2)
        r = jnp.sqrt(jnp.where(ok, r2, 1.0))
        ea = jax.scipy.special.erfc(alpha * r); ee = jax.scipy.special.erfc(eta * r)
        v = (ea - ee) / r
        g = (-(2 * alpha / SQPI) * jnp.exp(-(alpha * r) ** 2) + (2 * eta / SQPI) * jnp.exp(-(eta * r) ** 2)) / r
        dv_r = (g - v / r) / r                                       # (dv/dr) / r
        return jnp.where(ok, v, 0.0), jnp.where(ok, dv_r, 0.0), d

    def prep(x, idx_i, idx_j, capacity, phi_ff):
        """Per-configuration context: the electrode-electrolyte pairs, their kernel,
        and b, the potential (kcal/mol/e) at the electrode sites from the force-field
        charges. phi_ff: PME potential (e/A) at all sites from those charges."""
        ce, co, valid, ncross = cross_pairs(idx_i, idx_j, capacity)
        v, dv_r, d = real_kernel(x, ce, co, valid)
        le = jnp.where(valid, loc_j[jnp.minimum(ce, nat - 1)], n_e)    # n_e: unused slot
        b = phi_ff[eidx_j] * COULOMB + jnp.zeros((n_e,), x.dtype).at[le].add(
            COULOMB * q_ff_j[co] * v, mode='drop')
        return {'ce': ce, 'co': co, 'valid': valid, 'le': le, 'v': v, 'dv_r': dv_r, 'd': d,
                'b': b, 'ncross': ncross}

    def charge_terms(x, ctx, q_e, scale=1.0):
        """For electrode charges q_e: q_full (nat,), the charge-charge energy beyond
        the k-space pass (real-space electrode-electrolyte + electrode-electrode
        real/self - scale Psi.q, kcal/mol) and its forces (nat,3)."""
        le, co, v, dv_r, d = ctx['le'], ctx['co'], ctx['v'], ctx['dv_r'], ctx['d']
        q_full = q_ff_j.at[eidx_j].set(q_e)
        qq = COULOMB * _qe_at(q_e, le) * q_ff_j[co]
        e_cross = jnp.sum(qq * v)
        fo = -(qq * dv_r)[:, None] * d                               # force on the other site
        F = jnp.zeros((x.shape[0], 3), x.dtype).at[co].add(fo, mode='drop')
        e_ee = 0.5 * q_e @ (A_real_j @ q_e)
        return q_full, e_cross + e_ee - scale * (psi_j @ q_e), F

    def step(x, idx_i, idx_j, capacity, phi_ff, scale=1.0):
        """Electrode charges (no induced dipoles) and the extra energy / forces for
        one configuration. Returns q_e (n_e,), q_full (nat,), E_extra (kcal/mol),
        F_extra (nat,3), count of cross pairs."""
        ctx = prep(x, idx_i, idx_j, capacity, phi_ff)
        q_e = solve(ctx["b"], scale)
        q_full, e_x, F = charge_terms(x, ctx, q_e, scale)
        return q_e, q_full, e_x, F, ctx['ncross']

    # ---------------- coupling to induced dipoles (P3) ----------------
    # P4: the k-space part of C needs the grid of the electrode charges only and the
    # field at the polarizable sites only. The electrodes are frozen, so their
    # B-spline stencils are built once here; the polarizable sites' stencils once
    # per step (prep_coupling), outside the PCG loop.
    restricted = 'stencil' in recip and D.get('pol_data') is not None
    if restricted:
        pol_idx = np.flatnonzero(np.asarray(D['pol_data']['alpha_atom']) > 0)
        pol_idx_j = J(pol_idx)
        st_e = tuple(jax.device_put(a) for a in jax.jit(recip['stencil'])(J(x[eidx])))
        z_e = J(x[eidx, 2])
        elfact = float(recip['elfact'])
        slab_pme = bool(recip['slab'])
        info['pol_sites'] = int(pol_idx.size)

    def prep_coupling(x, ctx):
        """Add the polarizable sites' PME stencils to ctx (once per configuration)."""
        if not restricted:
            return ctx
        return dict(ctx, st_pol=recip['stencil'](x[pol_idx_j]))

    def _real_cfield(E, ctx, q_e):
        le, co, dv_r, d = ctx["le"], ctx["co"], ctx["dv_r"], ctx["d"]
        qe = _qe_at(q_e, le)
        return E.at[co].add(-(qe * dv_r)[:, None] * d, mode='drop')

    def cfield_full(x, ctx, q_e):
        """C q_e from a full PME pass over all sites (the P3 form; kept for checks)."""
        qv = jnp.zeros((x.shape[0],), x.dtype).at[eidx_j].set(q_e)
        return _real_cfield(recip['tables'](x, qv)['field'], ctx, q_e)

    def cfield(x, ctx, q_e):
        """C q_e: field (e/A^2, Gaussian units) from electrode charges q_e: the PME
        pass (k-space + planar) plus the real-space Gaussian part -q_e v'(r) r_hat
        over the electrode-electrolyte pairs. Linear in q_e; its transpose C^T mu
        (the potential at the electrode sites from the dipoles, sign included) is
        taken with jax.vjp, so the two directions are exact transposes and the
        coupled matrix stays symmetric. With ctx from prep_coupling the k-space
        field is computed at the polarizable sites only (zero elsewhere: no dipole
        sits there, so the solve does not see it)."""
        if 'st_pol' not in ctx:
            return cfield_full(x, ctx, q_e)
        phig = recip['potential_grid'](recip['spread'](st_e, q_e))
        Ep = recip['field_from_grid'](ctx['st_pol'], phig)
        if slab_pme:
            Ep = Ep.at[:, 2].add(-elfact * (q_e @ z_e))
        E = jnp.zeros((x.shape[0], 3), x.dtype).at[pol_idx_j].set(Ep)
        return _real_cfield(E, ctx, q_e)

    def dq_from_phi(phi_gauss):
        """Electrode-charge response (e, neutral) to a potential phi (e/A) at the
        electrode sites: A~^-1 (COULOMB phi), A~^-1 the inverse on the
        fixed-total-charge subspace."""
        y = COULOMB * phi_gauss
        return Ainv_j @ y - Ainv1_j * ((Ainv1_j @ y) / s1)

    def edip_energy_real(x, ctx, q_e, mu):
        """-sum_o mu_o . E_real,o(q_e): real-space electrode-charge / dipole energy
        (Gaussian units), recomputed from x so jax.grad gives its force."""
        ce, co, valid, le = ctx['ce'], ctx['co'], ctx['valid'], ctx['le']
        d = x.at[co].get(mode="fill", fill_value=0.0) - x.at[ce].get(mode="fill", fill_value=0.0)
        d = d - box_j * jnp.round(d / box_j)
        r2 = jnp.sum(d * d, axis=1)
        ok = valid & (r2 < rc2)
        r = jnp.sqrt(jnp.where(ok, r2, 1.0))
        v = (jax.scipy.special.erfc(alpha * r) - jax.scipy.special.erfc(eta * r)) / r
        g = (-(2 * alpha / SQPI) * jnp.exp(-(alpha * r) ** 2)
             + (2 * eta / SQPI) * jnp.exp(-(eta * r) ** 2)) / r
        dv_r = jnp.where(ok, (g - v / r) / r, 0.0)
        Eo = -(_qe_at(q_e, le) * dv_r)[:, None] * d
        return -jnp.sum(mu.at[co].get(mode="fill", fill_value=0.0) * Eo)

    A_j = J(A)

    def potential_q(ctx, q_e):
        """Potential (kcal/mol/e) at the electrode sites from all charges: A q + b
        (the induced dipoles' part is added by the caller)."""
        return A_j @ q_e + ctx['b']

    return {'potential_q': potential_q, 'psi_j': psi_j,
            'solve': solve, 'step': step, 'prep': prep, 'charge_terms': charge_terms,
            'cfield': cfield, 'cfield_full': cfield_full, 'prep_coupling': prep_coupling,
            'dq_from_phi': dq_from_phi, 'edip_energy_real': edip_energy_real,
            'cross_pairs': cross_pairs, 'eidx': eidx, 'n_lower': n_lo, 'A': A,
            'A_real': A_real, 'Ainv': Ainv, 'psi': psi, 'info': info}


def damped_solve(cpm, pol, x, idx_i, idx_j, ctx, rt0, q_prev, mu_ref, mu_init, rate,
                 psi_scale=1.0):
    """Damped electrode charges with induced dipoles (P5, --cpm-rate < 1).

    The old Fortran code's scheme: each step the charges move a fraction `rate`
    of the way to the constant-potential charges, q <- q_prev + rate (q* - q_prev).
    The target q* is the constant-potential solution at the current positions
    and the dipoles mu_ref (the SCF predictor, or the last step's dipoles):
    q* = q0 + A~^-1 C^T mu_ref. The dipoles are then solved at the fixed new
    charges (plain PCG on (alpha^-1 - arf - T) mu = E_ff + C q, no Schur term),
    so they are always at their minimum for the charges the forces use.

    Returns q_e, mu, niter, r, E_pol (kcal/mol), G, phi_mu: the potential
    (kcal/mol/e) at the electrode sites from the final dipoles, -COULOMB C^T mu
    (for the electrode potentials and the work term, see make_md_step)."""
    G = pol['geometry'](x, idx_i, idx_j)
    E_ff = pol['field'](x, idx_i, idx_j, rt0, G=G)
    ctx = cpm['prep_coupling'](x, ctx)
    q0 = cpm["solve"](ctx["b"], psi_scale)
    n_e = q0.shape[0]

    def C(qe):
        return cpm['cfield'](x, ctx, qe)

    _, C_vjp = jax.vjp(C, jnp.zeros((n_e,), x.dtype))
    target = q0 + cpm['dq_from_phi'](C_vjp(mu_ref)[0])
    q_e = q_prev + rate * (target - q_prev)
    E_rhs = E_ff + C(q_e)
    mu, niter, r = pol['scf'](E_rhs, G, idx_i, idx_j, mu_init)
    E_pol = -0.5 * COULOMB * (jnp.sum(E_rhs * mu) + jnp.sum(mu * r))
    phi_mu = -COULOMB * C_vjp(mu)[0]
    return q_e, mu, niter, r, E_pol, G, phi_mu


def coupled_solve(cpm, pol, x, idx_i, idx_j, ctx, rt0, mu_init=None, psi_scale=1.0):
    """Electrode charges and induced dipoles from one energy (P3).

    W(q, mu) = W_P2(q) + 1/2 mu.(alpha^-1 - arf - T).mu - mu.(E_ff + C q) is
    minimised jointly at fixed total electrode charge. q is eliminated exactly:
        q(mu) = q0 + A~^-1 C^T mu,       q0 = the P2 charges (mu = 0),
    and PCG solves the reduced system
        (alpha^-1 - arf - T - C A~^-1 C^T) mu = E_ff + C q0,
    every product applying the Schur term with one C and one C^T (PME + the
    real-space Gaussian pairs). pol: the polarization parts dict.

    Returns q_e, mu, niter, r (the reduced residual), E_pol (kcal/mol, the
    dipole part of W: -1/2 COULOMB (E_tot.mu + mu.r)), G (pair geometry)."""
    G = pol['geometry'](x, idx_i, idx_j)
    E_ff = pol['field'](x, idx_i, idx_j, rt0, G=G)
    ctx = cpm['prep_coupling'](x, ctx)
    q0 = cpm["solve"](ctx["b"], psi_scale)
    n_e = q0.shape[0]

    def C(qe):
        return cpm['cfield'](x, ctx, qe)

    _, C_vjp = jax.vjp(C, jnp.zeros((n_e,), x.dtype))

    def Ct(m):
        return C_vjp(m)[0]

    def schur(p):
        return C(cpm['dq_from_phi'](Ct(p)))

    E_rhs = E_ff + C(q0)
    mu, niter, r = pol['scf'](E_rhs, G, idx_i, idx_j, mu_init, extra_op=schur)
    ct = Ct(mu)
    dq = cpm['dq_from_phi'](ct)
    q_e = q0 + dq
    # E_tot.mu = E_rhs.mu + (C dq).mu = E_rhs.mu + dq.(C^T mu)
    E_pol = -0.5 * COULOMB * (jnp.sum(E_rhs * mu) + dq @ ct + jnp.sum(mu * r))
    return q_e, mu, niter, r, E_pol, G
