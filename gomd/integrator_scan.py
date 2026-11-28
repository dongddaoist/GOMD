"""
integrator_scan.py — the GOMD MD step, on device.

One MD step is split into three pieces so that the same arithmetic drives both
ways of running it:

    pre_force(S)                 thermostat half step (NVT), first half kick,
                                 drift + PBC wrap, SHAKE of the drifted positions
    <force evaluation at S['x']> PFF on device, or an MLIP on the host
    post_force(S, x, pe, f)      SHAKE predictor-corrector (combined force),
                                 second half kick, thermostat half step and
                                 COM-velocity removal (NVT), KE / H_ext

S = {'x', 'v', 'f', 'nhc', 'step'} is the small dynamic state; 'f' is the
SHAKE-combined force used by the next kick, 'nhc' the thermostat chain state
(xlogs, vlogs, glogs).

  * PFF propagation: scan_body = neighbor rebuild (lax.cond) + pre_force +
    PFF force + post_force, and the whole trajectory runs inside one lax.scan
    (no Python, no host transfers between steps). The scan carry adds the
    neighbor pairs, the positions they were built at, neighbor-list
    statistics, the dipole history, and the last physical PE and force (so a
    parallel MLIP evaluation can be compared with exactly the forces the
    integrator used). Build it with init_carry().
  * Neighbor rebuild: every rebuild_every steps (0 = never on a schedule), at
    the start of the step as before, and, with drift_rebuild, after the drift
    whenever any site of the force-evaluation configuration is more than
    skin/2 - drift_margin from where it was at the last build (the list then
    holds every pair inside rcut for this step's force, for any dt). Each
    rebuild also counts the pairs inside rcut that the stale list was missing,
    and whether the fresh list overflowed its fixed capacity (carry['nb']).
  * MLIP propagation: the driver calls jit(pre_force), the MLIP on the host,
    then jit(post_force) once per step (see gomd/mlip).

The step follows the reference pkg/integrator.py _vanilla_vv_step and
run_simulation:
  [NHC half step] -> kick -> drift -> SHAKE(x, bond vectors from the pre-drift
  x) -> forces -> SHAKE predictor-corrector -> kick -> [NHC half step ->
  COM-velocity removal]            ([...] = NVT only)
SHAKE after the drift is applied in NVE as well, as in the reference. Once the
positions are on the constraints the predictor-corrector already lands the
drift there and this SHAKE exits at once; it matters on the first step (the
input velocities have components along the constrained bonds) and whenever
velocities are rescaled (NVT). Without it (the Nov 9 engine) the first NVE
step showed a one-off ~8 kcal/mol total-energy dip.
"""
from __future__ import annotations
import jax
import jax.numpy as jnp
from functools import partial

from .forces.all_forces import compute_all_forces
from .forces.dummy import update_dummy_coords, dummy_force_redistribution
from .constraints.shake import shake_constrain
from .forces.neighbor_ondevice import (build_neighbor_ondevice_count, count_pairs_within,
                                       compact_pairs)
from . import thermostat as nhc_mod
from .cpm import coupled_solve, COULOMB as COULOMB_CPM

UNIT = 41.84
VSCALE = 1.0e-5


def _mi(d, box):
    return d - box * jnp.round(d / box)


def make_md_step(Dj, kx, ky, kz, ewself, excl_flat, capacity,
                 rebuild_every, rlist2, polarization_fn=None, use_aspc=False,
                 nhc_params=None, natreal=None, shake_max_iter=100,
                 skin=1.0, drift_rebuild=True, drift_margin=0.01,
                 cut_capacity=None, cut_margin=0.05, recip=None, frozen=None,
                 cpm=None, cross_capacity=None, pol_parts=None,
                 cpm_ramp_steps=0, cpm_layer_id=None, cpm_nlayer=0, poisson=None,
                 cpm_rate=1.0, slab_disp=None):
    """Build the step pieces.

    frozen: optional (nat,) bool, atoms held fixed (the electrodes,
        gomd/electrodes.py). They are not kicked, moved or thermostatted (their
        velocities must be zero), the neighbor build skips frozen-frozen pairs,
        and the NVT COM-velocity removal is off: the fixed atoms take momentum
        from the mobile ones, so the mobile COM momentum is not conserved and
        ndof does not count it.

    cpm: constant-potential electrodes (gomd/cpm.make_cpm; needs the PME
        recip). Each force evaluation then takes the PME potential of the
        force-field charges, solves the electrode charges, redoes the k-space
        pass with all charges, and adds the real-space electrode-electrolyte
        and electrode-electrode terms; the potential energy is U - Psi.q (the
        conserved quantity at constant potential). comps gets 'qlow', 'qup'
        (electrode totals) and 'ncross' (electrode-electrolyte pairs; more than
        cross_capacity means pairs were dropped).
    pol_parts: the polarization parts dict (make_polarization_parts, pcg). With
        cpm and polarization the electrode charges and the induced dipoles come
        from one coupled solve (cpm.coupled_solve, P3) instead of polarization_fn.
    cpm_ramp_steps: voltage ramp (P4). The electrode potentials are
        s(n) Psi with s(n) = min(1, n / cpm_ramp_steps) at MD step n (s = 0 at
        the step-0 force evaluation, so pass psi_scale=0.0 there); 0 = no ramp.
        While s changes, TE (or H_ext) is not conserved: the source does work.
        out['psi_scale'] lets the driver add W_psi = int q.dPsi, so that
        TE + W_psi is the conserved quantity throughout.
    cpm_layer_id, cpm_nlayer: optional layer index (0..cpm_nlayer-1) of every
        electrode site; comps / out then carry 'qlayer', the charge per layer.
    cpm_rate: damped electrode charges (P5). 1 (default): the exact solve every
        step. r < 1: the old code's relaxation, q <- q_prev + r (q* - q_prev),
        with q_prev and the external potential phi_ext in the carry
        (init_carry(q_e=..., phi_ext=...)); with polarization the dipoles are
        then solved at the fixed charges (cpm.damped_solve). The charges are off
        the minimum, so TE changes by the work of each update,
        dW_q = dq . [A q_mid + (phi_ext,n + phi_ext,n-1)/2 - s Psi]
        (phi_ext = b + the dipoles' potential). Averaging phi_ext over the two
        steps adds velocity Verlet's cross term 1/2 (F(q_n) - F(q_n-1)).dR (the
        drift into R_n ran with q_n-1) and, with dipoles, their response to dq;
        at fixed positions it is the exact energy change. out['dWq'] lets the
        driver keep TE - W_q conserved. out['dv_el'] is the actual potential
        difference between the electrodes (V), out['phi_rms'] the rms spread of
        the site potentials around each electrode's mean.
    slab_disp: optional slab dispersion tail correction (P5,
        forces/slab_dispersion.make_slab_dispersion); its energy and exact
        gradient are added every step, comps['edisp'].
    poisson: optional time-averaged Poisson accumulation (P4), a dict with
        'every' (sample every n-th step), 'start' (first step sampled), 'dz'
        (bin width, A), 'nbin' (bins covering 0..Lz). The carry then holds
        'pois': summed point charges per z bin, summed induced mu_z per bin,
        summed electrode charges per site, sample count (gomd/poisson.py turns
        them into rho(z), E(z), Psi(z)).

    nhc_params: None for NVE, or thermostat.make_nhc_params(...) for NVT.
    natreal: number of real (non-lone-pair) atoms, needed for NVT COM removal.
    shake_max_iter: cap on SHAKE iterations (tolerance: Dj['con']['tol']).

    rebuild_every: scheduled neighbor rebuild interval in steps (0 = none).
    skin: rlist - rcut (A); rlist2 must be (rcut + skin)^2.
    drift_rebuild: also rebuild when any site has moved more than
        skin/2 - drift_margin (A) since the last build. The test runs after
        the drift, on the positions the force is evaluated at (lone-pair
        sites placed), so it holds for any dt; drift_margin only absorbs the
        fp32 rounding of the build.

    cut_capacity: if set, force_fn first compacts the rlist pairs to those
        inside rcut + cut_margin (fp32 test), into cut_capacity slots, and every
        pair kernel runs on that shorter list (about 2.9M instead of 4.19M
        slots here). The margin keeps every pair either kernel's own rcut test
        (fp32 classical, fp64 polarization) could accept. comps['ncut'] is the
        count; ncut > cut_capacity means pairs were dropped (the driver stops).

    recip: the shared k-space pass (forces.recip_shared.make_recip). If set,
        force_fn builds its cos/sin(k.r) tables once per step and takes the
        classical reciprocal energy and force, the SCF's reciprocal field and
        the k-space Q-mu force from them (pass the same bundle to the
        polarization function). None: each term does its own pass.

    use_aspc: warm-start the SCF from mu_pred = 3*(mu1 - mu2) + mu3. Default
        False: with the Jacobi SCF and the reference max|dmu|^2 <= tolpol test a
        warm start can stop at a wrong fixed point (a 1% predictor error gave
        E_pol ~24 kcal/mol off). Cold start converges to the reference dipoles.
        The PCG solver (polarization_full solver='pcg') is the one meant to
        be warm-started.

    Returns a dict with: force_fn, place_dummies, rebuild, count_within,
    pre_force, post_force, scan_body, init_carry, nb_trigger.
    rebuild(x) -> (idx_i, idx_j, count); count > capacity means overflow.
    """
    nat = Dj['nat']
    box = Dj['box']
    dt = Dj['dt']
    mass = Dj['mass']
    massinv = Dj['massinv']
    ldummy = Dj['ldummy']
    con = Dj['con']
    rcut2 = float(Dj['rcut']) ** 2
    rebuild_every = int(rebuild_every)
    nb_trigger = 0.5 * float(skin) - float(drift_margin)
    if drift_rebuild and nb_trigger <= 0.0:
        raise ValueError(f"skin {skin} A is too small for a drift trigger "
                         f"(skin/2 - margin = {nb_trigger:.3f} A)")
    trig2 = nb_trigger * nb_trigger

    jik = Dj['dummy']['jik']
    adummy = Dj['dummy']['adummy']
    bdummy = Dj['dummy']['bdummy']
    cdummy = Dj['dummy']['cdummy']
    has_dummy = Dj['dummy']['ndummy'] > 0
    do_shake = con['constrain'] and con['nbcon'] > 0
    has_pol = polarization_fn is not None
    nvt = nhc_params is not None
    if nvt and natreal is None:
        raise ValueError("NVT needs natreal for COM-velocity removal")

    rmass = UNIT * massinv
    coupled = cpm is not None and has_pol and pol_parts is not None
    if cpm is not None and has_pol and pol_parts is None:
        raise ValueError('constant potential with polarization needs pol_parts (coupled solve)')
    has_frozen = frozen is not None and bool(jnp.any(jnp.asarray(frozen)))
    frozen = jnp.asarray(frozen, dtype=bool) if has_frozen else None
    # nd: the sites the integrator moves, kicks and thermostats (real, not frozen)
    nd = ((~ldummy) & (~frozen) if has_frozen else ~ldummy)[:, None]
    ramp_steps = int(cpm_ramp_steps or 0)
    cpm_rate = float(cpm_rate)
    if not (0.0 < cpm_rate <= 1.0):
        raise ValueError(f'cpm_rate must be in (0, 1], got {cpm_rate}')
    damped = cpm is not None and cpm_rate < 1.0
    if damped and has_pol and pol_parts is None:
        raise ValueError('damped constant potential with polarization needs pol_parts')
    if damped:
        from .cpm import damped_solve
        from .cpm import KCAL_PER_VOLT as _KV
        n_lo_e = int(cpm['n_lower'])
    layer_id = (jnp.asarray(cpm_layer_id, jnp.int32)
                if (cpm is not None and cpm_layer_id is not None) else None)
    if poisson is not None and cpm is None:
        raise ValueError('the Poisson accumulation needs the constant-potential electrodes')
    if poisson is not None:
        p_every = int(poisson['every']); p_start = int(poisson.get('start', 0))
        p_dz = float(poisson['dz']); p_nbin = int(poisson['nbin'])
        q_pt = jnp.asarray(Dj['q'])                    # electrode sites carry 0 here
        n_e_cpm = len(cpm['eidx'])
        # optional density profiles (P6-0): per site group (atom type) and per
        # species (molecular centres of mass); -1 = not counted
        dens = 'groups' in poisson
        if dens:
            d_grp = jnp.asarray(poisson['groups'], jnp.int32); d_ng = int(poisson['ngroup'])
            d_mol = jnp.asarray(poisson['mol'], jnp.int32); d_nmol = int(poisson['nmol'])
            d_msp = jnp.asarray(poisson['mol_species'], jnp.int32); d_nsp = int(poisson['nspecies'])
            d_mass = jnp.asarray(poisson['mass'])
            d_mtot = jax.ops.segment_sum(jnp.where(d_mol >= 0, d_mass, 0.0),
                                         jnp.where(d_mol >= 0, d_mol, d_nmol), num_segments=d_nmol + 1)[:d_nmol]

    def place_dummies(x):
        if has_dummy:
            x = update_dummy_coords(x, jik, adummy, bdummy, cdummy, box, nat)
        return x

    rcm2 = (float(Dj['rcut']) + float(cut_margin)) ** 2

    def compact(x, idx_i, idx_j):
        return compact_pairs(x, idx_i, idx_j, box, rcm2, int(cut_capacity))

    # jax.named_scope labels (gomd_*) cost nothing at run time; they name the
    # step's blocks in profiler traces (gomd/tests/trace_step.py)
    def force_fn(x, idx_i, idx_j, mu_init=None, psi_scale=None, q_prev=None, mu_ref=None,
                 phi_prev=None):
        """q_prev: last step's electrode charges (damped mode; None = exact solve,
        as at step 0); mu_ref: dipoles for the damped charges' target (default
        mu_init); phi_prev: last step's comps['phi_ext'] for the work term (None:
        this configuration's, i.e. the update work at fixed positions with the
        dipoles held)."""
        ps = 1.0 if psi_scale is None else psi_scale
        damp_out = None
        with jax.named_scope('gomd_lp_place'):
            x = place_dummies(x)
        ncut = None
        if cut_capacity:
            with jax.named_scope('gomd_compact'):
                idx_i, idx_j, ncut = compact(x, idx_i, idx_j)
        rt = recip_ef = None
        cpm_out = joint = None
        if recip is not None:
            with jax.named_scope('gomd_kspace'):
                rt = recip['tables'](x)
                if cpm is not None:
                    with jax.named_scope('gomd_cpm'):
                        ctx = cpm['prep'](x, idx_i, idx_j, int(cross_capacity), rt['phi'])
                        if damped and q_prev is not None:
                            if has_pol:
                                m_ref = mu_ref if mu_ref is not None else mu_init
                                if m_ref is None:
                                    m_ref = jnp.zeros((x.shape[0], 3), x.dtype)
                                q_e, mu_c, niter_c, _r, e_pol_c, G_c, phi_mu = damped_solve(
                                    cpm, pol_parts, x, idx_i, idx_j, ctx, rt, q_prev, m_ref,
                                    mu_init, cpm_rate, ps)
                                joint = (mu_c, niter_c, e_pol_c, G_c)
                            else:
                                q_t = cpm['solve'](ctx['b'], ps)
                                q_e = q_prev + cpm_rate * (q_t - q_prev)
                                phi_mu = 0.0
                            # phi_ext: potential at the electrode sites from everything but
                            # the electrode charges (force-field charges, dipoles), kcal/mol/e
                            phi_ext = ctx['b'] + phi_mu
                            p_prev = phi_ext if phi_prev is None else phi_prev
                            # work of the update, including velocity Verlet's cross term
                            # 1/2 (F(q_n) - F(q_n-1)).dR (the drift into R_n ran at q_n-1):
                            # dq . [A q_mid + (phi_ext,n + phi_ext,n-1)/2 - s Psi]. At fixed
                            # positions (phi_prev = phi_ext at q_prev) it is exact: the
                            # trapezoid rule on the quadratic energy, dipole response included
                            dq_ = q_e - q_prev
                            g_w = (cpm['potential_q'](dict(ctx, b=jnp.zeros_like(ctx['b'])),
                                                      0.5 * (q_e + q_prev))
                                   + 0.5 * (phi_ext + p_prev) - ps * cpm['psi_j'])
                            phi_e = (cpm['potential_q'](ctx, q_e) + phi_mu) / _KV       # V
                            m_lo = jnp.mean(phi_e[:n_lo_e]); m_up = jnp.mean(phi_e[n_lo_e:])
                            dev = jnp.concatenate([phi_e[:n_lo_e] - m_lo, phi_e[n_lo_e:] - m_up])
                            damp_out = {'dWq': g_w @ dq_, 'dv_el': m_up - m_lo,
                                        'phi_rms': jnp.sqrt(jnp.mean(dev * dev)), 'phi_ext': phi_ext}
                        elif coupled:
                            q_e, mu_c, niter_c, _r, e_pol_c, G_c = coupled_solve(
                                cpm, pol_parts, x, idx_i, idx_j, ctx, rt, mu_init, ps)
                            joint = (mu_c, niter_c, e_pol_c, G_c)
                        else:
                            q_e = cpm['solve'](ctx['b'], ps)
                        q_full, e_x, f_x = cpm['charge_terms'](x, ctx, q_e, ps)
                        cpm_out = (q_e, e_x, f_x, ctx)
                    rt = recip['tables'](x, q_full)              # all charges, electrodes included
                recip_ef = (recip['energy'](rt), recip['force'](rt))
        with jax.named_scope('gomd_classical'):
            pe, f, comps = compute_all_forces(x, Dj, idx_i, idx_j, kx, ky, kz, ewself,
                                              recip_ef=recip_ef)
        if ncut is not None:
            comps = dict(comps); comps['ncut'] = ncut
        if slab_disp is not None:
            with jax.named_scope('gomd_slab_disp'):
                e_d, f_d = slab_disp['energy_force'](x)
            pe = pe + e_d
            f = f + f_d
            comps = dict(comps); comps['edisp'] = e_d
        if cpm_out is not None:
            q_e, e_x, f_x, ctx = cpm_out
            pe = pe + e_x
            f = f + f_x
            nlo = cpm['n_lower']
            comps = dict(comps); comps['qlow'] = jnp.sum(q_e[:nlo]); comps['qup'] = jnp.sum(q_e[nlo:])
            comps['ncross'] = ctx['ncross']
            comps['q_e'] = q_e
            comps['psi_scale'] = jnp.asarray(ps, x.dtype)
            if damp_out is not None:
                comps.update(damp_out)
            elif damped:                  # step 0 of a damped run: the exact solve
                z0 = jnp.zeros((), x.dtype)
                dv0 = ps * (cpm['psi_j'][-1] - cpm['psi_j'][0]) / _KV
                # exact solution: A q + phi_ext - s Psi = const, so phi_ext = s Psi - A q up
                # to a constant, which the work term (sum dq = 0) does not see
                phi_ext0 = ps * cpm['psi_j'] - cpm["potential_q"](dict(ctx, b=jnp.zeros(
                    (q_e.shape[0],), x.dtype)), q_e)
                comps.update({'dWq': z0, 'dv_el': jnp.asarray(dv0, x.dtype), 'phi_rms': z0,
                              'phi_ext': phi_ext0})
            if layer_id is not None:
                comps['qlayer'] = jax.ops.segment_sum(q_e, layer_id, num_segments=int(cpm_nlayer))
        mu_out = None
        if joint is not None:
            mu_out, niter_c, e_pol_c, G_c = joint
            with jax.named_scope('gomd_pol_forces'):
                f_pol = pol_parts['forces'](x, mu_out, G_c, idx_i, idx_j, rt)
                g_ed = jax.grad(lambda y: cpm['edip_energy_real'](y, ctx, q_e, mu_out))(x)
                f_pol = f_pol - COULOMB_CPM * g_ed
            pe = pe + e_pol_c
            f = f + f_pol
            comps = dict(comps); comps['epol'] = e_pol_c; comps['scf_it'] = niter_c
            if pol_parts.get('lp_damping'):
                comps['nlp'] = pol_parts['lp_count'](idx_i, idx_j)
        elif has_pol:
            e_pol, f_pol, mu_out, pstats = polarization_fn(x, idx_i, idx_j, mu_init, rt)
            pe = pe + e_pol
            f = f + f_pol
            comps = dict(comps); comps['epol'] = e_pol; comps['scf_it'] = pstats['niter']
            if 'nlp' in pstats:
                comps['nlp'] = pstats['nlp']
        if has_dummy:
            with jax.named_scope('gomd_lp_forces'):
                f = dummy_force_redistribution(f, x, jik, adummy, bdummy, cdummy, box, nat)
        return x, pe, f, comps, mu_out

    def rebuild(x):
        return build_neighbor_ondevice_count(x, box, rlist2, excl_flat,
                                             nat=nat, capacity=capacity, skip=frozen)

    def count_within(x, idx_i, idx_j):
        return count_pairs_within(x, idx_i, idx_j, box, rcut2)

    def init_carry(S, x_built, idx_i, idx_j, count, mu, pe, f, q_e=None, phi_ext=None):
        """Scan carry. x_built: positions the pairs (idx_i, idx_j) were built at;
        count: the pair count that build returned; mu: dipole history
        (mu1, mu2, mu3), zeros for a classical force field; q_e, phi_ext: the
        step-0 comps['q_e'] and comps['phi_ext'] (needed with cpm_rate < 1)."""
        if damped and (q_e is None or phi_ext is None):
            raise ValueError('cpm_rate < 1: init_carry needs the step-0 q_e and phi_ext')
        count = jnp.asarray(count, dtype=jnp.int64)
        nb = {'nbuild': jnp.zeros((), jnp.int32),       # rebuilds inside the scan
              'nextra': jnp.zeros((), jnp.int32),       # ... triggered by drift alone
              'overflow': jnp.zeros((), jnp.int32),     # rebuilds with count > capacity
              'missed': jnp.zeros((), jnp.int64),       # max pairs in rcut missing from a stale list
              'count_last': count,
              'count_max': count,
              'disp2_peak': jnp.zeros((), x_built.dtype)}   # max squared drift before a rebuild
        carry = {'S': S, 'idx_i': idx_i, 'idx_j': idx_j, 'x_nb': x_built, 'nb': nb,
                 'mu': mu, 'pe': pe, 'fphys': f}
        if damped:
            carry['q_e'] = jnp.asarray(q_e, x_built.dtype)
            carry['phi_ext'] = jnp.asarray(phi_ext, x_built.dtype)
        if poisson is not None:
            carry['pois'] = {'q': jnp.zeros((p_nbin,), x_built.dtype),
                             'p': jnp.zeros((p_nbin,), x_built.dtype),
                             'qe': jnp.zeros((n_e_cpm,), x_built.dtype),
                             'n': jnp.zeros((), jnp.int32)}
            if dens:
                carry['pois']['nt'] = jnp.zeros((d_ng, p_nbin), x_built.dtype)
                carry['pois']['ns'] = jnp.zeros((d_nsp, p_nbin), x_built.dtype)
        return carry

    def _pois_add(pois, x, q_e, mu):
        """One Poisson sample: point charges and induced mu_z assigned to the z bins
        linearly (cloud-in-cell between the two nearest bin centres, which keeps
        each charge's first moment, so the potential drop is not biased by the
        bin width), electrode charges per site (their Gaussian marginals are added
        on the host)."""
        u = x[:, 2] / p_dz - 0.5                                     # bin centres at (k + 1/2) dz
        k0 = jnp.floor(u)
        w1 = u - k0
        k0 = k0.astype(jnp.int32)
        k1 = k0 + 1
        k0 = jnp.where((k0 >= 0) & (k0 < p_nbin), k0, p_nbin)        # out of range: dropped
        k1 = jnp.where((k1 >= 0) & (k1 < p_nbin), k1, p_nbin)

        def cic(v):
            return (jnp.zeros((p_nbin,), x.dtype).at[k0].add(v * (1.0 - w1), mode='drop')
                    .at[k1].add(v * w1, mode='drop'))
        new = {'q': pois['q'] + cic(q_pt), 'qe': pois['qe'] + q_e, 'n': pois['n'] + 1}
        new['p'] = pois['p'] + cic(mu[:, 2]) if mu is not None else pois['p']
        if dens:
            # site counts per group: rows d_grp, the same linear weights
            g = jnp.where(d_grp >= 0, d_grp, d_ng)
            nt = (jnp.zeros((d_ng + 1, p_nbin + 1), x.dtype).at[g, k0].add(1.0 - w1)
                  .at[g, k1].add(w1))[:d_ng, :p_nbin]
            # molecular centres of mass (z only: the slab does not wrap in z)
            mseg = jnp.where(d_mol >= 0, d_mol, d_nmol)
            zc = jax.ops.segment_sum(d_mass * x[:, 2], mseg, num_segments=d_nmol + 1)[:d_nmol] / d_mtot
            uc = zc / p_dz - 0.5
            c0 = jnp.floor(uc); cw = uc - c0
            c0 = c0.astype(jnp.int32); c1 = c0 + 1
            c0 = jnp.where((c0 >= 0) & (c0 < p_nbin), c0, p_nbin)
            c1 = jnp.where((c1 >= 0) & (c1 < p_nbin), c1, p_nbin)
            ns = (jnp.zeros((d_nsp, p_nbin + 1), x.dtype).at[d_msp, c0].add(1.0 - cw)
                  .at[d_msp, c1].add(cw))[:, :p_nbin]
            new['nt'] = pois['nt'] + nt
            new['ns'] = pois['ns'] + ns
        return new

    def _half_kick(v, f):
        return jnp.where(nd, v + (0.5 * dt * rmass)[:, None] * f, v)

    def _drift(x, v):
        x_new = jnp.where(nd, x + dt * VSCALE * v, x)
        return x_new - box * jnp.floor(x_new / box)

    def _wrap(x):
        return x - box * jnp.floor(x / box)

    def pre_force(S):
        x, v, f, nhc = S['x'], S['v'], S['f'], S['nhc']
        if nvt:
            v, nhc = nhc_mod.nhc_half(v, mass, nd, nhc, nhc_params)
        v = _half_kick(v, f)
        x_old = x
        x = _drift(x, v)
        if do_shake:
            # reference velocity_verlet_step: SHAKE(new x, bond vectors from the
            # pre-drift x); a no-op once the trajectory is on the constraints.
            x, _, _ = shake_constrain(
                x, x_old, con['con_i'], con['con_j'], con['d2'], con['massred'],
                massinv, box, nat, con['tol'], shake_max_iter)
            x = jnp.where(nd, _wrap(x), x)
        return dict(S, x=x, v=v, nhc=nhc)

    def post_force(S, x, pe, f):
        """x: positions the force was evaluated at (lone-pair sites placed)."""
        v, nhc = S['v'], S['nhc']
        if do_shake:
            # SHAKE reference position is the post-drift x, NOT the pre-drift one.
            x_ref = x
            x2 = jnp.where(nd, x + VSCALE*dt*v + VSCALE*dt*dt*f*rmass[:, None], x)
            x2 = x2 - box * jnp.floor(x2 / box)
            x2c, sigma, niter = shake_constrain(
                x2, x_ref, con['con_i'], con['con_j'], con['d2'], con['massred'],
                massinv, box, nat, con['tol'], shake_max_iter)
            diff = _mi(x2c - x_ref, box)
            denom = UNIT * VSCALE * dt * dt
            f = jnp.where(nd, (diff - VSCALE*dt*v) * mass[:, None] / denom, 0.0)

        v = _half_kick(v, f)

        if nvt:
            v, nhc = nhc_mod.nhc_half(v, mass, nd, nhc, nhc_params)
            if not has_frozen:
                v = nhc_mod.remove_com_velocity(v, mass, nd, natreal)

        vr = jnp.where(nd, v, 0.0)
        ke = 0.5 * jnp.sum(mass[:, None] * vr * vr) / (4184.0 * 1000.0)
        hext = pe + ke
        if nvt:
            hext = hext + nhc_mod.nhc_energy(nhc, nhc_params)
        out = {'pe': pe, 'ke': ke, 'hext': hext}
        return dict(S, x=x, v=v, f=f, nhc=nhc, step=S['step'] + 1), out

    def _maybe_rebuild(need, x_now, ii_old, jj_old, x_old, nb, on_drift):
        """lax.cond rebuild at x_now; returns (idx_i, idx_j, x_nb, nb)."""
        def _build(_):
            ii, jj, cnt = rebuild(x_now)
            missed = count_within(x_now, ii, jj) - count_within(x_now, ii_old, jj_old)
            # an overflowed fresh list is truncated: its count says nothing
            missed = jnp.where(cnt > capacity, jnp.zeros((), jnp.int64), missed)
            return ii, jj, cnt, missed, x_now

        def _keep(_):
            return ii_old, jj_old, nb['count_last'], jnp.zeros((), jnp.int64), x_old

        ii, jj, cnt, missed, x_nb = jax.lax.cond(need, _build, _keep, None)
        n = need.astype(jnp.int32)
        nb = dict(nb,
                  nbuild=nb['nbuild'] + n,
                  nextra=nb['nextra'] + (n if on_drift else jnp.zeros((), jnp.int32)),
                  overflow=nb['overflow'] + (need & (cnt > capacity)).astype(jnp.int32),
                  missed=jnp.maximum(nb['missed'], missed),
                  count_last=cnt,
                  count_max=jnp.maximum(nb['count_max'], cnt))
        return ii, jj, x_nb, nb

    def scan_body(carry, _):
        S = carry['S']
        nb = carry['nb']
        idx_i, idx_j, x_nb = carry['idx_i'], carry['idx_j'], carry['x_nb']
        mu1, mu2, mu3 = carry['mu']

        # --- (a) scheduled rebuild, at the start of the step (as before) ---
        if rebuild_every > 0:
            with jax.named_scope('gomd_nb_rebuild'):
                need = (S['step'] % rebuild_every) == 0
                idx_i, idx_j, x_nb, nb = _maybe_rebuild(need, S['x'], idx_i, idx_j, x_nb, nb, False)

        with jax.named_scope('gomd_pre_force'):
            S = pre_force(S)

        # --- (b) drift rebuild, at exactly the positions the force sees ---
        with jax.named_scope('gomd_nb_rebuild'):
            x_f = place_dummies(S['x'])
            dvec = _mi(x_f - x_nb, box)
            disp2 = jnp.max(jnp.sum(dvec * dvec, axis=1))
            nb = dict(nb, disp2_peak=jnp.maximum(nb['disp2_peak'], disp2))
            if drift_rebuild:
                idx_i, idx_j, x_nb, nb = _maybe_rebuild(disp2 > trig2, x_f, idx_i, idx_j, x_nb,
                                                        nb, True)
        need = nb['nbuild'] > carry['nb']['nbuild']

        # S['step'] is the number of the step being taken (1, 2, ...): the force
        # below is at t = step * dt
        n_step = S['step']
        psi_scale = None
        if cpm is not None and ramp_steps > 0:
            psi_scale = jnp.minimum(1.0, n_step.astype(jnp.float64) / ramp_steps)
        mu_new = None
        q_prev = carry['q_e'] if damped else None
        p_prev = carry['phi_ext'] if damped else None
        if has_pol:
            mu_pred = 3.0 * (mu1 - mu2) + mu3 if use_aspc else None
            x, pe, f, comps, mu_new = force_fn(S['x'], idx_i, idx_j, mu_pred, psi_scale, q_prev,
                                               mu_pred if use_aspc else mu1, p_prev)
            mu3 = mu2; mu2 = mu1; mu1 = mu_new
            scf_it = comps['scf_it']
        else:
            x, pe, f, comps, _ = force_fn(S['x'], idx_i, idx_j, None, psi_scale, q_prev, None, p_prev)
            scf_it = jnp.zeros((), jnp.int32)
        with jax.named_scope('gomd_post_force'):
            S, out = post_force(S, x, pe, f)
        out = dict(out, scf_it=scf_it, rebuilt=need,
                   ncut=comps.get('ncut', jnp.zeros((), jnp.int64)))
        if 'nlp' in comps:
            out['nlp'] = comps['nlp']
        if cpm is not None:
            out = dict(out, qlow=comps['qlow'], qup=comps['qup'], ncross=comps['ncross'],
                       psi_scale=comps['psi_scale'])
            if layer_id is not None:
                out['qlayer'] = comps['qlayer']
            if damped:
                out.update(dWq=comps['dWq'], dv_el=comps['dv_el'], phi_rms=comps['phi_rms'])
        if slab_disp is not None:
            out['edisp'] = comps['edisp']
        new_carry = {'S': S, 'idx_i': idx_i, 'idx_j': idx_j, 'x_nb': x_nb, 'nb': nb,
                     'mu': (mu1, mu2, mu3), 'pe': pe, 'fphys': f}
        if damped:
            new_carry['q_e'] = comps['q_e']
            new_carry['phi_ext'] = comps['phi_ext']
        if poisson is not None:
            with jax.named_scope('gomd_poisson'):
                take = (n_step >= p_start) & (n_step % p_every == 0)
                q_e = comps['q_e']
                new_carry['pois'] = jax.lax.cond(
                    take, lambda p: _pois_add(p, x, q_e, mu_new), lambda p: p, carry['pois'])
        return new_carry, out

    return {'force_fn': force_fn, 'place_dummies': place_dummies,
            'rebuild': rebuild, 'count_within': count_within,
            'compact': compact if cut_capacity else None,
            'cut_capacity': int(cut_capacity) if cut_capacity else None,
            'pre_force': pre_force, 'post_force': post_force,
            'scan_body': scan_body, 'init_carry': init_carry,
            'nb_trigger': nb_trigger}


def make_runner(scan_body):
    """jit'd fixed-length runner: run(carry, nsteps) -> (carry, per-step outputs).

    nsteps is static, so each distinct chunk length compiles once.
    """
    @partial(jax.jit, static_argnames=('nsteps',))
    def run(carry, nsteps):
        return jax.lax.scan(scan_body, carry, None, length=nsteps)
    return run
