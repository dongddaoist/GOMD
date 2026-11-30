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
(xlogs, vlogs, glogs). With dynamic_box it also holds 'box'.

NPT (task 4, make_md_step(barostat=...)): a C-rescale move drawn at the end of a
coupling step is applied in the next step between pre_force (drift + SHAKE) and
the force evaluation, so the forces belong to the scaled positions.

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
import numpy as np
import jax
import jax.numpy as jnp
from functools import partial

from .forces.all_forces import compute_all_forces
from .forces.dummy import update_dummy_coords, dummy_force_redistribution
from .constraints.shake import shake_constrain
from .forces.neighbor_ondevice import (build_neighbor_ondevice_count, count_pairs_within,
                                       compact_pairs, round_capacity, PAIR_STRIDE)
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
                 cpm_rate=1.0, slab_disp=None, dynamic_box=False, disp_tail=None,
                 virial=None, pressure_every=0, pressure_atomic=False, pressure_diag=True,
                 barostat=None, baro_nb_bound=True, pair_stride=PAIR_STRIDE):
    """Build the step pieces.

    baro_nb_bound: keep the compression term of the NPT drift trigger (below). False
        only for tests (gomd/tests/check_barostat.py shows the pairs it then misses).

    barostat (task 4, N2): isotropic stochastic cell rescaling (barostat.make_crescale),
        NPT = this barostat + the Nose-Hoover chain. Needs dynamic_box, the virial,
        the thermostat and the drift-triggered neighbor rebuild. Every
        barostat['every'] steps, at the end of the step, the trace of the molecular
        virial gives P_int and the move d eps; the move is applied in the next step
        after the drift and before the force evaluation (virial 'scale': molecular
        centres of mass and the box by alpha = exp(d eps / 3), centre-of-mass
        velocities by 1 / alpha), and the neighbor-list build positions are scaled
        with it. carry['baro'] holds the pending move, the cumulative scaling since
        the last neighbor build and the energy the moves put in. Per-step outputs:
        'vol', 'box', 'p_int' (G,) (P_g at the coupling steps, else 0) and, with
        barostat['check'], 'hnpt' = H_ext + P0 V - (energy put in by the moves).
        Neighbor trigger: compression since the last build brings pairs closer by up
        to (1 - alpha_cum) rlist, so the drift trigger is lowered by
        (1 - alpha_cum) rlist / 2 (and the list is rebuilt once that reaches zero).
        N3: barostat['groups'] (G, 3) couples groups of axes (semi-isotropic,
        anisotropic, fixed axes; barostat.coupling_groups): the virial is evaluated
        along each group (one tangent each), each group moves with its own d eps_g,
        its axes scale by exp(d eps_g / n_g), and alpha_cum is per axis (the smallest
        bounds the trigger). One group [[1, 1, 1]] is the isotropic N2 barostat.

    disp_tail (task 4, N1): the bulk dispersion tail correction
        (virial.dispersion_tail); its energy E_tail(V) is added to the potential
        energy of every force evaluation, comps['etail'].
    virial, pressure_every, pressure_atomic (task 4, N1): with virial
        (virial.make_virial) and pressure_every > 0, every step whose number is a
        multiple of pressure_every evaluates the molecular virial per component
        (ncomp, 3) and the molecular kinetic tensor diagonal (3,) at the end of
        the step (positions, velocities and dipoles of the new state); the
        per-step output out['press'] carries them (zeros on other steps).
        pressure_atomic adds the atomic virial, the atomic kinetic tensor and the
        SHAKE constraint virial (S['f'] - the physical force) for checks.

    dynamic_box (task 4, N0): keep the box in the scan state, S['box'] (3,), and
        pass it to every stage that uses it (minimum image, wrapping, lone-pair
        placement, SHAKE, the neighbor list, the classical forces, the shared
        k-space pass and the polarization), instead of the box fixed at build
        time. The barostat (N2) changes S['box']. Bulk runs only: refused with
        electrodes, constant potential, slab dispersion, Poisson output and a slab
        k-space pass (their setup bakes the box in). The stages' functions take an
        optional box argument (None: the fixed box, as before). The bulk PME pass
        takes the traced box too (N3: its influence function and grid scaling are
        recomputed from it; the grid sizes stay).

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
    pair_stride: slot order of the compacted list (forces.neighbor_ondevice.
        compact_pairs): 32 (default since 2026-11-29) deals it over 32 blocks so
        a warp's scatters go to different atoms; 1 keeps the i-sorted list order.
        cut_capacity is rounded up to a multiple of it (parts['cut_capacity']).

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
    dynamic_box = bool(dynamic_box)
    if dynamic_box:
        bad = [n for n, v in (('electrodes', has_frozen), ('constant potential', cpm is not None),
                              ('slab dispersion', slab_disp is not None),
                              ('Poisson output', poisson is not None)) if v]
        if recip is not None and recip.get('slab'):
            bad.append('the slab k-space pass')
        if bad:
            raise ValueError('dynamic_box (a box that can change) is for bulk runs only; not with '
                             + ', '.join(bad))
    pressure_every = int(pressure_every or 0)
    if pressure_every > 0:
        if virial is None:
            raise ValueError('pressure_every needs the virial (virial.make_virial)')
        bad = [n for n, v in (('electrodes', has_frozen), ('constant potential', cpm is not None),
                              ('slab dispersion', slab_disp is not None)) if v]
        if bad:
            raise ValueError('the pressure is for bulk runs only; not with ' + ', '.join(bad))
    if disp_tail is not None and (has_frozen or slab_disp is not None):
        raise ValueError('the bulk dispersion tail correction is not for electrode or slab runs')
    baro_on = barostat is not None
    baro_check = False
    if baro_on:
        if not dynamic_box:
            raise ValueError('the barostat needs dynamic_box (the box in the step state)')
        if virial is None:
            raise ValueError('the barostat needs the virial (virial.make_virial)')
        if not nvt:
            raise ValueError('the barostat needs the thermostat (NPT = Nose-Hoover chain + C-rescale)')
        if not drift_rebuild:
            raise ValueError('the barostat needs the drift-triggered neighbor rebuild')
        if 'scale' not in virial:
            raise ValueError('the virial bundle has no molecular scaling (virial.make_virial)')
        baro_every = int(barostat['every'])
        baro_step0 = int(barostat.get('step0', 0))      # coupling steps counted from t = 0
        baro_check = bool(barostat.get('check', False))
        baro_P0 = float(barostat['P0'])
        rlist_half = 0.5 * float(rlist2) ** 0.5 if baro_nb_bound else 0.0
        # groups of axes (N3): (G, 3) 0/1 rows; one group [[1,1,1]] = isotropic (N2)
        baro_groups = np.asarray(barostat.get('groups', np.ones((1, 3))), float)
        baro_ng = baro_groups.sum(axis=1)
        baro_G = int(baro_groups.shape[0])
        Gj = jnp.asarray(baro_groups)
        ngj = jnp.asarray(baro_ng)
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

    def _b(b):
        """The box to use: a traced one (dynamic_box) or the fixed one."""
        return box if b is None else b

    def place_dummies(x, b=None):
        if has_dummy:
            x = update_dummy_coords(x, jik, adummy, bdummy, cdummy, _b(b), nat)
        return x

    rcm2 = (float(Dj['rcut']) + float(cut_margin)) ** 2
    pair_stride = max(int(pair_stride), 1)
    if cut_capacity:
        cut_capacity = round_capacity(cut_capacity, pair_stride)

    def compact(x, idx_i, idx_j, b=None):
        return compact_pairs(x, idx_i, idx_j, _b(b), rcm2, int(cut_capacity), stride=pair_stride)

    # jax.named_scope labels (gomd_*) cost nothing at run time; they name the
    # step's blocks in profiler traces (gomd/tests/trace_step.py)
    def force_fn(x, idx_i, idx_j, mu_init=None, psi_scale=None, q_prev=None, mu_ref=None,
                 phi_prev=None, box_now=None):
        """q_prev: last step's electrode charges (damped mode; None = exact solve,
        as at step 0); mu_ref: dipoles for the damped charges' target (default
        mu_init); phi_prev: last step's comps['phi_ext'] for the work term (None:
        this configuration's, i.e. the update work at fixed positions with the
        dipoles held). box_now: the current box with dynamic_box (None: the
        fixed box)."""
        ps = 1.0 if psi_scale is None else psi_scale
        damp_out = None
        bkw = {} if box_now is None else {'box': box_now}
        with jax.named_scope('gomd_lp_place'):
            x = place_dummies(x, box_now)
        ncut = None
        if cut_capacity:
            with jax.named_scope('gomd_compact'):
                idx_i, idx_j, ncut = compact(x, idx_i, idx_j, box_now)
        rt = recip_ef = None
        cpm_out = joint = None
        if recip is not None:
            with jax.named_scope('gomd_kspace'):
                rt = recip['tables'](x, **bkw)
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
                                              recip_ef=recip_ef, **bkw)
        if ncut is not None:
            comps = dict(comps); comps['ncut'] = ncut
        if slab_disp is not None:
            with jax.named_scope('gomd_slab_disp'):
                e_d, f_d = slab_disp['energy_force'](x)
            pe = pe + e_d
            f = f + f_d
            comps = dict(comps); comps['edisp'] = e_d
        if disp_tail is not None:
            b_ = _b(box_now)
            e_t = disp_tail['energy'](b_[0] * b_[1] * b_[2])
            pe = pe + e_t
            comps = dict(comps); comps['etail'] = e_t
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
            e_pol, f_pol, mu_out, pstats = polarization_fn(x, idx_i, idx_j, mu_init, rt, **bkw)
            pe = pe + e_pol
            f = f + f_pol
            comps = dict(comps); comps['epol'] = e_pol; comps['scf_it'] = pstats['niter']
            if 'nlp' in pstats:
                comps['nlp'] = pstats['nlp']
        if has_dummy:
            with jax.named_scope('gomd_lp_forces'):
                f = dummy_force_redistribution(f, x, jik, adummy, bdummy, cdummy, _b(box_now), nat)
        return x, pe, f, comps, mu_out

    def rebuild(x, b=None):
        return build_neighbor_ondevice_count(x, _b(b), rlist2, excl_flat,
                                             nat=nat, capacity=capacity, skip=frozen)

    def count_within(x, idx_i, idx_j, b=None):
        return count_pairs_within(x, idx_i, idx_j, _b(b), rcut2)

    def init_carry(S, x_built, idx_i, idx_j, count, mu, pe, f, q_e=None, phi_ext=None):
        """Scan carry. x_built: positions the pairs (idx_i, idx_j) were built at;
        count: the pair count that build returned; mu: dipole history
        (mu1, mu2, mu3), zeros for a classical force field; q_e, phi_ext: the
        step-0 comps['q_e'] and comps['phi_ext'] (needed with cpm_rate < 1)."""
        if damped and (q_e is None or phi_ext is None):
            raise ValueError('cpm_rate < 1: init_carry needs the step-0 q_e and phi_ext')
        if dynamic_box and 'box' not in S:
            S = dict(S, box=jnp.asarray(box, dtype=jnp.float64))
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
        if baro_on:
            z = jnp.zeros((), jnp.float64)
            carry['baro'] = {'pend': jnp.zeros((), bool),         # a move waits for the next step
                             'alpha': jnp.ones((3,), jnp.float64),  # its scale factor per axis
                             'dlt': jnp.zeros((baro_G,), jnp.float64),  # its d eps_g per group
                             'upend': z,                     # -sum_g W_g,before d eps_g / (2 n_g)
                             'heat': z,                      # energy the moves put in
                             'nbs': jnp.ones((3,), jnp.float64)}    # scaling since the nb build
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

    def _drift(x, v, b):
        x_new = jnp.where(nd, x + dt * VSCALE * v, x)
        return x_new - b * jnp.floor(x_new / b)

    def _wrap(x, b):
        return x - b * jnp.floor(x / b)

    def _sbox(S):
        """The box of state S: S['box'] with dynamic_box, else the fixed box."""
        return S['box'] if dynamic_box else box

    pressure_terms = None
    if virial is not None:
        ncomp_v = len(virial['names'])

        def _vir_terms(c, diag, atomic):
            S = c['S']; b = _sbox(S); x = S['x']
            mu = c['mu'][0] if has_pol else None
            if diag:
                W = virial['virial'](x, b, mu, c['idx_i'], c['idx_j'], 'molecular')
            else:
                # the trace only (one tangent), spread evenly over the three axes
                W = jnp.repeat(virial['virial'](x, b, mu, c['idx_i'], c['idx_j'], 'molecular',
                                                diag=False)[:, None] / 3.0, 3, axis=1)
            res = {'W': W, 'K': virial['kinetic'](S['v'], 'molecular')}
            if pressure_atomic:
                z3 = jnp.zeros((3,), jnp.float64)
                if atomic:
                    res['W_at'] = virial['virial'](x, b, mu, c['idx_i'], c['idx_j'], 'atomic')
                    res['K_at'] = virial['kinetic'](S['v'], 'atomic')
                    res['Wc'] = virial['constraint_virial'](x, b, jnp.where(nd, S['f'] - c['fphys'], 0.0))
                else:
                    res.update(W_at=jnp.zeros((ncomp_v, 3), jnp.float64), K_at=z3, Wc=z3)
            return res

        def pressure_terms(c):
            """Diagonal virial per component (ncomp, 3) and kinetic tensor (3,) of the
            state in carry c (molecular; with pressure_atomic also the atomic ones and
            the SHAKE constraint virial). kcal/mol."""
            return _vir_terms(c, pressure_diag, True)

        def _press_zero(c):
            z3 = jnp.zeros((3,), jnp.float64)
            res = {'W': jnp.zeros((ncomp_v, 3), jnp.float64), 'K': z3}
            if pressure_atomic:
                res.update(W_at=jnp.zeros((ncomp_v, 3), jnp.float64), K_at=z3, Wc=z3)
            return res

    if baro_on:
        # the barostat's virial evaluations (lax.switch branches with one structure):
        # 'Wg' (G,) the molecular virial along each group of axes, 'K' (3,), and the
        # pressure-output fields of pressure_terms (zeros unless that branch runs)
        def _b_zero(c):
            return dict(_press_zero(c), Wg=jnp.zeros((baro_G,), jnp.float64))

        def _b_group(c):
            """One forward-mode tangent per group (one for isotropic coupling)."""
            S = c['S']
            mu = c['mu'][0] if has_pol else None
            Wg = virial['virial'](S['x'], S['box'], mu, c['idx_i'], c['idx_j'], 'molecular',
                                  dirs=Gj)
            return dict(_press_zero(c), K=virial['kinetic'](S['v'], 'molecular'), Wg=jnp.sum(Wg, axis=0))

        def _b_diag(c):
            """A pressure-output step: the diagonal virial, which also gives the groups'."""
            r = _vir_terms(c, True, True)
            return dict(r, Wg=Gj @ jnp.sum(r['W'], axis=0))

    if baro_on:
        def _move(S, x_nb, baro):
            """Apply the pending barostat move (lax.cond on baro['pend'])."""
            def _do(ops):
                S, x_nb, baro = ops
                a = baro['alpha']
                b0 = S['box']
                x2, v2, b2 = virial['scale'](S['x'], S['v'], b0, a)
                V0 = b0[0] * b0[1] * b0[2]
                V1 = b2[0] * b2[1] * b2[2]
                dK = 0.5 * (jnp.sum(virial['kinetic'](v2)) - jnp.sum(virial['kinetic'](S['v'])))
                dq = dK + baro_P0 * (V1 - V0)
                if disp_tail is not None:
                    dq = dq + disp_tail['energy'](V1) - disp_tail['energy'](V0)
                baro = dict(baro, pend=jnp.zeros((), bool), alpha=jnp.ones((3,), jnp.float64),
                            heat=baro['heat'] + dq, nbs=baro['nbs'] * a)
                # the build positions scale affinely with the box: minimum-image pair
                # vectors of the old list scale exactly by a, axis by axis
                return dict(S, x=x2, v=v2, box=b2), x_nb * a, baro
            return jax.lax.cond(baro['pend'], _do, lambda ops: ops, (S, x_nb, baro))

    def pre_force(S):
        x, v, f, nhc = S['x'], S['v'], S['f'], S['nhc']
        b = _sbox(S)
        if nvt:
            v, nhc = nhc_mod.nhc_half(v, mass, nd, nhc, nhc_params)
        v = _half_kick(v, f)
        x_old = x
        x = _drift(x, v, b)
        if do_shake:
            # reference velocity_verlet_step: SHAKE(new x, bond vectors from the
            # pre-drift x); a no-op once the trajectory is on the constraints.
            x, _, _ = shake_constrain(
                x, x_old, con['con_i'], con['con_j'], con['d2'], con['massred'],
                massinv, b, nat, con['tol'], shake_max_iter)
            x = jnp.where(nd, _wrap(x, b), x)
        return dict(S, x=x, v=v, nhc=nhc)

    def post_force(S, x, pe, f):
        """x: positions the force was evaluated at (lone-pair sites placed)."""
        v, nhc = S['v'], S['nhc']
        b = _sbox(S)
        if do_shake:
            # SHAKE reference position is the post-drift x, NOT the pre-drift one.
            x_ref = x
            x2 = jnp.where(nd, x + VSCALE*dt*v + VSCALE*dt*dt*f*rmass[:, None], x)
            x2 = x2 - b * jnp.floor(x2 / b)
            x2c, sigma, niter = shake_constrain(
                x2, x_ref, con['con_i'], con['con_j'], con['d2'], con['massred'],
                massinv, b, nat, con['tol'], shake_max_iter)
            diff = _mi(x2c - x_ref, b)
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

    def _maybe_rebuild(need, x_now, ii_old, jj_old, x_old, nb, on_drift, b=None):
        """lax.cond rebuild at x_now; returns (idx_i, idx_j, x_nb, nb)."""
        def _build(_):
            ii, jj, cnt = rebuild(x_now, b)
            missed = count_within(x_now, ii, jj, b) - count_within(x_now, ii_old, jj_old, b)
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

        # the traced box (dynamic_box) or None (the fixed one)
        bnow = S['box'] if dynamic_box else None
        baro = carry['baro'] if baro_on else None

        # --- (a) scheduled rebuild, at the start of the step (as before) ---
        if rebuild_every > 0:
            with jax.named_scope('gomd_nb_rebuild'):
                need = (S['step'] % rebuild_every) == 0
                idx_i, idx_j, x_nb, nb = _maybe_rebuild(need, S['x'], idx_i, idx_j, x_nb, nb, False,
                                                        bnow)
                if baro_on:
                    baro = dict(baro, nbs=jnp.where(need, 1.0, baro['nbs']))

        with jax.named_scope('gomd_pre_force'):
            S = pre_force(S)

        # --- barostat move drawn at the last coupling step (after the drift, before
        # the force: the force belongs to the scaled positions) ---
        moved = None
        if baro_on:
            with jax.named_scope('gomd_barostat_move'):
                moved = baro['pend']
                S, x_nb, baro = _move(S, x_nb, baro)
            bnow = S['box']

        # --- (b) drift rebuild, at exactly the positions the force sees ---
        with jax.named_scope('gomd_nb_rebuild'):
            x_f = place_dummies(S['x'], bnow)
            dvec = _mi(x_f - x_nb, _b(bnow))
            disp2 = jnp.max(jnp.sum(dvec * dvec, axis=1))
            nb = dict(nb, disp2_peak=jnp.maximum(nb['disp2_peak'], disp2))
            if drift_rebuild:
                if baro_on:
                    # compression since the build brings listed-out pairs in by up to
                    # (1 - alpha_cum) rlist: lower the per-site trigger by half of that
                    # (anisotropic: the most compressed axis bounds every pair)
                    trig = nb_trigger - jnp.maximum(0.0, 1.0 - jnp.min(baro['nbs'])) * rlist_half
                    need_d = (disp2 > trig * trig) | (trig <= 0.0)
                else:
                    need_d = disp2 > trig2
                idx_i, idx_j, x_nb, nb = _maybe_rebuild(need_d, x_f, idx_i, idx_j, x_nb,
                                                        nb, True, bnow)
                if baro_on:
                    baro = dict(baro, nbs=jnp.where(need_d, 1.0, baro['nbs']))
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
                                               mu_pred if use_aspc else mu1, p_prev, bnow)
            mu3 = mu2; mu2 = mu1; mu1 = mu_new
            scf_it = comps['scf_it']
        else:
            x, pe, f, comps, _ = force_fn(S['x'], idx_i, idx_j, None, psi_scale, q_prev, None, p_prev,
                                          bnow)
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
        if pressure_every > 0 and not baro_on:
            with jax.named_scope('gomd_pressure'):
                take = (n_step % pressure_every) == 0
                out['press'] = jax.lax.cond(take, pressure_terms, _press_zero, new_carry)
        if baro_on:
            with jax.named_scope('gomd_barostat'):
                take_c = ((n_step + baro_step0) % baro_every) == 0
                # one virial evaluation at the end of the step: the diagonal one on
                # pressure-output steps (it also gives the groups'), else one tangent per
                # group of axes on coupling steps and, with the check, after every move
                branches = [_b_zero, _b_group]
                k = jnp.where(take_c | (moved & baro_check), 1, 0)
                if pressure_every > 0:
                    branches.append(_b_diag)
                    k = jnp.where((n_step % pressure_every) == 0, 2, k)
                res = jax.lax.switch(k, branches, new_carry)
                Wg = res.pop('Wg')
                if pressure_every > 0:
                    out['press'] = res
                Kg = Gj @ res['K']
                b_ = S['box']
                V = b_[0] * b_[1] * b_[2]
                if baro_check:
                    # finish the trapezoid dU of the move applied in this step:
                    # dU = -sum_g (W_g,before + W_g,after) d eps_g / (2 n_g)
                    dU = baro['upend'] - jnp.sum(Wg * baro['dlt'] / ngj) / 2.0
                    baro = dict(baro, heat=baro['heat'] + jnp.where(moved, dU, 0.0))
                e_t = disp_tail['energy'](V) if disp_tail is not None else 0.0
                # P_g: the mean of P_aa over each group (tail: W_tail,aa = 2 E_tail)
                p_g = (Kg + Wg + ngj * 2.0 * e_t) / (ngj * V)
                dl = barostat['delta'](p_g, V, n_step)
                nxt = dict(baro, pend=jnp.ones((), bool), alpha=jnp.exp(Gj.T @ (dl / ngj)), dlt=dl,
                           upend=-jnp.sum(Wg * dl / ngj) / 2.0)
                baro = jax.tree_util.tree_map(lambda a_, b2: jnp.where(take_c, a_, b2), nxt, baro)
                new_carry['baro'] = baro
                out['p_int'] = jnp.where(take_c, p_g, 0.0)
                out['vol'] = V
                out['box'] = b_
                if baro_check:
                    out['hnpt'] = out['hext'] + baro_P0 * V - baro['heat']
        return new_carry, out

    return {'force_fn': force_fn, 'place_dummies': place_dummies,
            'rebuild': rebuild, 'count_within': count_within,
            'compact': compact if cut_capacity else None,
            'cut_capacity': int(cut_capacity) if cut_capacity else None, 'pair_stride': pair_stride,
            'pre_force': pre_force, 'post_force': post_force,
            'scan_body': scan_body, 'init_carry': init_carry,
            'nb_trigger': nb_trigger, 'pressure_terms': pressure_terms}


def make_runner(scan_body):
    """jit'd fixed-length runner: run(carry, nsteps) -> (carry, per-step outputs).

    nsteps is static, so each distinct chunk length compiles once.
    """
    @partial(jax.jit, static_argnames=('nsteps',))
    def run(carry, nsteps):
        return jax.lax.scan(scan_body, carry, None, length=nsteps)
    return run
