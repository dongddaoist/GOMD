"""
barostat.py — stochastic cell rescaling ("C-rescale") (task 4, N2: isotropic;
N3: semi-isotropic and anisotropic coupling of the orthorhombic box, fixed axes;
see make_crescale and coupling_groups).

Bernetti & Bussi, J. Chem. Phys. 153, 114107 (2020), Eq. 5, in eps = ln V (Ito):

    d eps = -(beta_T / tau_p) (P0 - P_int) dt + sqrt(2 kT beta_T / (V tau_p)) dW

P_int = (2 K_com + tr W_mol) / (3 V) + P_tail is the molecular pressure of N1
(gomd/virial.py): the instantaneous centre-of-mass kinetic energy, the trace of
the molecular virial at fixed induced dipoles, and the dispersion tail. A move
scales every molecular centre of mass by alpha = exp(d eps / 3) and divides the
centre-of-mass velocities by alpha (virial.make_virial 'scale'); the molecules stay
rigid. Holding the scaled centre-of-mass coordinates and momenta fixed, the
Jacobians of the two scalings cancel, and the stationary distribution is the NPT
one, rho(V) dV ~ exp(-(H + P0 V) / kT) dV. In the V form of the equation the drift
has a +kT/V term; changing variable to eps (Ito) cancels it, so Eq. 5 has none.

beta_T (the compressibility given) and tau_p set only how fast the volume relaxes
(relaxation time about tau_p beta_true / beta_T); the sampled ensemble does not
depend on them.

Discretization (the paper's Euler scheme, Sec. II.4, with the move inside the step):
every N_P steps (--pcouple-every), at the end of step n, d eps is drawn from P_int
of the state at step n (Euler-Maruyama over h = N_P dt). The move is applied in
step n + 1 after the drift and before the force evaluation, so the forces always
belong to the positions they kick (as in a leap-frog code, where the pressure of
step n scales the positions of step n + 1). The coupling steps are counted from
t = 0 (step0 + n a multiple of N_P, step0 the run clock in steps) and the noise of
the move drawn at step n is jax.random.fold_in(PRNGKey(seed), step0 + n): a run cut
into restart segments keeps one schedule and one sequence of numbers. A move drawn
at the last step of a run is not carried into the restart (one move skipped).

Conserved quantity (--barostat-check): H_npt = H_ext + P0 V - Q, where Q sums the
energy each move puts in, dK + dU + P0 dV. dK is exact (the centre-of-mass kinetic
energy scales by 1 / alpha^2), the tail part of dU is exact, and the rest of dU
comes from the trapezoid rule on the virial trace,
    dU = -(tr W_before + tr W_after) / 2 * d eps / 3,
with tr W_before from the drive at step n and tr W_after at the end of step n + 1
(the scaled positions with their converged dipoles): a second virial evaluation per
move. Its error is third order in d eps, plus a random part from tr W_before being
one step older than the positions it stands for. H_npt then changes only by the
integration error of the MD steps, like H_ext in NVT.
"""
from __future__ import annotations
import jax
import jax.numpy as jnp

from .thermostat import GASK_KCAL
from .virial import ATM_PER_KCAL_MOL_A3


def crescale_delta(P0, P_int, V, beta, tau, h, kT, R):
    """One Euler-Maruyama step of Eq. 5 over time h: d eps. P0, P_int in energy /
    volume, beta in volume / energy, kT in energy, tau and h in the same time unit,
    R a standard normal number."""
    return -(beta / tau) * (P0 - P_int) * h + jnp.sqrt(2.0 * kT * beta * h / (V * tau)) * R


COUPLINGS = ('isotropic', 'semiisotropic', 'anisotropic')


def coupling_groups(coupling='isotropic', fixed=''):
    """The barostat's groups of axes: (G, 3) 0/1 rows, one per independent volume
    variable, and their labels. isotropic: the free axes together; semiisotropic:
    x and y together, z alone; anisotropic: every free axis alone. fixed: the axes
    that keep their length ('z', 'xy', ...)."""
    import numpy as np
    if coupling not in COUPLINGS:
        raise ValueError(f'coupling {coupling!r}: one of {COUPLINGS}')
    fixed = ''.join(sorted(set(str(fixed or '').lower())))
    if any(c not in 'xyz' for c in fixed):
        raise ValueError(f'fixed axes {fixed!r}: give a subset of xyz')
    free = [a for a in range(3) if 'xyz'[a] not in fixed]
    if not free:
        raise ValueError('every axis is fixed: no volume to couple')
    if coupling == 'isotropic':
        sets = [free]
    elif coupling == 'anisotropic':
        sets = [[a] for a in free]
    else:
        if ('x' in fixed) != ('y' in fixed):
            raise ValueError('semiisotropic couples x and y together: fix both or neither')
        sets = [s for s in ([a for a in (0, 1) if a in free], [2] if 2 in free else []) if s]
    G = np.zeros((len(sets), 3))
    for g, s in enumerate(sets):
        G[g, s] = 1.0
    return G, [''.join('xyz'[a] for a in s) for s in sets]


def make_crescale(P0_atm, compressibility_atm, tau_ps, every, dt_fs, T, seed=0, step0=0,
                  check=False, coupling='isotropic', fixed=''):
    """C-rescale in GOMD units (kcal/mol, A^3, ps).

    P0_atm: target pressure (atm); compressibility_atm: beta_T (1/atm); tau_ps: tau_p;
    every: N_P, steps between moves; dt_fs: MD time step; T: temperature (the
    thermostat set point, K); seed, step0: the noise of the move drawn at step n is
    fold_in(PRNGKey(seed), step0 + n); check: evaluate the virial after each move for
    H_npt.

    coupling, fixed (task 4, N3): the groups of axes (coupling_groups). A group g of
    n_g axes scaled together has eps_g = sum_{a in g} ln L_a and
        d eps_g = -(n_g beta_T / 3 tau_p)(P0 - P_g) dt + sqrt(2 n_g kT beta_T / (3 V tau_p)) dW_g,
    P_g the mean of P_aa over the group. With one hydrostatic P0 the stationary
    distribution is exp(-(H + P0 V)/kT) on the flat measure of the free lengths, as
    for Eq. 5 (the derivation in the module docstring, per axis: the Jacobians of the
    scalings cancel and the Ito term cancels the kT/V term). n_g = 3 is Eq. 5; x y
    together and z alone are the paper's semi-isotropic Eqs. 9a and 9b (no surface
    tension). Each axis of group g scales by exp(d eps_g / n_g).

    Returns a dict: 'P0' (kcal/mol/A^3), 'beta' (A^3 mol/kcal), 'tau', 'h' (ps), 'kT',
    'every', 'check', 'groups' (G, 3), 'ng' (G,), 'labels', 'coupling', 'fixed',
    'delta': f(P_g (G,), V, n) -> d eps_g (G,) (traceable), 'desc'. For one group the
    noise is a scalar draw, as in N2."""
    import numpy as np
    every = int(every)
    if every < 1:
        raise ValueError('the barostat interval must be >= 1 step')
    if tau_ps <= 0 or compressibility_atm <= 0:
        raise ValueError('tau_p and the compressibility must be positive')
    groups, labels = coupling_groups(coupling, fixed)
    ng = groups.sum(axis=1)
    P0 = float(P0_atm) / ATM_PER_KCAL_MOL_A3
    beta = float(compressibility_atm) * ATM_PER_KCAL_MOL_A3
    tau = float(tau_ps)
    h = every * float(dt_fs) / 1000.0
    kT = GASK_KCAL * float(T)
    base = jax.random.PRNGKey(int(seed))
    step0 = int(step0)
    G = groups.shape[0]
    beta_g = jnp.asarray(beta * ng / 3.0)

    def delta(P_g, V, n):
        key = jax.random.fold_in(base, step0 + n)
        R = (jax.random.normal(key, (), jnp.float64)[None] if G == 1
             else jax.random.normal(key, (G,), jnp.float64))
        return crescale_delta(P0, P_g, V, beta_g, tau, h, kT, R)

    cdesc = coupling + (f" ({', '.join(labels)})" if coupling != 'isotropic' or fixed else '')
    if fixed:
        cdesc += f", {', '.join(fixed)} fixed"
    desc = (f"barostat: C-rescale (Bernetti & Bussi 2020), {cdesc}, molecular scaling; "
            f"P0 {P0_atm:g} atm, tau_p {tau:g} ps, compressibility {compressibility_atm:g} 1/atm, "
            f"a move every {every} steps ({h * 1000:g} fs) from the molecular pressure")
    return {'P0': P0, 'beta': beta, 'tau': tau, 'h': h, 'kT': kT, 'every': every,
            'step0': step0, 'check': bool(check), 'delta': delta, 'desc': desc,
            'groups': groups, 'ng': ng, 'labels': labels, 'coupling': coupling,
            'fixed': ''.join(sorted(set(fixed or ''))),
            'P0_atm': float(P0_atm), 'compressibility_atm': float(compressibility_atm)}


def density_g_cm3(mass_total, V):
    """Mass density, g/cm^3, from the total mass (g/mol) and the volume (A^3)."""
    return mass_total / (0.602214076 * V)


def compressibility_from_volume(V, T):
    """beta_T = <dV^2> / (kT <V>) in 1/atm from volume samples (A^3) at temperature T."""
    import numpy as np
    V = np.asarray(V, float)
    kT = GASK_KCAL * float(T)
    return float(np.var(V) / (kT * np.mean(V)) / ATM_PER_KCAL_MOL_A3)


__all__ = ['crescale_delta', 'make_crescale', 'coupling_groups', 'COUPLINGS', 'density_g_cm3',
           'compressibility_from_volume']
