"""
virial.py — virial, pressure and the bulk dispersion tail correction (task 4, N1).

Pressure tensor (diagonal: the box is orthorhombic)

    P_aa = (K_aa + W_aa) / V,        W_aa = -dU/d eps_a  at eps = 0,

where the strain eps (3,) scales the box, b -> (1 + eps) b, and moves the sites.

Molecular virial (the one the barostat uses). The strain moves the molecular
centres of mass and every site keeps its offset d_i from its molecule's centre:

    x_i(eps) = x_i + eps a_i,        a_i = x_i - d_i

(a_i is the centre of mass of i's molecule in the periodic image of site i, so
sites wrapped across the box are handled). Bond vectors and lone-pair offsets
do not change, so the rigid bonds (SHAKE) and the intramolecular terms (bonded,
Ewald exclusion and 1-4 corrections) contribute nothing and no constraint
virial is needed. K_aa = sum_mol M V_a^2, V the centre-of-mass velocity.

Atomic virial (for checks). The atoms scale, x_i(eps) = (1 + eps) x_i, and the
lone pairs are placed from them; with rigid bonds it needs the constraint
virial W^c = sum_i d_i f^c_i (f^c: the SHAKE force), and K_aa = sum_i m v_a^2.
The two pressures agree on average. At every configuration

    W_mol = W_at,pot - sum_i d_i F_i            (F_i: the potential forces)

holds exactly (gomd/tests/check_virial.py checks it).

U is evaluated in fp64 with the induced dipoles held fixed. The variational
polarization energy is stationary in mu at convergence (Hellmann-Feynman), so
the dipoles' response does not enter:

    U = U_pair (spline: vdW + real-space Coulomb) + U_recip (explicit-k Ewald)
      + U_bonded + U_excl                                   (atomic mode only)
      + C [ -mu . E0(x) - 1/2 mu . T(x) mu ]                 (polarization)

W is its forward-mode derivative (jax.jacfwd over the three diagonal strains)
through every box dependence: the minimum images, the k vectors and volume of
the reciprocal sum, and the lone-pair placement (atomic mode). In the atomic and
affine modes the bonded term (bond, bend, torsion) is sum_i d_i F_i from its
hand-written forces instead: exact for intramolecular terms, and free of the
singular derivatives of arccos and sqrt at a straight angle or a planar
dihedral, where the forward-mode derivative of the energy gives NaN. Two differences
from the forces the dynamics uses, both at the level of their fit errors:
  - the pair term differentiates the energy spline (the dynamics uses the force
    spline, fitted to the same potential, in fp32);
  - the real-space charge field uses the exact erfc (the SCF field uses linear
    interpolation in a 16,384-knot table, whose derivative is a step function).

Dispersion tail (bulk). The vdW potential A exp(-B r) - C / r^6 is cut at rc
without a shift. For a uniform fluid beyond rc,

    E_tail = -(2 pi / (3 V rc^3)) sum_{i != j} C_ij,    P_tail = 2 E_tail / V,

(the virial route: W_tail,aa = 2 E_tail). E_tail is added to the potential
energy, P_tail to the pressure. Lone-pair sites have C = 0.
"""
from __future__ import annotations
import numpy as np
import jax
import jax.numpy as jnp

from .forces.bonded import bond_energy_force, bend_energy_force, torsion_energy_force
from .forces.ewald import exclusion_correction
from .forces.dummy import update_dummy_coords, dummy_force_redistribution
from .forces.polarization import COULOMB_CONST
from .forces.neighbor_ondevice import compact_pairs

# 1 kcal/mol/A^3 in Pa, atm and bar
PA_PER_KCAL_MOL_A3 = 4184.0 / 6.02214076e23 / 1.0e-30
ATM_PER_KCAL_MOL_A3 = PA_PER_KCAL_MOL_A3 / 101325.0          # 68,568.4
BAR_PER_KCAL_MOL_A3 = PA_PER_KCAL_MOL_A3 / 1.0e5             # 69,477.0
KE_UNIT = 4184.0 * 1000.0       # m [g/mol] v^2 [(m/s)^2] / KE_UNIT -> kcal/mol


# ---------------------------------------------------------------------------
# dispersion tail
# ---------------------------------------------------------------------------
def dispersion_tail(D, rc=None):
    """Bulk C6 tail correction for the loader dict D (needs 'vdw_type', 'vdw_C6').

    Returns {'sum_c6': sum over ordered site pairs i != j of C_ij (kcal/mol A^6),
    'rc', 'energy': f(V) -> E_tail, 'virial': f(V) -> W_tail,aa (= 2 E_tail),
    'pressure': f(V) -> P_tail (kcal/mol/A^3), 'desc'}."""
    vt = np.asarray(D['vdw_type'], np.int64)
    C = np.asarray(D['vdw_C6'], np.float64)
    n = np.bincount(vt, minlength=C.shape[0]).astype(np.float64)
    s = float(n @ C @ n - np.sum(n * np.diag(C)))
    rc = float(D['rcut'] if rc is None else rc)
    c = -2.0 * np.pi * s / (3.0 * rc ** 3)

    def energy(V):
        return c / V

    def virial(V):
        return 2.0 * c / V

    def pressure(V):
        return 2.0 * c / (V * V)

    V0 = float(np.prod(np.asarray(D['box'], float)))
    nsite = int(np.sum(n[np.abs(C).max(axis=1) > 0]))
    desc = (f"dispersion tail correction (bulk, -C/r^6 beyond rc {rc:g} A, {nsite} sites): "
            f"E_tail {energy(V0):.4f} kcal/mol (in PE), P_tail "
            f"{pressure(V0) * ATM_PER_KCAL_MOL_A3:.2f} atm (in P)")
    return {'sum_c6': s, 'rc': rc, 'coef': c, 'energy': energy, 'virial': virial,
            'pressure': pressure, 'desc': desc}


# ---------------------------------------------------------------------------
# energy-only fp64 pair spline
# ---------------------------------------------------------------------------
def pair_energy(x, idx_i, idx_j, atomtype, typee, coefft_m, zs, deltainv, rcut2, box):
    """Energy of the splined pair term (vdW + real-space Coulomb) over the listed
    pairs, fp64, plain minimum image. Same arithmetic as the energy half of
    forces.pair_splined.splined_pair_energy_force."""
    dx = x[idx_j] - x[idx_i]
    dx = dx - box * jnp.round(dx / box)
    z = jnp.sum(dx * dx, axis=1)
    zs0 = zs[0]
    nz = zs.shape[0] - 1
    in_cut = (z <= rcut2) & (idx_i != idx_j)
    zc = jnp.where(z < zs0, zs0, z)
    ipiece = (jnp.floor((zc - zs0) * deltainv) + 1).astype(jnp.int32)
    ipiece = jnp.clip(ipiece, 1, nz - 1)
    zp = zc - zs[ipiece - 1]
    cE = coefft_m[ipiece, typee[atomtype[idx_i], atomtype[idx_j]]]
    e = cE[:, 0] + zp*(cE[:, 1] + zp*(cE[:, 2] + zp*(cE[:, 3] + zp*(cE[:, 4] + zp*cE[:, 5]))))
    return jnp.sum(jnp.where(in_cut, e, 0.0))


# ---------------------------------------------------------------------------
# virial
# ---------------------------------------------------------------------------
def make_virial(Dj, mol, recip, pol_parts=None, cut_capacity=None, cut_margin=0.05,
                tangents='vmap'):
    """Build the virial and pressure functions.

    Dj: the device dict (main_scan.build_Dj); mol: (nat,) molecule index per site
    (species.molecules; every site in a molecule, lone pairs with their parent);
    recip: the shared explicit-k pass (forces.recip_shared.make_recip); pol_parts:
    the polarization parts (polarization_full.make_polarization_parts) or None for
    a classical force field; cut_capacity: compact the pairs to rcut + cut_margin
    first, as the step does; tangents: 'vmap' (default: the three diagonal strains
    batched, the faster form: 37.8 against 50.1 ms on the polarizable md-input) or
    'map' (one after the other, a third of the tangent memory).

    Modes of the strain: 'molecular' (centres of mass move, the barostat's),
    'atomic' (atoms scale, lone pairs placed from them) and 'affine' (every site
    scales, lone pairs too: the textbook sum_pairs r (x) f with the lone pairs as
    sites, for comparisons with analytic per-term tensors).

    Returns a dict of jit-able functions:
        offsets(x, box) -> d (nat,3)            site offsets from the molecular centre
        virial(x, box, mu, idx_i, idx_j, mode='molecular', diag=True) -> W (ncomp, 3)
            diagonal virial per component (names in 'names'), kcal/mol; with
            diag=False the trace per component (ncomp,)
        strained_terms(s, x, box, mu, idx_i, idx_j, mode) -> U components at strain s
        kinetic(v, mode='molecular') -> K (3,)  2 x kinetic energy tensor diagonal
        constraint_virial(x, box, f_c) -> W^c (3,)
        scale(x, v, box, alpha) -> (x', v', box')  the barostat's molecular scaling
        names, nmol
    """
    nat = int(Dj['nat'])
    mass = jnp.asarray(Dj['mass'])
    ld = np.asarray(Dj['ldummy'], bool)
    mol = np.asarray(mol, np.int64)
    if mol.shape != (nat,) or mol.min() < 0:
        raise ValueError('make_virial: every site needs a molecule (no frozen sites)')
    nmol = int(mol.max()) + 1
    # reference site of each molecule: its first real atom
    ref = np.full(nmol, -1, np.int64)
    for i in range(nat - 1, -1, -1):
        if not ld[i]:
            ref[mol[i]] = i
    if (ref < 0).any():
        raise ValueError('make_virial: a molecule without a real atom')
    mol_j = jnp.asarray(mol, jnp.int32)
    ref_j = jnp.asarray(ref[mol], jnp.int32)
    m_real = jnp.where(jnp.asarray(ld), 0.0, mass)
    M = jax.ops.segment_sum(m_real, mol_j, num_segments=nmol)

    atomtype = Dj['atomtype']; typee = Dj['typee']; coefft_m = Dj['coefft_m']
    zs = Dj['zs']; deltainv = float(Dj['deltainv']); rcut2 = float(Dj['rcut']) ** 2
    rcm2 = (float(Dj['rcut']) + float(cut_margin)) ** 2
    dm = Dj['dummy']
    has_dummy = dm['ndummy'] > 0
    has_pol = pol_parts is not None
    if has_pol and pol_parts.get('dipole_lr'):
        raise ValueError('make_virial: the long-range dipole term (PME, slab) is not supported')
    if recip.get('slab'):
        raise ValueError('make_virial: bulk k-space only (no slab)')

    def offsets(x, box):
        u = x - x[ref_j]
        u = u - box * jnp.round(u / box)
        c = jax.ops.segment_sum(m_real[:, None] * u, mol_j, num_segments=nmol) / M[:, None]
        return u - c[mol_j]

    def _strained(s, x, box, mode, anchor):
        b = box * (1.0 + s)
        if mode == 'molecular':
            return x + anchor * s, b
        xs = x * (1.0 + s)
        if has_dummy and mode == 'atomic':
            xs = update_dummy_coords(xs, dm['jik'], dm['adummy'], dm['bdummy'], dm['cdummy'], b, nat)
        return xs, b

    names = ['pair', 'recip'] + (['pol'] if has_pol else []) + ['bonded', 'excl']

    def _terms(s, x, box, mu, ii, jj, mode, anchor, bonded_energy=True):
        """U per component at strain s. bonded_energy=False leaves the bonded term at 0:
        the virial takes it from the bonded forces instead (_bonded_virial)."""
        xs, b = _strained(s, x, box, mode, anchor)
        rt = recip['tables'](xs, box=b)
        out = [pair_energy(xs, ii, jj, atomtype, typee, coefft_m, zs, deltainv, rcut2, b),
               recip['energy'](rt)]
        if has_pol:
            E0 = pol_parts['field_exact'](xs, ii, jj, rt, b)
            G = pol_parts['geometry'](xs, ii, jj, b)
            Tmu = pol_parts['town'](mu, G, ii, jj)
            out.append(COULOMB_CONST * (-jnp.sum(mu * E0) - 0.5 * jnp.sum(mu * Tmu)))
        if mode == 'molecular':
            # rigid molecules: intramolecular terms do not change (exactly 0)
            z = jnp.zeros((), x.dtype)
            out += [z, z]
        else:
            if bonded_energy:
                eb, _ = bond_energy_force(xs, Dj['bonds'], Dj['stretch'], b, nat)
                ebe, _ = bend_energy_force(xs, Dj['bends'], Dj['bend'], b, nat)
                et, _ = torsion_energy_force(xs, Dj['torts'], Dj['twist'], Dj['nprms'], b, nat,
                                             Dj['max_torsion_terms'])
                out.append(eb + ebe + et)
            else:
                out.append(jnp.zeros((), x.dtype))
            ec, _ = exclusion_correction(xs, Dj['excl_qq'], Dj['excl_i'], Dj['excl_j'], b,
                                         Dj['alpha'], nat)
            out.append(ec)
        return jnp.stack(out)

    def _bonded_virial(x, box, mode):
        """sum_i d_i F_i (3,) of the bonded terms (bond, bend, torsion) from their
        hand-written forces, lone-pair forces redistributed in atomic mode. Exact for
        intramolecular terms (their forces sum to zero over each molecule and they
        have no image dependence), and free of the arccos and square-root
        singularities that the forward-mode derivative of their energies meets at a
        straight angle or a planar dihedral (one NaN sample in 4,000 at dt = 1 fs)."""
        _, fb = bond_energy_force(x, Dj['bonds'], Dj['stretch'], box, nat)
        _, fbe = bend_energy_force(x, Dj['bends'], Dj['bend'], box, nat)
        _, ft = torsion_energy_force(x, Dj['torts'], Dj['twist'], Dj['nprms'], box, nat,
                                     Dj['max_torsion_terms'])
        f = fb + fbe + ft
        if has_dummy and mode == 'atomic':
            f = dummy_force_redistribution(f, x, dm['jik'], dm['adummy'], dm['bdummy'],
                                           dm['cdummy'], box, nat)
        return jnp.sum(offsets(x, box) * f, axis=0)

    i_bonded = names.index('bonded')

    def _prep(x, box, mu, idx_i, idx_j, mode, stop=True):
        if mode not in ('molecular', 'atomic', 'affine'):
            raise ValueError(mode)
        if stop:
            x = jax.lax.stop_gradient(x)
        box = jnp.asarray(box, jnp.float64)
        if cut_capacity:
            idx_i, idx_j, _ = compact_pairs(x, idx_i, idx_j, box, rcm2, int(cut_capacity))
        if mu is None or not has_pol:
            mu = jnp.zeros((nat, 3), x.dtype)
        mu = jax.lax.stop_gradient(mu)
        anchor = x - offsets(x, box) if mode == 'molecular' else None
        return x, box, mu, idx_i, idx_j, anchor

    def virial(x, box, mu, idx_i, idx_j, mode='molecular', diag=True, dirs=None):
        """Virial per component, W_aa = -dU/d eps_a: (ncomp, 3) with diag (three
        forward-mode tangents), else (ncomp,) the trace sum_a W_aa (one tangent,
        enough for isotropic coupling).

        dirs (task 4, N3): (G, 3) strain directions instead; returns (ncomp, G), the
        virial along each, sum_a dirs[g, a] W_aa, with one tangent per row (the
        barostat's groups of axes: [[1,1,1]] isotropic, [[1,1,0],[0,0,1]]
        semi-isotropic, the unit rows anisotropic)."""
        x, box, mu, idx_i, idx_j, anchor = _prep(x, box, mu, idx_i, idx_j, mode)
        f = lambda s: _terms(s, x, box, mu, idx_i, idx_j, mode, anchor, bonded_energy=False)
        s0 = jnp.zeros(3, x.dtype)
        if dirs is not None:
            dj = jnp.asarray(dirs, x.dtype)
            if dj.shape[0] == 1:
                W = -jax.jvp(f, (s0,), (dj[0],))[1][:, None]
            elif tangents == 'vmap':
                W = -jax.vmap(lambda e: jax.jvp(f, (s0,), (e,))[1])(dj).T
            else:
                W = -jax.lax.map(lambda e: jax.jvp(f, (s0,), (e,))[1], dj).T
            if mode != 'molecular':
                W = W.at[i_bonded].set(dj @ _bonded_virial(x, box, mode))
            return W
        if diag:
            if tangents == 'vmap':
                W = -jax.jacfwd(f)(s0)
            else:
                # one tangent at a time (a loop): a third of the memory of the batched form
                W = -jax.lax.map(lambda e: jax.jvp(f, (s0,), (e,))[1], jnp.eye(3, dtype=x.dtype)).T
            if mode != 'molecular':
                W = W.at[i_bonded].set(_bonded_virial(x, box, mode))
            return W
        W = -jax.jvp(f, (s0,), (jnp.ones(3, x.dtype),))[1]
        if mode != 'molecular':
            W = W.at[i_bonded].set(jnp.sum(_bonded_virial(x, box, mode)))
        return W

    def strained_terms(s, x, box, mu, idx_i, idx_j, mode='molecular'):
        """The components of U at strain s (3,), dipoles fixed (for checks;
        differentiable in x: in atomic mode at s = 0 its gradient is minus the
        forces on the atoms, lone-pair forces redistributed)."""
        x, box, mu, idx_i, idx_j, anchor = _prep(x, box, mu, idx_i, idx_j, mode, stop=False)
        return _terms(jnp.asarray(s, x.dtype), x, box, mu, idx_i, idx_j, mode, anchor)

    def kinetic(v, mode='molecular'):
        """2 x the kinetic energy tensor diagonal, kcal/mol: sum_mol M V_a^2
        (molecular) or sum_i m v_a^2 (atomic)."""
        vr = jnp.where(jnp.asarray(ld)[:, None], 0.0, v)
        if mode == 'atomic':
            return jnp.sum(mass[:, None] * vr * vr, axis=0) / KE_UNIT
        P = jax.ops.segment_sum(m_real[:, None] * vr, mol_j, num_segments=nmol)
        return jnp.sum(P * P / M[:, None], axis=0) / KE_UNIT

    def constraint_virial(x, box, f_c):
        """sum_i d_i f^c_i (3,): the constraint forces are internal to each molecule."""
        return jnp.sum(offsets(x, box) * f_c, axis=0)

    ld_j = jnp.asarray(ld)[:, None]

    def scale(x, v, box, alpha):
        """Isotropic molecular scaling by alpha (the barostat move, task 4 N2).

        Every molecule's centre of mass moves to alpha times its position (taken in
        the periodic image of each site, as the virial's strain) and the sites keep
        their offsets from it; the box becomes alpha box. Centre-of-mass velocities
        are divided by alpha, velocities relative to the centre of mass are kept.
        So bond vectors, lone-pair offsets and the SHAKE velocity conditions do not
        change, and the centre-of-mass kinetic energy scales by 1 / alpha^2.
        Returns (x', v', box'), x' wrapped into the new box."""
        box = jnp.asarray(box, jnp.float64)
        anchor = x - offsets(x, box)
        b2 = box * alpha
        x2 = x + (alpha - 1.0) * anchor
        x2 = x2 - b2 * jnp.floor(x2 / b2)
        vr = jnp.where(ld_j, 0.0, v)
        Vc = jax.ops.segment_sum(m_real[:, None] * vr, mol_j, num_segments=nmol) / M[:, None]
        v2 = jnp.where(ld_j, v, v + (1.0 / alpha - 1.0) * Vc[mol_j])
        return x2, v2, b2

    return {'offsets': offsets, 'virial': virial, 'strained_terms': strained_terms,
            'kinetic': kinetic, 'constraint_virial': constraint_virial, 'scale': scale,
            'names': names, 'nmol': nmol}


def pressure_atm(K, W, V, w_tail=0.0):
    """Diagonal pressure (atm) from K (3,), the summed virial W (3,) and the tail
    virial per diagonal component (scalar)."""
    return (np.asarray(K) + np.asarray(W) + w_tail) / V * ATM_PER_KCAL_MOL_A3
