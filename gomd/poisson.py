"""
poisson.py — laterally averaged charge density and Poisson potential along z.

Constant-potential task, P2 (2026-11-18). For a slab cell (periodic in x, y; vacuum
above and below), the laterally averaged Poisson equation d2 Psi/dz2 = -4 pi rho(z)
(Gaussian units) is integrated from below the stack, where the field is zero:

    E(z)   = 4 pi int_zmin^z rho dz'
    Psi(z) = -int_zmin^z E dz'          (Psi(zmin) = 0)

rho(z) is (1/A) [ sum of the point charges (binned on the grid) + the Gaussian
electrode charges, each as its 1D marginal q eta/sqrt(pi) exp(-eta^2 (z - z_i)^2)
] - d P_z/dz, with P_z the laterally averaged induced-dipole density (binned
dipole z components; their bound charge), so polarizable runs are covered.
Psi is returned in V in the model's units (e/A times COULOMB / 23.0605). Reed,
Lanning & Madden (2007, Fig. 5) use the time average of this profile to check
that the drop between the electrodes equals the applied potential difference.
"""
from __future__ import annotations
import numpy as np

COULOMB = 332.08
KCAL_PER_VOLT = 23.0605


def _gauss_marginals(zc, zg, qg, area, eta):
    """Laterally averaged density (e/A^3) of Gaussian charges qg at heights zg."""
    rho = np.zeros(len(zc))
    for c0 in range(0, len(zg), 256):                      # chunked
        u = zc[None, :] - zg[c0:c0 + 256, None]
        rho += (qg[c0:c0 + 256, None] * (eta / np.sqrt(np.pi)) * np.exp(-(eta * u) ** 2)).sum(0) / area
    return rho


def _integrate(rho, dz):
    E = 4.0 * np.pi * np.cumsum(rho) * dz
    psi = -np.cumsum(E) * dz * COULOMB / KCAL_PER_VOLT
    return E, psi


def cic(z, w, lo, dz, nb):
    """Per-bin sums of weights w at heights z, assigned linearly to the two nearest
    bin centres lo + (k + 1/2) dz (cloud-in-cell: keeps sum w and sum w z)."""
    u = (np.asarray(z, float) - lo) / dz - 0.5
    k0 = np.floor(u).astype(np.int64)
    w1 = u - k0
    out = np.zeros(nb)
    w = np.asarray(w, float)
    for k, ww in ((k0, w * (1.0 - w1)), (k0 + 1, w * w1)):
        m = (k >= 0) & (k < nb)
        np.add.at(out, k[m], ww[m])
    return out


def profile(z, q, area, gauss=None, eta=1.979, mu_z=None, zmin=None, zmax=None, dz=0.02):
    """z, q: site heights and charges (all sites); gauss: bool mask of Gaussian sites
    (point charges otherwise); mu_z: optional induced-dipole z components. Point
    charges and dipoles are assigned to the grid linearly (cic). Returns
    (zgrid, rho e/A^3, E e/A^2, Psi V)."""
    z = np.asarray(z, float); q = np.asarray(q, float)
    gauss = np.zeros(len(z), bool) if gauss is None else np.asarray(gauss, bool)
    lo = (z.min() - 3.0) if zmin is None else zmin
    hi = (z.max() + 3.0) if zmax is None else zmax
    nb = int(np.ceil((hi - lo) / dz))
    zc = lo + dz * (np.arange(nb) + 0.5)
    pt = ~gauss
    rho = cic(z[pt], q[pt], lo, dz, nb) / (area * dz)
    if gauss.any():
        rho += _gauss_marginals(zc, z[gauss], q[gauss], area, eta)
    if mu_z is not None:
        P = cic(z, mu_z, lo, dz, nb) / (area * dz)
        rho -= np.gradient(P, dz)
    E, psi = _integrate(rho, dz)
    return zc, rho, E, psi


def profile_binned(dz, qsum, musum, zg, qg, area, eta=1.979, zmin=0.0):
    """The same profile from per-bin sums (the MD step's time-averaged accumulators,
    gomd/integrator_scan.py, cic-assigned): qsum (nbin,) point charge per bin, musum
    (nbin,) or None induced mu_z per bin, zg / qg the Gaussian electrode sites and their
    (averaged) charges. Bin k covers zmin + [k, k+1) dz. Returns (zc, rho, E, Psi V,
    {'mobile', 'electrode', 'bound'} densities)."""
    qsum = np.asarray(qsum, float)
    nb = len(qsum)
    zc = zmin + dz * (np.arange(nb) + 0.5)
    rho_m = qsum / (area * dz)
    rho_e = _gauss_marginals(zc, np.asarray(zg, float), np.asarray(qg, float), area, eta)
    if musum is not None:
        rho_b = -np.gradient(np.asarray(musum, float) / (area * dz), dz)
    else:
        rho_b = np.zeros(nb)
    rho = rho_m + rho_e + rho_b
    E, psi = _integrate(rho, dz)
    return zc, rho, E, psi, {'mobile': rho_m, 'electrode': rho_e, 'bound': rho_b}
