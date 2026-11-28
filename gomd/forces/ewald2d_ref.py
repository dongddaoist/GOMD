"""
forces/ewald2d_ref.py — reference electrostatics for slab systems (numpy, fp64, small N).

Constant-potential task, phase P1 (2026-11-18). Point charges and Gaussian charges,
periodic in x and y only (a slab), in Gaussian units (charges in e, lengths in A,
energy in e^2/A; multiply by COULOMB = 332.08 for kcal/mol). Two independent
routes to the same energy, so each checks the other:

  ewald2d_exact   the 2D Ewald sum (Parry; Heyes, Barber & Clarke; de Leeuw &
                  Perram; Hu, JCTC 2014 eqs 37-39), generalised to Gaussian
                  charges as in Reed, Lanning & Madden, JCP 2007 (eq A31).
  ewald3dc        3D Ewald in a box taller than the slab plus the planar dipole
                  term 2 pi M_z^2 / V (Yeh & Berkowitz 1999; Hu 2014 eq 19), i.e.
                  the trapezoid rule for the k_z integral of the 2D sum. Its error
                  is the slab's interaction with its z images (it falls roughly as
                  exp(-2 pi gap / L_x)).

Both return (U, phi, F): the energy, the potential at every site phi_i = dU/dq_i
(what a constant-potential electrode needs), and the forces -dU/dr_i.

Charge model. Site i is a point charge (eta_i = inf) or a Gaussian
rho_i(r) = q_i (eta_i / sqrt(pi))^3 exp(-eta_i^2 |r - r_i|^2) (Reed's convention;
eta = 1/width, e.g. 1.979 1/A for a width of 0.505 A). A pair then interacts through
    erf(s_ij r) / r,     1/s_ij^2 = 1/eta_i^2 + 1/eta_j^2   (s = inf: 1/r)
and the Ewald split with parameter alpha uses for the pair
    1/sig_ij^2 = 1/alpha^2 + 1/eta_i^2 + 1/eta_j^2
(sig = alpha for two points; Reed's gamma for point-Gaussian, beta for two
Gaussians). Unlike Reed's eq A31 the real-space kernel keeps the full form
erf(s r)/r - erf(sig r)/r: for graphite (C-C 1.41 A, eta 1.979) the dropped
erfc(eta r / sqrt 2) is 0.6 % at nearest neighbours.

Energy terms (sums over ordered pairs i, j including i = j where stated):
  real      1/2 sum_{i,j,n}' q_i q_j [erf(s r)/r - erf(sig r)/r],  r = |r_ij + n|,
            n over lateral images, prime: no i = j at n = 0
  k != 0    pi/(2A) sum_{i,j} q_i q_j sum_{K != 0} cos(K . rho_ij)/K F_K(z_ij)
            F_K(z) = e^{K z} erfc(K/2sig + sig z) + e^{-K z} erfc(K/2sig - sig z)
  k = 0     -pi/A sum_{i,j} q_i q_j [z_ij erf(sig z_ij) + exp(-sig^2 z_ij^2)/(sig sqrt pi)]
  self      -sum_i q_i^2 sig_ii / sqrt(pi)  +  sum_{Gaussian i} q_i^2 eta_i / sqrt(2 pi)
The system must be neutral.

Point dipoles (P7-0, 2026-11-24): the reference for the long-range induced
dipole-dipole term of the full-Ewald polarizable model (doc 4.32, 4.33).
  dipole_ewald    Ewald sum of point dipoles, U = -1/2 sum' mu_i . T_ij mu_j:
                  real-space erfc part + k-space + self (+ planar for a slab:
                  the EW3DC form, as for the charges). The field is
                  E_i = -dU/dmu_i, so E_i = sum_j T_ij mu_j.
  dipole_lr       the long-range term T_LR added to the APPLE&P short range:
                  k-space + self (+ planar) minus the erf part of every pair
                  within rc (listed or excluded). Inside rc the APPLE&P T is
                  then unchanged; beyond rc the total is the bare tensor up to
                  T_erfc(r >= rc).
  dipole_direct_lateral   the 2D-periodic dipole sum done directly over the
                  lateral images with a continuum tail: an independent route
                  for the slab, sharing no Ewald code. (A +-q pair route through
                  ewald2d_exact was tried and dropped: its cancellation, ~q^2/d,
                  limits it to ~1e-5.)
"""
from __future__ import annotations
import numpy as np
from scipy.special import erf, erfc, erfcx

SQPI = np.sqrt(np.pi)
COULOMB = 332.08


def _inv2(eta):
    eta = np.asarray(eta, dtype=np.float64)
    return np.where(np.isinf(eta), 0.0, 1.0 / np.where(np.isinf(eta), 1.0, eta) ** 2)


def _pair_s_sig(inv2_i, inv2_j, alpha):
    """s (inf for two points) and sig for broadcast site pairs."""
    tot = inv2_i + inv2_j
    s = np.where(tot > 0, 1.0 / np.sqrt(np.where(tot > 0, tot, 1.0)), np.inf)
    sig = 1.0 / np.sqrt(1.0 / alpha ** 2 + tot)
    return s, sig


def _kernel(r, s, sig):
    """phi(r) = erf(s r)/r - erf(sig r)/r and dphi/dr (s = inf: erfc(sig r)/r)."""
    point = np.isinf(s)
    sfin = np.where(point, 1.0, s)
    phi = np.where(point, erfc(sig * r), erf(sfin * r) - erf(sig * r)) / r
    g = (2.0 / SQPI) * (np.where(point, 0.0, sfin * np.exp(-(sfin * r) ** 2))
                        - sig * np.exp(-(sig * r) ** 2))
    dphi = (g * r - phi * r) / (r * r)          # d/dr [erf(.)/r]: (g r - erf)/r^2, erf = phi r
    return phi, dphi


def real_space(x, q, eta, box_xy, alpha, rcut):
    """Real-space part with explicit lateral images (no z images): U, phi, F."""
    x = np.asarray(x, float); q = np.asarray(q, float)
    n = len(q)
    inv2 = _inv2(eta)
    s, sig = _pair_s_sig(inv2[:, None], inv2[None, :], alpha)
    L = np.asarray(box_xy, float)
    nmax = np.ceil((rcut + L) / L).astype(int)
    U = 0.0; phi = np.zeros(n); F = np.zeros((n, 3))
    d0 = x[:, None, :] - x[None, :, :]                      # r_i - r_j
    for ix in range(-nmax[0], nmax[0] + 1):
        for iy in range(-nmax[1], nmax[1] + 1):
            d = d0 + np.array([ix * L[0], iy * L[1], 0.0])
            r = np.sqrt((d * d).sum(-1))
            m = r < rcut
            if ix == 0 and iy == 0:
                np.fill_diagonal(m, False)
            if not m.any():
                continue
            rr = np.where(m, r, 1.0)
            ph, dph = _kernel(rr, s, sig)
            ph = np.where(m, ph, 0.0); dph = np.where(m, dph, 0.0)
            U += 0.5 * np.sum(q[:, None] * q[None, :] * ph)
            phi += ph @ q
            F -= ((q[:, None] * q[None, :] * dph / rr)[:, :, None] * d).sum(1)
    return U, phi, F


def _self(q, eta, alpha):
    inv2 = _inv2(eta)
    sig_ii = 1.0 / np.sqrt(1.0 / alpha ** 2 + 2.0 * inv2)
    gauss = ~np.isinf(np.asarray(eta, float))
    s_ii = np.where(gauss, 1.0 / np.sqrt(np.where(gauss, 2.0 * inv2, 1.0)), 0.0)
    U = -np.sum(q * q * sig_ii) / SQPI + np.sum(np.where(gauss, q * q * s_ii, 0.0)) / SQPI
    phi = -2.0 * q * sig_ii / SQPI + np.where(gauss, 2.0 * q * s_ii / SQPI, 0.0)
    return U, phi


def _FK(K, z, sig):
    """F_K(z) and dF_K/dz, overflow-safe (erfcx for non-negative arguments)."""
    a = K / (2.0 * sig)
    def E(sgn):
        u = a + sgn * sig * z
        pos = erfcx(np.maximum(u, 0.0)) * np.exp(-a * a - (sig * z) ** 2)
        neg = erfc(np.minimum(u, 0.0)) * np.exp(np.minimum(sgn * K * z, 700.0))
        return np.where(u >= 0, pos, neg)
    Ep, Em = E(1.0), E(-1.0)
    return Ep + Em, K * (Ep - Em)


def ewald2d_exact(x, q, eta, box_xy, alpha, rcut, kmax, chunk=32):
    """Exact 2D Ewald sum (module docstring). kmax: lateral integer limits (kx, ky);
    every K != 0 with |kx| <= kmax[0], |ky| <= kmax[1] is used."""
    x = np.asarray(x, float); q = np.asarray(q, float); eta = np.asarray(eta, float)
    n = len(q)
    if abs(q.sum()) > 1e-10:
        raise ValueError(f"2D Ewald needs a neutral system (sum q = {q.sum():.3e})")
    Lx, Ly = map(float, box_xy); A = Lx * Ly
    U, phi, F = real_space(x, q, eta, (Lx, Ly), alpha, rcut)
    Us, ps = _self(q, eta, alpha)
    U += Us; phi += ps
    inv2 = _inv2(eta)
    _, sig = _pair_s_sig(inv2[:, None], inv2[None, :], alpha)
    rho = x[:, None, :2] - x[None, :, :2]
    z = x[:, 2][:, None] - x[:, 2][None, :]
    qq = q[:, None] * q[None, :]
    # ---- K != 0 ----
    kx, ky = np.meshgrid(np.arange(-kmax[0], kmax[0] + 1), np.arange(-kmax[1], kmax[1] + 1),
                         indexing='ij')
    Kv = np.stack([kx.ravel() * 2 * np.pi / Lx, ky.ravel() * 2 * np.pi / Ly], 1)
    Kv = Kv[np.any(Kv != 0, axis=1)]
    for c0 in range(0, len(Kv), chunk):
        Kc = Kv[c0:c0 + chunk]                                   # (m,2)
        K = np.sqrt((Kc ** 2).sum(1))                            # (m,)
        ph = np.einsum('ijd,md->ijm', rho, Kc)                    # (n,n,m)
        cs, sn = np.cos(ph), np.sin(ph)
        Fk, dFk = _FK(K[None, None, :], z[:, :, None], sig[:, :, None])
        w = (np.pi / (2.0 * A)) / K
        U += np.sum(qq[:, :, None] * cs * Fk * w)
        phi += 2.0 * np.einsum('ijm,j->i', cs * Fk * w, q)
        # lateral: F_i = (pi/A) q_i sum_j q_j sum_K Kvec sin(K.rho_ij)/K F_K
        F[:, :2] += 2.0 * np.einsum('ijm,md->id', qq[:, :, None] * sn * Fk * w, Kc)
        F[:, 2] += -2.0 * np.sum(qq[:, :, None] * cs * dFk * w, axis=(1, 2))
    # ---- K = 0 ----
    G = z * erf(sig * z) + np.exp(-(sig * z) ** 2) / (sig * SQPI)
    U += -(np.pi / A) * np.sum(qq * G)
    phi += -(2.0 * np.pi / A) * (G @ q)
    F[:, 2] += (2.0 * np.pi / A) * q * (erf(sig * z) @ q)
    return U, phi, F


def kgrid(kmax):
    """Integer k-vectors k != 0 of the full grid inside the ellipsoid
    (kx/kmax_x)^2 + (ky/kmax_y)^2 + (kz/kmax_z)^2 <= 1 (both signs)."""
    g = np.meshgrid(*[np.arange(-k, k + 1) for k in kmax], indexing='ij')
    kint = np.stack([a.ravel() for a in g], 1)
    keep = ((kint / np.asarray(kmax, float)) ** 2).sum(1) <= 1.0
    return kint[keep & np.any(kint != 0, axis=1)]


def recip3d(x, q, eta, box, alpha, kint, weight=1.0, planar=True, chunk=256):
    """k-space part of 3D Ewald (+ planar term): U, phi, F and the field E (= F/q for
    a site with charge q). kint: integer k-vectors; weight 2 for a half-space set
    (GOMD's ewald.build_kvectors), 1 for a full set (kgrid)."""
    x = np.asarray(x, float); q = np.asarray(q, float)
    n = len(q)
    box = np.asarray(box, float); V = float(np.prod(box))
    inv2 = _inv2(eta)
    U = 0.0; phi = np.zeros(n); E = np.zeros((n, 3))
    Hall = np.asarray(kint, float) * (2 * np.pi / box)
    for c0 in range(0, len(Hall), chunk):
        H = Hall[c0:c0 + chunk]
        k2 = (H ** 2).sum(1)
        w = weight * np.exp(-k2 / (4 * alpha ** 2)) / k2         # (m,)
        gfac = np.exp(-k2[None, :] * inv2[:, None] / 4.0)        # (n,m) Gaussian factors
        ph = x @ H.T
        c, s = np.cos(ph) * gfac, np.sin(ph) * gfac
        C = q @ c; S = q @ s
        U += (2 * np.pi / V) * np.sum(w * (C * C + S * S))
        phi += (4 * np.pi / V) * (c @ (w * C) + s @ (w * S))
        E += (4 * np.pi / V) * ((s * C[None, :] - c * S[None, :]) * w) @ H
    if planar:
        Mz = float(q @ x[:, 2])
        U += (2 * np.pi / V) * Mz * Mz
        phi += (4 * np.pi / V) * Mz * x[:, 2]
        E[:, 2] += -(4 * np.pi / V) * Mz
    return U, phi, q[:, None] * E, E


def ewald3dc(x, q, eta, box, alpha, rcut, kmax, planar=True, chunk=256):
    """3D Ewald in `box` (taller than the slab, vacuum >= rcut) + the planar dipole
    term: the trapezoid form of the 2D sum. kmax: integer limits (kx, ky, kz); the
    full grid within the ellipsoid (kx/kmax_x)^2 + ... <= 1 is used, k != 0."""
    x = np.asarray(x, float); q = np.asarray(q, float); eta = np.asarray(eta, float)
    box = np.asarray(box, float)
    U, phi, F = real_space(x, q, eta, box[:2], alpha, rcut)
    Us, ps = _self(q, eta, alpha)
    Ur, pr, Fr, _ = recip3d(x, q, eta, box, alpha, kgrid(kmax), 1.0, planar, chunk)
    return U + Us + Ur, phi + ps + pr, F + Fr


# ---------------------------------------------------------------------------
# Point dipoles (P7-0). Gaussian units: mu in e*A, field in e/A^2, energy e^2/A.
# ---------------------------------------------------------------------------

def dipole_B(r, beta, lmax=3):
    """[B_0, ..., B_lmax](r), the Ewald-screened dipole kernels:
    B_0 = erfc(beta r)/r,
    B_l = [(2l - 1) B_{l-1} + (2 beta^2)^l exp(-beta^2 r^2) / (beta sqrt pi)] / r^2.
    beta = 0 gives the bare kernels 1/r, 1/r^3, 3/r^5, 15/r^7. They satisfy
    dB_l/dr = -r B_{l+1}; the field of mu_j at i is B_2 (mu_j.d) d - B_1 mu_j."""
    r = np.asarray(r, float)
    out = [erfc(beta * r) / r if beta > 0 else 1.0 / r]
    ex = np.exp(-(beta * r) ** 2) if beta > 0 else None
    for l in range(1, lmax + 1):
        t = (2 * l - 1) * out[-1]
        if beta > 0:
            t = t + (2.0 * beta * beta) ** l * ex / (beta * SQPI)
        out.append(t / (r * r))
    return out


def _shifts(box, rcut, periodic_z):
    L = np.asarray(box, float)
    nx, ny = (int(np.ceil((rcut + L[a]) / L[a])) for a in (0, 1))
    nz = int(np.ceil((rcut + L[2]) / L[2])) if periodic_z else 0
    return [np.array([ix * L[0], iy * L[1], iz * L[2]])
            for ix in range(-nx, nx + 1) for iy in range(-ny, ny + 1) for iz in range(-nz, nz + 1)]


def taper_fn(r, rtaper, ro):
    """APPLE&P's dipole-dipole switch tau(r) and dtau/dr: 1 below rtaper, a cubic
    to 0 at ro, tau = 1 + w^2 (w/3 + (rtaper - ro)/2) / tauden, w = r - rtaper,
    tauden = (ro - rtaper)^3 / 6 (polarization_full.geometry)."""
    r = np.asarray(r, float)
    tauden = (ro - rtaper) ** 3 / 6.0
    w = r - rtaper
    mid = (r > rtaper) & (r < ro)
    tau = np.where(r <= rtaper, 1.0, np.where(r >= ro, 0.0, 1.0 + w * w * (w / 3.0 + 0.5 * (rtaper - ro)) / tauden))
    dtau = np.where(mid, w * (r - ro) / tauden, 0.0)
    return tau, dtau


def dipole_real(x, mu, box, beta, rcut, periodic_z=False, pair_mask=None, rmin=0.0, taper=None):
    """Pair sum over images with rmin <= r < rcut of the erfc-screened (beta > 0)
    or bare (beta = 0) dipole tensor: U, E (field at every site), F (forces).
    Lateral images always, z images with periodic_z. pair_mask (n,n) bool,
    symmetric: the pairs to include (default all; the diagonal selects the
    self-image terms i = j, n != 0, which carry no force). i = j at n = 0 is
    always left out. taper = (rtaper, ro): weight every pair by tau(r)
    (taper_fn); the forces then carry the -u tau' d/r term."""
    x = np.asarray(x, float); mu = np.asarray(mu, float)
    n = len(x)
    pm = np.ones((n, n), bool) if pair_mask is None else np.asarray(pair_mask, bool)
    U = 0.0; E = np.zeros((n, 3)); F = np.zeros((n, 3))
    d0 = x[:, None, :] - x[None, :, :]                       # r_i - r_j
    mm = mu @ mu.T                                           # mu_i . mu_j
    eye = np.eye(n, dtype=bool)
    for sh in _shifts(box, rcut, periodic_z):
        d = d0 + sh
        r = np.sqrt((d * d).sum(-1))
        m = pm & (r < rcut) & (r >= rmin)
        if not np.any(sh):
            m &= ~eye
        if not m.any():
            continue
        rr = np.where(m, r, 1.0)
        _, B1, B2, B3 = dipole_B(rr, beta, 3)
        B1 = np.where(m, B1, 0.0); B2 = np.where(m, B2, 0.0); B3 = np.where(m, B3, 0.0)
        mid = np.einsum('ijk,ik->ij', d, mu)                 # mu_i . d
        mjd = np.einsum('ijk,jk->ij', d, mu)                 # mu_j . d
        u = B1 * mm - B2 * mid * mjd                         # pair energy (unweighted)
        if taper is not None:
            tau, dtau = taper_fn(rr, *taper)
            tau = np.where(m, tau, 0.0); dtau = np.where(m, dtau, 0.0)
        else:
            tau = np.where(m, 1.0, 0.0); dtau = np.zeros_like(rr)
        E += np.einsum('ij,ijk->ik', tau * B2 * mjd, d) - (tau * B1) @ mu
        U += 0.5 * np.sum(tau * u)
        mf = m & ~eye                                        # self images: no force
        B2f = np.where(mf, tau * B2, 0.0); B3f = np.where(mf, tau * B3, 0.0)
        F += (np.einsum('ij,ijk->ik', B2f * mm - B3f * mid * mjd - np.where(mf, u * dtau / rr, 0.0), d)
              + (B2f * mjd).sum(1)[:, None] * mu + (B2f * mid) @ mu)
    return U, E, F


def dipole_recip(x, mu, box, beta, kint, chunk=256):
    """k-space part of the dipolar Ewald sum over the full integer set kint
    (k != 0, both signs): U, E, F. A_k = sum_j (k.mu_j) cos(k.r_j),
    B_k = sum_j (k.mu_j) sin(k.r_j), U = 2 pi/V sum_k w_k (A_k^2 + B_k^2),
    w_k = exp(-k^2/4 beta^2)/k^2."""
    x = np.asarray(x, float); mu = np.asarray(mu, float)
    n = len(x)
    box = np.asarray(box, float); V = float(np.prod(box))
    U = 0.0; E = np.zeros((n, 3)); F = np.zeros((n, 3))
    Hall = np.asarray(kint, float) * (2 * np.pi / box)
    for c0 in range(0, len(Hall), chunk):
        H = Hall[c0:c0 + chunk]
        k2 = (H * H).sum(1)
        w = np.exp(-k2 / (4 * beta * beta)) / k2
        ph = x @ H.T
        c, s = np.cos(ph), np.sin(ph)
        mk = mu @ H.T                                        # (n, m): k . mu_i
        A = (mk * c).sum(0); B = (mk * s).sum(0)
        U += (2 * np.pi / V) * np.sum(w * (A * A + B * B))
        E += -(4 * np.pi / V) * ((c * A + s * B) * w) @ H
        F += -(4 * np.pi / V) * ((mk * (c * B - s * A)) * w) @ H
    return U, E, F


def dipole_self(mu, beta):
    """Removes each dipole's interaction with its own Gaussian in the k-space
    sum: U = -(2 beta^3 / 3 sqrt pi) sum |mu|^2, E = +(4 beta^3 / 3 sqrt pi) mu."""
    mu = np.asarray(mu, float)
    c = 2.0 * beta ** 3 / (3.0 * SQPI)
    return -c * float(np.sum(mu * mu)), 2.0 * c * mu


def dipole_planar(mu, box):
    """EW3DC planar term of the dipoles alone: U = 2 pi M_z^2 / V, M_z = sum mu_z;
    the field -4 pi M_z / V along z at every site; no force."""
    mu = np.asarray(mu, float)
    V = float(np.prod(np.asarray(box, float)))
    Mz = float(mu[:, 2].sum())
    E = np.zeros_like(mu); E[:, 2] = -(4 * np.pi / V) * Mz
    return (2 * np.pi / V) * Mz * Mz, E


def dipole_kmax(box, beta, tol=6.5):
    """Integer k limits with exp(-k^2 / 4 beta^2) <= exp(-tol^2) at the edge."""
    return tuple(int(np.ceil(2 * beta * tol * L / (2 * np.pi))) for L in np.asarray(box, float))


def dipole_ewald(x, mu, box, beta, rcut=None, kmax=None, slab=True):
    """Ewald sum of point dipoles: U, E, F. slab=True: lateral images in real
    space and the planar term (the box must be taller than the slab, vacuum
    >= rcut); slab=False: 3D periodic, tinfoil (no planar term). rcut default
    6.5/beta, kmax default dipole_kmax."""
    rcut = 6.5 / beta if rcut is None else rcut
    kmax = dipole_kmax(box, beta) if kmax is None else kmax
    U, E, F = dipole_real(x, mu, box, beta, rcut, periodic_z=not slab)
    Uk, Ek, Fk = dipole_recip(x, mu, box, beta, kgrid(kmax))
    Us, Es = dipole_self(mu, beta)
    U += Uk + Us; E = E + Ek + Es; F = F + Fk
    if slab:
        Up, Ep = dipole_planar(mu, box)
        U += Up; E = E + Ep
    return U, E, F


def dipole_lr(x, mu, box, beta, rc, kmax=None, slab=True, taper=None):
    """The long-range term of the APPLE&P + full dipole Ewald model:
        T_LR mu = E_k + E_self (+ E_planar) - sum_{pairs r < rc} tau(r) T_erf mu,
    T_erf = T_bare - T_erfc(beta), over every pair (and image) within rc,
    excluded pairs included (APPLE&P leaves those out, so their k-space part
    must go too). tau is APPLE&P's dipole-dipole taper (taper = (rtaper, ro);
    1 without one): inside rtaper the total is APPLE&P's T, and across the
    taper region it goes over smoothly to T_erf, so nothing jumps at rc (with
    the plain erf subtraction the total would fall to 0 at rc and jump to
    T_erf beyond). Returns U_LR, E_LR, F_LR. With no taper, the APPLE&P short
    range plus this is the full sum minus the excluded pairs and minus
    T_erfc(r >= rc)."""
    kmax = dipole_kmax(box, beta) if kmax is None else kmax
    Uk, Ek, Fk = dipole_recip(x, mu, box, beta, kgrid(kmax))
    Us, Es = dipole_self(mu, beta)
    Ub, Eb, Fb = dipole_real(x, mu, box, 0.0, rc, periodic_z=not slab, taper=taper)
    Uc, Ec, Fc = dipole_real(x, mu, box, beta, rc, periodic_z=not slab, taper=taper)
    U = Uk + Us - (Ub - Uc); E = Ek + Es - (Eb - Ec); F = Fk - (Fb - Fc)
    if slab:
        Up, Ep = dipole_planar(mu, box)
        U += Up; E = E + Ep
    return U, E, F


def dipole_direct_lateral(x, mu, box_xy, rmax):
    """The 2D-periodic dipole sum done directly, with no Ewald split: bare
    tensor over every lateral image with |rho_n| < rmax, plus the continuum
    tail beyond rmax, (2 pi / A rmax) (mu_i.mu_j - 3/2 mu_i,par . mu_j,par) per
    ordered pair and its field. It converges as 1/rmax^2 (rmax ~ 6000 A gives
    ~1e-9 relative here). An independent route for the slab sum; small n
    only. Returns U, E, F."""
    x = np.asarray(x, float); mu = np.asarray(mu, float)
    Lx, Ly = map(float, box_xy); A = Lx * Ly
    n = len(x)
    N = int(rmax / min(Lx, Ly)) + 1
    ix, iy = np.meshgrid(np.arange(-N, N + 1), np.arange(-N, N + 1), indexing='ij')
    sh = np.stack([ix.ravel() * Lx, iy.ravel() * Ly, np.zeros(ix.size)], 1)
    rho = np.sqrt((sh[:, :2] ** 2).sum(1))
    sh = sh[rho < rmax + 2 * max(Lx, Ly)]
    U = 0.0; E = np.zeros((n, 3)); F = np.zeros((n, 3))
    tail = 2 * np.pi / (A * rmax)
    par = np.array([1.0, 1.0, 0.0])
    for i in range(n):
        for j in range(n):
            d = x[i] - x[j] + sh
            r2 = (d * d).sum(1)
            m = np.sqrt((d[:, :2] ** 2).sum(1)) < rmax
            if i == j:
                m &= r2 > 0
            d = d[m]; r2 = r2[m]
            r = np.sqrt(r2); B1 = 1 / (r * r2); B2 = 3 * B1 / r2; B3 = 5 * B2 / r2
            mid = d @ mu[i]; mjd = d @ mu[j]; mm = mu[i] @ mu[j]
            U += 0.5 * np.sum(B1 * mm - B2 * mid * mjd) + 0.5 * tail * (mm - 1.5 * (mu[i] * par) @ mu[j])
            E[i] += (B2 * mjd) @ d - B1.sum() * mu[j] - tail * (mu[j] - 1.5 * mu[j] * par)
            if i != j:
                F[i] += ((B2 * mm - B3 * mid * mjd) @ d + (B2 * mjd).sum() * mu[i]
                         + (B2 * mid).sum() * mu[j])
    return U, E, F
