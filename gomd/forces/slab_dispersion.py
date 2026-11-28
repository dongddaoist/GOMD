"""
forces/slab_dispersion.py — long-range dispersion correction for a slab (P5).

The pair potential E = A exp(-B r) - C / r^6 + ... is cut at rc. In a cell that is
uniform laterally but not along z (electrodes, an interface, vacuum), the missing
-C/r^6 tail is not a constant. Averaged over the lateral plane, a site at z feels
a layer of number density n (per area) at height z' as

    u(dz) = -(pi/2) C n / max(dz^2, rc^2)^2,          dz = z - z'

(Janecek, J. Phys. Chem. B 110, 6264 (2006); the old Fortran's surftrunc uses the
same tail energy), so the correction to the energy is

    E_disp = 1/(2A) sum_{i,j} C_ij u1(z_i - z_j),     u1(dz) = -(pi/2) / max(dz^2, rc^2)^2

over all site pairs (self pairs included: they add a constant), A = Lx Ly.

Here E_disp is evaluated every step: each vdW type's sites are assigned to a z
grid linearly (cloud-in-cell), the grid is convolved with u1 by FFT (zero-padded,
no z images: the slab has vacuum above and below), and E is the CIC-weighted sum.
The force is jax.grad of that energy, so it is the exact gradient and energy is
conserved. Two differences from WMI-MD's surftrunc:
  - surftrunc freezes the density for P2up (50 ps) and refreshes it, so the
    energy steps at every refresh; here the density follows the sites;
  - surftrunc's force for |dz| < rc is the sum of the pair forces beyond rc,
    -2 pi C n dz / rc^6, which is not the gradient of its energy (u is flat
    there). In a laterally uniform system the gradient of the truncated pair
    energy already contains the matching boundary term (the cutoff sphere moves
    with the site), so the consistent correction force is -dE_disp/dz: zero from
    layers within rc, -2 pi C n / dz^5 from layers beyond.
Only the -C/r^6 tail beyond rc is corrected (not the taper region or the r^-12
core term), as in surftrunc.
"""
from __future__ import annotations
import numpy as np
import jax
import jax.numpy as jnp


def _fft_size(n):
    from gomd.forces.pme import nice_size
    return nice_size(n)


def make_slab_dispersion(D, dz=0.05, rc=None):
    """Build the correction for the loader dict D (needs 'vdw_type', 'vdw_C6').
    Returns {'energy': f(x) -> kcal/mol, 'energy_force': f(x) -> (E, F (nat,3)),
    'info': ...}."""
    box = np.asarray(D['box'], np.float64)
    Lz = float(box[2]); area = float(box[0] * box[1])
    rc = float(D['rcut'] if rc is None else rc)
    vt_all = np.asarray(D['vdw_type'], np.int64)
    C_all = np.asarray(D['vdw_C6'], np.float64)
    used = np.unique(vt_all)
    # keep the types with any dispersion (lone-pair sites have C = 0)
    used = np.array([t for t in used if np.abs(C_all[t, used]).max() > 0], np.int64)
    remap = np.full(C_all.shape[0], -1, np.int64); remap[used] = np.arange(len(used))
    vt = remap[vt_all]                                   # -1: no dispersion
    sel = np.flatnonzero(vt >= 0)
    C = C_all[np.ix_(used, used)]
    nt = len(used)
    N = int(np.ceil(Lz / dz)); h = Lz / N
    M = _fft_size(2 * N)
    k = np.arange(N) * h
    u1 = -(np.pi / 2.0) / np.maximum(k * k, rc * rc) ** 2           # u1(j h), j = 0..N-1
    K = np.zeros(M); K[:N] = u1; K[M - N + 1:] = u1[1:][::-1]        # even, no wrap-around
    Khat = jnp.asarray(np.fft.rfft(K))
    C_j = jnp.asarray(C); sel_j = jnp.asarray(sel); vt_j = jnp.asarray(vt[sel])
    inv2A = 0.5 / area

    def energy(x):
        z = x[sel_j, 2]
        u = z / h - 0.5                                   # bin centres (k + 1/2) h
        k0 = jnp.floor(u); w1 = u - k0
        k0 = k0.astype(jnp.int32); k1 = k0 + 1
        k0 = jnp.clip(k0, 0, N - 1); k1 = jnp.clip(k1, 0, N - 1)    # slab: sites are well inside
        n = (jnp.zeros((nt, M), x.dtype).at[vt_j, k0].add(1.0 - w1)
             .at[vt_j, k1].add(w1))
        nhat = jnp.fft.rfft(n, axis=1)
        phi = jnp.fft.irfft((C_j @ nhat) * Khat[None, :], n=M, axis=1)   # sum_s C_ts (u1 * n_s)
        return inv2A * jnp.sum(n * phi)

    def energy_force(x):
        e, g = jax.value_and_grad(energy)(x)
        return e, -g

    info = {'types': [int(t) for t in used], 'nsites': int(sel.size), 'bins': N, 'h': h,
            'fft': M, 'rc': rc, 'area': area}
    return {'energy': energy, 'energy_force': energy_force, 'info': info,
            'desc': f"slab dispersion tail correction: {len(used)} vdW types, {sel.size} sites, "
                    f"{N} z bins of {h:.4f} A (FFT {M}), rc {rc:g} A"}


def reference_energy(z, vt, C, area, rc):
    """Direct O(N^2) mean-field tail energy (numpy, no grid) for checks."""
    z = np.asarray(z, float); vt = np.asarray(vt)
    E = 0.0
    for i0 in range(0, len(z), 512):
        dzm = z[i0:i0 + 512, None] - z[None, :]
        u = -(np.pi / 2.0) / np.maximum(dzm * dzm, rc * rc) ** 2
        E += float(np.sum(C[vt[i0:i0 + 512]][:, vt] * u))
    return 0.5 * E / area


def surftrunc_energy_force(z, vt, C, area, rc, Lz, nslice=3600):
    """WMI-MD's surftrunc (histogram per type on nslice slices, tail energy with the
    1/2, missing-pair force), for comparison. Returns (E, Fz per site)."""
    z = np.asarray(z, float); vt = np.asarray(vt)
    nt = C.shape[0]
    subh = Lz / nslice
    iz = np.clip((z / subh + 1e-6).astype(int), 0, nslice - 1)
    rho = np.zeros((nt, nslice))
    np.add.at(rho, (vt, iz), 1.0 / (subh * area))
    zc = (np.arange(nslice) + 0.5) * subh
    d = zc[:, None] - zc[None, :]
    den = np.maximum(d * d, rc * rc)
    We = subh * np.pi / (2.0 * den ** 2)                 # etr kernel
    Wf = -subh * 2.0 * np.pi * d / den ** 3              # ftr kernel
    entr = 0.5 * (C @ (rho @ We.T))                      # (nt, nslice): sum_j C_tj sum_k rho_j We
    fotr = C @ (rho @ Wf.T)
    E = -float(np.sum(entr[vt, iz]))
    return E, fotr[vt, iz]
