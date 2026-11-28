"""
profiles_io.py — time-averaged z profiles of a constant-potential run (P6-0).

The MD step accumulates raw per-bin sums (integrator_scan, poisson=...):
    q   point charge per bin            p   induced mu_z per bin (polarizable)
    qe  electrode charge per site       n   number of samples
    nt  site counts per atom type       ns  molecule (centre of mass) counts per species
save_sums writes them with the metadata to <prefix>_profiles.npz, so segments
of one run (restart directories) can be summed exactly (merge_segments.py).
write_profiles turns sums into
    <prefix>_poisson.csv  rho(z) (mobile, electrode, bound), E(z), Psi(z)
    <prefix>_density.csv  species number densities (molecular centres of mass)
                          and atom-type site densities, per A^3
and returns the potential drops: across the cell (electrode interiors) and at
each interface against the bulk electrolyte (mean Psi over the middle of the
gap).
"""
from __future__ import annotations
import numpy as np

PER_A3_TO_MOL_L = 1.0e27 / 6.02214076e23       # 1 / A^3 -> mol/L (= 1660.539)
_SUMS = ('q', 'p', 'qe', 'n', 'nt', 'ns')


def save_sums(path, pois, meta):
    """pois: the scan's accumulator dict (device or numpy); meta: dict of scalars,
    arrays and string lists (see the driver)."""
    import jax
    pois = jax.device_get(pois)
    out = {k: np.asarray(pois[k]) for k in _SUMS if k in pois}
    for k, v in meta.items():
        out['meta_' + k] = np.asarray(v)
    np.savez(path, **out)


def load_sums(paths):
    """Sum the accumulators of several _profiles.npz files (one run's segments,
    the same grid). Returns (sums dict, meta dict of the first file, with
    t_first / t_last spanning all and n_files)."""
    tot, meta = None, None
    for p in paths:
        z = np.load(p, allow_pickle=False)
        s = {k: z[k] for k in _SUMS if k in z.files}
        m = {k[5:]: z[k] for k in z.files if k.startswith('meta_')}
        if tot is None:
            tot, meta = {k: v.astype(float).copy() for k, v in s.items()}, m
            meta['t_last'] = m['t_last']
        else:
            if s['q'].shape != tot['q'].shape or float(m['dz']) != float(meta['dz']):
                raise ValueError(f"{p}: a different z grid than the first segment")
            for k in tot:
                tot[k] = tot[k] + s[k]
            meta['t_first'] = min(float(meta['t_first']), float(m['t_first']))
            meta['t_last'] = max(float(meta['t_last']), float(m['t_last']))
    meta['n_files'] = len(paths)
    return tot, meta


def write_profiles(prefix, sums, meta, bulk_halfwidth=10.0):
    """Write <prefix>_poisson.csv and, with density sums, <prefix>_density.csv.
    Returns a dict: samples, drop_cell (V), drop_lower / drop_upper (interface vs
    bulk, V; positive when the electrode is above the bulk), psi_bulk."""
    from gomd.poisson import profile_binned
    ns = int(sums['n'])
    if ns == 0:
        return {'samples': 0}
    dz = float(meta['dz']); area = float(meta['area']); eta = float(meta['eta'])
    p = sums.get('p')
    pol = bool(meta['polarizable'])
    zc, rho, E, psi, parts = profile_binned(dz, sums['q'] / ns, (p / ns) if (pol and p is not None) else None,
                                            np.asarray(meta['ze']), sums['qe'] / ns, area, eta=eta)
    span = f"{ns} samples, t = {float(meta['t_first']):.3f}..{float(meta['t_last']):.3f} ps"
    with open(prefix + '_poisson.csv', 'w') as fh:
        fh.write(f"# time-averaged laterally averaged profile, {span} (every {int(meta['every'])} "
                 f"steps); applied dV {float(meta['dv']):+.6f} V; Psi = 0 at z = 0\n")
        fh.write("z_A,rho_e_per_A3,rho_mobile,rho_electrode,rho_bound,E_e_per_A2,psi_V\n")
        for k in range(len(zc)):
            fh.write(f"{zc[k]:.4f},{rho[k]:.6e},{parts['mobile'][k]:.6e},{parts['electrode'][k]:.6e},"
                     f"{parts['bound'][k]:.6e},{E[k]:.6e},{psi[k]:.6f}\n")
    if 'ns' in sums:
        sp = [str(s) for s in meta['species']]; gl = [str(s) for s in meta['group_labels']]
        norm = 1.0 / (area * dz * ns)
        with open(prefix + '_density.csv', 'w') as fh:
            fh.write(f"# number densities per A^3 ({span}); n_<species>: molecular centres of mass, "
                     f"t_<type>: sites of that force-field type. x {PER_A3_TO_MOL_L:.3f} -> mol/L\n")
            fh.write("z_A," + ",".join(f"n_{s}" for s in sp) + "," + ",".join(f"t_{g}" for g in gl) + "\n")
            for k in range(len(zc)):
                fh.write(f"{zc[k]:.4f}," + ",".join(f"{v * norm:.6e}" for v in sums['ns'][:, k]) + ","
                         + ",".join(f"{v * norm:.6e}" for v in sums['nt'][:, k]) + "\n")
    lz = np.sort(np.asarray(meta['lower_layers_z'], float)); uz = np.sort(np.asarray(meta['upper_layers_z'], float))
    lo_band = (lz[0] - 0.25, (lz[-2] if len(lz) > 1 else lz[0]) + 0.25)
    up_band = ((uz[1] if len(uz) > 1 else uz[-1]) - 0.25, uz[-1] + 0.25)
    psi_lo = psi[(zc >= lo_band[0]) & (zc <= lo_band[1])].mean()
    psi_up = psi[(zc >= up_band[0]) & (zc <= up_band[1])].mean()
    mid = 0.5 * (lz[-1] + uz[0])
    psi_b = psi[np.abs(zc - mid) <= bulk_halfwidth].mean()
    return {'samples': ns, 'drop_cell': float(psi_up - psi_lo), 'drop_lower': float(psi_lo - psi_b),
            'drop_upper': float(psi_up - psi_b), 'psi_bulk': float(psi_b), 'zc': zc, 'psi': psi}
