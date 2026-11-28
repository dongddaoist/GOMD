"""
tools/felt_field.py — which field do the induced dipoles respond to? (P6-3, 2026-11-24)

    python -m gomd.tools.felt_field PREFIX [--input-dir md-input3] [--ref-dir pkg]
           [--zmin 60] [--zmax 150] [--slab 5]

PREFIX is a polarizable electrode run's output prefix (PREFIX_profiles.npz and
PREFIX_poisson.csv). Per slab of --slab A it prints, in V/A:
  E_felt  = sum mu_z / sum alpha, the mean field the dipoles feel (from the
            accumulated dipole and per-type site sums);
  E_tot   = the Poisson (total, laterally averaged) field;
  E_free  = the field of the electrode and permanent charges alone;
  P/eps0  = the polarization from the bound charge.
With correct long-range electrostatics E_felt ~ E_tot + P/(3 eps0), and in a
bulk with E_tot ~ 0 the polarization is small (eps_inf ~ 2 gives
P/eps0 ~ 0.5 E_free). With the APPLE&P real-space-only dipole-dipole
interaction the dipoles miss the depolarization field -P/eps0, and
E_felt ~ E_free + (near field), P/eps0 ~ E_free (doc 4.32).
"""
from __future__ import annotations
import argparse, contextlib, io, sys
import numpy as np

COUL = 14.399645              # V*A per e: a field in e/A^2 -> V/A
FAC = 4 * np.pi * COUL        # sigma (e/A^2) / eps0 -> V/A


def csvread(path):
    body = [l for l in open(path) if not l.startswith('#')]
    cols = body[0].strip().split(',')
    a = np.array([[float(v) for v in l.split(',')] for l in body[1:]])
    return {c: a[:, i] for i, c in enumerate(cols)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('prefix')
    ap.add_argument('--input-dir', default='md-input3')
    ap.add_argument('--ref-dir', default='pkg')
    ap.add_argument('--zmin', type=float, default=60.0)
    ap.add_argument('--zmax', type=float, default=150.0)
    ap.add_argument('--slab', type=float, default=5.0)
    a = ap.parse_args(argv)

    sys.path.insert(0, a.ref_dir)
    from gomd.io.assembly_loader import load_m2_system
    with contextlib.redirect_stdout(io.StringIO()):
        D = load_m2_system(a.input_dir, a.ref_dir)
    pol = np.asarray(D['pol_data']['pol'])
    alpha_of = {D['atom_labels'][t]: float(pol[t]) for t in range(len(D['atom_labels']))}

    S = np.load(a.prefix + '_profiles.npz')
    n = int(S['n']); A = float(S['meta_area']); dz = float(S['meta_dz'])
    al = np.array([alpha_of[str(g)] for g in S['meta_group_labels']])
    asum = (al[:, None] * S['nt']).sum(0) / n           # sum alpha per bin, A^3
    musum = S['p'] / n                                  # sum mu_z per bin, e A
    p = csvread(a.prefix + '_poisson.csv')
    z = p['z_A']
    cum = lambda c: np.cumsum(p[c]) * dz                # e/A^2 below z
    E_tot = FAC * cum('rho_e_per_A3')
    E_free = FAC * (cum('rho_mobile') + cum('rho_electrode'))
    P_eps = -FAC * cum('rho_bound')

    print(f"{a.prefix}: {n} samples, area {A:.2f} A^2; fields in V/A")
    print("    z      E_felt    E_tot   E_free   P/eps0   E_tot+P/(3eps0)")
    for lo in np.arange(a.zmin, a.zmax, a.slab):
        m = (z >= lo) & (z < lo + a.slab)
        if asum[m].sum() <= 0:
            continue
        ef = musum[m].sum() / asum[m].sum() * COUL
        print(f"  {lo:6.1f}  {ef:+8.3f} {E_tot[m].mean():+8.3f} {E_free[m].mean():+8.3f} "
              f"{P_eps[m].mean():+8.3f}   {E_tot[m].mean() + P_eps[m].mean() / 3:+8.3f}")
    m = (z >= a.zmin) & (z < a.zmax)
    ef = musum[m].sum() / asum[m].sum() * COUL
    chi = 4 * np.pi * asum[m].sum() / (A * m.sum() * dz)
    pe, efr, et = P_eps[m].mean(), E_free[m].mean(), E_tot[m].mean()
    near = (ef - efr) / pe if abs(pe) > 1e-9 else float('nan')
    print(f"  {a.zmin:g}-{a.zmax:g} A: E_felt {ef:+.3f}, E_tot {et:+.3f}, E_free {efr:+.3f}, P/eps0 {pe:+.3f}")
    print(f"  P/eps0 / E_free = {pe / efr:.3f};  chi' = 4 pi sum(alpha)/V = {chi:.3f};  "
          f"near-field factor (E_felt - E_free)/(P/eps0) = {near:+.3f}")
    print(f"  with the depolarization field: P/eps0 = chi' E_free / (1 + chi' (1 - near)) = "
          f"{chi / (1 + chi * (1 - near)):.3f} E_free  (eps_inf ~ {1 / (1 - chi / (1 + chi * (1 - near))):.2f})")


if __name__ == '__main__':
    main()
