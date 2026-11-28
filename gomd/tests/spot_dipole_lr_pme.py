"""tests/spot_dipole_lr_pme.py — P7-1 spot check of the engine's long-range dipole term
against the numpy reference on md-input3 (seed of the P7-2 check).

    python gomd/tests/spot_dipole_lr_pme.py BETA SPACING ORDER (from the project root,
                                                            the 0 V restart in md-output)

Dipoles on 300 random polarizable sites; GOMD T_LR = (town with dipole_lr - town
without) + lr_field, against ewald2d_ref.dipole_lr. Prints the field and force
differences (PME discretization) and the operator symmetry."""
import sys, io, contextlib, time
sys.path.insert(0, '.'); sys.path.insert(0, 'pkg')
import numpy as np
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from gomd.io.assembly_loader import load_m2_system
from gomd.forces.neighbor import build_neighbor_pairs
from gomd.forces.ewald import build_kvectors
from gomd.forces.pme import make_recip_pme
from gomd.forces.polarization_full import make_polarization_parts
from gomd.forces import ewald2d_ref as R

with contextlib.redirect_stdout(io.StringIO()):
    D = load_m2_system('md-output/edl_v0_seg002_restart', 'pkg')
box = np.asarray(D['box']); print('box', box)
D['pol_data']['tolpol'] = 1e-9
beta = float(sys.argv[1]); spacing = float(sys.argv[2]); order = int(sys.argv[3])
recip = make_recip_pme(D['box'], D['q'], D['alpha'], spacing=spacing, order=order, slab=True, dipole_beta=beta)
kx, ky, kz = build_kvectors(D['box'], *D['klimit'])
x = np.asarray(D['x'])
ii, jj = build_neighbor_pairs(x, D['box'], D['rcut'], skin=1.0, exclusions=D['excl_set'])
print('pairs', ii.size)
on = make_polarization_parts(D, kx, ky, kz, solver='pcg', recip=recip, dipole_lr=True)
off = make_polarization_parts(D, kx, ky, kz, solver='pcg', recip=recip, dipole_lr=False)
print('excluded polarizable pairs', on['n_lr_excl'])
rng = np.random.default_rng(7)
pol = np.flatnonzero(np.asarray(D['pol_data']['alpha_atom']) > 0)
sub = np.sort(rng.choice(pol, 300, replace=False))
mu = np.zeros((D['nat'], 3)); mu[sub] = rng.normal(0, 0.2, (300, 3))
xj = jnp.asarray(x); ij = jnp.asarray(ii); jjj = jnp.asarray(jj); muj = jnp.asarray(mu)
t = time.time()
Gon = on['geometry'](xj, ij, jjj); Goff = off['geometry'](xj, ij, jjj)
T_lr = (on['town'](muj, Gon, ij, jjj) - off['town'](muj, Goff, ij, jjj)) + on['lr_field'](muj, Gon)
T_lr = np.asarray(T_lr)
print(f'GOMD T_LR in {time.time() - t:.1f} s')
# reference: dipoles on the subset only; field at the subset sites
t = time.time()
xs = x[sub].copy()
xs[:, :2] = np.mod(xs[:, :2], box[:2])
_, Eref, Fref = R.dipole_lr(xs, mu[sub], box, beta, float(D['rcut']))
print(f'reference in {time.time() - t:.1f} s')
E_g = T_lr[sub]
err = np.abs(E_g - Eref)
print(f'field at the dipole sites: |E_ref| max {np.abs(Eref).max():.3e}, rms {np.sqrt((Eref**2).mean()):.3e}; '
      f'|diff| max {err.max():.3e}, rms {np.sqrt((err**2).mean()):.3e} '
      f'(rel max {err.max() / np.abs(Eref).max():.2e}, rel rms {np.sqrt((err**2).mean() / (Eref**2).mean()):.2e})')
# forces of the T_LR term at fixed mu
F_g = np.asarray(on['force_parts']['lr'](xj, muj, Gon, ij, jjj))[sub]
ef = np.abs(F_g - Fref)
print(f'T_LR forces: |F_ref| max {np.abs(Fref).max():.3e}; |diff| max {ef.max():.3e} (rel {ef.max() / np.abs(Fref).max():.2e}), '
      f'rel rms {np.sqrt((ef**2).mean() / (Fref**2).mean()):.2e}')
# symmetry <a, T b> = <T a, b> of the LR operator (k-space + self + planar + excluded)
b2 = np.zeros_like(mu); b2[sub] = rng.normal(0, 0.2, (300, 3))
Ta = np.asarray(on['lr_field'](muj, Gon)); Tb = np.asarray(on['lr_field'](jnp.asarray(b2), Gon))
print(f'symmetry: <b, T a> {np.sum(b2 * Ta):+.12e}  <a, T b> {np.sum(mu * Tb):+.12e}')
