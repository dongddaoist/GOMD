"""Export a GOMD bulk system (arrays + GOMD's own PME energy and forces) for an OpenMM port.

    JAX_PLATFORMS=cpu python export_bulk.py INPUT_DIR OUT.npz

Runs in the gomd env. The output holds force-field parameters derived from ff.dat:
it stays on this machine (WSL ~/omm_bench), it is not copied anywhere else.
"""
import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
sys.path.insert(0, os.getcwd())
import numpy as np, jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from gomd.io.assembly_loader import load_m2_system
from gomd.main_scan import build_Dj
from gomd.forces.neighbor import build_neighbor_pairs
from gomd.forces.ewald import build_kvectors, self_energy
from gomd.forces.pme import make_recip_pme
from gomd.forces.all_forces import compute_all_forces
from gomd.forces.dummy import update_dummy_coords, dummy_force_redistribution

src, out = sys.argv[1], sys.argv[2]
D = load_m2_system(src, 'pkg')
Dj = build_Dj(D); Dj['use_segsum_pair'] = False            # fp64 pair kernel
nat = D['nat']; box = jnp.asarray(D['box'], jnp.float64); dm = Dj['dummy']
x = update_dummy_coords(Dj['x'], dm['jik'], dm['adummy'], dm['bdummy'], dm['cdummy'], box, nat)
ii, jj = build_neighbor_pairs(np.asarray(x), D['box'], D['rcut'], skin=1.0, exclusions=D['excl_set'])
R = make_recip_pme(D['box'], D['q'], D['alpha'], spacing=1.0, order=5)      # OpenMM: order 5
kx, ky, kz = [jnp.asarray(a) for a in build_kvectors(D['box'], *D['klimit'])]
ews = self_energy(D['q'], D['alpha'])
rt = R['tables'](x)
pe, f, comps = compute_all_forces(x, Dj, jnp.asarray(ii), jnp.asarray(jj), kx, ky, kz, ews,
                                  recip_ef=(R['energy'](rt), R['force'](rt)))
f = dummy_force_redistribution(f, x, dm['jik'], dm['adummy'], dm['bdummy'], dm['cdummy'], box, nat)
print(f"{src}: nat {nat}, box {np.asarray(box).round(4)}, PME grid {R['grid']}, PE {float(pe):.4f} kcal/mol")
for k, v in comps.items():
    print(f"   {k}: {float(v):.4f}")
excl = np.array(sorted(D['excl_set']), np.int64).reshape(-1, 2)
pdat = D.get('pol_data') or {}
np.savez(out,
         box=np.asarray(box), x=np.asarray(x), v=np.asarray(D['v']), mass=np.asarray(D['mass']),
         q=np.asarray(D['q']), ldummy=np.asarray(D['ldummy'], bool), atomtype=np.asarray(D['atomtype']),
         vdw_type=np.asarray(D['vdw_type']), vdw_A=np.asarray(D['vdw_A']), vdw_B=np.asarray(D['vdw_B']),
         vdw_C6=np.asarray(D['vdw_C6']), excl=excl,
         con_i=np.asarray(D['con']['con_i']), con_j=np.asarray(D['con']['con_j']),
         con_d=np.sqrt(np.asarray(D['con']['d2'])),
         bonds=np.asarray(D['conn']['bonds']), stretch=np.asarray(D['ffb']['stretch']),
         bends=np.asarray(D['conn']['bends']), bend=np.asarray(D['ffb']['bend']),
         torts=np.asarray(D['conn']['torts']), twist=np.asarray(D['ffb']['twist']),
         nprms=np.asarray(D['ffb']['nprms']),
         jik=np.asarray(D['dummy']['jik']), adummy=np.asarray(D['dummy']['adummy']),
         bdummy=np.asarray(D['dummy']['bdummy']), cdummy=np.asarray(D['dummy']['cdummy']),
         alpha=float(D['alpha']), rcut=float(D['rcut']), dt=float(D['dt']), Tset=float(D['ensemble']['Tset']),
         alpha_atom=np.asarray(pdat.get('alpha_atom', np.zeros(nat))),
         c1=np.asarray(pdat.get('c1', np.zeros((1, 1)))),
         pe=float(pe), f=np.asarray(f), comps=np.array([float(comps[k]) for k in comps]),
         comp_names=np.array(list(comps)), pme_grid=np.array(R['grid']))
print("wrote", out)
