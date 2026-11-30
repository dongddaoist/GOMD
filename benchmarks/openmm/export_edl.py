"""Export the md-input3 EDL cell (a GOMD slab restart) for the OpenMM constant-potential benchmark.

    JAX_PLATFORMS=cpu python export_edl.py RESTART_DIR OUT.npz [NLOW NUP]

Electrodes: the first NLOW and the last NUP atoms (md-input3: 1,792 each). The slab box of
the restart is kept, so both codes run the same cell and PME grid. Runs in the gomd env;
the output holds force-field parameters derived from ff.dat and stays in WSL ~/omm_bench.
"""
import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
sys.path.insert(0, os.getcwd())
import numpy as np, jax
jax.config.update('jax_enable_x64', True)
from gomd.io.assembly_loader import load_m2_system
from gomd.forces.dummy import update_dummy_coords
import jax.numpy as jnp

src, out = sys.argv[1], sys.argv[2]
nlo = int(sys.argv[3]) if len(sys.argv) > 3 else 1792
nup = int(sys.argv[4]) if len(sys.argv) > 4 else 1792
D = load_m2_system(src, 'pkg')
nat = D['nat']; box = np.asarray(D['box'], float)
dm = D['dummy']
x = np.asarray(update_dummy_coords(jnp.asarray(D['x']), jnp.asarray(dm['jik']), jnp.asarray(dm['adummy']),
                                   jnp.asarray(dm['bdummy']), jnp.asarray(dm['cdummy']), jnp.asarray(box), nat))
real = np.flatnonzero(~np.asarray(D['ldummy'], bool))
lower = real[:nlo]; upper = real[-nup:]
pdat = D.get('pol_data') or {}
excl = np.array(sorted(D['excl_set']), np.int64).reshape(-1, 2)
print(f"{src}: nat {nat}, box {box.round(3)}, electrodes {lower.size} + {upper.size}, "
      f"z lower {x[lower, 2].mean():.2f}, upper {x[upper, 2].mean():.2f} A")
np.savez(out, box=box, x=x, v=np.asarray(D['v']), mass=np.asarray(D['mass']), q=np.asarray(D['q']),
         ldummy=np.asarray(D['ldummy'], bool), vdw_type=np.asarray(D['vdw_type']),
         vdw_A=np.asarray(D['vdw_A']), vdw_B=np.asarray(D['vdw_B']), vdw_C6=np.asarray(D['vdw_C6']),
         excl=excl, con_i=np.asarray(D['con']['con_i']), con_j=np.asarray(D['con']['con_j']),
         con_d=np.sqrt(np.asarray(D['con']['d2'])), bonds=np.asarray(D['conn']['bonds']),
         stretch=np.asarray(D['ffb']['stretch']), bends=np.asarray(D['conn']['bends']),
         bend=np.asarray(D['ffb']['bend']), torts=np.asarray(D['conn']['torts']),
         twist=np.asarray(D['ffb']['twist']), nprms=np.asarray(D['ffb']['nprms']),
         jik=np.asarray(dm['jik']), adummy=np.asarray(dm['adummy']), bdummy=np.asarray(dm['bdummy']),
         cdummy=np.asarray(dm['cdummy']), alpha=float(D['alpha']), rcut=float(D['rcut']),
         dt=float(D['dt']), Tset=float(D['ensemble']['Tset']),
         alpha_atom=np.asarray(pdat.get('alpha_atom', np.zeros(nat))),
         lower=lower, upper=upper, eta=1.979,
         pme_grid=np.array([int(np.ceil(L)) for L in box]))
print("wrote", out)
