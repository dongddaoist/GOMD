"""Scratch (P7-2): polarization results of one gomd tree (sys.argv[1] on sys.path),
on the CPU, saved to sys.argv[2] (npz); the off path of the current code is compared
bit for bit with the rebuilt pre-P7 tree."""
import sys, io, contextlib
sys.path.insert(0, sys.argv[1]); sys.path.insert(1, 'pkg')
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import gomd
print('gomd from', gomd.__file__)
from gomd.io.assembly_loader import load_m2_system
from gomd.electrodes import prepare_electrodes
from gomd.forces.ewald import build_kvectors
from gomd.forces.neighbor import build_neighbor_pairs
from gomd.forces.pme import make_recip_pme
from gomd.forces.polarization_full import make_polarization_parts
from gomd.cpm import make_cpm, coupled_solve
out = {}
with contextlib.redirect_stdout(io.StringIO()):
    D = load_m2_system('md-input3', 'pkg')
info = prepare_electrodes(D, 'first:1792', 'last:1792', 'flat', 205.0, D['rcut'] + 1.0, emit=lambda s: None)
D['pol_data']['tolpol'] = 1e-12
frozen = D['frozen']
kx, ky, kz = build_kvectors(D['box'], *D['klimit'])
recip = make_recip_pme(D['box'], D['q'], D['alpha'], spacing=1.0, order=6, slab=True)
pol = make_polarization_parts(D, kx, ky, kz, scf_max_iter=400, solver='pcg', recip=recip)
cpm = make_cpm(D, recip, info['lower_idx'], info['upper_idx'], -1.0, 1.0, emit=lambda s: None)
ii, jj = build_neighbor_pairs(np.asarray(D['x']), D['box'], D['rcut'], skin=1.0, exclusions=D['excl_set'])
keep = ~(frozen[ii] & frozen[jj]); ii, jj = jnp.asarray(ii[keep]), jnp.asarray(jj[keep])
x = jnp.asarray(D['x'])
e, f, mu, st = jax.jit(pol['compute'])(x, ii, jj)
out.update(slab_e=np.asarray(e), slab_f=np.asarray(f), slab_mu=np.asarray(mu))
is_e = np.zeros(D['nat'], bool); is_e[cpm['eidx']] = True
xcap = int(np.sum(is_e[np.asarray(ii)] != is_e[np.asarray(jj)]) * 1.3) + 64
rt0 = jax.jit(recip['tables'])(x)
ctx = jax.jit(lambda x_, i_, j_, p_: cpm['prep'](x_, i_, j_, xcap, p_))(x, ii, jj, rt0['phi'])
q_e, mu_c, niter, r, E_pol, G = jax.jit(lambda x_, i_, j_, c_, r_: coupled_solve(cpm, pol, x_, i_, j_, c_, r_, None))(x, ii, jj, ctx, rt0)
out.update(cpm_q=np.asarray(q_e), cpm_mu=np.asarray(mu_c), cpm_e=np.asarray(E_pol), cpm_n=np.asarray(niter))
fc = jax.jit(pol['forces'])(x, mu_c, G, ii, jj, rt0)
out.update(cpm_f=np.asarray(fc))
with contextlib.redirect_stdout(io.StringIO()):
    B = load_m2_system('md-input', 'pkg')
B['pol_data']['tolpol'] = 1e-12
kxb, kyb, kzb = build_kvectors(B['box'], *B['klimit'])
pb = make_polarization_parts(B, kxb, kyb, kzb, solver='pcg', scf_max_iter=200)
ib, jb = build_neighbor_pairs(np.asarray(B['x']), B['box'], B['rcut'], skin=1.0, exclusions=B['excl_set'])
e, f, mu, st = jax.jit(pb['compute'])(jnp.asarray(B['x']), jnp.asarray(ib), jnp.asarray(jb))
out.update(bulk_e=np.asarray(e), bulk_f=np.asarray(f), bulk_mu=np.asarray(mu))
np.savez(sys.argv[2], **out)
print('saved', sys.argv[2], {k: (v.shape if v.ndim else float(v)) for k, v in out.items()})
