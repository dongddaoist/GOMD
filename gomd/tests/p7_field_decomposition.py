"""tests/p7_field_decomposition.py — P7-3: on one 0 V frame (md-output/edl_v0_seg002_restart),
the alpha-weighted mean z-field the induced dipoles feel in the bulk (60-150 A), split into
the charges (force field + electrode Gaussians), the APPLE&P dipole pairs and T_LR, with the
term off and on (coupled CPM solve at 0 V, tolpol 1e-12), against the Poisson E_free and P/eps0.

    python gomd/tests/p7_field_decomposition.py      (from the project root)
"""
import sys, io, contextlib
sys.path.insert(0, '.'); sys.path.insert(0, 'pkg')
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from gomd.io.assembly_loader import load_m2_system
from gomd.electrodes import prepare_electrodes
from gomd.forces.ewald import build_kvectors
from gomd.forces.neighbor import build_neighbor_pairs
from gomd.forces.pme import make_recip_pme
from gomd.forces.polarization_full import make_polarization_parts
from gomd.cpm import make_cpm, coupled_solve
COUL = 14.399645; FAC = 4 * np.pi * COUL
with contextlib.redirect_stdout(io.StringIO()):
    D = load_m2_system('md-output/edl_v0_seg002_restart', 'pkg')
info = prepare_electrodes(D, 'first:1792', 'last:1792', 'flat', 205.0, D['rcut'] + 1.0, emit=lambda s: None)
D['pol_data']['tolpol'] = 1e-12
frozen = D['frozen']; box = np.asarray(D['box']); A = box[0] * box[1]
kx, ky, kz = build_kvectors(D['box'], *D['klimit'])
ii, jj = build_neighbor_pairs(np.asarray(D['x']), D['box'], D['rcut'], skin=1.0, exclusions=D['excl_set'])
keep = ~(frozen[ii] & frozen[jj]); ii, jj = jnp.asarray(ii[keep]), jnp.asarray(jj[keep])
x = jnp.asarray(D['x']); z = np.asarray(D['x'])[:, 2]
q = np.asarray(D['q'], float); alpha = np.asarray(D['pol_data']['alpha_atom'], float)
recip = make_recip_pme(D['box'], D['q'], D['alpha'], spacing=1.0, order=6, slab=True, dipole_beta=0.30)
on = make_polarization_parts(D, kx, ky, kz, scf_max_iter=400, solver='pcg', recip=recip, dipole_lr=True)
off = make_polarization_parts(D, kx, ky, kz, scf_max_iter=400, solver='pcg', recip=recip, dipole_lr=False)
cpm = make_cpm(D, recip, info['lower_idx'], info['upper_idx'], 0.0, 0.0, emit=lambda s: None)
is_e = np.zeros(D['nat'], bool); is_e[cpm['eidx']] = True
xcap = int(np.sum(is_e[np.asarray(ii)] != is_e[np.asarray(jj)]) * 1.3) + 64
rt0 = jax.jit(recip['tables'])(x)
ctx = jax.jit(lambda x_, i_, j_, p_: cpm['prep'](x_, i_, j_, xcap, p_))(x, ii, jj, rt0['phi'])
ctx = cpm['prep_coupling'](x, ctx)
G_on = jax.jit(on['geometry'])(x, ii, jj); G_off = jax.jit(off['geometry'])(x, ii, jj)
E_ff = np.asarray(jax.jit(on['field'])(x, ii, jj, rt0))
bulk = (z > 60) & (z < 150) & (alpha > 0)
w = alpha[bulk]

def avg(E):
    return float(np.sum(w * E[bulk, 2]) / w.sum()) * COUL

def poisson(qf, mu):
    dz = 0.1; edges = np.arange(0.0, box[2] + dz, dz); zc = 0.5 * (edges[1:] + edges[:-1])
    E_free = FAC * np.cumsum(np.histogram(z, edges, weights=qf)[0]) / A
    P = FAC * (np.histogram(z, edges, weights=mu[:, 2])[0] / dz) / A
    m = (zc > 60) & (zc < 150)
    return E_free[m].mean(), P[m].mean()

for lr in (False, True):
    p = on if lr else off; G = G_on if lr else G_off
    q_e, mu, niter, r, E_pol, _ = jax.jit(lambda x_, i_, j_, c_, r_: coupled_solve(cpm, p, x_, i_, j_, c_, r_, None))(x, ii, jj, ctx, rt0)
    Eq = E_ff + np.asarray(cpm['cfield'](x, ctx, q_e))
    Eapple = np.asarray(off['town'](mu, G_off, ii, jj))
    Elr = (np.asarray(on['town'](mu, G_on, ii, jj)) - Eapple + np.asarray(on['lr_field'](mu, G_on))) if lr else 0 * Eapple
    mu = np.asarray(mu); felt = mu / np.where(alpha > 0, alpha, 1.0)[:, None]
    qf = q.copy(); qf[cpm['eidx']] = np.asarray(q_e)
    Ef, Pe = poisson(qf, mu)
    print(f"\n{'ON ' if lr else 'OFF'}: Q_lower {float(np.asarray(q_e)[:1792].sum()):+.4f} e; alpha-weighted bulk means of E_z (V/A):")
    print(f"   felt mu/alpha {avg(felt):+.4f} = charges {avg(Eq):+.4f} + APPLE&P dipoles {avg(Eapple):+.4f} + T_LR {avg(Elr):+.4f}"
          f"  (sum {avg(Eq) + avg(Eapple) + avg(Elr):+.4f})")
    print(f"   Poisson: E_free {Ef:+.4f}, P/eps0 {Pe:+.4f}, E_tot {Ef - Pe:+.4f};  dipole part / (P/eps0): APPLE&P "
          f"{avg(Eapple) / Pe:+.3f}, T_LR {avg(Elr) / Pe:+.3f}; charges / E_free {avg(Eq) / Ef:.3f}")
