"""
tests/check_npt_run.py — check a finished NPT run against the C-rescale equation (task 4, N2).

    python -m gomd.tests.check_npt_run RUN_npt.csv --tau-p 0.5 --compressibility 4.5e-5
                                       [--pressure 1] [--pcouple-every 10] [--dt 0.5]
                                       [--T 296.15] [--barostat-seed 1] [--discard 20]

Give the run's own barostat options. Every row of <out>_npt.csv holds the volume and P_int of
the state a move was drawn from, and the next row the volume after the move, so each move's
noise number can be recovered:

    R_k = (ln(V_k+1 / V_k) + (beta_T / tau_p)(P0 - P_k) h) / sqrt(2 kT beta_T h / (V_k tau_p)).

  1. R_k must equal the generator's number for that step, fold_in(PRNGKey(seed), step0 + n_k)
     (CSV rounding: about 1e-6). This checks the whole move in the MD: P_int, V, the
     constants, the noise and its step, and that every move was applied once.
  2. The recovered numbers are standard normal (mean, variance).
  3. In stationary state the moves add up exactly:
        <P_int> - P0 = (d eps_total - sum_k sigma_k R_k) tau_p / (beta_T h N),
     so the offset of the measured mean pressure from P0 is split into the net volume change
     and the noise sum, whose 1-sigma width is the honest error of <P_int>.
With --pcouple semiisotropic|anisotropic [--pcouple-fixed AXES] (N3) the same is done per
group of axes g, from eps_g = sum_{a in g} ln L_a and the CSV's P_<group>_atm columns, with
beta_T n_g / 3 in place of beta_T (barostat.make_crescale).
Exit code 0 when 1 and 2 pass.
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('--tau-p', type=float, required=True)
    ap.add_argument('--compressibility', type=float, required=True)
    ap.add_argument('--pressure', type=float, default=1.0)
    ap.add_argument('--pcouple-every', type=int, default=10)
    ap.add_argument('--dt', type=float, default=0.5)
    ap.add_argument('--T', type=float, default=296.15)
    ap.add_argument('--barostat-seed', type=int, default=1)
    ap.add_argument('--discard', type=float, default=0.0, help='ps dropped for 2 and 3')
    ap.add_argument('--pcouple', default='isotropic',
                    choices=['isotropic', 'semiisotropic', 'anisotropic'])
    ap.add_argument('--pcouple-fixed', default='')
    args = ap.parse_args(argv)
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    from gomd.tools.npt_stats import read_csv
    from gomd.thermostat import GASK_KCAL
    from gomd.virial import ATM_PER_KCAL_MOL_A3 as ATM
    from gomd.barostat import coupling_groups

    a = read_csv(args.csv)
    t, V, st = a['time_ps'], a['V_A3'], a['step'].astype(np.int64)
    groups, labels = coupling_groups(args.pcouple, args.pcouple_fixed)
    G = len(labels); ng = groups.sum(axis=1)
    if G == 1:
        Pg = a['P_atm'][:, None]
    else:
        Pg = np.stack([a[f'P_{l}_atm'] for l in labels], axis=1)
    lnL = np.log(np.stack([a['Lx_A'], a['Ly_A'], a['Lz_A']], axis=1))
    eps = lnL @ groups.T                                     # eps_g = sum_{a in g} ln L_a
    if G == 1 and ng[0] == 3:
        eps = np.log(V)[:, None]                             # the same, from the 4-decimal volume
    if np.any(np.diff(st) != args.pcouple_every):
        raise SystemExit('the CSV rows are not consecutive moves (joined segments? give one run)')
    step0 = int(round((t[0] - st[0] * args.dt / 1000.0) * 1000.0 / args.dt))
    h = args.pcouple_every * args.dt / 1000.0
    kT = GASK_KCAL * args.T
    beta = args.compressibility * ATM                       # A^3 mol / kcal
    beta_g = beta * ng / 3.0
    tau = args.tau_p
    d = eps[1:] - eps[:-1]                                   # (moves, G)
    drift = -(beta_g / tau) * (args.pressure - Pg[:-1]) / ATM * h
    sig = np.sqrt(2.0 * kT * beta_g[None, :] * h / (V[:-1, None] * tau))
    R = (d - drift) / sig
    base = jax.random.PRNGKey(args.barostat_seed)
    if G == 1:
        gen = lambda n: jax.random.normal(jax.random.fold_in(base, n), (), jnp.float64)[None]
    else:
        gen = lambda n: jax.random.normal(jax.random.fold_in(base, n), (G,), jnp.float64)
    Rg = np.asarray(jax.vmap(gen)(jnp.asarray(step0 + st[:-1])))
    err = float(np.abs(R - Rg).max())
    ok1 = err < 1e-3
    print(f"{args.csv}: {R.shape[0]} moves from step {st[0]} (absolute step {step0 + st[0]}); "
          f"{args.pcouple} coupling, groups {' '.join(labels)}")
    print(f"  [{'PASS' if ok1 else 'FAIL'}] recovered noise = the generator's: max |diff| {err:.1e} "
          f"(rms {np.sqrt(np.mean((R - Rg) ** 2)):.1e})")
    k = t[:-1] >= t[0] + args.discard
    N = int(k.sum())
    ok2 = True
    for g, l in enumerate(labels):
        Rk, sk = Rg[k, g], sig[k, g]
        zm = Rk.mean() * np.sqrt(N)
        okg = abs(zm) < 4 and abs(Rk.var() - 1) < 5 * np.sqrt(2.0 / N)
        ok2 &= okg
        print(f"  [{'PASS' if okg else 'FAIL'}] group {l}, after {args.discard:g} ps, {N} moves: mean R "
              f"{Rk.mean():+.4f} (z {zm:+.1f}), variance {Rk.var():.4f}")
        de = float(eps[1:][k][-1, g] - eps[:-1][k][0, g])
        pref = tau / (args.compressibility * ng[g] / 3.0 * h * N)    # atm per unit of eps_g
        nz = float(np.sum(sk * Rk))
        print(f"      <P_{l}> - P0 = {Pg[:-1][k][:, g].mean() - args.pressure:+.2f} atm = net change "
              f"{de * pref:+.2f} - noise sum {nz * pref:+.2f} (1 sigma of the noise sum: "
              f"{np.sqrt(np.sum(sk ** 2)) * pref:.2f} atm)")
    return 0 if (ok1 and ok2) else 1


if __name__ == '__main__':
    sys.exit(main())
