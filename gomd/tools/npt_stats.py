"""
tools/npt_stats.py — statistics of an NPT run from <out>_npt.csv (task 4, N2).

    python -m gomd.tools.npt_stats RUN_npt.csv [MORE_npt.csv ...] [--discard PS]
                                   [--blocks 10] [--T 296.15] [--log RUN.out] [--dt 0.5]

Several files (restart segments of one run) are joined in the order given. After
dropping the first --discard ps of the run clock it prints:
  * <P_int> and <V> with standard errors from --blocks block means, and the density;
  * the integrated autocorrelation time of V (summed to the first zero of the
    autocorrelation function) and the number of independent samples;
  * the compressibility from the volume fluctuations, beta_T = <dV^2> / (kT <V>),
    with its standard error from the block variances.
--log RUN.out [...]: the run logs; fits the slope of H_npt (with --barostat-check) and
of H_ext against time over the kept steps (step counts from each log's start; the
logs are taken as consecutive segments). --dt: time step in fs for the logs.
"""
from __future__ import annotations
import argparse, sys
import numpy as np

from gomd.thermostat import GASK_KCAL
from gomd.virial import ATM_PER_KCAL_MOL_A3


def read_csv(path):
    """A GOMD CSV: '#' comment lines (which may hold commas), then a header line,
    then numbers. Returns {column: array}."""
    names = None; rows = []
    for line in open(path):
        if line.startswith('#') or not line.strip():
            continue
        tok = line.strip().split(',')
        if names is None:
            names = tok
            continue
        rows.append([float(t) for t in tok])
    a = np.asarray(rows, float).reshape(-1, len(names))
    return {n: a[:, k] for k, n in enumerate(names)}


def read_npt(paths):
    parts = [read_csv(p) for p in paths]
    return {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}


def tau_int(x, dt):
    """Integrated autocorrelation time (same unit as dt), summed to the first zero."""
    x = np.asarray(x, float) - np.mean(x)
    n = x.size
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf = acf / acf[0]
    k0 = np.argmax(acf < 0) if np.any(acf < 0) else n
    return dt * (0.5 + float(np.sum(acf[1:k0])))


def block_stats(x, nb):
    b = np.array_split(np.asarray(x, float), nb)
    means = np.array([bb.mean() for bb in b])
    return means, float(np.std(means, ddof=1) / np.sqrt(nb))


def read_log(paths, dt_fs):
    """(time ps, H_ext, H_npt or None) from consecutive run logs."""
    t, he, hn = [], [], []
    off = 0
    for p in paths:
        cols = None; last = 0
        for line in open(p):
            tok = line.split()
            if tok and tok[0] == 'step' and 'PE' in tok:
                cols = tok
                continue
            if cols and tok and tok[0].isdigit() and len(tok) == len(cols):
                s = int(tok[0]); last = s
                t.append((off + s) * dt_fs / 1000.0)
                he.append(float(tok[cols.index('H_ext')]))
                hn.append(float(tok[cols.index('H_npt')]) if 'H_npt' in cols else np.nan)
        off += last
    hn = np.asarray(hn)
    return np.asarray(t), np.asarray(he), (None if np.all(np.isnan(hn)) else hn)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('csv', nargs='+')
    ap.add_argument('--discard', type=float, default=0.0, help='ps dropped from the start')
    ap.add_argument('--blocks', type=int, default=10)
    ap.add_argument('--T', type=float, default=296.15)
    ap.add_argument('--log', nargs='*', default=None)
    ap.add_argument('--dt', type=float, default=0.5)
    args = ap.parse_args(argv)
    a = read_npt(args.csv)
    t = a['time_ps']
    keep = t >= t[0] + args.discard
    t = t[keep]; V = a['V_A3'][keep]; P = a['P_atm'][keep]; rho = a['density_g_cm3'][keep]
    if V.size < 2 * args.blocks:
        raise SystemExit(f'only {V.size} samples after --discard {args.discard}')
    ds = float(np.median(np.diff(t)))
    kT = GASK_KCAL * args.T
    _, se_P = block_stats(P, args.blocks)
    _, se_V = block_stats(V, args.blocks)
    _, se_r = block_stats(rho, args.blocks)
    tV = tau_int(V, ds); tP = tau_int(P, ds)
    beta = float(np.var(V) / (kT * np.mean(V)) / ATM_PER_KCAL_MOL_A3)
    bv = np.array([np.mean((bb - V.mean()) ** 2) for bb in np.array_split(V, args.blocks)])
    se_b = float(np.std(bv, ddof=1) / np.sqrt(args.blocks)) / (kT * np.mean(V)) / ATM_PER_KCAL_MOL_A3
    span = t[-1] - t[0]
    print(f"{', '.join(args.csv)}: {V.size} samples every {ds * 1000:g} fs over {span:.2f} ps "
          f"(t {t[0]:.3f}..{t[-1]:.3f} ps; first {args.discard:g} ps dropped)")
    print(f"  P_int   {P.mean():+9.2f} +- {se_P:.2f} atm   (std {P.std():.1f}; tau_int {tP * 1000:.0f} fs)")
    print(f"  V       {V.mean():10.2f} +- {se_V:.2f} A^3  (std {V.std():.2f}; tau_int {tV:.3f} ps, "
          f"{span / (2 * tV):.0f} independent samples)")
    print(f"  density {rho.mean():.5f} +- {se_r:.5f} g/cm^3")
    print(f"  beta_T = <dV^2>/(kT <V>) = {beta:.4g} +- {se_b:.2g} 1/atm  (T {args.T:g} K, "
          f"{args.blocks} blocks; the compressibility when all three axes are free)")
    # semi-isotropic / anisotropic runs (N3): each group's pressure and the box shape
    gcols = [c for c in a if c.startswith('P_') and c.endswith('_atm') and c != 'P_atm']
    for c in gcols:
        x = a[c][keep]
        print(f"  {c[:-4]:<7} {x.mean():+9.2f} +- {block_stats(x, args.blocks)[1]:.2f} atm")
    L = np.stack([a['Lx_A'][keep], a['Ly_A'][keep], a['Lz_A'][keep]], axis=1)
    if np.ptp(L / L[:, :1], axis=0).max() > 1e-9:          # the shape changes
        se_L = [block_stats(L[:, k], args.blocks)[1] for k in range(3)]
        print("  box     " + "  ".join(f"L{'xyz'[k]} {L[:, k].mean():.4f} +- {se_L[k]:.4f}" for k in range(3))
              + f" A; Lx/Lz {L[0, 0] / L[0, 2]:.4f} -> {L[-1, 0] / L[-1, 2]:.4f}, Ly/Lz "
              f"{L[0, 1] / L[0, 2]:.4f} -> {L[-1, 1] / L[-1, 2]:.4f}")
    if args.log:
        tl, he, hn = read_log(args.log, args.dt)
        sel = tl >= tl[0] + args.discard if tl.size else tl
        for lab, h in (('H_ext', he), ('H_npt', hn)):
            if h is None or np.sum(sel) < 3:
                continue
            sl = float(np.polyfit(tl[sel], h[sel], 1)[0])
            print(f"  {lab}: slope {sl:+.4f} kcal/mol/ps over {tl[sel][-1] - tl[sel][0]:.1f} ps "
                  f"(range {h[sel].min():.3f}..{h[sel].max():.3f})")
    return 0


if __name__ == '__main__':
    sys.exit(main())
