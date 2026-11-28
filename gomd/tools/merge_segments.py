"""
tools/merge_segments.py — join the restart segments of one constant-potential run
and report the electrode charge statistics (P6-0).

    python -m gomd.tools.merge_segments SEG1 SEG2 ... --out PREFIX
           [--skip-ps T] [--blocks 5] [--temp 300] [--bulk-halfwidth 10] [--dcd]

SEGk is a segment's output prefix (the --out path without '.out', e.g.
md-output/v2_seg3), in time order. Each segment's driver run wrote
SEGk_charges.csv, SEGk_profiles.npz and, with --traj-every, SEGk_traj.dcd/.pdb.

Writes PREFIX_charges.csv (rows on the run clock, the duplicate boundary rows
dropped), PREFIX_profiles.npz (summed accumulators), PREFIX_poisson.csv,
PREFIX_density.csv, PREFIX_traj.dcd (--dcd: frames joined) and
PREFIX_summary.txt. Statistics use the charge rows with time >= --skip-ps
(equilibration excluded); profiles sum the segments whose first sample is at or
after --skip-ps (they are accumulated per segment, so run equilibration and
production as separate segments).

Reported:
  mean and sd of Q_lower, Q_upper and every layer, with block errors (--blocks);
  sigma = Q/A in uC/cm^2; integral capacitance of the cell sigma/dV, uF/cm^2;
  differential capacitance from the charge fluctuations at constant potential,
  C_diff = <dQ^2> / (k_B T A) (e.g. Scalfi et al., JCP 153, 174704 (2020));
  Poisson drops: across the cell and at each interface against the bulk, and
  the per-interface integral capacitances sigma/|drop|.
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np

E_C = 1.602176634e-19
K_B = 1.380649e-23
SIGMA_UC_CM2 = E_C / 1e-16 * 1e6          # e/A^2 -> uC/cm^2 (1602.18)


def read_charges(path):
    with open(path) as fh:
        lines = [l.rstrip('\n') for l in fh]
    head = [l for l in lines if l.startswith('#')]
    body = [l for l in lines if l and not l.startswith('#')]
    cols = body[0].split(',')
    data = np.array([[float(v) for v in l.split(',')] for l in body[1:]]) if len(body) > 1 \
        else np.zeros((0, len(cols)))
    area = None
    for h in head:
        if 'Electrode area' in h:
            area = float(h.split('Electrode area')[1].split()[0])
    return cols, data, area, head


def block_err(v, nb):
    v = np.asarray(v, float)
    n = len(v) // nb
    if nb < 2 or n < 1:
        return float('nan')
    m = v[:n * nb].reshape(nb, n).mean(1)
    return float(m.std(ddof=1) / np.sqrt(nb))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('segments', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--skip-ps', type=float, default=0.0)
    ap.add_argument('--blocks', type=int, default=5)
    ap.add_argument('--temp', type=float, default=300.0)
    ap.add_argument('--bulk-halfwidth', type=float, default=10.0)
    ap.add_argument('--dcd', action='store_true', help='also join the segments\' trajectories')
    a = ap.parse_args(argv)
    segs = [s[:-4] if s.endswith('.out') else s for s in a.segments]
    lines = []

    def say(s=''):
        print(s); lines.append(s)

    # each segment is valid up to its last saved state: the time of its profile sums,
    # written at every restart and at the end (a segment whose session died
    # continues from that restart, so its later output is an abandoned branch)
    t_end = {}
    for s in segs:
        z = np.load(s + '_profiles.npz')
        t_end[s] = float(z['meta_t_last'])
    # ---- charges ----
    cols = None; rows = []; area = None; t_last = -np.inf
    for s in segs:
        c, d, ar, _ = read_charges(s + '_charges.csv')
        if cols is None:
            cols = c; area = ar
        elif c != cols:
            raise SystemExit(f"{s}_charges.csv: other columns than the first segment")
        it = cols.index('time_ps')
        n_all = len(d)
        d = d[d[:, it] <= t_end[s] + 1e-9]
        if len(d) < n_all:
            say(f"segment {s}: {n_all - len(d)} charge rows after its last saved state "
                f"(t = {t_end[s]:.3f} ps) dropped")
        d = d[d[:, it] > t_last + 1e-9]
        if len(d):
            t_last = d[-1, it]
        rows.append(d)
        say(f"segment {s}: {len(d)} charge rows, t = {d[0, it]:.3f}..{d[-1, it]:.3f} ps" if len(d)
            else f"segment {s}: no new charge rows")
    Q = np.concatenate(rows)
    with open(a.out + '_charges.csv', 'w') as fh:
        fh.write(f"# merged from {len(segs)} segments: {', '.join(segs)}\n")
        fh.write(",".join(cols) + "\n")
        for r in Q:
            fh.write(",".join(f"{v:.8f}" if j else f"{int(v)}" for j, v in enumerate(r)) + "\n")
    it = cols.index('time_ps')
    sel = Q[:, it] >= a.skip_ps
    P = Q[sel]
    dv = float(P[-1, cols.index('dV_V')]) if len(P) else float('nan')
    say(f"\ncharge statistics over t >= {a.skip_ps:g} ps: {len(P)} rows "
        f"({P[0, it]:.3f}..{P[-1, it]:.3f} ps), dV {dv:+.4f} V, electrode area {area:.4f} A^2, "
        f"{a.blocks} blocks")
    stats = {}
    for name in cols[3:]:
        if name.startswith('dV_el') or name.startswith('phi_rms'):
            continue
        v = P[:, cols.index(name)]
        stats[name] = (v.mean(), v.std(), block_err(v, a.blocks))
        say(f"  {name:<12s} mean {v.mean():+.5f} e  sd {v.std():.5f}  block error {stats[name][2]:.5f}")
    ql, qu = stats['Q_lower'], stats['Q_upper']
    sig = 0.5 * (qu[0] - ql[0]) / area * SIGMA_UC_CM2
    sig_err = 0.5 * np.hypot(qu[2], ql[2]) / area * SIGMA_UC_CM2
    say(f"  sigma (upper - lower)/2 = {sig:+.4f} +- {sig_err:.4f} uC/cm^2")
    if dv:
        say(f"  integral capacitance of the cell sigma/dV = {sig / dv:.4f} +- {sig_err / abs(dv):.4f} uF/cm^2")
    var = P[:, cols.index('Q_upper')].var()
    cd = var * E_C ** 2 / (K_B * a.temp * area * 1e-20) * 100.0           # F/m^2 -> uF/cm^2
    nb = len(P) // a.blocks
    vb = [P[k * nb:(k + 1) * nb, cols.index('Q_upper')].var() for k in range(a.blocks)] if nb > 1 else []
    cd_err = (np.std(vb, ddof=1) / np.sqrt(len(vb)) * E_C ** 2 / (K_B * a.temp * area * 1e-20) * 100.0
              if len(vb) > 1 else float('nan'))
    say(f"  differential capacitance <dQ^2>/(k_B T A) = {cd:.4f} +- {cd_err:.4f} uF/cm^2 "
        f"(T {a.temp:g} K; <dQ^2> {var:.3e} e^2)")

    # ---- profiles ----
    from gomd.profiles_io import load_sums, write_profiles, save_sums
    use = []
    for s in segs:
        z = np.load(s + '_profiles.npz')
        tf = float(z['meta_t_first']); n = int(z['n'])
        dt_s = float(z['meta_every']) * float(z['meta_dt_fs']) / 1000.0
        if n and tf >= a.skip_ps - dt_s - 1e-9:
            use.append(s + '_profiles.npz')
        else:
            say(f"profiles: {s} left out ({n} samples from t = {tf:.3f} ps)")
    if use:
        sums, meta = load_sums(use)
        save_sums(a.out + '_profiles.npz', sums, {k: v for k, v in meta.items() if k != 'n_files'})
        res = write_profiles(a.out, sums, meta, bulk_halfwidth=a.bulk_halfwidth)
        say(f"\nprofiles from {len(use)} segments, {res['samples']} samples, t = "
            f"{float(meta['t_first']):.3f}..{float(meta['t_last']):.3f} ps -> {a.out}_poisson.csv, "
            f"{a.out}_density.csv")
        say(f"  Poisson drop across the cell {res['drop_cell']:+.4f} V (applied {dv:+.4f} V)")
        say(f"  against the bulk (middle {2 * a.bulk_halfwidth:g} A of the gap): lower electrode "
            f"{res['drop_lower']:+.4f} V, upper {res['drop_upper']:+.4f} V")
        for lab, d in (('lower', res['drop_lower']), ('upper', res['drop_upper'])):
            if abs(d) > 1e-6:
                say(f"  integral capacitance at the {lab} interface sigma/|drop| = {abs(sig / d):.4f} uF/cm^2")

    # ---- trajectory ----
    if a.dcd:
        from gomd.io.trajectory import read_dcd, DCDWriter
        w = None; nf = 0; t_prev = -np.inf
        for s in segs:
            fr, cells, h = read_dcd(s + '_traj.dcd')
            if w is None:
                w = DCDWriter(a.out + '_traj.dcd', h['natom'], h['dt_fs'], h['nsavc'], istart=h['istart'],
                              title=f"GOMD merged {a.out}")
            for k, (f_, c) in enumerate(zip(fr, cells)):
                t_f = (h['istart'] + k * h['nsavc']) * h['dt_fs'] / 1000.0      # run clock, ps
                if t_f <= t_prev + 1e-9 or t_f > t_end[s] + 1e-9:
                    continue
                w.write(f_, (c[0], c[2], c[5])); nf += 1; t_prev = t_f
        if w is not None:
            w.close()
            import shutil
            shutil.copyfile(segs[0] + '_traj.pdb', a.out + '_traj.pdb')
            say(f"\ntrajectory: {nf} frames -> {a.out}_traj.dcd (+ .pdb)")
    with open(a.out + '_summary.txt', 'w') as fh:
        fh.write("\n".join(lines) + "\n")
    return 0


if __name__ == '__main__':
    sys.exit(main())
