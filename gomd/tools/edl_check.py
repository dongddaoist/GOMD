"""
tools/edl_check.py — progress check on an electrode run, running or finished, against
a reference run from the same start (P7-4, 2026-11-25).

    python -m gomd.tools.edl_check PREFIX [--ref REF1,REF2] [--block 20] [--edl 10]
           [--input-dir md-input3] [--ref-dir pkg]

PREFIX and each REF are output prefixes. Each needs PREFIX_charges.csv; the
trajectory part also uses PREFIX_traj.dcd and PREFIX_traj.pdb when present. A DCD
that is still being written is read up to its last complete frame. Several REF
prefixes are chained in time (segments of one run; a later one wins where they
overlap). A merged charges file works as a REF prefix too.

It prints, in --block ps blocks on the run clock:
  - Q_lower (e) for the run and the reference;
  - from the trajectories, the electrolyte's permanent-charge dipole M_z about the
    mid-plane (e A), and the net mobile charge (e) within --edl A of each
    electrode's inner layer;
  - per ion species, the number of molecules (by centre z) in each of those layers;
and, for the run, a linear trend of Q_lower over its second half with an error from
5 sub-block means.
"""
from __future__ import annotations
import argparse, contextlib, io, os, re, sys
import numpy as np


def read_charges(prefix):
    """(time_ps, Q_lower, inner-layer z of the lower / upper electrode or None)."""
    path = prefix + '_charges.csv'
    zl = zu = None
    t, ql = [], []
    cols = None
    with open(path) as f:
        for line in f:
            if line.startswith('#'):
                lo = [float(v) for v in re.findall(r'q_lower_\d+ (-?\d+\.\d+)', line)]
                up = [float(v) for v in re.findall(r'q_upper_\d+ (-?\d+\.\d+)', line)]
                if lo and up:
                    zl, zu = max(lo), min(up)
                continue
            if cols is None:
                cols = line.strip().split(',')
                it, iq = cols.index('time_ps'), cols.index('Q_lower')
                continue
            p = line.split(',')
            if len(p) == len(cols):
                t.append(float(p[it])); ql.append(float(p[iq]))
    return np.asarray(t), np.asarray(ql), zl, zu


def chain(parts):
    """Concatenate (t, y) pieces in order; a later piece replaces earlier times it covers."""
    t_all, y_all = np.zeros(0), None
    for t, y in parts:
        if len(t) == 0:
            continue
        if y_all is None:
            t_all, y_all = t, y
            continue
        keep = t_all < t[0] - 1e-9
        t_all = np.concatenate([t_all[keep], t])
        y_all = np.concatenate([y_all[keep], y], axis=0)
    return t_all, y_all


def read_traj(prefix, q, zl, zu, edl):
    """Per frame: time, M_z, net mobile charge near each electrode, ion counts there."""
    from gomd.io.trajectory import read_dcd
    dcd, pdb = prefix + '_traj.dcd', prefix + '_traj.pdb'
    if not (os.path.exists(dcd) and os.path.exists(pdb)):
        return None
    lines = [l for l in open(pdb) if l.startswith(('ATOM', 'HETATM'))]
    res = np.array([l[17:21].strip() for l in lines])
    rid = np.array([l[22:26].strip() + ':' + l[17:21].strip() for l in lines])
    fr, _, h = read_dcd(dcd)
    if len(fr) == 0:
        return None
    mob = res != 'GRA'
    ions = [r for r in dict.fromkeys(res[mob]) if r != 'DME']
    # molecule membership, for centre-of-site z per molecule
    uid, inv = np.unique(rid, return_inverse=True)
    mol_res = np.empty(len(uid), dtype=object)
    mol_res[inv] = res
    nsite = np.bincount(inv)
    zmid = 0.5 * (zl + zu)
    t = (h['istart'] + np.arange(len(fr)) * h['nsavc']) * h['dt_fs'] / 1000.0
    rows = []
    for k in range(len(fr)):
        z = fr[k][:, 2].astype(float)
        Mz = float(np.sum(q[mob] * (z[mob] - zmid)))
        inl = mob & (z >= zl) & (z < zl + edl)
        inu = mob & (z <= zu) & (z > zu - edl)
        zc = np.bincount(inv, weights=z) / nsite
        cnt = []
        for r in ions:
            m = mol_res == r
            cnt += [int(np.sum(m & (zc >= zl) & (zc < zl + edl))),
                    int(np.sum(m & (zc <= zu) & (zc > zu - edl)))]
        rows.append([Mz, float(q[inl].sum()), float(q[inu].sum())] + cnt)
    return t, np.asarray(rows), ions


def block_means(t, y, edges):
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (t >= a) & (t < b)
        out.append(y[m].mean(axis=0) if m.any() else np.full(np.shape(y)[1:], np.nan))
    return np.asarray(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('prefix')
    ap.add_argument('--ref', default='', help='reference prefixes, comma-separated, in time order')
    ap.add_argument('--block', type=float, default=20.0, help='block length, ps')
    ap.add_argument('--edl', type=float, default=10.0, help='layer width next to each electrode, A')
    ap.add_argument('--input-dir', default='md-input3', help='for the site charges')
    ap.add_argument('--ref-dir', default='pkg')
    ap.add_argument('--no-traj', action='store_true', help='charges only (no system load)')
    args = ap.parse_args(argv)

    t, ql, zl, zu = read_charges(args.prefix)
    if zl is None:
        zl, zu = 48.661, 156.353
    refs = [r for r in args.ref.split(',') if r]
    rc = [read_charges(r) for r in refs]
    tr, qr = chain([(c[0], c[1]) for c in rc]) if refs else (np.zeros(0), None)
    t0, t1 = t[0], t[-1]
    edges = t0 + args.block * np.arange(int(np.floor((t1 - t0) / args.block)) + 2)
    edges = edges[edges <= t1 + args.block]
    if edges[-1] > t1:
        edges[-1] = t1 + 1e-9                                  # last block: partial
    print(f"{args.prefix}: t {t0:.3f}..{t1:.3f} ps ({len(t)} charge rows); electrode inner layers "
          f"z {zl:.3f} / {zu:.3f} A; layers {args.edl:g} A; blocks {args.block:g} ps"
          + (f"; reference {', '.join(refs)}" if refs else ''))

    traj = tref = None
    if not args.no_traj:
        sys.path.insert(0, args.ref_dir)
        os.environ.setdefault('JAX_PLATFORMS', 'cpu')
        with contextlib.redirect_stdout(io.StringIO()):
            from gomd.io.assembly_loader import load_m2_system
            q = np.asarray(load_m2_system(args.input_dir, args.ref_dir)['q'], float)
        traj = read_traj(args.prefix, q, zl, zu, args.edl)
        parts = [read_traj(r, q, zl, zu, args.edl) for r in refs]
        parts = [p for p in parts if p is not None]
        if parts:
            ions = parts[0][2]
            tref = chain([(p[0], p[1]) for p in parts]) + (ions,)

    qb = block_means(t, ql, edges)
    qrb = block_means(tr, qr, edges) if refs else None
    tb = tm = None
    if traj is not None:
        tb = block_means(traj[0], traj[1], edges)
    if tref is not None:
        tm = block_means(tref[0], tref[1], edges)
    hdr = "  block (ps)        Q_lower (e)"
    if refs:
        hdr += " run / ref"
    if tb is not None:
        hdr += "      M_z (e A) run" + (" / ref" if tm is not None else "") + \
               "    net q near lower, upper (e) run" + (" / ref" if tm is not None else "")
    print(hdr)
    for i in range(len(edges) - 1):
        s = f"  {edges[i]:7.1f}-{edges[i + 1]:<7.1f}  {qb[i]:+8.3f}"
        if refs:
            s += f" / {qrb[i]:+8.3f}"
        if tb is not None:
            s += f"     {tb[i, 0]:+8.1f}"
            if tm is not None:
                s += f" / {tm[i, 0]:+8.1f}"
            s += f"     {tb[i, 1]:+6.2f} {tb[i, 2]:+6.2f}"
            if tm is not None:
                s += f" / {tm[i, 1]:+6.2f} {tm[i, 2]:+6.2f}"
        print(s)

    if traj is not None:
        ions = traj[2]
        print(f"\n  molecules with their centre within {args.edl:g} A of the lower / upper electrode, block means"
              + (" (run | ref)" if tm is not None else ''))
        print("  block (ps)       " + "".join(f"{r:>14s}" for r in ions))
        for i in range(len(edges) - 1):
            s = f"  {edges[i]:7.1f}-{edges[i + 1]:<7.1f}"
            for j in range(len(ions)):
                s += f"   {tb[i, 3 + 2 * j]:4.1f}/{tb[i, 4 + 2 * j]:4.1f}"
            if tm is not None:
                s += "  |" + "".join(f" {tm[i, 3 + 2 * j]:4.1f}/{tm[i, 4 + 2 * j]:4.1f}" for j in range(len(ions)))
            print(s)

    # trend of the run's Q_lower over its second half, from 5 sub-block means
    h0 = 0.5 * (t0 + t1)
    m = t >= h0
    if m.sum() >= 50:
        sub = np.linspace(h0, t1 + 1e-9, 6)
        tc = 0.5 * (sub[1:] + sub[:-1])
        yb = block_means(t[m], ql[m], sub)
        A = np.vstack([tc - tc.mean(), np.ones_like(tc)]).T
        coef, *_ = np.linalg.lstsq(A, yb, rcond=None)
        r = yb - A @ coef
        se = np.sqrt(np.sum(r ** 2) / 3 / np.sum((tc - tc.mean()) ** 2))
        print(f"\n  run, second half ({h0:.1f}..{t1:.1f} ps): Q_lower mean {ql[m].mean():+.4f} e, sd {ql[m].std():.4f}; "
              f"trend {coef[0] * 1000:+.2f} +- {se * 1000:.2f} me/ps (5 sub-blocks)")
    if refs:
        m = (tr >= t0) & (tr <= t1)
        if m.any():
            print(f"  reference over the same times: Q_lower mean {qr[m].mean():+.4f} e; "
                  f"at the end ({tr[m][-1]:.1f} ps) {qr[m][-200:].mean():+.4f} e")
    return 0


if __name__ == '__main__':
    sys.exit(main())
