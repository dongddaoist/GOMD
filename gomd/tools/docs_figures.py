"""
tools/docs_figures.py — the figures in README.md and docs/ (2026-11-26).

    python -m gomd.tools.docs_figures [--which all|bulk|edl|mlip|checks] [--out docs/images]
           [--ref-dir pkg] [--md-output md-output]

Writes SVG files with numpy alone (no plotting package): ball models drawn back to front
(orthographic view, sphere shading by radial gradients, darker with depth), and line and
bar charts.

  bulk    system_bulk.svg: md-input, the periodic polarizable system, ball and stick with the
          force field's bonds and lone pairs linked to their atoms. (a) the whole box; (b) one
          Li+ and the molecules within 7.5 A, with the induced dipoles of one SCF solve at the
          input configuration (explicit-k field, PCG to 1e-10).
  edl     system_edl.svg: md-input3. (a) the input cell, periodic in z; (b) the slab box the
          driver builds with --slab-height 205 (the stack centred, vacuum above and below for
          the 2D-Ewald equivalence), at the last frame of the 2 V run edl_lr_v2_seg001.
  mlip    system_mlip.svg: md-input2, ball and stick with bonds inferred from distances
          (no connectivity in XYZ). (a) system.xyz, the lone-pair-free periodic copy of
          md-input; (b) sphere_2000.xyz, the vacuum cluster used to validate UMA.
  checks  edl_potential.svg (Poisson potential across the cell, 0 V and 2 V, with and
          without the long-range dipole term), edl_charge.svg (Q_lower against time),
          edl_benchmark.svg (ms/step of md-input3 configurations). It also prints the drops
          it reads off the profiles.

The system figures load md-input / md-input3 through pkg/ on the CPU (about 0.5 and 2
minutes) and need the 2 V run's trajectory in --md-output.
"""
from __future__ import annotations
import argparse, contextlib, io, os, sys
import numpy as np

INK = '#1f2328'
MUTED = '#59636e'
GRID = '#d8dee4'
FONT = "font-family=\"'Segoe UI', Helvetica, Arial, sans-serif\""

EL_COLOR = {'H': '#e6e6e6', 'C': '#8a8f94', 'N': '#3050f8', 'O': '#ee2a1b', 'F': '#7ccf4a',
            'S': '#f2c935', 'Li': '#a066e0', 'Zn': '#f28e2b', 'Lp': '#d43fbf'}
EL_RADIUS = {'H': 0.32, 'C': 0.62, 'N': 0.62, 'O': 0.58, 'F': 0.55, 'S': 0.90, 'Li': 1.0,
             'Zn': 1.2, 'Lp': 0.17}
# ball and stick: drawing radii (A), and covalent radii (Cordero et al. 2008) to infer bonds
BS_RADIUS = {'H': 0.20, 'C': 0.33, 'N': 0.33, 'O': 0.32, 'F': 0.30, 'S': 0.43, 'Li': 0.62,
             'Zn': 0.70, 'Lp': 0.12}
RCOV = {'H': 0.31, 'C': 0.76, 'N': 0.71, 'O': 0.66, 'F': 0.57, 'S': 1.05}
# EDL species (PDB residue names of the driver's topology)
SP_COLOR = {'GRA': '#4a4f55', 'DME': '#c9cdd2', 'ZN': '#f28e2b', 'OTF': '#e15759',
            'PYR': '#4e79a7', 'TFSI': '#59a14f'}
SP_LABEL = {'GRA': 'graphite electrode', 'DME': 'DME (solvent)', 'ZN': 'Zn²⁺', 'OTF': 'OTf⁻',
            'PYR': 'Pyr14⁺', 'TFSI': 'TFSI⁻'}


# ----------------------------------------------------------------------------- SVG
def esc(s):
    return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def hex2rgb(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255.0


def rgb2hex(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return '#%02x%02x%02x' % tuple(int(round(v * 255)) for v in c)


class SVG:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.defs, self.body = [], []
        self._grad = {}

    def add(self, s):
        self.body.append(s)

    def text(self, x, y, s, size=13, anchor='start', weight='normal', color=INK, style='',
             rotate=None):
        tr = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate is not None else ''
        st = f' font-style="{style}"' if style else ''
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
                 f'font-weight="{weight}" fill="{color}"{st}{tr}>{esc(s)}</text>')

    def lines(self, x, y, rows, size=12.5, gap=16.5, **kw):
        for k, r in enumerate(rows):
            self.text(x, y + k * gap, r, size=size, **kw)

    def line(self, x1, y1, x2, y2, color=INK, width=1.0, dash=None, opacity=1.0, marker=None):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        m = f' marker-end="url(#{marker})"' if marker else ''
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
                 f'stroke-width="{width}" stroke-opacity="{opacity}"{d}{m}/>')

    def rect(self, x, y, w, h, fill='none', stroke='none', width=1.0, opacity=1.0, dash=None, rx=0):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
                 f'fill-opacity="{opacity}" stroke="{stroke}" stroke-width="{width}"{d}/>')

    def polyline(self, pts, color=INK, width=1.6, dash=None, opacity=1.0):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        p = ' '.join(f'{a:.1f},{b:.1f}' for a, b in pts)
        self.add(f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="{width}" '
                 f'stroke-opacity="{opacity}" stroke-linejoin="round"{d}/>')

    def arrow_marker(self, mid, color):
        self.defs.append(f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" '
                         f'markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
                         f'fill="{color}"/></marker>')

    def hatch(self, pid, color):
        self.defs.append(f'<pattern id="{pid}" width="8" height="8" patternUnits="userSpaceOnUse" '
                         f'patternTransform="rotate(45)"><rect width="8" height="8" fill="#eaf2fb"/>'
                         f'<line x1="0" y1="0" x2="0" y2="8" stroke="#9fc2e7" stroke-width="2"/></pattern>')

    def gradient(self, color, level, nlev):
        key = (color, level)
        if key not in self._grad:
            gid = f'g{len(self._grad)}'
            base = hex2rgb(color) * (0.58 + 0.42 * level / max(nlev - 1, 1))
            light = base + 0.55 * (1 - base)
            dark = base * 0.62
            self.defs.append(f'<radialGradient id="{gid}" cx="0.36" cy="0.34" r="0.72">'
                             f'<stop offset="0" stop-color="{rgb2hex(light)}"/>'
                             f'<stop offset="0.55" stop-color="{rgb2hex(base)}"/>'
                             f'<stop offset="1" stop-color="{rgb2hex(dark)}"/></radialGradient>')
            self._grad[key] = gid
        return self._grad[key]

    def save(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
                    f'width="{self.w}" height="{self.h}" {FONT}>\n')
            f.write(f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>\n')
            if self.defs:
                f.write('<defs>' + ''.join(self.defs) + '</defs>\n')
            f.write('\n'.join(self.body))
            f.write('\n</svg>\n')
        print(f"wrote {path} ({os.path.getsize(path) / 1e6:.2f} MB)")


# ----------------------------------------------------------------------------- ball models
def view(az, el):
    """Rows: screen x, screen y (up), depth (toward the viewer). az about z, then tilt el."""
    a, e = np.radians(az), np.radians(el)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    M = Rx @ Rz
    return np.vstack([M[0], M[2], -M[1]])


class Panel:
    """Maps model coordinates (A) to SVG pixels for one view."""

    def __init__(self, V, x0, y0, scale, center):
        self.V, self.x0, self.y0, self.s = V, x0, y0, scale
        self.c = np.asarray(center, float)

    def proj(self, P):
        Q = (np.asarray(P, float) - self.c) @ self.V.T
        return self.x0 + self.s * Q[:, 0], self.y0 - self.s * Q[:, 1], Q[:, 2]


def balls(svg, pan, P, r, colors, opacity=None, nlev=7):
    X, Y, d = pan.proj(P)
    order = np.argsort(d, kind='stable')
    dn = (d - d.min()) / max(float(np.ptp(d)), 1e-9)
    lev = np.clip(np.rint(dn * (nlev - 1)).astype(int), 0, nlev - 1)
    out = []
    for i in order:
        gid = svg.gradient(colors[i], int(lev[i]), nlev)
        op = '' if opacity is None or opacity[i] >= 0.999 else f' fill-opacity="{opacity[i]:.2f}"'
        out.append(f'<circle cx="{X[i]:.1f}" cy="{Y[i]:.1f}" r="{max(pan.s * r[i], 0.4):.1f}" '
                   f'fill="url(#{gid})"{op}/>')
    svg.add('\n'.join(out))


def ball_and_stick(svg, pan, P, r, colors, bonds, links=None, link_color='#d43fbf', stick=0.15,
                   nlev=7):
    """Spheres and bonds drawn back to front together. Each bond is two halves, each in the
    colour of its atom, placed at the depth of its own middle, so a stick pointing at the viewer
    covers its atom and one pointing away is hidden by it. links: extra (i, j) pairs drawn
    thinner in link_color (lone-pair sites to their atoms)."""
    X, Y, d = pan.proj(P)
    d0, dspan = float(d.min()), max(float(np.ptp(d)), 1e-9)

    def level(dd):
        return int(np.clip(round((dd - d0) / dspan * (nlev - 1)), 0, nlev - 1))

    items = []
    for i in range(len(P)):
        gid = svg.gradient(colors[i], level(d[i]), nlev)
        items.append((d[i], f'<circle cx="{X[i]:.1f}" cy="{Y[i]:.1f}" r="{max(pan.s * r[i], 0.4):.1f}" '
                            f'fill="url(#{gid})"/>'))

    def halves(pairs, width, colour_of):
        for i, j in pairs:
            mx, my, md = 0.5 * (X[i] + X[j]), 0.5 * (Y[i] + Y[j]), 0.5 * (d[i] + d[j])
            for k in (i, j):
                dd = 0.5 * (d[k] + md)
                c = rgb2hex(hex2rgb(colour_of(k)) * (0.58 + 0.42 * level(dd) / (nlev - 1)) * 0.82)
                items.append((dd, f'<line x1="{X[k]:.1f}" y1="{Y[k]:.1f}" x2="{mx:.1f}" y2="{my:.1f}" '
                                  f'stroke="{c}" stroke-width="{width:.2f}" stroke-linecap="round"/>'))

    halves(np.asarray(bonds).reshape(-1, 2), max(2 * pan.s * stick, 0.8), lambda k: colors[k])
    if links is not None and len(links):
        halves(np.asarray(links).reshape(-1, 2), max(pan.s * stick, 0.5), lambda k: link_color)
    items.sort(key=lambda t: t[0])
    svg.add('\n'.join(s for _, s in items))


def infer_bonds(x, el, box=None, factor=1.2):
    """Covalent bonds from distances: d < factor (r_i + r_j) with covalent radii; ions and
    elements without a radius here get none. box: periodic (minimum image). -> (nb, 2)."""
    from scipy.spatial import cKDTree
    el = np.asarray(el)
    idx = np.flatnonzero([e in RCOV for e in el])
    y = np.asarray(x, float)[idx]
    if box is not None:
        y = y - box * np.floor(y / box)
        tree = cKDTree(y, boxsize=box)
    else:
        tree = cKDTree(y)
    p = tree.query_pairs(r=factor * 2 * max(RCOV.values()), output_type='ndarray')
    dv = y[p[:, 1]] - y[p[:, 0]]
    if box is not None:
        dv -= box * np.rint(dv / box)
    rc = np.array([RCOV[e] for e in el[idx]])
    keep = np.linalg.norm(dv, axis=1) < factor * (rc[p[:, 0]] + rc[p[:, 1]])
    return idx[p[keep]]


def components(n, bonds):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    b = np.asarray(bonds).reshape(-1, 2)
    g = coo_matrix((np.ones(len(b)), (b[:, 0], b[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def subset_pairs(pairs, idx, n):
    """Pairs with both ends in idx, renumbered to positions in idx."""
    m = np.full(n, -1)
    m[idx] = np.arange(len(idx))
    p = m[np.asarray(pairs).reshape(-1, 2)]
    return p[(p >= 0).all(1)]


def box_edges(svg, pan, lo, hi, front, color='#6e7781', width=1.0, dash=None):
    """Draw the box edges behind (front=False) or in front of (front=True) the atoms."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    cs = np.array([[lo[0] if i & 1 == 0 else hi[0], lo[1] if i & 2 == 0 else hi[1],
                    lo[2] if i & 4 == 0 else hi[2]] for i in range(8)])
    X, Y, d = pan.proj(cs)
    dc = pan.proj(0.5 * (lo + hi)[None, :])[2][0]
    for a in range(8):
        for b in range(a + 1, 8):
            if bin(a ^ b).count('1') != 1:
                continue
            is_front = 0.5 * (d[a] + d[b]) > dc + 1e-6
            if is_front == front:
                svg.line(X[a], Y[a], X[b], Y[b], color=color, width=width, dash=dash,
                         opacity=0.9 if front else 0.55)


def legend(svg, x, y, items, size=12.5, gap=19, ncol=1, colw=150):
    """items: (color, label, kind) with kind 'ball' or 'line:<dash>' or 'swatch'."""
    for k, (c, lab, kind) in enumerate(items):
        cx = x + (k % ncol) * colw
        cy = y + (k // ncol) * gap
        if kind == 'ball':
            gid = svg.gradient(c, 6, 7)
            svg.add(f'<circle cx="{cx + 7:.1f}" cy="{cy - 4:.1f}" r="6" fill="url(#{gid})"/>')
        elif kind.startswith('line'):
            dash = kind.split(':', 1)[1] if ':' in kind else None
            svg.line(cx, cy - 4, cx + 22, cy - 4, color=c, width=2.4, dash=dash or None)
        else:
            svg.rect(cx, cy - 11, 16, 12, fill=c, stroke='#9fc2e7')
        svg.text(cx + (28 if kind.startswith('line') else 20), cy, lab, size=size)


def unwrap_molecules(x, box, mol):
    """Keep each molecule whole: sites as minimum images of the molecule's first site, then
    the molecule's centre wrapped into the box. mol < 0: left as is (wrapped)."""
    x = np.array(x, float)
    out = x - box * np.floor(x / box)
    m = mol >= 0
    if not m.any():
        return out
    idx = np.flatnonzero(m)
    first = {}
    for i in idx:
        first.setdefault(int(mol[i]), i)
    ref = np.array([first[int(mol[i])] for i in idx])
    d = x[idx] - x[ref]
    d -= box * np.rint(d / box)
    y = x[ref] + d
    nm = int(mol[idx].max()) + 1
    cnt = np.bincount(mol[idx], minlength=nm)
    cen = np.stack([np.bincount(mol[idx], weights=y[:, k], minlength=nm) for k in range(3)], 1)
    cen /= np.maximum(cnt, 1)[:, None]
    shift = box * np.floor(cen / box)
    out[idx] = y - shift[mol[idx]]
    return out


def load_system(input_dir, ref_dir):
    sys.path.insert(0, ref_dir)
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    from gomd.io.assembly_loader import load_m2_system
    with contextlib.redirect_stdout(io.StringIO()):
        D = load_m2_system(input_dir, ref_dir)
    return D


def pdb_resnames(path):
    lines = [l for l in open(path) if l.startswith(('ATOM', 'HETATM'))]
    res = np.array([l[17:21].strip() for l in lines])
    rid = np.array([int(l[22:26]) if l[22:26].strip().isdigit() else -1 for l in lines])
    el = np.array([l[76:78].strip() for l in lines])
    return res, rid, el


# ----------------------------------------------------------------------------- bulk
def fig_bulk(a):
    from jax import config
    config.update('jax_enable_x64', True)
    import jax, jax.numpy as jnp
    D = load_system(a.bulk_input, a.ref_dir)
    from gomd.species import molecules
    from gomd.forces.neighbor import build_neighbor_pairs
    from gomd.forces.ewald import build_kvectors
    from gomd.forces.dummy import update_dummy_coords
    from gomd.forces.polarization_full import make_polarization_parts
    from gomd.forces.polarization import solve_scf_pcg
    J = jnp.asarray
    nat = int(D['nat']); box = np.asarray(D['box'], float)
    dm = D['dummy']
    x = update_dummy_coords(J(D['x']), J(dm['jik']), J(dm['adummy']), J(dm['bdummy']), J(dm['cdummy']),
                            J(box), nat)
    ii, jj = build_neighbor_pairs(np.asarray(x), box, D['rcut'], skin=1.0, exclusions=D['excl_set'])
    ii, jj = J(ii), J(jj)
    kx, ky, kz = [J(v) for v in build_kvectors(box, *D['klimit'])]
    pp = make_polarization_parts(D, kx, ky, kz, scf_max_iter=200, solver='pcg')
    G = jax.jit(pp['geometry'])(x, ii, jj)
    Ef = jax.jit(pp['field'])(x, ii, jj)
    fac = (G['rx'], G['ry'], G['rz'], G['tfact'], G['three_zf_l5'])
    mu, nit, _ = solve_scf_pcg(Ef, pp['alpha_atom'], ii, jj, *fac, None, pp['arf'], 1e-10, nat, 200, 0)
    mu = np.asarray(mu); x = np.asarray(x)
    polz = np.asarray(pp['alpha_atom']) > 0
    print(f"bulk: {nat} sites, induced dipoles from {int(nit)} T.mu products, "
          f"|mu| max {np.abs(mu).max():.3f} e A")

    sp = molecules(D)
    el = np.asarray(sp['element']).astype(str)
    names = np.array(sp['species'])
    msp = np.full(nat, '', dtype=object)
    ok = sp['mol'] >= 0
    msp[ok] = names[sp['mol_species'][sp['mol'][ok]]]
    xw = unwrap_molecules(x, box, np.asarray(sp['mol']))
    L = box
    counts = {n: int(c) for n, c in zip(names, sp['count'])}
    ld = np.asarray(D['ldummy'], bool)
    bc = np.asarray(D['conn']['bonds'])
    bonds = np.stack([bc[0], bc[1]], 1)                          # the force field's bonds
    bonds = bonds[~(ld[bonds[:, 0]] | ld[bonds[:, 1]])]          # atom-lone pair bonds are drawn as links
    jik = np.asarray(D['dummy']['jik'])
    links = np.stack([jik[1], jik[3]], 1) if jik.shape[1] else np.zeros((0, 2), int)   # lone pair -> atom
    print(f"bulk: {len(bonds)} bonds from the connectivity, {len(links)} lone-pair links")

    S = SVG(1240, 640)
    S.text(24, 34, 'Bulk, polarizable force field — md-input (LiFSI in F5DEE)', size=19, weight='600')
    S.text(24, 56, f"{nat:,} sites = {nat - int(ld.sum()):,} atoms + {int(ld.sum()):,} lone-pair sites · "
                   f"{counts.get('Li+', 0)} Li⁺, {counts.get('FSI-', 0)} FSI⁻, {counts.get('F5DEE', 0)} F5DEE · "
                   f"cubic box {L[0]:.2f} Å, periodic in x, y and z · explicit-k Ewald",
           size=13, color=MUTED)
    # (a) whole box
    V = view(32, 20)
    pan = Panel(V, 310, 340, 6.3, 0.5 * L)
    S.text(24, 92, '(a) the whole box, ball and stick by element', size=14, weight='600')
    box_edges(S, pan, [0, 0, 0], L, front=False)
    r = np.array([BS_RADIUS.get(e, 0.33) for e in el])
    col = [EL_COLOR.get(e, '#999999') for e in el]
    ball_and_stick(S, pan, xw, r, col, bonds, links=links)
    box_edges(S, pan, [0, 0, 0], L, front=True)
    legend(S, 40, 600, [(EL_COLOR[e], e if e != 'Lp' else 'lone pair', 'ball')
                        for e in ('H', 'C', 'O', 'F', 'N', 'S', 'Li', 'Lp')], ncol=8, colw=66)
    # (b) one Li+ and the molecules around it, with lone pairs and induced dipoles
    mol = np.asarray(sp['mol'])
    li = np.flatnonzero(el == 'Li')
    dl = xw[li] - 0.5 * L
    dl -= L * np.rint(dl / L)
    i0 = li[np.argmin(np.linalg.norm(dl, axis=1))]
    c0 = xw[i0]
    dd = xw - c0
    dd -= L * np.rint(dd / L)                       # every site as its image nearest the Li
    rad = 7.5
    near = np.unique(mol[(np.linalg.norm(dd, axis=1) < rad) & (mol >= 0)])
    idx = np.flatnonzero(np.isin(mol, near))
    pos = c0 + dd[idx]
    V2 = view(28, 16)
    pan2 = Panel(V2, 935, 320, 12.5, c0)
    S.text(640, 92, f'(b) one Li⁺ and every molecule with a site within {rad:g} Å of it', size=14, weight='600')
    r2 = np.array([BS_RADIUS.get(e, 0.33) for e in el[idx]])
    r2[el[idx] == 'Lp'] = 0.15
    ball_and_stick(S, pan2, pos, r2, [EL_COLOR.get(e, '#999999') for e in el[idx]],
                   subset_pairs(bonds, idx, nat), links=subset_pairs(links, idx, nat))
    S.arrow_marker('ah', '#111111')
    sel = np.flatnonzero(polz[idx])
    k = 1.8 / max(np.percentile(np.linalg.norm(mu[polz], axis=1), 98), 1e-9)   # A per e A
    Xs, Ys, _ = pan2.proj(pos[sel])
    mu_s = mu[idx[sel]] @ V2.T
    for t in range(len(sel)):
        dx, dy = pan2.s * k * mu_s[t, 0], -pan2.s * k * mu_s[t, 1]
        if np.hypot(dx, dy) < 3.0:
            continue
        S.line(Xs[t], Ys[t], Xs[t] + dx, Ys[t] + dy, color='#111111', width=1.1, opacity=0.85, marker='ah')
    nsp = {}
    for m_ in near:
        n_ = names[sp['mol_species'][m_]]
        nsp[n_] = nsp.get(n_, 0) + 1
    S.lines(640, 560, ['Shown: ' + ', '.join(f'{v} {k_}' for k_, v in sorted(nsp.items())).replace('Li+', 'Li⁺')
                       .replace('FSI-', 'FSI⁻') + '. Arrows: the induced dipoles μ = α E_local of one',
                       f'SCF solve at the input configuration (1 e·Å drawn as {k:.1f} Å). Lone-pair sites (magenta)',
                       'carry charge but no polarizability.'], size=12.5, gap=16, color=MUTED)
    print(f"bulk: polarizable sites {int(polz.sum())} of {nat}; lone pairs polarizable: {bool(polz[ld].any())}; "
          f"panel (b) shows {len(idx)} sites")
    S.text(1216, 625, 'python -m gomd.tools.docs_figures --which bulk', size=11, anchor='end', color=MUTED)
    S.save(os.path.join(a.out, 'system_bulk.svg'))


# ----------------------------------------------------------------------------- EDL
def fig_edl(a):
    from gomd.io.trajectory import read_dcd
    pre = os.path.join(a.md_output, 'edl_lr_v2_seg001')
    res, rid, pel = pdb_resnames(pre + '_traj.pdb')
    fr, cells, h = read_dcd(pre + '_traj.dcd')
    xb = np.asarray(fr[-1], float)
    tb = (h['istart'] + (len(fr) - 1) * h['nsavc']) * h['dt_fs'] / 1000.0
    D = load_system(a.edl_input, a.ref_dir)
    xa = np.asarray(D['x'], float); boxa = np.asarray(D['box'], float)
    ld = np.asarray(D['ldummy'], bool)
    n = len(res)
    assert n == len(xa) == len(xb), (n, len(xa), len(xb))
    Lx, Ly = boxa[0], boxa[1]
    Lza, Lzb = boxa[2], 205.0
    zl = (38.394, 48.661); zu = (156.353, 166.606)
    print(f"edl: input box z {Lza:.3f} A; slab frame at t = {tb:.1f} ps; {n} sites")

    S = SVG(1440, 852)
    S.text(24, 34, 'EDL cell — md-input3: graphite | Zn²⁺ electrolyte | graphite, constant potential',
           size=19, weight='600')
    S.text(24, 56, f"{n:,} sites ({int(ld.sum()):,} lone pairs) · two electrodes of 4 graphene sheets "
                   f"(1,792 atoms each) · lateral box {Lx:.2f} × {Ly:.2f} Å, periodic in x and y · "
                   f"40 Zn²⁺, 80 OTf⁻, 80 Pyr14⁺, 80 TFSI⁻, 480 DME",
           size=13, color=MUTED)
    sc = 6.15
    V = np.array([[0, 0, 1.0], [1.0, 0, 0], [0, -1.0, 0]])     # screen x = z, screen y = x, depth = -y
    r = np.array([EL_RADIUS.get(e if e else 'C', 0.6) for e in pel])
    r[ld] = EL_RADIUS['Lp']
    col = np.array([SP_COLOR.get(s, '#999999') for s in res], dtype=object)
    col[ld] = EL_COLOR['Lp']
    op = np.where(res == 'DME', 0.45, 1.0)
    big = np.isin(res, ['ZN'])
    r[big] = 1.25
    S.hatch('vac', '#9fc2e7')
    S.arrow_marker('aa', MUTED)

    def row(y0, x_pos, Lz, title):
        pan = Panel(V, 60, y0 + 0.5 * Lx * sc, sc, [0.5 * Lx, 0.5 * Ly, 0.0])
        S.text(24, y0 - 34, title, size=14, weight='600')
        X0, Ya, _ = pan.proj(np.array([[0, 0, 0]])); X1, Yb, _ = pan.proj(np.array([[Lx, 0, Lz]]))
        return pan, X0[0], X1[0], min(Ya[0], Yb[0]), max(Ya[0], Yb[0])

    # (a) input cell
    pan, xa0, xa1, ya0, ya1 = row(120, None, Lza,
                                  '(a) the input cell as given (md-input3/coords.inp): periodic in z, '
                                  f'height {Lza:.1f} Å')
    xa_w = xa - boxa * np.floor(xa / boxa)
    S.rect(xa0, ya0, xa1 - xa0, ya1 - ya0, stroke='#6e7781')
    balls(S, pan, xa_w, r, list(col), opacity=op)
    S.rect(xa0, ya0, xa1 - xa0, ya1 - ya0, stroke='#6e7781')
    S.text(xa1 + 12, ya0 + 16, 'z = 131.6 Å', size=12, color=MUTED)
    S.lines(xa1 + 12, ya0 + 40, ['The lower electrode\'s bottom sheet is', 'wrapped to z = 131.3 Å, and each',
                                 'electrode faces the other\'s periodic', 'image across the boundary. A plain',
                                 '3D Ewald sum would couple the cell', 'to its images along z.'],
            size=12, gap=15, color=MUTED)

    # (b) slab box
    y0b = 400
    pan, xb0, xb1, yb0, yb1 = row(y0b, None, Lzb,
                                  f'(b) the slab box GOMD builds (--slab-height 205), 2 V run at t = {tb:.0f} ps: '
                                  'stack centred, vacuum added above and below')
    za, zb = zl[0], zu[1]
    Xv0, _, _ = pan.proj(np.array([[0, 0, za]])); Xv1, _, _ = pan.proj(np.array([[0, 0, zb]]))
    S.rect(xb0, yb0, Xv0[0] - xb0, yb1 - yb0, fill='url(#vac)')
    S.rect(Xv1[0], yb0, xb1 - Xv1[0], yb1 - yb0, fill='url(#vac)')
    balls(S, pan, xb, r, list(col), opacity=op)
    S.rect(xb0, yb0, xb1 - xb0, yb1 - yb0, stroke='#6e7781')
    S.text(0.5 * (xb0 + Xv0[0]), 0.5 * (yb0 + yb1) - 6, 'vacuum', size=13, anchor='middle', weight='600',
           color='#2f6eb5')
    S.text(0.5 * (xb0 + Xv0[0]), 0.5 * (yb0 + yb1) + 12, f'{za:.1f} Å', size=12.5, anchor='middle',
           color='#2f6eb5')
    S.text(0.5 * (Xv1[0] + xb1), 0.5 * (yb0 + yb1) - 6, 'vacuum', size=13, anchor='middle', weight='600',
           color='#2f6eb5')
    S.text(0.5 * (Xv1[0] + xb1), 0.5 * (yb0 + yb1) + 12, f'{Lzb - zb:.1f} Å', size=12.5, anchor='middle',
           color='#2f6eb5')
    # brackets under the slab row
    def zx(z):
        return pan.proj(np.array([[0, 0, z]]))[0][0]
    yb = yb1 + 22
    for (z1, z2, lab, yy) in [(0.0, Lzb, 'slab box 205 Å = stack 128.2 Å + vacuum 76.8 Å', yb + 44),
                              (za, zb, 'stack 128.2 Å (outer sheets 38.4 … 166.6 Å)', yb + 22),
                              (zl[1], zu[0], 'electrolyte gap 107.7 Å between the inner sheets', yb)]:
        S.line(zx(z1), yy - 4, zx(z2), yy - 4, color=MUTED, width=1.0)
        S.line(zx(z1), yy - 9, zx(z1), yy + 1, color=MUTED); S.line(zx(z2), yy - 9, zx(z2), yy + 1, color=MUTED)
        S.text(0.5 * (zx(z1) + zx(z2)), yy - 8, lab, size=12, anchor='middle', color=MUTED)
    S.text(zx(np.mean(zl)), yb0 - 8, 'Ψ = −1 V', size=12.5, anchor='middle', weight='600', color='#4a4f55')
    S.text(zx(np.mean(zu)), yb0 - 8, 'Ψ = +1 V', size=12.5, anchor='middle', weight='600', color='#4a4f55')
    # note on the added space
    S.rect(24, 692, 1392, 94, fill='#f6f8fa', stroke='#d0d7de', rx=6)
    S.text(40, 714, 'Why the extra space (2D-Ewald equivalence)', size=13.5, weight='600')
    S.lines(40, 734, [
        'The electrodes break the periodicity along z, so the electrostatics must be periodic in x and y only. GOMD keeps '
        'the 3D Ewald / PME machinery and makes it',
        'equivalent to the slab (2D) Ewald sum: the stack is placed in a box made 205 Å tall (76.8 Å of vacuum, at least '
        'the 13 Å pair-list radius), kmax_z is scaled with the',
        'height (16 → 25), and the planar dipole term 2π M_z² / V is added (the EW3DC correction), which removes the '
        'interaction of the cell with its images along z.'], size=12.5, gap=17, color=INK)
    legend(S, 40, 816, [(SP_COLOR[k], SP_LABEL[k], 'ball') for k in ('GRA', 'ZN', 'OTF', 'PYR', 'TFSI', 'DME')]
           + [(EL_COLOR['Lp'], 'lone pair', 'ball')], ncol=7, colw=172)
    S.text(1416, 842, 'python -m gomd.tools.docs_figures --which edl', size=11, anchor='end', color=MUTED)
    S.save(os.path.join(a.out, 'system_edl.svg'))


# ----------------------------------------------------------------------------- MLIP
def fig_mlip(a):
    from gomd.io.xyz import read_extxyz
    A = read_extxyz(a.mlip_bulk)
    B = read_extxyz(a.mlip_cluster)
    S = SVG(1240, 640)
    S.text(24, 34, 'MLIP systems — md-input2: lone-pair-free, complete molecules', size=19, weight='600')
    S.text(24, 56, 'Made from md-input by gomd.io.make_lp_free and make_subsystem. The MLIP takes atomic numbers, '
                   'positions, cell, pbc, charge and spin only.', size=13, color=MUTED)
    # (a) periodic copy
    xa = np.asarray(A['x'], float); La = np.asarray(A['box'], float); ea = list(A['symbols'])
    pan = Panel(view(32, 20), 310, 340, 6.3, 0.5 * La)
    S.text(24, 92, f'(a) system.xyz: {len(ea):,} atoms, periodic {La[0]:.2f} Å box', size=14, weight='600')
    box_edges(S, pan, [0, 0, 0], La, front=False)
    ba = infer_bonds(xa, ea, box=La)                     # no connectivity in XYZ: bonds from distances
    xw = unwrap_molecules(xa, La, components(len(ea), ba))
    print(f"mlip: system.xyz {len(ba)} bonds inferred")
    ball_and_stick(S, pan, xw, np.array([BS_RADIUS.get(e, 0.33) for e in ea]), [EL_COLOR.get(e, '#999') for e in ea],
                   ba)
    box_edges(S, pan, [0, 0, 0], La, front=True)
    S.lines(24, 572, ['md-input with its 1,316 lone-pair sites removed (charge kept: 0).',
                      'UMA on this size ran out of memory on a 40 GB A100.'], size=12.5, color=MUTED)
    # (b) cluster
    xb = np.asarray(B['x'], float); Lb = np.asarray(B['box'], float); eb = list(B['symbols'])
    cen = xb.mean(0)
    R = float(np.max(np.linalg.norm(xb - cen, axis=1)))
    pan2 = Panel(view(18, 10), 935, 345, 4.8, 0.5 * Lb)
    S.text(640, 92, f'(b) sphere_2000.xyz: {len(eb):,} atoms in vacuum (the UMA validation system)', size=14,
           weight='600')
    box_edges(S, pan2, [0, 0, 0], Lb, front=False, dash='5 4')
    bb = infer_bonds(xb, eb)
    print(f"mlip: sphere_2000.xyz {len(bb)} bonds inferred")
    ball_and_stick(S, pan2, xb, np.array([BS_RADIUS.get(e, 0.33) for e in eb]), [EL_COLOR.get(e, '#999') for e in eb],
                   bb, stick=0.17)
    box_edges(S, pan2, [0, 0, 0], Lb, front=True, dash='5 4')
    S.lines(640, 578, ['108 complete molecules with their centre within 18.6 Å: 86 F5DEE, 11 Li⁺, 11 FSI⁻',
                       f'(2 counter-ions added for neutrality); outermost atom at {R:.1f} Å. Dashed: the',
                       f'{Lb[0]:.2f} Å frame, not periodic (pbc F). Validated with UMA on a Colab L4.'],
            size=12.5, gap=16, color=MUTED)
    legend(S, 40, 625, [(EL_COLOR[e], e, 'ball') for e in ('H', 'C', 'O', 'F', 'N', 'S', 'Li')], ncol=7, colw=66)
    S.text(1216, 625, 'python -m gomd.tools.docs_figures --which mlip', size=11, anchor='end', color=MUTED)
    S.save(os.path.join(a.out, 'system_mlip.svg'))


# ----------------------------------------------------------------------------- charts
def nice_ticks(lo, hi, n=6):
    span = hi - lo
    step = 10 ** np.floor(np.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (m * step) <= n:
            step *= m
            break
    t0 = np.ceil(lo / step) * step
    return np.arange(t0, hi + 1e-9 * step, step)


class Axes:
    def __init__(self, svg, x, y, w, h, xlim, ylim, xlabel='', ylabel='', xticks=None, yticks=None):
        self.S, self.x, self.y, self.w, self.h = svg, x, y, w, h
        self.xl, self.yl = xlim, ylim
        S = svg
        S.rect(x, y, w, h, fill='#ffffff', stroke='#8c959f')
        for t in (yticks if yticks is not None else nice_ticks(*ylim)):
            yy = self.Y(t)
            S.line(x, yy, x + w, yy, color=GRID, width=0.8)
            S.text(x - 7, yy + 4, f'{t:g}', size=11.5, anchor='end', color=MUTED)
        for t in (xticks if xticks is not None else nice_ticks(*xlim)):
            xx = self.X(t)
            S.line(xx, y + h, xx, y + h + 4, color='#8c959f')
            S.text(xx, y + h + 18, f'{t:g}', size=11.5, anchor='middle', color=MUTED)
        S.text(x + w / 2, y + h + 38, xlabel, size=12.5, anchor='middle')
        S.text(x - 46, y + h / 2, ylabel, size=12.5, anchor='middle', rotate=-90)

    def X(self, v):
        return self.x + (np.asarray(v, float) - self.xl[0]) / (self.xl[1] - self.xl[0]) * self.w

    def Y(self, v):
        return self.y + self.h - (np.asarray(v, float) - self.yl[0]) / (self.yl[1] - self.yl[0]) * self.h

    def series(self, xs, ys, **kw):
        m = (xs >= self.xl[0]) & (xs <= self.xl[1])
        self.S.polyline(list(zip(self.X(xs[m]), np.clip(self.Y(ys[m]), self.y, self.y + self.h))), **kw)

    def span(self, a, b, fill='#e9ecef', opacity=1.0):
        self.S.rect(self.X(a), self.y + 0.5, self.X(b) - self.X(a), self.h - 1, fill=fill, opacity=opacity)


def read_csv(path):
    body = [l for l in open(path) if not l.startswith('#')]
    cols = body[0].strip().split(',')
    arr = np.array([[float(v) for v in l.split(',')] for l in body[1:] if l.strip()])
    hdr = [l for l in open(path) if l.startswith('#')]
    return {c: arr[:, i] for i, c in enumerate(cols)}, (hdr[0].strip() if hdr else '')


def bin_series(t, y, width):
    e = np.arange(t[0], t[-1] + width, width)
    k = np.clip(np.digitize(t, e) - 1, 0, len(e) - 2)
    c = np.bincount(k, minlength=len(e) - 1)
    ok = c > 0
    return (np.bincount(k, weights=t, minlength=len(e) - 1)[ok] / c[ok],
            np.bincount(k, weights=y, minlength=len(e) - 1)[ok] / c[ok])


def fig_checks(a):
    mo = a.md_output
    zl, zu = (38.394, 48.661), (156.353, 166.606)
    runs = [('edl_lr_v2_seg001', '2 V, long-range dipole term (273–493 ps)', '#1f6feb', None),
            ('edl_v2_seg001', '2 V, real-space dipoles only (1013–2003 ps)', '#e8740c', '6 4'),
            ('edl_lr_v0_seg001', '0 V, long-range dipole term (23–263 ps)', '#2da44e', None),
            ('edl_v0_seg002', '0 V, real-space dipoles only (163–1003 ps)', '#8250df', '6 4')]
    prof = {}
    for pre, lab, c, d in runs:
        P, hdr = read_csv(os.path.join(mo, pre + '_poisson.csv'))
        z, psi = P['z_A'], P['psi_V']
        def band(lo, hi):
            m = (z >= lo) & (z <= hi)
            return float(psi[m].mean())
        lo_e = band(zl[0] - 0.25, 45.228 + 0.25); up_e = band(159.762 - 0.25, zu[1] + 0.25)
        mid = band(102.5 - 10, 102.5 + 10)
        drop_mid = band(117.5, 127.5) - band(67.5, 77.5)
        prof[pre] = (z, psi)
        print(f"{pre}: cell drop {up_e - lo_e:+.4f} V; lower {lo_e - mid:+.3f}, upper {up_e - mid:+.3f} V "
              f"against the bulk; middle drop psi(117.5-127.5) - psi(67.5-77.5) {drop_mid:+.3f} V")
        prof[pre] = (z, psi, up_e - lo_e, drop_mid)

    # ---- potential across the cell
    S = SVG(1240, 620)
    S.text(24, 34, 'Potential across the EDL cell — md-input3, time-averaged Poisson profile ψ(z)', size=19,
           weight='600')
    S.text(24, 56, 'Laterally averaged ψ from all charges, including the Gaussian electrode charges and the bound '
                   'charge of the induced dipoles; ψ = 0 at z = 0', size=13, color=MUTED)
    ax = Axes(S, 92, 86, 1010, 400, (30, 175), (-1.7, 2.6), xlabel='z (Å)', ylabel='ψ (V)',
              xticks=np.arange(30, 176, 10), yticks=np.arange(-1.5, 2.51, 0.5))
    ax.span(*zl, fill='#d0d7de'); ax.span(*zu, fill='#d0d7de')
    S.text(ax.X(np.mean(zl)), 104, 'lower', size=12, anchor='middle', color=MUTED)
    S.text(ax.X(np.mean(zl)), 119, 'electrode', size=12, anchor='middle', color=MUTED)
    S.text(ax.X(np.mean(zu)), 104, 'upper', size=12, anchor='middle', color=MUTED)
    S.text(ax.X(np.mean(zu)), 119, 'electrode', size=12, anchor='middle', color=MUTED)
    for pre, lab, c, d in runs:
        z, psi, drop, _ = prof[pre]
        ax.series(z, psi, color=c, width=1.7, dash=d)
    leg = []
    for pre, lab, c, d in runs:
        drop = prof[pre][2]
        leg.append((c, f'{lab}: drop {drop:+.4f} V', 'line' + (':' + d if d else '')))
    legend(S, 110, 520, leg, ncol=2, colw=560, gap=21)
    S.lines(24, 572, ['Consistency: the drop between the electrode interiors equals the applied ΔV (2 V: '
                      f"{prof['edl_lr_v2_seg001'][2]:.4f} and {prof['edl_v2_seg001'][2]:.4f} V; 0 V: "
                      f"{prof['edl_lr_v0_seg001'][2]:+.4f} and {prof['edl_v0_seg002'][2]:+.4f} V).",
                      'Without the long-range term the bulk is strongly structured (the slab over-polarizes). With it '
                      'the 0 V bulk is flat, while at 2 V about',
                      '1.2 V still lies across the middle of the gap after 220 ps, an open question.'],
            size=12.5, gap=16, color=MUTED)
    S.save(os.path.join(a.out, 'edl_potential.svg'))

    # ---- electrode charge against time
    from gomd.tools.edl_check import read_charges, chain
    def q_of(prefixes):
        parts = []
        for p in prefixes:
            t, q, _, _ = read_charges(os.path.join(mo, p))
            parts.append((t, q))
        return chain(parts)
    S = SVG(1240, 560)
    S.text(24, 34, 'Electrode charge — Q of the lower electrode, 1 ps means', size=19, weight='600')
    S.text(24, 56, 'Left: 0 V from md-input3 (t = 0). Right: 2 V, from the branch point of each model (10 ps ramp).',
           size=13, color=MUTED)
    t0, q0 = q_of(['edl_v0_seg001', 'edl_v0_seg002'])
    lr0 = ['p7_v0_lr20ps', 'edl_lr_v0_seg001'] if os.path.exists(os.path.join(mo, 'p7_v0_lr20ps_charges.csv')) \
        else ['edl_lr_v0_seg001']
    t1, q1 = q_of(lr0)
    axl = Axes(S, 92, 86, 500, 360, (0, 1000), (-3.6, 0.6), xlabel='t (ps)', ylabel='Q_lower (e)',
               xticks=np.arange(0, 1001, 200), yticks=np.arange(-3.5, 0.51, 0.5))
    for (t, q, c, d) in [(t0, q0, '#8250df', '6 4'), (t1, q1, '#2da44e', None)]:
        tt, qq = bin_series(t, q, 1.0)
        axl.series(tt, qq, color=c, width=1.5, dash=d)
    t2, q2 = q_of(['edl_v2_seg001']); t3, q3 = q_of(['edl_lr_v2_seg001'])
    axr = Axes(S, 692, 86, 500, 360, (0, 1000), (-4.4, 0.0), xlabel='t since the 2 V branch (ps)',
               ylabel='Q_lower (e)', xticks=np.arange(0, 1001, 200), yticks=np.arange(-4.0, 0.01, 0.5))
    for (t, q, c, d) in [(t2, q2, '#e8740c', '6 4'), (t3, q3, '#1f6feb', None)]:
        tt, qq = bin_series(t - t[0], q, 1.0)
        axr.series(tt, qq, color=c, width=1.5, dash=d)
    S.text(92, 78, '(a) 0 V', size=13.5, weight='600')
    S.text(692, 78, '(b) 2 V', size=13.5, weight='600')
    legend(S, 110, 500, [('#2da44e', 'long-range dipole term (to 263 ps)', 'line'),
                         ('#8250df', 'real-space dipoles only', 'line:6 4')], gap=21)
    legend(S, 710, 500, [('#1f6feb', 'long-range dipole term (stopped at 230 ps)', 'line'),
                         ('#e8740c', 'real-space dipoles only', 'line:6 4')], gap=21)
    S.text(24, 548, 'Q_upper = −Q_lower to rounding in every row (the electrodes together stay neutral).', size=12.5,
           color=MUTED)
    S.save(os.path.join(a.out, 'edl_charge.svg'))

    # ---- benchmark
    rows = [('classical, constant potential 2 V, NVE', 15.7, 'RTX 5070 laptop', ''),
            ('polarizable, fixed electrode charges', 44.0, 'RTX 5070 laptop', ''),
            ('polarizable, constant potential 2 V (tolpol 1e-9)', 64.0, 'RTX 5070 laptop', ''),
            ('production, real-space dipoles only (--dipole-lr off)', 69.5, 'RTX 5070 laptop', ''),
            ('production, long-range dipole term (default)', 94.8, 'RTX 5070 laptop', ''),
            ('production, real-space dipoles only', 81.0, 'Colab L4', '79.9–82.3'),
            ('old Fortran code, 40 MPI ranks', 225.0, 'CPU cluster', '')]
    S = SVG(1240, 470)
    S.text(24, 34, 'EDL benchmark — md-input3, 17,544 sites, 205 Å slab, PME', size=19, weight='600')
    S.text(24, 56, 'ms per MD step (dt 0.5 fs); production = polarizable, constant potential, NVT 300 K, slab '
                   'dispersion, lone-pair damping', size=13, color=MUTED)
    x0, w, y0, bh, gap = 470, 600, 84, 26, 14
    vmax = 240.0
    for k, (lab, v, gpu, rng) in enumerate(rows):
        y = y0 + k * (bh + gap)
        c = '#1f6feb' if 'long-range' in lab else ('#8c959f' if 'Fortran' in lab else
                                                   ('#e8740c' if gpu == 'Colab L4' else '#57606a'))
        S.text(x0 - 12, y + 17, lab, size=13, anchor='end')
        S.text(x0 - 12, y + 31, gpu, size=11, anchor='end', color=MUTED)
        S.rect(x0, y, w * v / vmax, bh, fill=c, rx=2)
        hn = v / 1.8                                    # 2e6 steps per ns at 0.5 fs
        S.text(x0 + w * v / vmax + 8, y + 18, f'{v:g} ms/step · {hn:.1f} h per ns' + (f' ({rng})' if rng else ''),
               size=12.5)
    for t in (0, 50, 100, 150, 200):
        S.line(x0 + w * t / vmax, y0 - 6, x0 + w * t / vmax, y0 + len(rows) * (bh + gap) - gap + 4,
               color=GRID, width=0.8)
        S.text(x0 + w * t / vmax, y0 + len(rows) * (bh + gap) + 10, f'{t}', size=11.5, anchor='middle',
               color=MUTED)
    S.lines(24, 400, ['The long-range dipole term costs +36 % on the laptop (94.8 against 69.5 ms/step), about 6 ms '
                      'of it from the tighter SCF tolerance it needs (1e-10).',
                      'The laptop GPU switches clock states; compare only runs made back to back. The L4 has not been '
                      'timed with the long-range term. Sources: GOMD_DOCUMENTATION.md §1, §4.36; PROJECT_STATUS.md P6-1.'],
            size=12.5, color=MUTED)
    S.save(os.path.join(a.out, 'edl_benchmark.svg'))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--which', default='all', choices=['all', 'bulk', 'edl', 'mlip', 'checks'])
    ap.add_argument('--out', default='docs/images')
    ap.add_argument('--ref-dir', default='pkg')
    ap.add_argument('--md-output', default='md-output')
    ap.add_argument('--bulk-input', default='md-input')
    ap.add_argument('--edl-input', default='md-input3')
    ap.add_argument('--mlip-bulk', default='md-input2/system.xyz')
    ap.add_argument('--mlip-cluster', default='md-input2/sphere_2000.xyz')
    a = ap.parse_args(argv)
    a.ref_dir = os.path.abspath(a.ref_dir)
    os.makedirs(a.out, exist_ok=True)
    todo = ['checks', 'mlip', 'edl', 'bulk'] if a.which == 'all' else [a.which]
    for w in todo:
        {'bulk': fig_bulk, 'edl': fig_edl, 'mlip': fig_mlip, 'checks': fig_checks}[w](a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
