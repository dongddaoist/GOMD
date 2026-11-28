"""
species.py — molecules and species of a loaded system (P6-0, production outputs).

    molecules(D) -> dict with
        'mol'        (nat,) molecule index per site, -1 for frozen (electrode) sites
        'nmol'       number of mobile molecules
        'mol_species'(nmol,) species index per molecule
        'species'    list of species names (formula + charge, or a known alias)
        'count'      molecules per species
        'element'    (nat,) element symbol per site ('Lp' for lone-pair sites)
        'type_label' (nat,) the force field's charge-type label per site

Molecules are the connected components of the bond graph; lone-pair sites join
the molecule of the atom they hang on (jik row 1). A species is the set of
molecules with the same element counts and net charge, named by a known alias
when there is one (Zn2+, OTf-, TFSI-, Pyr14+, DME, Li+, FSI-, ...), else by its
Hill formula and charge.
"""
from __future__ import annotations
import numpy as np

# (Hill formula, net charge) -> alias
ALIASES = {
    ('Zn', 2): 'Zn2+', ('Li', 1): 'Li+', ('Na', 1): 'Na+', ('Mg', 2): 'Mg2+',
    ('CF3O3S', -1): 'OTf-', ('C2F6NO4S2', -1): 'TFSI-', ('F2NO4S2', -1): 'FSI-',
    ('C9H20N', 1): 'Pyr14+', ('C4H10O2', 0): 'DME', ('C2H4O', 0): 'PEO unit',
    ('C6H9F5O2', 0): 'F5DEE',
}
# 3-4 character residue names for trajectory topologies
RESNAMES = {'Zn2+': 'ZN', 'Li+': 'LI', 'Na+': 'NA', 'Mg2+': 'MG', 'OTf-': 'OTF', 'TFSI-': 'TFSI',
            'FSI-': 'FSI', 'Pyr14+': 'PYR', 'DME': 'DME', 'F5DEE': 'F5D'}


def hill(symbols):
    """Hill formula of a list of element symbols (C first, then H, then the rest
    alphabetically; alphabetical when there is no carbon)."""
    from collections import Counter
    c = Counter(symbols)
    keys = (['C'] + (['H'] if 'H' in c else []) + sorted(k for k in c if k not in ('C', 'H'))
            if 'C' in c else sorted(c))
    return ''.join(f"{k}{c[k] if c[k] > 1 else ''}" for k in keys)


def molecules(D):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from gomd.mlip.elements import numbers_from_masses, SYMBOLS
    nat = int(D['nat'])
    ld = np.asarray(D['ldummy'], bool)
    frozen = np.asarray(D.get('frozen', np.zeros(nat, bool)), bool)
    b = np.asarray(D['conn']['bonds'])
    keep = ~(frozen[b[0]] | frozen[b[1]])
    b = b[:, keep]
    g = coo_matrix((np.ones(b.shape[1]), (b[0], b[1])), shape=(nat, nat))
    _, comp = connected_components(g, directed=False)
    # lone-pair sites: the molecule of their parent atom
    jik = np.asarray(D['dummy']['jik'])
    if jik.shape[1]:
        comp[jik[3]] = comp[jik[1]]
    comp = np.where(frozen, -1, comp)
    mob = np.flatnonzero(comp >= 0)
    uniq, mol_m = np.unique(comp[mob], return_inverse=True)
    mol = np.full(nat, -1, np.int64); mol[mob] = mol_m
    nmol = len(uniq)
    z = numbers_from_masses(D['mass'], ld)
    element = np.array(['Lp' if ld[i] else SYMBOLS[int(z[i])] for i in range(nat)], dtype=object)
    labels = list(D['atom_labels']); at = np.asarray(D['atomtype'])
    type_label = np.array([labels[t].strip() if t < len(labels) else str(t) for t in at], dtype=object)
    q = np.asarray(D['q'], float)
    # single-atom ions: the force-field label names the element ('Zn 1'); APPLE&P
    # labels of atoms in molecules ('Cm', 'Cg', 'O=') are not element symbols, so
    # those keep the element of their mass. A label/mass mismatch is reported.
    warnings = []
    real = set(SYMBOLS.values())
    heavy = mob[~ld[mob]]
    n_heavy = np.bincount(mol[heavy], minlength=nmol)
    for i in heavy[n_heavy[mol[heavy]] == 1]:
        sym = ''.join(ch for ch in str(type_label[i]) if ch.isalpha())
        if sym in real and sym != element[i]:
            msg = (f"site type '{type_label[i]}' has mass {float(D['mass'][i]):.3f} amu, the mass of "
                   f"{element[i]}; named {sym} from its label (check the force field's mass)")
            if msg not in warnings:
                warnings.append(msg)
            element[i] = sym
    key_of = {}
    mol_species = np.zeros(nmol, np.int64); names = []
    order = np.argsort(mol[mob], kind='stable')
    sites_by_mol = np.split(mob[order], np.flatnonzero(np.diff(mol[mob][order])) + 1)
    for m, s in enumerate(sites_by_mol):
        f = hill([e for e in element[s] if e != 'Lp'])
        qn = int(round(float(q[s].sum())))
        key = (f, qn)
        if key not in key_of:
            key_of[key] = len(names)
            names.append(ALIASES.get(key, f"{f}({qn:+d})" if qn else f))
        mol_species[m] = key_of[key]
    count = np.bincount(mol_species, minlength=len(names))
    return {'mol': mol, 'nmol': nmol, 'mol_species': mol_species, 'species': names,
            'count': count, 'element': element, 'type_label': type_label, 'warnings': warnings}


def describe(sp):
    return ", ".join(f"{n} x{c}" for n, c in zip(sp['species'], sp['count']))
