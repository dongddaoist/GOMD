"""OpenMM port of a GOMD bulk system (export_bulk.py / export_edl.py npz), for a same-hardware benchmark.

    python omm_port.py DATA.npz check                 # energy/forces vs GOMD (Reference, double)
    python omm_port.py DATA.npz time MODEL [opts]     # MODEL: cls | drude | amoeba

The classical model is the APPLE&P-styled force field of the export, term by term:
    NonbondedForce      charges, PME (alpha and grid as the export), cutoff rc, exclusions
    CustomNonbondedForce  A exp(-B r) - C / r^6 + D / r^12 per vdW type pair, cutoff rc, no tail
    HarmonicAngleForce  0.5 k (theta - theta0)^2
    PeriodicTorsionForce  V0 - sum_t V_t / 2 cos(t phi)   (k = -V_t / 2, phase 0; constant offset)
    constraints         every bond (the export's SHAKE list)
    LocalCoordinatesSite  the lone pairs (x = x_i - b xhat + c zhat)
drude: each site with a polarizability gets a Drude particle (k = 1000 kcal/mol/A^2, 0.4 amu),
    Thole screening (a = 2.6) on excluded polarizable pairs, DrudeLangevinIntegrator.
amoeba: AmoebaMultipoleForce with the same charges and polarizabilities (no permanent
    dipoles or quadrupoles), mutual induction, PME; the vdW stays in CustomNonbondedForce.
"""
import sys, time, argparse
import numpy as np
import openmm as mm
import openmm.unit as u

KJ = 4.184                       # kJ per kcal
COUL_GOMD = 332.08               # GOMD / APPLE&P Coulomb constant, kcal A / (mol e^2)
COUL_OMM = 138.935456 / KJ * 10  # OpenMM's, kcal A / (mol e^2)


def unwrap(d):
    """Positions (A) with every molecule whole: a walk over the bonds (constraints) and the
    lone-pair parents places each neighbour at the minimum image of the site before it."""
    x = d['x'].astype(float).copy(); box = d['box']
    nat = x.shape[0]
    adj = [[] for _ in range(nat)]
    bl = d['bonds']
    for i, j in list(zip(d['con_i'], d['con_j'])) + list(zip(bl[0], bl[1])):
        adj[int(i)].append(int(j)); adj[int(j)].append(int(i))
    jik = d['jik']
    for c in range(jik.shape[1]):
        iat, idat = int(jik[1, c]), int(jik[3, c])
        adj[iat].append(idat); adj[idat].append(iat)
    seen = np.zeros(nat, bool)
    for s in range(nat):
        if seen[s]:
            continue
        seen[s] = True
        stack = [s]
        while stack:
            a = stack.pop()
            for b in adj[a]:
                if not seen[b]:
                    dv = x[b] - x[a]
                    x[b] = x[a] + dv - box * np.round(dv / box)
                    seen[b] = True
                    stack.append(b)
    return x


def build(d, model='cls', cutoff_nm=None, drude_k=1000.0, thole_drude=2.6, amoeba_eps=1e-5,
          amoeba_cut=None, cpm_dv=None, cpm_method='matrix'):
    """cpm_dv (V): the EDL cell of export_edl.py at constant potential (ConstantPotentialForce,
    electrodes 'lower'/'upper' at -dv/2, +dv/2, frozen: mass 0, no constraints or bonded terms
    among them, and their mutual vdW pairs skipped with interaction groups, as GOMD skips them)."""
    nat = int(d['x'].shape[0])
    ld = d['ldummy'].astype(bool)
    rc = float(d['rcut']) * 0.1 if cutoff_nm is None else float(cutoff_nm)
    box = d['box'] * 0.1
    S = mm.System()
    S.setDefaultPeriodicBoxVectors(mm.Vec3(box[0], 0, 0), mm.Vec3(0, box[1], 0), mm.Vec3(0, 0, box[2]))
    mass = d['mass'].astype(float).copy()
    mass[ld] = 0.0
    edl = cpm_dv is not None
    is_e = np.zeros(nat, bool)
    if edl:
        is_e[d['lower']] = True; is_e[d['upper']] = True
        mass[is_e] = 0.0
    for i in range(nat):
        S.addParticle(mass[i])
    # lone pairs
    jik = d['jik']
    for c in range(jik.shape[1]):
        jat, iat, kat, idat, it = (int(v) for v in jik[:, c])
        aa, bb, cc = float(d['adummy'][it]), float(d['bdummy'][it]), float(d['cdummy'][it])
        sgn = 1.0 if aa < 1.0 else -1.0
        S.setVirtualSite(idat, mm.LocalCoordinatesSite([iat, jat, kat], [1.0, 0.0, 0.0], [-1.0, 1.0 - aa, aa],
                                                       [-1.0, 0.0, 1.0], mm.Vec3(-bb * 0.1, 0.0, sgn * cc * 0.1)))
    for i, j, dd in zip(d['con_i'], d['con_j'], d['con_d']):
        if is_e[int(i)] or is_e[int(j)]:
            continue
        S.addConstraint(int(i), int(j), float(dd) * 0.1)
    qscale = np.sqrt(COUL_GOMD / COUL_OMM)
    q = d['q'].astype(float) * qscale
    excl = [(int(a), int(b)) for a, b in d['excl']]
    # vdW
    A, B, C = d['vdw_A'], d['vdw_B'], d['vdw_C6']
    nt = A.shape[0]
    Ae = np.where(B >= 1e-6, A, 0.0) * KJ
    Bv = np.where(B >= 1e-6, B, 0.0) * 10.0
    with np.errstate(divide='ignore', over='ignore'):
        D12 = np.where(B >= 1e-6, 0.5e-4 * (12.0 / np.where(B >= 1e-6, B, 1.0)) ** 12, A) * KJ * 1e-12
    C6 = C * KJ * 1e-6
    vt = d['vdw_type'].astype(int)
    pol = d['alpha_atom'].astype(float)                    # A^3
    # Drude particles
    drude_of = {}
    if model == 'drude':
        for i in np.flatnonzero((pol > 0) & ~is_e):
            m_d = 0.4
            S.setParticleMass(int(i), mass[i] - m_d)
            drude_of[int(i)] = S.addParticle(m_d)
    ntot = S.getNumParticles()
    g = [int(v) for v in d['pme_grid']]
    if edl:
        nb = mm.ConstantPotentialForce()
        nb.setCutoffDistance(rc)
        nb.setPMEParameters(float(d['alpha']) * 10.0, *g)
        nb.setConstantPotentialMethod(mm.ConstantPotentialForce.Matrix if cpm_method == 'matrix'
                                      else mm.ConstantPotentialForce.CG)
    elif model != 'amoeba':
        nb = mm.NonbondedForce()
        nb.setNonbondedMethod(mm.NonbondedForce.PME)
        nb.setCutoffDistance(rc)
        nb.setPMEParameters(float(d['alpha']) * 10.0, *g)
        nb.setUseDispersionCorrection(False)
        nb.setUseSwitchingFunction(False)
    cnb = mm.CustomNonbondedForce('Ae*exp(-Bv*r) - C6/r^6 + D12/r^12; Ae=tA(t1,t2); Bv=tB(t1,t2); '
                                  'C6=tC(t1,t2); D12=tD(t1,t2)')
    ntz = nt + 1                                           # an extra all-zero type for Drude particles
    def tab(M):
        Z = np.zeros((ntz, ntz)); Z[:nt, :nt] = M
        return mm.Discrete2DFunction(ntz, ntz, Z.T.flatten().tolist())
    for name, M in (('tA', Ae), ('tB', Bv), ('tC', C6), ('tD', D12)):
        cnb.addTabulatedFunction(name, tab(M))
    cnb.addPerParticleParameter('t')
    cnb.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    cnb.setCutoffDistance(rc)
    cnb.setUseLongRangeCorrection(False)
    qd = {}
    if model == 'drude':
        kd = drude_k * KJ * 100.0                           # kJ/mol/nm^2 (E = 1/2 k d^2)
        for i, di in drude_of.items():
            alpha_nm3 = pol[i] * 1e-3
            qd[i] = -np.sqrt(kd * alpha_nm3 / 138.935456)
    def nb_add(qv):
        if edl:
            nb.addParticle(qv)
        else:
            nb.addParticle(qv, 1.0, 0.0)
    for i in range(nat):
        qi = 0.0 if is_e[i] else q[i] - qd.get(i, 0.0)
        if model != 'amoeba':
            nb_add(qi)
        cnb.addParticle([float(vt[i])])
    for i, di in drude_of.items():
        nb_add(qd[i])
        cnb.addParticle([float(nt)])
    if edl:
        KJ_PER_V = 96.485332                       # kJ/mol per (e V)
        w = 0.1 / float(d['eta'])                  # nm
        nb.addElectrode(set(int(i) for i in d['lower']), -0.5 * cpm_dv * KJ_PER_V, w, 0.0)
        nb.addElectrode(set(int(i) for i in d['upper']), +0.5 * cpm_dv * KJ_PER_V, w, 0.0)
        mob = [i for i in range(S.getNumParticles()) if i >= nat or not is_e[i]]
        # electrolyte-electrolyte and electrode-electrolyte, each pair once; electrode-electrode
        # pairs (constant) are skipped
        cnb.addInteractionGroup(mob, mob)
        ele = [int(i) for i in np.flatnonzero(is_e)]
        cnb.addInteractionGroup(ele, mob)
    pairs = set(excl)
    if model == 'drude':
        extra = set()
        for a, b in excl:
            da, db = drude_of.get(a), drude_of.get(b)
            if da is not None: extra.add((da, b))
            if db is not None: extra.add((a, db))
            if da is not None and db is not None: extra.add((da, db))
        for i, di in drude_of.items():
            extra.add((i, di))
        pairs |= extra
    for a, b in sorted(pairs):
        if edl:
            ea = a < nat and is_e[a]; eb = b < nat and is_e[b]
            if not (ea or eb):
                nb.addException(a, b, 0.0)
        elif model != 'amoeba':
            nb.addException(a, b, 0.0, 1.0, 0.0)
        cnb.addExclusion(a, b)
    if model != 'amoeba':
        S.addForce(nb)
    S.addForce(cnb)
    # flexible bonds (md-input3 has no SHAKE): 0.5 k (r - r0)^2, the bonds not constrained
    conset = {(min(int(i), int(j)), max(int(i), int(j))) for i, j in zip(d['con_i'], d['con_j'])}
    hb = mm.HarmonicBondForce()
    for i, j, t in d['bonds'][:3].T:
        i, j = int(i), int(j)
        if (min(i, j), max(i, j)) in conset or (is_e[i] and is_e[j]):
            continue
        kb, r0 = d['stretch'][int(t), 0], d['stretch'][int(t), 1]
        hb.addBond(i, j, float(r0) * 0.1, float(kb) * KJ * 100.0)
    if hb.getNumBonds():
        S.addForce(hb)
    # bends, torsions
    ha = mm.HarmonicAngleForce()
    for i, j, k, t in d['bends'][:4].T:
        if is_e[int(i)] and is_e[int(j)] and is_e[int(k)]:
            continue
        kk, th0 = d['bend'][int(t), 0], d['bend'][int(t), 1]
        ha.addAngle(int(i), int(j), int(k), float(th0) * np.pi / 180.0, float(kk) * KJ)
    S.addForce(ha)
    pt = mm.PeriodicTorsionForce()
    const = 0.0
    tw, npr = d['twist'], d['nprms']
    for i, j, k, l, t in d['torts'][:5].T:
        if is_e[int(i)] and is_e[int(j)] and is_e[int(k)] and is_e[int(l)]:
            continue
        t = int(t); nterm = int(npr[t])
        if nterm > 0:
            const += float(tw[0, t])
        for n in range(1, nterm):
            kn = -0.5 * float(tw[n, t])
            if kn != 0.0:
                pt.addTorsion(int(i), int(j), int(k), int(l), n, 0.0, kn * KJ)
                const -= kn                                 # OpenMM: k (1 + cos): an extra +k each
    S.addForce(pt)
    if model == 'drude':
        df = mm.DrudeForce()
        for i, di in drude_of.items():
            df.addParticle(di, i, -1, -1, -1, qd[i], pol[i] * 1e-3, 1.0, 1.0)
        idx = {i: k for k, i in enumerate(drude_of)}
        for a, b in excl:
            if a in idx and b in idx:
                df.addScreenedPair(idx[a], idx[b], thole_drude)
        S.addForce(df)
    if model == 'amoeba':
        am = mm.AmoebaMultipoleForce()
        am.setNonbondedMethod(mm.AmoebaMultipoleForce.PME)
        am.setCutoffDistance(rc if amoeba_cut is None else float(amoeba_cut))
        am.setAEwald(float(d['alpha']) * 10.0)
        am.setPmeGridDimensions([int(v) for v in d['pme_grid']])
        am.setPolarizationType(mm.AmoebaMultipoleForce.Mutual)
        am.setMutualInducedTargetEpsilon(amoeba_eps)
        for i in range(nat):
            p = pol[i] * 1e-3
            am.addMultipole(q[i], [0.0, 0.0, 0.0], [0.0] * 9, mm.AmoebaMultipoleForce.NoAxisType, -1, -1, -1,
                            0.39, p ** (1.0 / 6.0) if p > 0 else 0.0, p)
        # covalent maps from the exclusions (1-2 and 1-3 here) and the molecules as polarization groups
        nbr = [[] for _ in range(nat)]
        for a, b in excl:
            nbr[a].append(b); nbr[b].append(a)
        for i in range(nat):
            am.setCovalentMap(i, mm.AmoebaMultipoleForce.Covalent12, nbr[i])
            am.setCovalentMap(i, mm.AmoebaMultipoleForce.PolarizationCovalent11, nbr[i])
        S.addForce(am)
    for k, f in enumerate(S.getForces()):
        f.setForceGroup(min(k, 31))
    # OpenMM's bonded terms, constraints, exceptions and virtual sites take the plain
    # difference of positions: make every molecule whole (GOMD wraps atom by atom)
    xw = unwrap(d)
    pos = [mm.Vec3(*(p * 0.1)) for p in xw]
    for i, di in drude_of.items():
        pos.append(mm.Vec3(*(xw[i] * 0.1)) + mm.Vec3(1e-4, 0, 0))
    vel = [mm.Vec3(*(v * 1e-3)) for v in d['v']] + [mm.Vec3(*(d['v'][i] * 1e-3)) for i in drude_of]
    return S, pos, vel, const, len(drude_of)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('npz'); ap.add_argument('action', choices=['check', 'time'])
    ap.add_argument('model', nargs='?', default='cls', choices=['cls', 'drude', 'amoeba'])
    ap.add_argument('--dt', type=float, default=0.5, help='fs')
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--precision', default='mixed')
    ap.add_argument('--platform', default='CUDA')
    ap.add_argument('--cutoff', type=float, default=None, help='nm (default: the export rc)')
    ap.add_argument('--amoeba-eps', type=float, default=1e-5)
    ap.add_argument('--amoeba-cutoff', type=float, default=None)
    ap.add_argument('--integrator', default='nh', choices=['nh', 'langevin', 'verlet'])
    ap.add_argument('--cpm-dv', type=float, default=None, help='EDL export: constant potential, V')
    ap.add_argument('--drude-wall', type=float, default=0.02, help='nm (0: none)')
    ap.add_argument('--no-drude-relax', action='store_true', help='skip the SCF start of the Drude positions')
    ap.add_argument('--cpm-method', default='matrix', choices=['matrix', 'cg'])
    a = ap.parse_args()
    d = dict(np.load(a.npz))
    S, pos, vel, const, nd = build(d, a.model, a.cutoff, amoeba_eps=a.amoeba_eps, amoeba_cut=a.amoeba_cutoff,
                                   cpm_dv=a.cpm_dv, cpm_method=a.cpm_method)
    print(f"{a.npz}: {S.getNumParticles()} particles ({nd} Drude), {S.getNumConstraints()} constraints, "
          f"model {a.model}, cutoff {a.cutoff or d['rcut'] * 0.1:.2f} nm, OpenMM {mm.version.version}", flush=True)
    T = float(d['Tset'])
    if a.action == 'check':
        integ = mm.VerletIntegrator(0.0005)
        plat = mm.Platform.getPlatformByName('Reference')
        ctx = mm.Context(S, integ, plat)
        ctx.setPositions(pos)
        ctx.computeVirtualSites()
        st = ctx.getState(getEnergy=True, getForces=True)
        e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) / KJ + const
        F = np.asarray(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)) / KJ / 10.0
        names = [S.getForce(k).__class__.__name__ for k in range(S.getNumForces())]
        for k, n in enumerate(names):
            ek = ctx.getState(getEnergy=True, groups={k}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) / KJ
            print(f"   {n}: {ek:.4f} kcal/mol")
        ld = d['ldummy'].astype(bool)
        Fg = d['f']; real = ~ld
        dF = F[:Fg.shape[0]][real] - Fg[real]
        print(f"OpenMM PE {e:.4f} vs GOMD {float(d['pe']):.4f} kcal/mol (diff {e - float(d['pe']):+.4f}); "
              f"forces on atoms: rms diff {np.sqrt(np.mean(dF ** 2)):.2e}, max {np.abs(dF).max():.2e}, "
              f"rms force {np.sqrt(np.mean(Fg[real] ** 2)):.2f} kcal/mol/A")
        return
    dt = a.dt * 1e-3
    if a.model == 'drude':
        # DrudeLangevinIntegrator (5 / ps on the atoms, 20 / ps on the Drude pairs at 1 K, the
        # usual settings): the Nose-Hoover and SCF Drude integrators gave NaN on this conversion
        integ = mm.DrudeLangevinIntegrator(T, 5.0, 1.0, 20.0, dt)
        integ.setMaxDrudeDistance(a.drude_wall)
    elif a.integrator == 'nh':
        integ = mm.NoseHooverIntegrator(T * u.kelvin, 1.0 / u.picosecond, dt * u.picoseconds)
    elif a.integrator == 'langevin':
        integ = mm.LangevinMiddleIntegrator(T, 1.0, dt)
    else:
        integ = mm.VerletIntegrator(dt)
    integ.setConstraintTolerance(1e-6)
    plat = mm.Platform.getPlatformByName(a.platform)
    props = {'Precision': a.precision} if a.platform in ('CUDA', 'OpenCL', 'HIP') else {}
    if a.model == 'drude' and not a.no_drude_relax:
        # start from relaxed Drude positions (the self-consistent ones), as Drude runs do:
        # a few steps of the SCF integrator, which minimizes the Drude positions each step
        i0 = mm.DrudeSCFIntegrator(dt)
        i0.setMinimizationErrorTolerance(0.1)
        c0 = mm.Context(S, i0, plat, props)
        c0.setPositions(pos); c0.setVelocities(vel); c0.applyConstraints(1e-6)
        i0.step(5)
        s0 = c0.getState(getPositions=True, getVelocities=True)
        pos = s0.getPositions(); vel = s0.getVelocities()
        del c0, i0
    ctx = mm.Context(S, integ, plat, props)
    ctx.setPositions(pos)
    ctx.setVelocities(vel)
    ctx.applyConstraints(1e-6)
    integ.step(200)
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy()
    t0 = time.perf_counter()
    integ.step(a.steps)
    st = ctx.getState(getEnergy=True)
    el = time.perf_counter() - t0
    ms = el / a.steps * 1000.0
    nsday = a.dt * 1e-6 * a.steps / el * 86400.0
    print(f"RESULT model {a.model} platform {a.platform} {a.precision} dt {a.dt} fs: {ms:.3f} ms/step, "
          f"{nsday:.2f} ns/day, {ms * 1e3 / S.getNumParticles():.4f} us per particle-step "
          f"({S.getNumParticles()} particles); PE {e0.value_in_unit(u.kilojoule_per_mole) / KJ:.1f} -> "
          f"{st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) / KJ:.1f} kcal/mol", flush=True)


if __name__ == '__main__':
    main()
