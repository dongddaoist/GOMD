"""
main_scan.py — GOMD driver.

Forces: the APPLE&P polarizable force field (PFF, on device) and/or an ML
interatomic potential (MLIP: UMA through fairchem, in its own process).
  --propagate pff   (default) the PFF drives the dynamics; the whole trajectory
                    runs on device in lax.scan chunks.
  --propagate mlip  the MLIP drives the dynamics (one host round trip per step).
  --mlip uma|mace|mock  also evaluate the other engine every --compare-every steps
                    at the same configuration and log the agreement to
                    <out>.compare.csv (energy-difference drift, force RMSE /
                    MAE / max / relative error / cosine, per-element RMSE).

Ensembles: NVE, NVT with a Nose-Hoover chain (as the reference), and NPT (bulk
runs, task 4): the same chain + isotropic stochastic cell rescaling (C-rescale,
gomd/barostat.py) driven by the molecular pressure (gomd/virial.py). --ensemble
auto takes it from mdrun.params (NPT: Pfix). Electrode (EDL) runs stay NVT.

Log columns: NVE  step PE KE TE [scf_it] ms/step
             NVT  step PE KE TE T H_ext [scf_it] ms/step   (H_ext = conserved energy)
             NPT  NVT + V_A3 rho P_atm [H_npt]   (rho in g/cm^3; P_atm = mean P_int of the
                  barostat's samples since the last line; H_npt with --barostat-check)
scf_it (polarizable PFF runs) = mean SCF matrix-vector products per step over
the print interval. ms/step is the MD time; MLIP comparison time is reported
separately. Neighbor list: rebuilt every --rebuild-every steps and whenever a
site has drifted more than skin/2 - 0.01 A; overflow stops the run, and pairs
a stale list missed are reported (# nb lines and the final summary).

Usage:
    python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg \
        --steps 200 --print-every 50 --rebuild-every 100 --polarizable \
        --out md-output/md_scan.out
    ... --mlip uma --compare-every 50                       # PFF + UMA alongside
    ... --mlip uma --propagate mlip --compare-every 50      # UMA dynamics
"""
from __future__ import annotations
import sys, os, time, argparse, math


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='GOMD: GPU-accelerated Open MD')
    ap.add_argument('--input-dir', default='.')
    ap.add_argument('--ref-dir', required=True)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--print-every', type=int, default=50)
    ap.add_argument('--rebuild-every', type=int, default=100,
                    help='scheduled neighbor rebuild interval in steps (0 = only on drift)')
    ap.add_argument('--cpu', action='store_true', help='force the CPU backend (debugging)')
    ap.add_argument('--xla-command-buffers', choices=['auto', 'on', 'off'], default='auto',
                    help='XLA command buffers (CUDA graphs) with control flow and min graph size 1: '
                         'auto (default) = on for jaxlib >= 0.12, the tested versions; off = XLA '
                         'defaults. A command-buffer flag in XLA_FLAGS overrides both '
                         '(md-input: -15%% classical, -6%% polarizable; gomd/xla_flags.py)')
    ap.add_argument('--polarizable', action='store_true',
                    help='full polarizable force field: induced-dipole SCF each step')
    g = ap.add_argument_group('neighbor list')
    g.add_argument('--skin', type=float, default=1.0, help='rlist - rcut, A')
    g.add_argument('--no-drift-rebuild', action='store_true',
                   help='rebuild only every --rebuild-every steps, not when a site has '
                        'drifted more than skin/2 (diagnostic: the log then reports the pairs '
                        'the stale list missed at each rebuild)')
    g.add_argument('--nb-capacity', type=float, default=1.25,
                   help='pair-list capacity as a multiple of the first build')
    g.add_argument('--cut-capacity', type=float, default=1.10,
                   help='capacity of the per-step list of pairs inside rcut + 0.05 A, as a '
                        'multiple of the first count (0 = run the pair kernels on the whole list)')
    g.add_argument('--pair-stride', type=int, default=None,
                   help='slot order of that per-step list: 32 (default) deals the i-sorted list '
                        'over 32 blocks, so a GPU warp scatters into 32 different atoms instead of '
                        'one; 1 keeps list order (default with --reference-parity)')
    g.add_argument('--pol-precision', choices=['mixed', 'fp64'], default=None,
                   help='induced-dipole pair kernels: mixed (default) = fp32 per-pair work with '
                        'fp64 sums, dipoles, SCF vectors and energy; fp64 = the reference '
                        'arithmetic (default with --reference-parity)')
    g = ap.add_argument_group('accuracy')
    g.add_argument('--tolpol', type=float, default=None,
                   help='SCF tolerance on max|dmu|^2 (default: the mdrun.params value)')
    g.add_argument('--scf-max-iter', type=int, default=50)
    g.add_argument('--continue-on-scf-cap', action='store_true',
                   help='only warn when the SCF hits --scf-max-iter (default: stop the run, keep the '
                        'last good restart)')
    g.add_argument('--scf-solver', choices=['jacobi', 'pcg'], default=None,
                   help='pcg (default) = preconditioned conjugate gradient (residual test, '
                        'variational energy, safe to warm-start); jacobi = the reference iteration '
                        '(default with --reference-parity)')
    g.add_argument('--scf-guess', choices=['cold', 'predict'], default=None,
                   help='SCF start: predict (default with pcg: extrapolate the last 3 steps) or '
                        'cold (mu = 0; default with jacobi)')
    g.add_argument('--shake-tol', type=float, default=None,
                   help='SHAKE tolerance on mean (d0^2 - d^2)^2, A^4 (default 1e-12; '
                        'the reference uses 1e-6)')
    g.add_argument('--shake-max-iter', type=int, default=100)
    g.add_argument('--reference-pol-forces', action='store_true',
                   help='omit the k-space charge-dipole polarization force, as the reference '
                        'pkg does (non-conservative)')
    g.add_argument('--reference-parity', action='store_true',
                   help='reproduce the reference pkg: SHAKE tol 1e-6 (unless --shake-tol), '
                        '--reference-pol-forces and --lp-damping off')
    g.add_argument('--lp-damping', choices=['on', 'off'], default='on',
                   help='Thole-damp the field of lone-pair charges on the induced dipoles '
                        '(c = a_thole / alpha of the polarizable site). The reference leaves it '
                        'undamped, which lets a lone pair collapse onto a polarizable atom '
                        '(md-input3: TFSI- N lone pair onto a Zn-bound O every ~4-11 ps). '
                        'Default on; --reference-parity sets off')
    g.add_argument('--lp-damping-a', type=float, default=2.5,
                   help='Thole constant of --lp-damping (c = a / alpha). Default 2.5 (user choice, '
                        '2026-11-19): damps only below ~1.2 A, E_pol +0.2 kcal/mol on md-input3; 0.2 is the dipole-dipole '
                        'value; a larger a confines the damping to shorter range')
    g.add_argument('--dipole-lr', choices=['auto', 'on', 'off'], default='auto',
                   help='long-range induced dipole-dipole term (P7): APPLE&P short range + full '
                        'dipole Ewald (k-space, self, planar). APPLE&P alone has the dipole-dipole '
                        'interaction in real space only, which in a slab misses the depolarization '
                        'field (doc 4.32). auto: on for polarizable electrode (slab) runs, off in '
                        'bulk (the reference model); on needs PME (the default, not --kspace '
                        'explicit). '
                        '--reference-parity sets off')
    g.add_argument('--dipole-beta', type=float, default=0.30,
                   help='Ewald parameter of the dipole k-space pass, 1/A. Default 0.30 balances the '
                        'two errors on the 1 A / order-6 grid (md-input3, P7-1): the T_erfc remainder '
                        'beyond the 12 A cutoff (~1e-6 of the dipole field; 1e-8 at 0.35) and the '
                        'PME error of the dipole pass (~1.5e-5 of the dipole field; 7e-5 at 0.35)')
    ap.add_argument('--out', default='md_scan.out')
    g = ap.add_argument_group('restart')
    g.add_argument('--restart-dir', default=None,
                   help='write a restart input directory here (coords.inp with the final positions, '
                        'velocities and thermostat state + copies of the other inputs); continue with '
                        '--input-dir DIR. Default <out>_restart; "none" disables')
    g.add_argument('--restart-every', type=int, default=0,
                   help='also rewrite the restart every N steps (0 = only at the end)')
    g = ap.add_argument_group('ensemble')
    g.add_argument('--dt', type=float, default=None, help='time step, fs (default: mdrun.params)')
    g.add_argument('--ensemble', choices=['auto', 'nve', 'nvt', 'npt'], default='auto',
                   help='auto = from mdrun.params (default). npt: the Nose-Hoover chain + the '
                        'C-rescale barostat (bulk PFF runs with the explicit-k Ewald sum)')
    g.add_argument('--dynamic-box', action='store_true',
                   help='keep the box in the step state (task 4, N0; NPT uses it). Bulk runs only. '
                        'The trajectory must match a run without it to round-off')
    g = ap.add_argument_group('barostat (--ensemble npt)')
    g.add_argument('--pressure', type=float, default=None,
                   help='target pressure P0, atm (default: Pfix of mdrun.params when it asks for '
                        'NPT, else 1 atm)')
    g.add_argument('--tau-p', type=float, default=1.0,
                   help='C-rescale relaxation time tau_p, ps (default 1). With the compressibility '
                        'it sets how fast the volume relaxes, not the ensemble')
    g.add_argument('--compressibility', type=float, default=4.5e-5,
                   help='isothermal compressibility beta_T given to the barostat, 1/atm (default '
                        '4.5e-5, about water). Only the coupling strength: the volume relaxes in '
                        'about tau_p beta_true / beta_T')
    g.add_argument('--pcouple', choices=['isotropic', 'semiisotropic', 'anisotropic'], default=None,
                   help='how the box lengths are coupled (orthorhombic box, one hydrostatic P0): '
                        'isotropic (default) scales the free axes together; semiisotropic scales x '
                        'and y together and z on its own; anisotropic scales every free axis on its '
                        'own. A liquid has no restoring force on the box shape, so its shape drifts '
                        'under semi-isotropic or anisotropic coupling')
    g.add_argument('--pcouple-fixed', default=None,
                   help='axes that keep their length, e.g. z or xy (default: none; from mdrun.params '
                        'the axes whose "Allow Box Rescaling?" flag is F)')
    g.add_argument('--pcouple-every', type=int, default=10,
                   help='steps between barostat moves, N_P (default 10). Each move costs one '
                        'evaluation of the molecular virial trace')
    g.add_argument('--barostat-seed', type=int, default=1,
                   help='seed of the barostat noise; the number for the move drawn at step n is '
                        'fold_in(seed, absolute step), so restart segments continue one sequence')
    g.add_argument('--barostat-check', action='store_true',
                   help='also evaluate the virial after every move (a second evaluation per move) '
                        'and log H_npt = H_ext + P0 V - (energy the moves put in), which must stay '
                        'as flat as H_ext in NVT')
    g = ap.add_argument_group('pressure (bulk runs)')
    g.add_argument('--pressure-every', type=int, default=0,
                   help='evaluate the pressure every N steps (0: off): the molecular virial (centres '
                        'of mass scale, molecules stay rigid, so no constraint virial) as the fp64 '
                        'strain derivative of the energy at fixed induced dipoles, plus the '
                        'centre-of-mass kinetic term and the dispersion tail. The log shows the mean '
                        'of the samples since the last line; every sample goes to <out>_pressure.csv '
                        '(atm, per axis and per term). Bulk PFF runs with the explicit-k Ewald sum')
    g.add_argument('--pressure-check', action='store_true',
                   help='also write the atomic pressure (atomic virial, SHAKE constraint virial and '
                        'atomic kinetic term) to <out>_pressure.csv; it must agree with the molecular '
                        'one on average. Costs a second virial evaluation per sample')
    g.add_argument('--dispersion-tail', choices=['auto', 'on', 'off'], default='auto',
                   help='bulk dispersion tail correction for the -C/r^6 vdW cut at rc: E_tail = '
                        '-(2 pi / 3 V rc^3) sum C added to PE (a constant at fixed volume), P_tail = '
                        '2 E_tail / V to the pressure. auto (default): on for bulk runs, off with '
                        'electrodes (slab runs have --slab-dispersion) and with --reference-parity')
    g = ap.add_argument_group('MLIP')
    g.add_argument('--mlip', choices=['none', 'uma', 'mace', 'mock'], default='none',
                   help='ML potential to run alongside (or to propagate with)')
    g.add_argument('--propagate', choices=['pff', 'mlip'], default='pff',
                   help='which engine drives the dynamics')
    g.add_argument('--compare-every', type=int, default=0,
                   help='evaluate the other engine every N steps (default: --print-every)')
    g.add_argument('--compare-out', default=None, help='default: <out>.compare.csv')
    g.add_argument('--mlip-model', default=None,
                   help='uma: fairchem model name or checkpoint path (default uma-s-1p2p1; uma-s-1p1, '
                        'uma-m-1p1, ...); mace: mp:<name>, off:<size>, omol:<name> or a .model path '
                        '(default mp:medium)')
    g.add_argument('--mlip-task', default='omol', help='UMA task head: omol, omat, omc, odac, oc20')
    g.add_argument('--mlip-settings', default='default',
                   help='UMA: fairchem inference settings (default, high-precision, ..., lowmem, '
                        'lowmem-fp64); MACE: default, fp64, cueq, cueq-fp64, optionally +cpunl '
                        'or +ase')
    g.add_argument('--mlip-device', default='auto', help='auto, cuda or cpu')
    g.add_argument('--mlip-python', default=None,
                   help='Python that runs the MLIP server (e.g. a venv with fairchem); '
                        'default: this Python')
    g.add_argument('--charge', type=int, default=None,
                   help='total charge for UMA omol (default: sum of PFF charges, rounded)')
    g.add_argument('--spin', type=int, default=1, help='spin multiplicity for UMA omol')
    g = ap.add_argument_group('electrodes (constant-potential task, P0: fixed electrodes normal to z)')
    g.add_argument('--electrode-lower', default=None,
                   help="atoms of the lower electrode: 'first:N', 'last:N', 'a-b' (1-based, "
                        "inclusive) or single indices, comma-separated")
    g.add_argument('--electrode-upper', default=None, help='atoms of the upper electrode (same syntax)')
    g.add_argument('--electrode-geometry', choices=['flat', 'snapshot'], default='flat',
                   help='flat: each layer at its mean z, graphene layers snapped onto the ideal '
                        'lattice; snapshot: input positions')
    g.add_argument('--slab-height', type=float, default=None,
                   help='make the box this tall in z (A), cell in the middle, vacuum outside the '
                        'electrodes (default: keep the periodic input box). The k-space sum is '
                        'then the 2D Ewald sum: 3D sum in this box + the planar dipole term')
    g.add_argument('--kmax', default=None,
                   help='Ewald k-limits kx,ky,kz of the explicit-k sum (default: mdrun.params, kz '
                        'scaled with --slab-height). Without electrodes, giving it makes '
                        '--kspace auto pick the explicit-k sum. On md-input3 in the 205 A slab, '
                        '8,8,35 cuts the k-space force error from 0.035 to 0.002 kcal/mol/A '
                        '(tests/kspace_convergence.py)')
    g.add_argument('--cpm-dv', type=float, default=None,
                   help='constant potential: Psi_upper - Psi_lower, V (needs the electrodes and '
                        '--slab-height; with --polarizable the charges and the induced dipoles '
                        'come from one coupled solve). The lower electrode is at '
                        '-dV/2 and the upper at +dV/2 unless --cpm-psi-lower is given')
    g.add_argument('--cpm-psi-lower', type=float, default=None, help='Psi_lower, V')
    g.add_argument('--cpm-ramp', type=float, default=0.0,
                   help='ramp the electrode potentials linearly from 0 to full over this time, ps '
                        '(counted from step 0 of this run: leave it off when continuing a run that '
                        'already reached the full potential). During the ramp the source does work '
                        'on the system; the log adds W_psi = int q.dPsi and TE + W_psi (NVE) or '
                        'H_ext + W_psi (NVT), which stays conserved')
    g.add_argument('--cpm-rate', type=float, default=1.0,
                   help='electrode charge relaxation rate per step, 0 < r <= 1 (the old code\'s '
                        'scheme: q += r (q* - q)). 1 (default) solves the charges exactly every '
                        'step. r < 1 lets them lag: the electrode potentials then deviate from Psi '
                        '(logged as dV_el), and the log adds W_q, the work of the charge updates, '
                        'so that TE - W_q stays conserved')
    g.add_argument('--slab-dispersion', action='store_true',
                   help='add the long-range dispersion (-C/r^6 beyond the cutoff) correction for '
                        'the slab: laterally averaged, evaluated every step with its exact '
                        'gradient (gomd/forces/slab_dispersion.py; needs --slab-height)')
    g.add_argument('--disp-bin', type=float, default=0.05,
                   help='z grid spacing of --slab-dispersion, A')
    g.add_argument('--charge-every', type=int, default=10,
                   help='write the electrode charges (totals and per layer) every N steps to '
                        '<out>_charges.csv (0: off)')
    g.add_argument('--poisson-every', type=int, default=10,
                   help='accumulate the time-averaged Poisson profile every N steps (0: off); '
                        'written to <out>_poisson.csv at the end and at each restart')
    g.add_argument('--poisson-start', type=int, default=None,
                   help='first step of the Poisson average (default: the end of --cpm-ramp, else 1)')
    g.add_argument('--poisson-bin', type=float, default=0.1, help='Poisson profile bin width, A')
    g.add_argument('--traj-every', type=int, default=0,
                   help='write positions every N steps to <out>_traj.dcd (CHARMM/NAMD DCD, all sites, '
                        'with a unit cell) and the topology <out>_traj.pdb (0: off)')
    g.add_argument('--electrode-eta', type=float, default=1.979,
                   help='Gaussian width parameter of the electrode charges, 1/A (width 1/eta)')
    g = ap.add_argument_group('k-space')
    g.add_argument('--kspace', choices=['auto', 'explicit', 'pme'], default='auto',
                   help='auto: smooth PME (--pme-spacing, --pme-order), in bulk too since '
                        '2026-11-29 (on md-input faster and ~1000x more accurate than kmax 7/7/7, '
                        'doc 4.46); the explicit-k sum with --reference-parity, or without '
                        'electrodes when --kmax is given. explicit: the explicit-k sum with the '
                        'mdrun.params kmax, as the reference code. --reference-parity refuses pme')
    g.add_argument('--pme-spacing', type=float, default=1.0,
                   help='PME grid spacing, A (grid sizes rounded up to 2^a 3^b 5^c)')
    g.add_argument('--pme-order', type=int, default=6, help='PME B-spline order')
    g.add_argument('--no-planar-term', action='store_true',
                   help='slab box without the planar dipole term (3D Ewald with tinfoil '
                        'boundaries; for comparisons only)')
    return ap.parse_args(argv)


def build_Dj(D):
    """Device copies of the loader arrays used by the force kernels."""
    import jax.numpy as jnp
    J = jnp.asarray
    Dj = dict(D)
    for k in ['x','v','box','q','atomtype','mass','massinv','ldummy',
              'typee','coefft','coeffft','coeffee','coefft_m','coeffft_m','zs',
              'excl_qq','excl_i','excl_j']:
        Dj[k] = J(D[k])
    Dj['bonds']=J(D['conn']['bonds']); Dj['bends']=J(D['conn']['bends']); Dj['torts']=J(D['conn']['torts'])
    Dj['stretch']=J(D['ffb']['stretch']); Dj['bend']=J(D['ffb']['bend'])
    Dj['twist']=J(D['ffb']['twist']); Dj['nprms']=J(D['ffb']['nprms'])
    Dj['con'] = {'con_i':J(D['con']['con_i']),'con_j':J(D['con']['con_j']),
                 'd2':J(D['con']['d2']),'massred':J(D['con']['massred']),
                 'tol':D['con']['tol'],'nbcon':D['con']['nbcon'],
                 'constrain':D['con']['constrain']}
    Dj['dummy'] = {'jik':J(D['dummy']['jik']),'adummy':J(D['dummy']['adummy']),
                   'bdummy':J(D['dummy']['bdummy']),'cdummy':J(D['dummy']['cdummy']),
                   'ndummy':D['dummy']['ndummy']}
    # fp32 + segment_sum pair kernel
    Dj['use_segsum_pair'] = True
    Dj['coefft_m32'] = J(D['coefft_m']).astype(jnp.float32)
    Dj['coeffft_m32'] = J(D['coeffft_m']).astype(jnp.float32)
    Dj['zs32'] = J(D['zs']).astype(jnp.float32)
    return Dj


def main(argv=None):
    args = parse_args(argv)
    if args.propagate == 'mlip' and args.mlip == 'none':
        raise SystemExit('--propagate mlip needs --mlip uma, mace (or mock)')
    if args.mlip_model is None:
        args.mlip_model = {'uma': 'uma-s-1p2p1', 'mace': 'mp:medium'}.get(args.mlip, '')
    use_mlip = args.mlip != 'none'
    if args.dynamic_box and use_mlip:
        raise SystemExit('--dynamic-box is for PFF runs: the MLIP server keeps a fixed cell')
    if use_mlip and args.compare_every <= 0:
        args.compare_every = args.print_every
    if not use_mlip:
        args.compare_every = 0
    if args.no_drift_rebuild and args.rebuild_every <= 0:
        raise SystemExit('--no-drift-rebuild with --rebuild-every 0 would never rebuild the '
                         'neighbor list')
    if args.skin <= 0.1:
        raise SystemExit(f'--skin {args.skin} A is too small (the drift trigger is skin/2 - 0.01 A)')
    # SCF defaults: PCG + predicted start (2,000-step NVE, 2026-11-17: same energy
    # conservation as Jacobi at tolpol 1e-8 with 2.3 instead of 10 T.mu products per
    # step); --reference-parity falls back to the reference Jacobi cold start.
    if args.scf_solver is None:
        args.scf_solver = 'jacobi' if args.reference_parity else 'pcg'
    if args.scf_guess is None:
        args.scf_guess = 'predict' if args.scf_solver == 'pcg' else 'cold'
    # speed-ups 3 and 4 (2026-11-29): fp32 induced-dipole pair kernels with fp64 sums, and
    # the strided per-step pair order; --reference-parity keeps the reference arithmetic
    if args.pol_precision is None:
        args.pol_precision = 'fp64' if args.reference_parity else 'mixed'
    if args.pair_stride is None:
        args.pair_stride = 1 if args.reference_parity else 32
    if args.pair_stride < 1:
        raise SystemExit('--pair-stride must be >= 1')

    # Environment must be set before JAX initializes.
    if args.cpu:
        os.environ['JAX_PLATFORMS'] = 'cpu'
    if use_mlip:
        # the MLIP server process shares the GPU: do not let JAX grab 75% of it
        os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    from gomd import xla_flags
    xla_note = xla_flags.apply(args.xla_command_buffers)
    from jax import config as jc
    jc.update('jax_enable_x64', True)
    import jax, jax.numpy as jnp
    import numpy as np

    args.out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    input_dir_abs = os.path.abspath(args.input_dir)
    restart_dir = None
    if (args.restart_dir or '').lower() != 'none':
        restart_dir = (os.path.abspath(args.restart_dir) if args.restart_dir
                       else os.path.splitext(args.out)[0] + '_restart')
        if restart_dir == input_dir_abs:
            raise SystemExit('--restart-dir must differ from --input-dir')
    _logf = open(args.out, 'w')
    def _emit(line):
        print(line, flush=True); _logf.write(line + '\n'); _logf.flush()
    _emit(f'# GOMD scan log  devices={jax.devices()}  jax {jax.__version__}')
    if jax.default_backend() == 'gpu':
        _emit(xla_note)

    from gomd.io.assembly_loader import load_m2_system
    from gomd.forces.neighbor import build_neighbor_pairs
    from gomd.forces.neighbor_ondevice import (
        build_neighbor_ondevice, exclusions_to_flat)
    from gomd.forces.ewald import build_kvectors, self_energy
    from gomd.integrator_scan import make_md_step, make_runner
    from gomd import thermostat as nhc_mod

    print("Loading system (reference setup)...")
    t0 = time.time()
    D = load_m2_system(args.input_dir, args.ref_dir)
    print(f"  loaded in {time.time()-t0:.1f}s  nat={D['nat']} ndummy={D['ndummy']}")
    if args.dt is not None:
        _emit(f"time step: {args.dt:g} fs (mdrun.params: {D['dt']:g} fs)")
        D['dt'] = float(args.dt)

    # ---------------- fixed electrodes (constant-potential task, P0) ----------------
    if (args.electrode_lower is None) != (args.electrode_upper is None):
        raise SystemExit('give both --electrode-lower and --electrode-upper')
    frozen = None
    if args.electrode_lower is not None:
        if use_mlip:
            raise SystemExit('fixed electrodes are not supported together with an MLIP')
        from gomd.electrodes import prepare_electrodes
        prepare_electrodes(D, args.electrode_lower, args.electrode_upper,
                           geometry=args.electrode_geometry, slab_height=args.slab_height,
                           rlist=D['rcut'] + args.skin, emit=_emit)
        frozen = D['frozen']
    elif args.slab_height is not None:
        raise SystemExit('--slab-height needs the electrodes (--electrode-lower / --electrode-upper)')
    if args.kmax is not None:
        kset = tuple(int(t) for t in args.kmax.split(','))
        if len(kset) != 3 or min(kset) < 1:
            raise SystemExit(f'--kmax {args.kmax}: give three positive integers kx,ky,kz')
        _emit(f"Ewald k-limits: {kset} (input: {tuple(D['klimit'])})")
        D['klimit'] = kset
    ndeforms = int(D['conn'].get('deforms', np.zeros((8, 0))).shape[1])
    if ndeforms:
        raise SystemExit(f"the connectivity has {ndeforms} out-of-plane (deformation) terms on "
                         f"mobile atoms; GOMD does not evaluate them (they are only dropped "
                         f"on frozen electrodes)")

    # ---------------- ensemble ----------------
    E = D['ensemble']
    ens = args.ensemble
    P0_atm = args.pressure
    pc_fixed = args.pcouple_fixed
    if ens == 'auto':
        if E['npt']:
            pf = np.asarray(E['Pfix'], float)
            free = np.asarray(E['box_rescale'], bool)
            if not free.any():
                raise SystemExit("mdrun.params asks for NPT but allows no axis to rescale; run NVT")
            if np.ptp(pf[free]) > 0 and P0_atm is None:
                raise SystemExit(
                    f"mdrun.params asks for NPT with Pfix {pf.tolist()} atm on the rescaled axes "
                    f"{''.join(a for a, f in zip('xyz', free) if f)}: GOMD's barostat takes one "
                    f"hydrostatic pressure. Give --pressure P (and --pcouple), or run NVT")
            ens = 'npt'
            if P0_atm is None:
                P0_atm = float(pf[free][0])
            if pc_fixed is None:
                pc_fixed = ''.join(a for a, f in zip('xyz', free) if not f)
            _emit(f"ensemble: NPT from mdrun.params (Pfix {P0_atm:g} atm"
                  + (f", fixed axes {pc_fixed}" if pc_fixed else "")
                  + f"; its OmegaW {E['OmegaW']:g} 1/fs is the reference's MTK barostat frequency and "
                  f"is not used: --tau-p {args.tau_p:g} ps)"
                  + ("; # note: the 4th flag of line 1 (labelled Anisotropic) is not read; "
                     "--pcouple sets the coupling" if E['flag4'] else ""))
        else:
            ens = 'nvt' if E['nvt'] else 'nve'
    if ens == 'npt' and P0_atm is None:
        P0_atm = 1.0
    pc_mode = args.pcouple or 'isotropic'
    pc_fixed = pc_fixed or ''
    if args.pressure is not None and ens != 'npt':
        raise SystemExit('--pressure is the NPT target pressure: it needs --ensemble npt')
    if (args.pcouple is not None or args.pcouple_fixed is not None) and ens != 'npt':
        raise SystemExit('--pcouple and --pcouple-fixed need --ensemble npt')
    if E['multibig'] > 1:
        _emit(f"# WARNING: mdrun.params sets Large Steps = {E['multibig']} (RESPA); GOMD "
              f"does not port RESPA and evaluates every force at dt = {D['dt']} fs")
    nhc_params = None
    if ens in ('nvt', 'npt'):
        nhc_params = nhc_mod.make_nhc_params(E['Tset'], E['ndof'], E['nnos'], E['qfreq'], D['dt'])
        _emit(f"ensemble: {ens.upper()}, Nose-Hoover chain (MTK, 5x5 Yoshida-Suzuki)  T = {E['Tset']} K  "
              f"chain = {E['nnos']}  OmegaQ = {E['qfreq']} 1/fs  ndof = {E['ndof']}"
              + ("  + C-rescale barostat (below)" if ens == 'npt' else ""))
    else:
        _emit(f"ensemble: NVE  ndof = {E['ndof']}")
    if ens == 'npt':
        # EDL runs stay NVT (the user, 2026-11-27); the other refusals are where the
        # box cannot change or the virial is not available
        bad = [m for m, c in (
            ('electrodes (EDL runs stay NVT at fixed volume)', frozen is not None),
            ('an MLIP (the MLIP server keeps a fixed cell)', use_mlip),
            ('--reference-parity (the reference has no valid barostat)', args.reference_parity),
            ('--no-drift-rebuild (the drift trigger carries the compression bound)',
             args.no_drift_rebuild)) if c]
        if bad:
            raise SystemExit('--ensemble npt is not available with ' + '; '.join(bad))
        if args.pcouple_every < 1:
            raise SystemExit('--pcouple-every must be >= 1')
        args.dynamic_box = True

    kx, ky, kz = build_kvectors(D['box'], *D['klimit'])
    # one k-space pass per step for the classical reciprocal term, the SCF field
    # and the k-space Q-mu force (forces/recip_shared.py)
    from gomd.forces.recip_shared import make_recip
    slab = args.slab_height is not None and not args.no_planar_term
    kspace = args.kspace
    if kspace == 'auto':
        # smooth PME everywhere since 2026-11-29 (doc 4.46): in bulk md-input, 1 A / order 6 is
        # 29 % (classical) and 11 % (polarizable) faster than the input's kmax 7/7/7 and about
        # 1000x closer to the converged sum. Explicit-k: the reference's sum (--reference-parity),
        # or asked for with --kmax in a run without electrodes.
        explicit = args.reference_parity or (args.kmax is not None and frozen is None)
        kspace = 'explicit' if explicit else 'pme'
    if args.reference_parity and kspace == 'pme':
        raise SystemExit('--reference-parity uses the reference explicit-k sum; drop --kspace pme')
    # P7: long-range induced dipole-dipole term (APPLE&P + full dipole Ewald)
    dipole_lr = False
    if args.polarizable:
        if args.dipole_lr == 'auto':
            dipole_lr = (frozen is not None and args.slab_height is not None
                         and not args.reference_parity)
        else:
            dipole_lr = args.dipole_lr == 'on'
        if args.reference_parity and dipole_lr:
            raise SystemExit('--reference-parity is the APPLE&P model: drop --dipole-lr on')
        if dipole_lr:
            if kspace != 'pme':
                raise SystemExit('--dipole-lr on needs --kspace pme')
            if args.scf_solver != 'pcg':
                raise SystemExit('--dipole-lr on needs --scf-solver pcg')
            pd_ = D.get('pol_data') or {}
            if float(pd_.get('arf', 0.0)) != 0.0:
                raise SystemExit(f"--dipole-lr on with a reaction field (arf {pd_['arf']}) is not defined")
            if frozen is not None and np.any(np.asarray(pd_['alpha_atom'])[np.asarray(frozen, bool)] > 0):
                raise SystemExit('--dipole-lr: polarizable electrode sites are not supported (their '
                                 'frozen-frozen pairs are not in the neighbour list)')
    if kspace == 'pme':
        from gomd.forces.pme import make_recip_pme
        recip = make_recip_pme(D['box'], D['q'], D['alpha'], spacing=args.pme_spacing,
                               order=args.pme_order, slab=slab,
                               dipole_beta=(args.dipole_beta if dipole_lr else None))
        kdesc = f"alpha {D['alpha']:g}, {recip['desc']}"
        if args.kspace == 'auto' and frozen is None:
            kdesc += (f" (--kspace explicit: the reference's explicit-k sum, kmax "
                      f"{'/'.join(str(k) for k in D['klimit'])})")
    else:
        recip = make_recip(D['box'], D['q'], kx, ky, kz, D['alpha'], slab=slab)
        kdesc = (f"alpha {D['alpha']:g}, explicit k-vectors, kmax "
                 f"{'/'.join(str(k) for k in D['klimit'])} ({recip['nk']} vectors)")
    _emit(f"k-space: {kdesc}; "
          + ("2D Ewald (3D sum in the slab box + planar dipole term)" if slab else
             "3D Ewald, tinfoil boundaries"
             + (" (slab box WITHOUT the planar term)" if args.slab_height is not None else "")))
    kx = jnp.asarray(kx); ky = jnp.asarray(ky); kz = jnp.asarray(kz)
    ewself = self_energy(D['q'], D['alpha'])

    J = jnp.asarray
    Dj = build_Dj(D)
    # SHAKE tolerance: the reference's 1e-6 stops the Jacobi iteration after ~2
    # sweeps (bond errors up to 3e-4 A); the residual makes the constraint force
    # ring with period 2 steps (+-4 kcal/mol in TE). 1e-12 takes ~11 sweeps.
    ref_shake_tol = float(Dj['con']['tol'])
    if args.shake_tol is not None:
        Dj['con']['tol'] = float(args.shake_tol)
    elif not args.reference_parity:
        Dj['con']['tol'] = 1e-12
    if Dj['con']['constrain'] and Dj['con']['nbcon'] > 0:
        _emit(f"SHAKE: {Dj['con']['nbcon']} constraints, tol {Dj['con']['tol']:g} "
              f"(reference {ref_shake_tol:g}), max {args.shake_max_iter} iterations")
    # A step above 0.5 fs is validated only with every real bond rigid: md-input at 1 fs
    # (all 7,008 bonds under SHAKE), 2026-11-29. A flexible X-H bond vibrates with a period
    # of about 11 fs, and md-input3 has no SHAKE at all.
    if D['dt'] > 0.5:
        b = np.asarray(D['conn']['bonds'])
        ld = np.asarray(D['ldummy'], bool)
        fz = np.zeros(ld.size, bool) if frozen is None else np.asarray(frozen, bool)
        moving = ~(ld[b[0]] | ld[b[1]]) & ~(fz[b[0]] & fz[b[1]])
        rigid = set()
        if Dj['con']['constrain']:
            ci, cj = np.asarray(D['con']['con_i']), np.asarray(D['con']['con_j'])
            rigid = set(zip(np.minimum(ci, cj).tolist(), np.maximum(ci, cj).tolist()))
        flex = [k for k in np.flatnonzero(moving)
                if (min(b[0, k], b[1, k]), max(b[0, k], b[1, k])) not in rigid]
        if flex:
            m = np.asarray(D['mass'])
            n_h = sum(1 for k in flex if min(m[b[0, k]], m[b[1, k]]) < 1.5)
            _emit(f"# WARNING: dt {D['dt']:g} fs with {len(flex)} flexible bonds ({n_h} of them "
                  f"to H). Steps above 0.5 fs are validated only with every bond constrained "
                  f"(md-input at 1 fs); a flexible X-H bond has a ~11 fs period.")

    # Size capacity from one host build (host build used ONCE, at setup only).
    xnp = np.asarray(D['x'])
    ii0, jj0 = build_neighbor_pairs(xnp, D['box'], D['rcut'], skin=args.skin,
                                    exclusions=D['excl_set'])
    if frozen is not None:                    # as the device build: no frozen-frozen pairs
        keep = ~(frozen[ii0] & frozen[jj0])
        _emit(f"neighbor pairs between frozen atoms left out: {int((~keep).sum())}")
        ii0, jj0 = ii0[keep], jj0[keep]
    capacity = int(ii0.size * args.nb_capacity)
    _emit(f"neighbor pairs: {ii0.size}, padded capacity: {capacity}")

    rlist2 = float((D['rcut'] + args.skin) ** 2)
    excl_flat = exclusions_to_flat(D['excl_set'], D['nat'])
    cut_capacity = None
    if args.cut_capacity > 0:
        from gomd.forces.neighbor_ondevice import count_pairs_within, round_capacity
        ncut0 = int(count_pairs_within(jnp.asarray(D['x']), jnp.asarray(ii0), jnp.asarray(jj0),
                                       jnp.asarray(D['box']), float((D['rcut'] + 0.05) ** 2)))
        cut_capacity = round_capacity(int(ncut0 * args.cut_capacity), args.pair_stride)
        _emit(f"pairs inside rcut + 0.05 A: {ncut0}; per-step compacted list capacity {cut_capacity}"
              + (f", slots dealt over {args.pair_stride} blocks (--pair-stride)" if args.pair_stride > 1
                 else ", list order"))

    polarization_fn = None
    lp_damp = False; lp_cap = None
    if args.polarizable:
        if D.get('pol_data') is None:
            raise SystemExit("--polarizable set but this system is not "
                             "polarizable (no pol_data from loader).")
        from gomd.forces.polarization_full import make_polarization_fn
        if args.tolpol is not None:
            D['pol_data']['tolpol'] = float(args.tolpol)
        if args.cpm_dv is not None and args.cpm_rate < 1.0 and D['pol_data']['tolpol'] > 1e-11:
            # damped charges jump the SCF right-hand side by C dq every step; a predicted
            # start converged only to 1e-9 then leaves a dipole error that correlates with
            # the motion, and TE - W_q drifts (md-input3, rate 0.3: +1.4 kcal/mol per 1,000
            # steps at 1e-9, +0.1 +- 0.2 at 1e-12)
            if args.tolpol is None:
                _emit(f"damped electrode charges with induced dipoles: tolpol "
                      f"{D['pol_data']['tolpol']:g} (mdrun.params) -> 1e-12; at 1e-9 the energy "
                      f"drifts (TE - W_q +1.4 kcal/mol per 1,000 steps on md-input3). --tolpol "
                      f"overrides")
                D['pol_data']['tolpol'] = 1e-12
            else:
                _emit(f"# WARNING: --cpm-rate < 1 with induced dipoles at tolpol {args.tolpol:g}: the "
                      f"energy drifts above ~1e-11 (TE - W_q +1.4 kcal/mol per 1,000 steps at 1e-9 on "
                      f"md-input3); use --tolpol 1e-12")
        if dipole_lr and args.tolpol is None and D['pol_data']['tolpol'] > 1e-10:
            # P7-2/P7-3: with the long-range dipole term the forces are more sensitive to the
            # SCF stop. NVE at 2 V on md-input3, TE slope (kcal/mol/ps) and ms/step: 1e-9 +2.4,
            # 88; 1e-10 +0.04, 94; 1e-11 +0.04, 99; 1e-12 -0.02, 105 (APPLE&P alone at 1e-9 +0.3)
            _emit(f"long-range dipole term: tolpol {D['pol_data']['tolpol']:g} (mdrun.params) -> 1e-10; "
                  f"at 1e-9 the energy drifts (NVE at 2 V on md-input3: +2.4 kcal/mol/ps at 1e-9, "
                  f"+0.04 at 1e-10). --tolpol overrides")
            D['pol_data']['tolpol'] = 1e-10
        if args.reference_parity:
            args.reference_pol_forces = True
            args.lp_damping = 'off'
        lp_damp = args.lp_damping == 'on' and bool(np.any(np.asarray(D['ldummy'])))
        lp_cap = None
        if lp_damp:
            from gomd.forces.polarization_full import lp_pair_capacity
            lp_cap = lp_pair_capacity(D)
            _emit(f"lone-pair fields on the induced dipoles: Thole-damped (c = {args.lp_damping_a:g}/alpha of the "
                  f"polarizable site; --lp-damping off for the reference's undamped fields); "
                  f"pair list capacity {lp_cap}")
        if D['pol_data']['tolpol'] > 1e-6:
            _emit(f"# WARNING: tolpol {D['pol_data']['tolpol']:g} is loose — the SCF stops before "
                  f"E_pol converges (on the 8,716-site LiFSI/F5DEE system Jacobi at 1e-4 left E_pol "
                  f"19 kcal/mol off). Use --tolpol 1e-8: with PCG + predicted start it costs about "
                  f"2.3 T.mu products per step.")
        polarization_fn = make_polarization_fn(D, kx, ky, kz, scf_max_iter=args.scf_max_iter,
                                               recip_qmu_force=not args.reference_pol_forces,
                                               solver=args.scf_solver, recip=recip,
                                               lp_damping=lp_damp, lp_damping_a=args.lp_damping_a,
                                               dipole_lr=dipole_lr, precision=args.pol_precision)
        if dipole_lr:
            npol = int(np.sum(np.asarray(D['pol_data']['alpha_atom']) > 0))
            nex = sum(1 for (i, j) in D['excl_set'] if D['pol_data']['alpha_atom'][i] > 0
                      and D['pol_data']['alpha_atom'][j] > 0)
            _emit(f"induced dipole-dipole: APPLE&P short range (Thole, {float(D['rcut']):g} A) + full dipole "
                  f"Ewald (k-space on the PME grid, beta {args.dipole_beta:g} 1/A, self"
                  + (", planar" if slab else "") + f"; erf part removed inside the cutoff and from "
                  f"{nex} excluded pairs); {npol} polarizable sites (--dipole-lr off: APPLE&P alone)")
        else:
            _emit("induced dipole-dipole: APPLE&P, real space only"
                  + (" (# note: in a slab this misses the depolarization field, doc 4.32; "
                     "--dipole-lr on adds it)" if args.slab_height is not None else ""))
        _emit(f"polarization: ENABLED (full induced-dipole SCF each step, "
              f"{args.scf_solver} solver, {args.scf_guess} start, "
              f"tolpol {D['pol_data']['tolpol']:g}, max {args.scf_max_iter} iterations"
              + ("; k-space charge-dipole force OMITTED (reference parity)" if args.reference_pol_forces
                 else "; with k-space charge-dipole force")
              + ("; pair kernels fp32 with fp64 sums (--pol-precision mixed)" if args.pol_precision == 'mixed'
                 else "; pair kernels fp64") + ")")
        if args.scf_guess == 'predict' and args.scf_solver == 'jacobi':
            _emit("# WARNING: --scf-guess predict with the Jacobi solver can stop at a wrong fixed "
                  "point (E_pol ~24 kcal/mol off from a 1% biased start); use --scf-solver pcg")
    else:
        _emit("polarization: disabled (classical force field)")
    pff_label = "polarizable" if args.polarizable else "classical"

    # ---------------- constant-potential electrodes (P2) ----------------
    cpm = None; cross_capacity = None
    if args.cpm_dv is not None:
        if frozen is None or args.slab_height is None or args.no_planar_term:
            raise SystemExit('--cpm-dv needs the electrodes, --slab-height and the planar term')
        if args.polarizable and args.scf_solver != 'pcg':
            raise SystemExit('constant potential with induced dipoles needs --scf-solver pcg')
        if recip.get('kind') != 'pme':
            raise SystemExit('constant potential needs --kspace pme')
        from gomd.cpm import make_cpm
        psi_lo = args.cpm_psi_lower if args.cpm_psi_lower is not None else -0.5 * args.cpm_dv
        psi_up = psi_lo + args.cpm_dv
        ei = D['electrodes']
        cpm = make_cpm(D, recip, ei['lower_idx'], ei['upper_idx'], psi_lo, psi_up,
                       eta=args.electrode_eta, emit=_emit)
        is_e = np.zeros(D['nat'], bool); is_e[cpm['eidx']] = True
        ncross0 = int(np.sum(is_e[ii0] != is_e[jj0]))
        cross_capacity = int(ncross0 * 1.3) + 64
        ci = cpm['info']
        _emit(f"constant potential: Psi lower {psi_lo:+.4f} V, upper {psi_up:+.4f} V (dV {args.cpm_dv:+.4f} V); "
              f"{ci['n_e']} Gaussian sites, eta {ci['eta']} 1/A; electrode total charge {ci['Q']:+.4f} e; "
              f"A: eigenvalues {ci['A_eig'][0]:.3f}..{ci['A_eig'][1]:.1f} kcal/mol/e^2, built and "
              f"inverted in {ci['setup_s']:.0f} s; electrode-electrolyte pairs {ncross0} "
              f"(capacity {cross_capacity}). PE below is U - Psi.q")
    # ---- P4: voltage ramp, per-layer charges, Poisson accumulation ----
    ramp_steps = 0; layer_id = None; layer_names = []; poisson_cfg = None
    psi_kcal = None
    if cpm is not None:
        from gomd.cpm import KCAL_PER_VOLT
        psi_kcal = (psi_lo * KCAL_PER_VOLT, psi_up * KCAL_PER_VOLT)
        if args.cpm_ramp > 0:
            ramp_steps = max(1, int(round(args.cpm_ramp * 1000.0 / D['dt'])))
            _emit(f"voltage ramp: Psi = s Psi_full, s = step / {ramp_steps} up to 1 "
                  f"({args.cpm_ramp:g} ps); the log adds W_psi = int q.dPsi")
        # layer of every electrode site, numbered bottom to top over both electrodes
        loc = {int(a): k for k, a in enumerate(cpm['eidx'])}
        rows = [(r['z_final'], name, r) for name in ('lower', 'upper') for r in ei['layers'][name]]
        rows.sort(key=lambda t: t[0])
        layer_id = np.zeros(len(cpm['eidx']), np.int32)
        cnt = {'lower': 0, 'upper': 0}
        for lid, (zf, name, r) in enumerate(rows):
            cnt[name] += 1
            layer_names.append((f"q_{name}_{cnt[name]}", zf))
            for a in np.asarray(r['atoms']):
                layer_id[loc[int(a)]] = lid
        if args.poisson_every > 0:
            p_start = (args.poisson_start if args.poisson_start is not None
                       else (ramp_steps if ramp_steps > 0 else 1))
            nbin = int(np.ceil(float(D['box'][2]) / args.poisson_bin))
            poisson_cfg = {'every': args.poisson_every, 'start': p_start,
                           'dz': float(D['box'][2]) / nbin, 'nbin': nbin}
            _emit(f"Poisson profile: averaged every {args.poisson_every} steps from step {p_start}, "
                  f"{nbin} bins of {poisson_cfg['dz']:.4f} A -> "
                  f"{os.path.splitext(args.out)[0]}_poisson.csv")
            # density profiles on the same samples and grid (P6-0)
            from gomd.species import molecules, describe
            sp = molecules(D)
            mob = sp['mol'] >= 0
            tl = sp['type_label']
            group_labels = sorted(set(tl[mob]))
            gidx = {l: k for k, l in enumerate(group_labels)}
            groups = np.array([gidx[tl[i]] if mob[i] else -1 for i in range(D['nat'])], np.int32)
            poisson_cfg.update(groups=groups, ngroup=len(group_labels), mol=sp['mol'],
                               nmol=sp['nmol'], mol_species=sp['mol_species'],
                               nspecies=len(sp['species']), mass=np.asarray(D['mass']),
                               species_names=list(sp['species']), group_labels=group_labels)
            for wmsg in sp['warnings']:
                _emit(f"# WARNING: {wmsg}")
            _emit(f"density profiles (same samples): {sp['nmol']} molecules: {describe(sp)}; "
                  f"{len(group_labels)} atom types -> {os.path.splitext(args.out)[0]}_density.csv")
    # the run's clock: coords.inp 'Time = ... picoseconds' (a restart directory carries
    # the time it was written at), so segments of one run line up
    t0_ps = 0.0
    try:
        import re as _re
        with open(os.path.join(input_dir_abs, 'coords.inp')) as _fh:
            for _l in _fh:
                _m = _re.search(r'Time\s*=\s*([-+0-9.eEdD]+)', _l)
                if _m:
                    t0_ps = float(_m.group(1).replace('D', 'e').replace('d', 'e')); break
    except OSError:
        pass
    if cpm is not None:
        _emit(f"run clock: starts at t = {t0_ps:.3f} ps (coords.inp)")
        if ramp_steps > 0 and t0_ps > 0:
            _emit(f"# note: --cpm-ramp starts again from 0 V at this run's step 0 (t = {t0_ps:.3f} ps); "
                  f"leave it off when continuing a run that already reached full potential")
    damped = cpm is not None and args.cpm_rate < 1.0
    if args.cpm_rate <= 0.0 or args.cpm_rate > 1.0:
        raise SystemExit('--cpm-rate must be in (0, 1]')
    if damped:
        _emit(f"damped electrode charges: q += {args.cpm_rate:g} (q* - q) each step (exact solve at "
              f"step 0); the electrode potentials lag Psi. The log adds dV_el (actual potential "
              f"difference, V) and W_q (work of the charge updates)"
              + ("; dipoles solved at the fixed charges each step" if args.polarizable else ""))
    slab_disp = None
    if args.slab_dispersion:
        if args.slab_height is None:
            raise SystemExit('--slab-dispersion needs the slab box (--slab-height)')
        from gomd.forces.slab_dispersion import make_slab_dispersion
        slab_disp = make_slab_dispersion(D, dz=args.disp_bin)
        _emit(slab_disp['desc'])
    pol_parts = None
    if cpm is not None and args.polarizable:
        from gomd.forces.polarization_full import make_polarization_parts
        pol_parts = make_polarization_parts(D, kx, ky, kz, scf_max_iter=args.scf_max_iter,
                                            recip_qmu_force=not args.reference_pol_forces,
                                            solver="pcg", recip=recip, lp_damping=lp_damp,
                                            lp_damping_a=args.lp_damping_a, dipole_lr=dipole_lr,
                                            precision=args.pol_precision)
        _emit("constant potential + polarization: electrode charges and induced dipoles from one "
              "coupled solve (PCG on the dipoles with the electrode response eliminated exactly)")

    # ---------------- dispersion tail and pressure (task 4, N1) ----------------
    disp_tail = None
    tail_mode = args.dispersion_tail
    if tail_mode == 'auto':
        tail_mode = 'off' if (frozen is not None or args.reference_parity) else 'on'
    if tail_mode == 'on':
        if frozen is not None:
            raise SystemExit('--dispersion-tail on is the bulk (uniform fluid) correction; electrode '
                             'and slab runs have --slab-dispersion')
        from gomd.virial import dispersion_tail
        disp_tail = dispersion_tail(D)
        _emit(disp_tail['desc'] + "; --dispersion-tail off leaves the vdW truncated, as the reference")
    elif args.dispersion_tail == 'off' or args.reference_parity:
        _emit("dispersion tail correction: off (vdW truncated at rc, as the reference)")
    virial = None
    if args.pressure_every < 0:
        raise SystemExit('--pressure-every must be >= 0')
    if args.pressure_check and args.pressure_every <= 0:
        raise SystemExit('--pressure-check needs --pressure-every')
    if args.barostat_check and ens != 'npt':
        raise SystemExit('--barostat-check needs --ensemble npt')
    if args.pressure_every > 0 or ens == 'npt':
        what = '--pressure-every' if ens != 'npt' else '--ensemble npt'
        if frozen is not None:
            raise SystemExit(f'{what} is for bulk runs (EDL runs stay NVT at fixed volume)')
        if args.propagate == 'mlip':
            raise SystemExit(f'{what}: the MLIP propagation has no virial')
        if dipole_lr:
            raise SystemExit(f'{what} with the long-range dipole term (--dipole-lr on) is not '
                             'supported')
        from gomd.species import molecules
        from gomd.virial import make_virial
        pol_parts_v = None
        if args.polarizable:
            from gomd.forces.polarization_full import make_polarization_parts
            pol_parts_v = make_polarization_parts(
                D, kx, ky, kz, scf_max_iter=args.scf_max_iter,
                recip_qmu_force=not args.reference_pol_forces, solver=args.scf_solver, recip=recip,
                lp_damping=lp_damp, lp_damping_a=args.lp_damping_a)
        virial = make_virial(Dj, molecules(D)['mol'], recip, pol_parts_v, cut_capacity=cut_capacity)
        vdesc = (f"molecular virial of {virial['nmol']} molecules (fp64 strain derivative at fixed "
                 f"dipoles: " + ", ".join(n for n in virial['names'] if n not in ('bonded', 'excl'))
                 + ") + centre-of-mass kinetic term" + (" + tail" if disp_tail is not None else ""))
        if args.pressure_every > 0:
            _emit(f"pressure: every {args.pressure_every} steps; " + vdesc
                  + (f"; atomic pressure alongside (--pressure-check)" if args.pressure_check else "")
                  + f" -> {os.path.splitext(args.out)[0]}_pressure.csv")
        if args.reference_pol_forces and args.polarizable:
            _emit("# note: --reference-pol-forces drops the k-space charge-dipole force; the virial "
                  "keeps its energy term, so the pressure does not match those forces")
    barostat = None
    if ens == 'npt':
        from gomd.barostat import make_crescale
        step0_abs = int(round(t0_ps * 1000.0 / D['dt']))
        try:
            barostat = make_crescale(P0_atm, args.compressibility, args.tau_p, args.pcouple_every,
                                     D['dt'], E['Tset'], seed=args.barostat_seed, step0=step0_abs,
                                     check=args.barostat_check, coupling=pc_mode, fixed=pc_fixed)
        except ValueError as e:
            raise SystemExit(f'--pcouple / --pcouple-fixed: {e}')
        ntan = len(barostat['labels'])
        _emit(barostat['desc'] + " (" + vdesc + f", {ntan} forward-mode tangent"
              + ("s" if ntan > 1 else "") + " per move)"
              + ("; --barostat-check: the virial again after every move, H_npt in the log"
                 if args.barostat_check else "")
              + f"; noise seed {args.barostat_seed} from absolute step {step0_abs}")
        if pc_mode != 'isotropic':
            _emit(f"# note: {pc_mode} coupling of a liquid: nothing restores the box shape, so "
                  f"Lx, Ly, Lz drift apart at constant volume; the run stops if a box length falls "
                  f"below 2 rlist")
        _emit(f"# NPT samples (every move) -> {os.path.splitext(args.out)[0]}_npt.csv")

    parts = make_md_step(
        Dj, kx, ky, kz, ewself, excl_flat, capacity,
        args.rebuild_every, rlist2, polarization_fn=polarization_fn,
        use_aspc=(args.scf_guess == 'predict'),
        nhc_params=nhc_params, natreal=E['natreal'], shake_max_iter=args.shake_max_iter,
        skin=args.skin,
        drift_rebuild=(not args.no_drift_rebuild) and args.propagate == 'pff',
        cut_capacity=cut_capacity, recip=recip, frozen=frozen,
        cpm=cpm, cross_capacity=cross_capacity, pol_parts=pol_parts,
        cpm_ramp_steps=ramp_steps, cpm_layer_id=layer_id, cpm_nlayer=len(layer_names),
        poisson=poisson_cfg, cpm_rate=args.cpm_rate, slab_disp=slab_disp,
        dynamic_box=args.dynamic_box, disp_tail=disp_tail, virial=virial,
        pressure_every=args.pressure_every, pressure_atomic=args.pressure_check,
        barostat=barostat, pair_stride=args.pair_stride)
    force_fn = parts['force_fn']
    if args.dynamic_box and ens != 'npt':
        _emit("box: in the step state (--dynamic-box)")
    if args.propagate == 'pff':
        rules = ([f"every {args.rebuild_every} steps"] if args.rebuild_every > 0 else []) + \
                ([] if args.no_drift_rebuild else
                 [f"whenever a site drifts > {parts['nb_trigger']:.2f} A"])
        _emit(f"neighbor list: rlist {D['rcut'] + args.skin:g} A (skin {args.skin:g}), rebuilt "
              + " and ".join(rules)
              + ("; NPT: the build positions scale with the box, and the drift trigger is lowered "
                 "by (1 - alpha) rlist / 2 for a compression alpha since the build" if ens == 'npt'
                 else ""))

    @jax.jit
    def pff_fresh(x):
        """PFF at an arbitrary configuration: fresh pairs, SCF cold start."""
        ii, jj, cnt = parts['rebuild'](x)
        xo, pe, f, comps, _ = force_fn(x, ii, jj)
        return xo, pe, f, jnp.maximum(cnt - capacity, comps.get('ncut', 0) - (cut_capacity or 0))

    # ---------------- MLIP ----------------
    provider = comparator = None
    if use_mlip:
        from gomd.mlip.elements import numbers_from_masses, formula
        from gomd.mlip.client import MLIPProvider
        from gomd.mlip.compare import Comparator
        numbers = numbers_from_masses(D['mass'], D['ldummy'])
        charge = args.charge if args.charge is not None else int(round(float(np.sum(D['q']))))
        x_sites = np.asarray(jax.jit(parts['place_dummies'])(Dj['x']))
        _emit(f"MLIP: {args.mlip}  ({formula(numbers)}; {int((numbers > 0).sum())} atoms sent, "
              f"{D['ndummy']} lone-pair sites excluded)  charge {charge}  spin {args.spin}")
        if args.mlip in ('uma', 'mace'):
            _emit(f"MLIP: model {args.mlip_model}"
                  + (f"  task {args.mlip_task}" if args.mlip == 'uma' else '')
                  + f"  settings {args.mlip_settings}  periodic cell "
                  + ' x '.join(f'{b:.4f}' for b in D['box']) + " A")
        t0 = time.time()
        provider = MLIPProvider.start(
            args.mlip, numbers, D['box'], x_sites, python=args.mlip_python,
            model=args.mlip_model, task=args.mlip_task, settings=args.mlip_settings,
            device=args.mlip_device, charge=charge, spin=args.spin)
        _emit(f"MLIP server ready in {time.time()-t0:.1f}s: {provider.info}")
        cmp_path = args.compare_out or (os.path.splitext(args.out)[0] + '.compare.csv')
        comparator = Comparator(numbers, cmp_path, args.propagate)
        _emit(f"compare: {('MLIP' if args.propagate == 'pff' else 'PFF (' + pff_label + ')')} "
              f"evaluated every {args.compare_every} steps -> {cmp_path}")

    def compare(step, x, e_prop, f_prop):
        """Evaluate the non-propagating engine at x and log the agreement."""
        t0 = time.perf_counter()
        if args.propagate == 'pff':
            e_m, f_m = provider(np.asarray(x))
            e_p, f_p = float(e_prop), np.asarray(f_prop)
        else:
            _, e_p, f_p, over = pff_fresh(jnp.asarray(x))
            if int(over) > 0:
                _emit(f"# WARNING: step {step}: a PFF pair list overflows by {int(over)} pairs; this "
                      f"PFF comparison is wrong. Raise --nb-capacity / --cut-capacity.")
            e_p, f_p = float(e_p), np.asarray(f_p)
            e_m, f_m = float(e_prop), np.asarray(f_prop)
        row = comparator.add(step, e_p, f_p, e_m, f_m, time.perf_counter() - t0)
        _emit(comparator.line(row))

    # ---------------- initial state ----------------
    x0 = Dj['x']
    if E['nnos'] and ens in ('nvt', 'npt'):
        nhc0 = (J(E['xlogs']), J(E['vlogs']), J(E['glogs']))
    else:
        nhc0 = (jnp.zeros(1), jnp.zeros(1), jnp.zeros(1))

    x0 = jax.jit(parts['place_dummies'])(x0)          # build at the placed sites
    x_built = x0
    idx_i0, idx_j0, cnt0 = parts['rebuild'](x0)
    if int(cnt0) > capacity:
        raise SystemExit(f"initial neighbor list overflows: {int(cnt0)} pairs > capacity "
                         f"{capacity}; raise --nb-capacity")
    if args.propagate == 'pff':
        x0, pe0, f0, comps0, mu0 = force_fn(x0, idx_i0, idx_j0, None,
                                            0.0 if ramp_steps > 0 else None)
        f0.block_until_ready()
        if cut_capacity and int(comps0['ncut']) > cut_capacity:
            raise SystemExit(f"initial pairs inside rcut ({int(comps0['ncut'])}) exceed the "
                             f"compacted capacity {cut_capacity}; raise --cut-capacity")
        _emit(f"Initial {pff_label} PE: {float(pe0):.4f} kcal/mol"
              + (f"  (SCF: {int(comps0['scf_it'])} T.mu products, E_pol "
                 f"{float(comps0['epol']):.4f})" if args.polarizable else "")
              + (f"  (includes E_tail {float(comps0['etail']):.4f})" if disp_tail is not None else ""))
        if cpm is not None:
            if int(comps0['ncross']) > cross_capacity:
                raise SystemExit(f"initial electrode-electrolyte pairs ({int(comps0['ncross'])}) exceed "
                                 f"the capacity {cross_capacity}")
            _emit(f"Initial electrode charges: lower {float(comps0['qlow']):+.6f} e, upper "
                  f"{float(comps0['qup']):+.6f} e"
                  + (" (ramp: potentials at 0 at step 0)" if ramp_steps > 0 else ""))
        if slab_disp is not None:
            _emit(f"Initial slab dispersion correction: {float(comps0['edisp']):.4f} kcal/mol (in PE)")
    else:
        x0 = jax.jit(parts['place_dummies'])(x0)
        e0, f0n = provider(np.asarray(x0))
        pe0, f0 = jnp.asarray(e0), jnp.asarray(f0n)
        mu0 = None
        _emit(f"Initial MLIP PE: {e0:.4f} kcal/mol  ({e0/23.060547830619026:.6f} eV)")

    # dipole history for the SCF predictor (unused with --scf-guess cold). All
    # three slots start at mu0, so the first prediction 3(mu1-mu2)+mu3 = mu0.
    if args.polarizable and mu0 is not None:
        mu = (mu0, mu0, mu0)
    else:
        z = jnp.zeros((D['nat'], 3)); mu = (z, z, z)

    S0 = {'x': x0, 'v': Dj['v'], 'f': f0, 'nhc': nhc0, 'step': jnp.array(1)}
    ke0 = float(nhc_mod.kinetic_energy(Dj['v'], Dj['mass'], (~Dj['ldummy'])[:, None]))
    _emit(f"Initial KE: {ke0:.4f} kcal/mol  T = {nhc_mod.temperature(ke0, E['ndof']):.2f} K")

    nvt = ens in ('nvt', 'npt')          # the thermostat runs (H_ext)
    npt = ens == 'npt'
    show_scf = args.polarizable and args.propagate == 'pff'

    from gomd.io.restart import write_restart_dir

    def cur_box(S):
        """The box of state S: S['box'] when it is in the step state, else the input box."""
        return np.asarray(S['box'], float) if 'box' in S else np.asarray(D['box'], float)

    def save_restart(S, nsteps_done):
        """coords.inp (positions, velocities, NHC state, the current box) + the other
        inputs -> restart_dir."""
        nhc_state = tuple(np.asarray(a) for a in S['nhc']) if nvt else None
        write_restart_dir(input_dir_abs, restart_dir, np.asarray(S['x']), np.asarray(S['v']),
                          cur_box(S), nhc=nhc_state, time_add_ps=nsteps_done * D['dt'] / 1000.0,
                          klimit=D['klimit'])
    # ---- pressure samples (task 4, N1) ----
    press = None
    V_in = float(np.prod(np.asarray(D['box'], float)))
    if virial is not None:
        from gomd.virial import ATM_PER_KCAL_MOL_A3 as _ATM
        vnames = virial['names']
        if args.pressure_every > 0:
            p_path = os.path.splitext(args.out)[0] + '_pressure.csv'
            press = {'f': open(p_path, 'w'), 'all': [], 'diag': [], 'atomic': [], 'since': [],
                     'parts': [], 'V': V_in}
            press['f'].write(f"# GOMD pressure samples, atm. Molecular virial (centres of mass scale) + "
                             f"centre-of-mass kinetic term" + (" + dispersion tail" if disp_tail else "")
                             + f"; every {args.pressure_every} steps; step counts from this run's start, "
                             f"time_ps is the run clock (starts at {t0_ps:.3f} ps). P_<term> = mean of the "
                             f"diagonal of that term's virial / V (V_A3: the volume at that step)\n")
            press['f'].write("step,time_ps,P,Pxx,Pyy,Pzz,P_kin," + ",".join(f"P_{n}" for n in vnames
                                                                              if n not in ('bonded', 'excl'))
                             + ",P_tail,V_A3" + (",P_atomic,P_atomic_kin,P_constraint"
                                                 if args.pressure_check else "") + "\n")

        def press_eval(pr, V):
            """(P (3,) diag, kinetic, per-term means, tail, atomic or None) in atm."""
            W = np.asarray(pr['W'], float); K = np.asarray(pr['K'], float)
            wt = float(disp_tail['virial'](V)) if disp_tail is not None else 0.0
            Pd = (K + W.sum(axis=0) + wt) / V * _ATM
            terms = {n: float(W[k].mean()) / V * _ATM for k, n in enumerate(vnames)}
            atom = None
            if 'W_at' in pr:
                Wa = np.asarray(pr['W_at'], float); Ka = np.asarray(pr['K_at'], float)
                Wc = np.asarray(pr['Wc'], float)
                atom = (float(((Ka + Wa.sum(axis=0) + Wc + wt) / V * _ATM).mean()),
                        float(Ka.mean() / V * _ATM), float(Wc.mean() / V * _ATM))
            return Pd, float(K.mean() / V * _ATM), terms, wt / V * _ATM, atom

        def press_sample(step, pr, V=None):
            V = press['V'] if V is None else float(V)
            Pd, pk, terms, pt, atom = press_eval(pr, V)
            P = float(Pd.mean())
            press['all'].append(P); press['diag'].append(Pd); press['since'].append(P)
            press['parts'].append([pk] + [terms[n] for n in vnames] + [pt])
            if atom is not None:
                press['atomic'].append(atom[0])
            press['f'].write(f"{step},{t0_ps + step * D['dt'] / 1000.0:.6f},{P:.4f},"
                             + ",".join(f"{v:.4f}" for v in Pd) + f",{pk:.4f},"
                             + ",".join(f"{terms[n]:.4f}" for n in vnames if n not in ('bonded', 'excl'))
                             + f",{pt:.4f},{V:.4f}"
                             + ("," + ",".join(f"{v:.4f}" for v in atom) if atom is not None else "")
                             + "\n")

        # the input state: positions, velocities, step-0 dipoles (molecular terms only)
        S_p = dict(S0, box=jnp.asarray(D['box'], jnp.float64)) if args.dynamic_box else S0
        pr0 = jax.jit(parts['pressure_terms'])({'S': S_p, 'mu': mu, 'idx_i': idx_i0,
                                                'idx_j': idx_j0, 'fphys': f0})
        Pd0, pk0, terms0, pt0, _ = press_eval({'W': pr0['W'], 'K': pr0['K']}, V_in)
        _emit(f"Initial pressure: {Pd0.mean():+.1f} atm (xx {Pd0[0]:+.1f}, yy {Pd0[1]:+.1f}, zz "
              f"{Pd0[2]:+.1f}); kinetic {pk0:+.1f}, "
              + ", ".join(f"{n} {terms0[n]:+.1f}" for n in vnames if n not in ('bonded', 'excl'))
              + (f", tail {pt0:+.1f}" if disp_tail is not None else "") + " atm")

    # ---- NPT samples (task 4, N2) ----
    npt_st = None
    if npt:
        from gomd.barostat import density_g_cm3, compressibility_from_volume
        m_tot = float(np.sum(np.asarray(D['mass'])[~np.asarray(D['ldummy'], bool)]))
        n_path = os.path.splitext(args.out)[0] + '_npt.csv'
        g_lab = barostat['labels']; g_n = np.asarray(barostat['ng'], float)
        multi = len(g_lab) > 1
        npt_st = {'f': open(n_path, 'w'), 'path': n_path, 'm': m_tot, 'P': [], 'V': [],
                  'since': [], 'H': [], 'Pg': [], 'L': [], 'lab': g_lab, 'n': g_n}
        npt_st['f'].write(f"# GOMD NPT samples at every barostat move (every {args.pcouple_every} steps): "
                          f"the volume and the molecular pressure P_int (atm) of the state the move is "
                          f"drawn from (the move is applied in the next step). P0 {P0_atm:g} atm, "
                          f"tau_p {args.tau_p:g} ps, compressibility {args.compressibility:g} 1/atm, "
                          f"coupling {pc_mode}" + (f", fixed {pc_fixed}" if pc_fixed else "")
                          + f" (groups {' '.join(g_lab)}). P_atm: the mean over the coupled axes"
                          + ("; P_<group>_atm: each group's P_g" if multi else "")
                          + f". step counts from this run's start; time_ps is the run clock (starts at "
                          f"{t0_ps:.3f} ps). Total mass {m_tot:.4f} g/mol\n")
        npt_st['f'].write("step,time_ps,V_A3,Lx_A,Ly_A,Lz_A,density_g_cm3,P_atm"
                          + "".join(f",P_{l}_atm" for l in g_lab if multi) + "\n")
        _emit(f"Initial volume: {V_in:.3f} A^3, density {density_g_cm3(m_tot, V_in):.5f} g/cm^3 "
              f"(mass {m_tot:.3f} g/mol)")

    scf_hdr = f" {'scf_it':>7}" if show_scf else ""
    if cpm is not None:
        scf_hdr += f" {'Q_lower':>10} {'Q_upper':>10}"
        if ramp_steps > 0:
            scf_hdr += f" {'dV':>8} {'W_psi':>12}"
        if damped:
            scf_hdr += f" {'dV_el':>8} {'W_q':>12}"
        if ramp_steps > 0 or damped:
            cons_lab = (('H_ext' if nvt else 'TE') + ('+W_psi' if ramp_steps > 0 else '')
                        + ('-W_q' if damped else ''))
            scf_hdr += f" {cons_lab:>16}"
    if npt:
        scf_hdr += (f" {'V_A3':>12} {'rho':>8} {'P_atm':>9}"
                    + (f" {'H_npt':>14}" if args.barostat_check else ""))
    elif virial is not None:
        scf_hdr += f" {'P_atm':>9}"
    if nvt:
        _emit(f"{'step':>6} {'PE':>14} {'KE':>12} {'TE':>14} {'T':>9} {'H_ext':>14}{scf_hdr} {'ms/step':>10}")
    else:
        _emit(f"{'step':>6} {'PE':>14} {'KE':>12} {'TE':>14}{scf_hdr} {'ms/step':>10}")

    # ---- electrode charge file and the source's work during a ramp (P4) ----
    chg_f = None
    ramp_state = None
    if cpm is not None and args.propagate == 'pff':
        # the work integral starts at step 0: s and Psi_full . q of the initial force call
        ramp_state = {'s': float(comps0['psi_scale']),
                      'pq': psi_kcal[0] * float(comps0['qlow']) + psi_kcal[1] * float(comps0['qup']),
                      'W': 0.0}
        damp_state = {'W': 0.0, 'dv_el': float(comps0['dv_el']) if damped else 0.0,
                      'dv_sum': 0.0, 'n': 0, 'rms_max': 0.0}
        if args.charge_every > 0:
            chg_path = os.path.splitext(args.out)[0] + '_charges.csv'
            chg_f = open(chg_path, 'w')
            chg_f.write("# electrode charges, e. Layers numbered bottom to top within each electrode; "
                        "z (A): " + ", ".join(f"{n} {z:.3f}" for n, z in layer_names)
                        + f". step counts from this run's start; time_ps is the run clock "
                          f"(starts at {t0_ps:.3f} ps). Electrode area {float(D['box'][0] * D['box'][1]):.4f} A^2\n")
            chg_f.write("step,time_ps,dV_V,Q_lower,Q_upper," + ",".join(n for n, _ in layer_names)
                        + (",dV_el_V,phi_rms_V" if damped else "") + "\n")
            dt_ps = D['dt'] / 1000.0

            def chg_rows(steps, s, ql, qu, qlay, dve=None, prms=None):
                for k in range(len(steps)):
                    chg_f.write(f"{steps[k]},{t0_ps + steps[k] * dt_ps:.6f},{s[k] * args.cpm_dv:.6f},"
                                f"{ql[k]:.8f},{qu[k]:.8f}," + ",".join(f"{v:.8f}" for v in qlay[k])
                                + (f",{dve[k]:.6f},{prms[k]:.3e}" if dve is not None else "") + "\n")
            chg_rows([0], [float(comps0['psi_scale'])], [float(comps0['qlow'])], [float(comps0['qup'])],
                     [np.asarray(comps0['qlayer'])],
                     *(([float(comps0['dv_el'])], [float(comps0['phi_rms'])]) if damped else ()))
            _emit(f"electrode charges every {args.charge_every} steps -> {chg_path}")

    def ramp_work(s, ql, qu):
        """Add the source's work W_psi = int (Psi_full . q) ds over one chunk (trapezoid
        rule between consecutive steps); returns W_psi at the chunk's last step."""
        pq = psi_kcal[0] * np.asarray(ql) + psi_kcal[1] * np.asarray(qu)     # Psi_full . q
        s = np.asarray(s)
        s_prev = np.concatenate([[ramp_state['s']], s[:-1]])
        pq_prev = np.concatenate([[ramp_state['pq']], pq[:-1]])
        ramp_state['W'] += float(np.sum((s - s_prev) * 0.5 * (pq + pq_prev)))
        ramp_state['s'] = float(s[-1]); ramp_state['pq'] = float(pq[-1])
        return ramp_state['W']

    def write_poisson(pois, steps_done):
        """Time-averaged profiles from the scan accumulators: raw sums to
        <out>_profiles.npz (for merging segments), <out>_poisson.csv and
        <out>_density.csv. Returns profiles_io.write_profiles' dict."""
        from gomd.profiles_io import save_sums, write_profiles
        pre = os.path.splitext(args.out)[0]
        n_s = int(jax.device_get(pois['n']))
        p_first = max(int(poisson_cfg['start']), 1)
        p_first = ((p_first + poisson_cfg['every'] - 1) // poisson_cfg['every']) * poisson_cfg['every']
        meta = {'dz': poisson_cfg['dz'], 'nbin': poisson_cfg['nbin'],
                'area': float(D['box'][0] * D['box'][1]), 'eta': args.electrode_eta,
                'ze': np.asarray(Dj['x'])[cpm['eidx']][:, 2], 'polarizable': bool(args.polarizable),
                'dv': args.cpm_dv, 'every': poisson_cfg['every'], 'dt_fs': D['dt'],
                't_first': t0_ps + p_first * D['dt'] / 1000.0,
                't_last': t0_ps + steps_done * D['dt'] / 1000.0,
                'lower_layers_z': [r['z_final'] for r in ei['layers']['lower']],
                'upper_layers_z': [r['z_final'] for r in ei['layers']['upper']],
                'species': poisson_cfg.get('species_names', []),
                'group_labels': poisson_cfg.get('group_labels', [])}
        save_sums(pre + '_profiles.npz', pois, meta)
        if n_s == 0:
            return {'samples': 0}
        sums = {k: np.asarray(v, float) for k, v in jax.device_get(pois).items()}
        return write_profiles(pre, sums, meta)

    def row(step, pe, ke, hext, ms, scf=float('nan'), qe=None, ramp=None, damp=None, p=None,
            nptv=None):
        """nptv: (V, P or None, H_npt or None) for the NPT columns."""
        te = pe + ke
        s = f" {scf:>7.2f}" if show_scf else ""
        if qe is not None:
            s += f" {qe[0]:>+10.5f} {qe[1]:>+10.5f}"
        W = 0.0
        if ramp is not None:
            sc, W_psi = ramp
            s += f" {sc * args.cpm_dv:>+8.4f} {W_psi:>12.4f}"
            W += W_psi
        if damp is not None:
            dv_el, W_q = damp
            s += f" {dv_el:>+8.4f} {W_q:>12.4f}"
            W -= W_q
        if ramp is not None or damp is not None:
            s += f" {((hext if nvt else te) + W):>16.4f}"
        if npt:
            Vn, Pn, Hn = nptv
            s += (f" {Vn:>12.2f} {density_g_cm3(npt_st['m'], Vn):>8.5f}"
                  + (f" {Pn:>+9.1f}" if Pn is not None else f" {'-':>9}")
                  + ((f" {Hn:>14.4f}" if Hn is not None else f" {'-':>14}") if args.barostat_check
                     else ""))
        elif press is not None:
            s += f" {p:>+9.1f}" if p is not None else f" {'-':>9}"
        if nvt:
            T = nhc_mod.temperature(ke, E['ndof'])
            return f"{step:>6} {pe:>14.4f} {ke:>12.4f} {te:>14.4f} {T:>9.2f} {hext:>14.4f}{s} {ms:>10.1f}"
        return f"{step:>6} {pe:>14.4f} {ke:>12.4f} {te:>14.4f}{s} {ms:>10.1f}"

    if comparator is not None:
        compare(0, x0, pe0, f0)

    t_md = 0.0          # MD time only (excludes MLIP comparisons)
    t_md_since = 0.0; steps_since = 0
    exit_code = 0
    nb_summary = None
    if args.propagate == 'pff':
        # ---------- PFF: lax.scan chunks ----------
        run = make_runner(parts['scan_body'])
        chunk = args.print_every
        if args.compare_every:
            chunk = math.gcd(args.print_every, args.compare_every)
        traj = None
        if args.traj_every > 0:
            # frames at chunk ends: steps traj_every, 2 traj_every, ... of this run (no
            # step-0 frame, so the segments of a run join without duplicates)
            chunk = math.gcd(chunk, args.traj_every)
            from gomd.io.trajectory import DCDWriter, write_pdb
            from gomd.species import molecules, RESNAMES
            sp_t = molecules(D)
            pre = os.path.splitext(args.out)[0]
            spn = [RESNAMES.get(s, s[:4]) for s in sp_t['species']]
            resn = np.array(['GRA' if m < 0 else spn[sp_t['mol_species'][m]] for m in sp_t['mol']])
            resid = np.where(sp_t['mol'] >= 0, sp_t['mol'] + 1, 0)
            names = [str(l).replace(' ', '')[:4] for l in sp_t['type_label']]
            elems = ['' if e == 'Lp' else e for e in sp_t['element']]
            write_pdb(pre + '_traj.pdb', np.asarray(x0), D['box'], names, resn, resid, elems,
                      title=f"GOMD topology for {pre}_traj.dcd ({D['nat']} sites; resname GRA = "
                            f"electrode, resid = molecule; lone pairs have no element)")
            step0 = int(round(t0_ps * 1000.0 / D['dt']))
            traj = DCDWriter(pre + '_traj.dcd', D['nat'], D['dt'], args.traj_every,
                             istart=step0 + args.traj_every, title=f"GOMD {pre}")
            _emit(f"trajectory: every {args.traj_every} steps -> {pre}_traj.dcd (+ {pre}_traj.pdb); "
                  f"{D['nat']} sites, {D['nat'] * 12 / 1e6:.2f} MB per frame")
        carry0 = parts['init_carry'](S0, x_built, idx_i0, idx_j0, cnt0, mu, pe0, f0,
                                     q_e=comps0['q_e'] if damped else None,
                                     phi_ext=comps0['phi_ext'] if damped else None)
        # warm-compile one chunk (excluded from timing); result discarded
        c_w, _ = run(carry0, nsteps=min(chunk, args.steps))
        c_w['S']['x'].block_until_ready(); del c_w
        carry = carry0
        done = 0
        scf_sum = 0.0; scf_n = 0; scf_tot = 0.0; scf_capped = False; ncut_max = 0
        nb_last = jax.device_get(carry0['nb'])
        nb_printed = nb_last
        while done < args.steps:
            n = min(chunk, args.steps - done)
            t0 = time.time()
            carry, hist = run(carry, nsteps=n)
            carry['S']['x'].block_until_ready()
            dt_ = time.time() - t0
            t_md += dt_; t_md_since += dt_; steps_since += n
            done += n
            if show_scf:
                it = np.asarray(hist['scf_it'])
                scf_sum += float(it.sum()); scf_n += n; scf_tot += float(it.sum())
                if not scf_capped and int(it.max()) >= args.scf_max_iter:
                    scf_capped = True
                    k_cap = int(np.argmax(it >= args.scf_max_iter))
                    if args.continue_on_scf_cap:
                        _emit(f"# WARNING: the SCF hit --scf-max-iter {args.scf_max_iter} before "
                              f"tolpol (first seen by step {done}); E_pol and the forces are unconverged")
                    else:
                        _emit(f"# ERROR: the SCF hit --scf-max-iter {args.scf_max_iter} before tolpol at "
                              f"step {done - n + 1 + k_cap}: the dipoles did not converge (a polarization "
                              f"catastrophe or a collapsing contact). The run is stopped and no restart is "
                              f"written over the last good one (--continue-on-scf-cap to go on)")
                        exit_code = 2
                        nb_last = jax.device_get(carry['nb'])
                        break
            nb = jax.device_get(carry['nb'])
            # a site that moves more than the skin before a rebuild has blown up (no atom
            # moves 0.5 A per step at any sane temperature); stop before the state is saved
            if float(nb['disp2_peak']) > args.skin ** 2:
                _emit(f"# ERROR: in steps {done - n + 1}-{done} a site moved "
                      f"{math.sqrt(float(nb['disp2_peak'])):.2f} A between neighbor-list builds (more "
                      f"than the {args.skin:g} A skin): the dynamics blew up. The run is stopped and no "
                      f"restart is written over the last good one")
                exit_code = 2
                nb_last = nb
                break
            if cut_capacity:
                nc = int(np.max(np.asarray(hist['ncut'])))
                ncut_max = max(ncut_max, nc)
                if nc > cut_capacity:
                    _emit(f"# ERROR: the per-step list of pairs inside rcut overflowed in steps "
                          f"{done - n + 1}-{done}: {nc} pairs > capacity {cut_capacity}. Pairs were "
                          f"dropped, so the state at step {done} is not valid; the run is stopped. "
                          f"Rerun with --cut-capacity {args.cut_capacity * nc / cut_capacity * 1.05:.2f}")
                    exit_code = 2
                    nb_last = nb
                    break
            if lp_cap is not None and 'nlp' in hist:
                nl = int(np.max(np.asarray(hist['nlp'])))
                if nl > lp_cap:
                    _emit(f"# ERROR: the lone-pair damping pair list overflowed in steps {done - n + 1}-"
                          f"{done}: {nl} pairs > capacity {lp_cap}; the run is stopped")
                    exit_code = 2
                    nb_last = nb
                    break
            if cpm is not None:
                nx = int(np.max(np.asarray(hist['ncross'])))
                if nx > cross_capacity:
                    _emit(f"# ERROR: electrode-electrolyte pairs overflowed in steps {done - n + 1}-"
                          f"{done}: {nx} > capacity {cross_capacity}; the run is stopped")
                    exit_code = 2
                    nb_last = nb
                    break
                h_s = np.asarray(hist['psi_scale']); h_ql = np.asarray(hist['qlow'])
                h_qu = np.asarray(hist['qup'])
                ramp_work(h_s, h_ql, h_qu)
                if damped:
                    h_dve = np.asarray(hist['dv_el']); h_prms = np.asarray(hist['phi_rms'])
                    damp_state['W'] += float(np.sum(np.asarray(hist['dWq'])))
                    damp_state['dv_el'] = float(h_dve[-1])
                    full = np.arange(done - n + 1, done + 1) >= ramp_steps    # after the ramp
                    damp_state['dv_sum'] += float(h_dve[full].sum()); damp_state['n'] += int(full.sum())
                    damp_state['rms_max'] = max(damp_state['rms_max'], float(h_prms.max()))
                if chg_f is not None:
                    st = np.arange(done - n + 1, done + 1)
                    sel = np.flatnonzero(st % args.charge_every == 0)
                    if sel.size:
                        chg_rows(st[sel], h_s[sel], h_ql[sel], h_qu[sel], np.asarray(hist['qlayer'])[sel],
                                 *((h_dve[sel], h_prms[sel]) if damped else ()))
                        chg_f.flush()
            if int(nb['overflow']) > 0:
                _emit(f"# ERROR: neighbor list overflow in steps {done - n + 1}-{done}: "
                      f"{int(nb['count_max'])} pairs > capacity {capacity}. Pairs were dropped from "
                      f"the overflow on, so the state at step {done} is not valid; the run is "
                      f"stopped. Rerun with --nb-capacity "
                      f"{args.nb_capacity * int(nb['count_max']) / capacity * 1.1:.2f}")
                exit_code = 2
                nb_last = nb
                break
            if int(nb['missed']) > int(nb_last['missed']):
                _emit(f"# WARNING: by step {done} a stale neighbor list missed up to "
                      f"{int(nb['missed'])} pairs inside rcut (peak drift so far "
                      f"{math.sqrt(float(nb['disp2_peak'])):.3f} A; skin/2 = {args.skin/2:g} A)")
            nb_last = nb
            if press is not None:
                st = np.arange(done - n + 1, done + 1)
                selp = np.flatnonzero(st % args.pressure_every == 0)
                if selp.size:
                    hp = jax.device_get(hist['press'])
                    hv = np.asarray(hist['vol']) if npt else None
                    for k in selp:
                        press_sample(int(st[k]), {kk: vv[k] for kk, vv in hp.items()},
                                     None if hv is None else hv[k])
                    press['f'].flush()
            if npt:
                st = np.arange(done - n + 1, done + 1)
                selc = np.flatnonzero((st + barostat['step0']) % args.pcouple_every == 0)
                if selc.size:
                    hbox = np.asarray(hist['box'])[selc]
                    hvol = np.asarray(hist['vol'])[selc]
                    hPg = np.asarray(hist['p_int']).reshape(n, -1)[selc] * _ATM      # (k, G)
                    hP = hPg @ npt_st['n'] / npt_st['n'].sum()        # mean over the coupled axes
                    for k in range(selc.size):
                        s_ = int(st[selc[k]])
                        npt_st['f'].write(f"{s_},{t0_ps + s_ * D['dt'] / 1000.0:.6f},{hvol[k]:.4f},"
                                          + ",".join(f"{L:.8f}" for L in hbox[k])
                                          + f",{density_g_cm3(npt_st['m'], hvol[k]):.6f},{hP[k]:.3f}"
                                          + ("".join(f",{p:.3f}" for p in hPg[k]) if len(npt_st['lab']) > 1
                                             else "") + "\n")
                    npt_st['f'].flush()
                    npt_st['P'].extend(hP.tolist()); npt_st['V'].extend(hvol.tolist())
                    npt_st['Pg'].extend(hPg.tolist()); npt_st['L'].extend(hbox.tolist())
                    npt_st['since'].extend(hP.tolist())
                if args.barostat_check:
                    npt_st['H'].append((done, float(hist['hnpt'][-1])))
                # a liquid's box shape is free under semi-isotropic / anisotropic coupling:
                # stop before a box length drops below twice the list radius (minimum image)
                Lmin = float(np.min(np.asarray(hist['box'])[-1]))
                if Lmin < 2.0 * (D['rcut'] + args.skin):
                    _emit(f"# ERROR: by step {done} a box length is {Lmin:.3f} A, below twice the "
                          f"neighbor-list radius ({2.0 * (D['rcut'] + args.skin):g} A): the minimum-image "
                          f"pair terms are no longer valid. The run is stopped; use isotropic coupling "
                          f"or fix that axis")
                    exit_code = 2
                    nb_last = nb
                    break
            if (restart_dir and args.restart_every and done < args.steps
                    and done // args.restart_every > (done - n) // args.restart_every):
                save_restart(carry['S'], done)
                if poisson_cfg is not None:
                    write_poisson(carry['pois'], done)
            if traj is not None and done % args.traj_every == 0:
                traj.write(np.asarray(carry['S']['x']), cur_box(carry['S']))
            if args.compare_every and (done % args.compare_every == 0 or done == args.steps):
                compare(done, carry['S']['x'], carry['pe'], carry['fphys'])
            if done % args.print_every == 0 or done == args.steps:
                _emit(row(done, float(hist['pe'][-1]), float(hist['ke'][-1]),
                          float(hist['hext'][-1]), t_md_since / steps_since * 1000,
                          scf_sum / max(scf_n, 1),
                          qe=((float(hist['qlow'][-1]), float(hist['qup'][-1]))
                              if cpm is not None else None),
                          ramp=((ramp_state['s'], ramp_state['W']) if ramp_steps > 0 else None),
                          damp=((damp_state['dv_el'], damp_state['W']) if damped else None),
                          p=(float(np.mean(press['since'])) if press is not None and press['since']
                             else None),
                          nptv=((float(hist['vol'][-1]),
                                 float(np.mean(npt_st['since'])) if npt_st['since'] else None,
                                 float(hist['hnpt'][-1]) if args.barostat_check else None)
                                if npt else None)))
                if press is not None:
                    press['since'] = []
                if npt:
                    npt_st['since'] = []
                d_extra = int(nb['nextra']) - int(nb_printed['nextra'])
                if d_extra > 0:
                    _emit(f"# nb: {int(nb['nbuild']) - int(nb_printed['nbuild'])} rebuilds since the "
                          f"last line, {d_extra} of them on drift > {parts['nb_trigger']:.2f} A")
                nb_printed = nb
                t_md_since = 0.0; steps_since = 0; scf_sum = 0.0; scf_n = 0
        nb = nb_last
        nb_summary = (f"# neighbor list: {int(nb['nbuild'])} rebuilds in {done} steps "
                      f"({int(nb['nextra'])} on drift alone), peak drift before a rebuild "
                      f"{math.sqrt(float(nb['disp2_peak'])):.3f} A (trigger "
                      + ("off" if args.no_drift_rebuild else f"{parts['nb_trigger']:.2f} A")
                      + f"), max pairs {int(nb['count_max'])} / capacity {capacity} "
                      f"({int(nb['count_max']) / capacity:.0%}), max pairs missed by a stale list "
                      f"{int(nb['missed'])}")
        if cut_capacity:
            nb_summary += (f"\n# pairs inside rcut + 0.05 A per step: max {ncut_max} / capacity "
                           f"{cut_capacity} ({ncut_max / cut_capacity:.0%})")
        if show_scf and done:
            nb_summary += f"\n# SCF: {scf_tot / done:.2f} T.mu products per step on average"
        if press is not None and press['all']:
            P = np.asarray(press['all']); Pd = np.asarray(press['diag'])
            parts_m = np.asarray(press['parts']).mean(axis=0)

            def _se(a, nb=5):
                """' +- e' with e the standard error from nb block means ('' if too few)."""
                if len(a) < 2 * nb:
                    return ''
                bm = [b.mean() for b in np.array_split(np.asarray(a), nb)]
                return f" +- {float(np.std(bm, ddof=1) / np.sqrt(nb)):.1f}"
            labels = ['kinetic'] + list(vnames) + ['tail']
            nb_summary += (f"\n# pressure: {P.size} samples every {args.pressure_every} steps, mean "
                           f"{P.mean():+.1f}{_se(P)} atm"
                           + (" (standard error from 5 block means), " if _se(P) else ", ") +
                           f"xx {Pd[:, 0].mean():+.1f}, yy {Pd[:, 1].mean():+.1f}, zz {Pd[:, 2].mean():+.1f}; "
                           + ", ".join(f"{l} {v:+.1f}" for l, v in zip(labels, parts_m)
                                       if l not in ('bonded', 'excl')
                                       and not (l == 'tail' and disp_tail is None))
                           + f" atm -> {os.path.basename(p_path)}")
            if press['atomic']:
                A = np.asarray(press['atomic'])
                nb_summary += (f"\n# atomic pressure (--pressure-check): mean {A.mean():+.1f}{_se(A)} "
                               f"atm; molecular - atomic {np.mean(P - A):+.1f}{_se(P - A)} atm")
        if npt and npt_st['P']:
            Pn = np.asarray(npt_st['P']); Vn = np.asarray(npt_st['V'])
            rho = density_g_cm3(npt_st['m'], Vn)

            def _se5(a, fmt):
                """' +- e' from 5 block means ('' with fewer than 10 samples)."""
                if len(a) < 10:
                    return ''
                bm = [b.mean() for b in np.array_split(np.asarray(a), 5)]
                return " +- " + format(float(np.std(bm, ddof=1) / np.sqrt(5)), fmt)
            nb_summary += (f"\n# NPT: {Pn.size} barostat moves every {args.pcouple_every} steps; P_int mean "
                           f"{Pn.mean():+.1f}{_se5(Pn, '.1f')} atm (target {P0_atm:g}); V mean "
                           f"{Vn.mean():.1f}{_se5(Vn, '.1f')} A^3 (input {V_in:.1f}, last {Vn[-1]:.1f}), "
                           f"density {rho.mean():.5f}{_se5(rho, '.5f')} g/cm^3; whole run, equilibration "
                           f"included (gomd/tools/npt_stats.py --discard for the production part) -> "
                           f"{os.path.basename(npt_st['path'])}")
            if len(npt_st['lab']) > 1 or pc_fixed:
                Pg = np.asarray(npt_st['Pg']); Ln = np.asarray(npt_st['L'])
                nb_summary += (f"\n# NPT {pc_mode} coupling" + (f" (fixed {pc_fixed})" if pc_fixed else "")
                               + ": " + ", ".join(f"P_{l} {Pg[:, k].mean():+.1f}{_se5(Pg[:, k], '.1f')} atm"
                                                  for k, l in enumerate(npt_st['lab']))
                               + "; box " + " x ".join(f"{Ln[-1, a]:.3f}" for a in range(3))
                               + " A at the end (mean " + " x ".join(f"{Ln[:, a].mean():.3f}" for a in range(3))
                               + f"; Lx/Lz {Ln[0, 0] / Ln[0, 2]:.4f} -> {Ln[-1, 0] / Ln[-1, 2]:.4f})")
            nb_summary += (f"\n# NPT volume fluctuation over the whole run: rms {Vn.std():.1f} A^3, "
                           f"<dV^2>/(kT <V>) = {compressibility_from_volume(Vn, E['Tset']):.3g} 1/atm "
                           f"(the compressibility when all three axes are free; meaningful only after "
                           f"equilibration)")
            if args.barostat_check and len(npt_st['H']) >= 3:
                th = np.array([t0_ps + s * D['dt'] / 1000.0 for s, _ in npt_st['H']])
                hh = np.array([h for _, h in npt_st['H']])
                slope = float(np.polyfit(th, hh, 1)[0])
                nb_summary += (f"\n# H_npt (--barostat-check): {hh[0]:.4f} -> {hh[-1]:.4f} kcal/mol over "
                               f"{th[-1] - th[0]:.2f} ps, fitted slope {slope:+.4f} kcal/mol/ps "
                               f"({len(hh)} log lines)")
    else:
        # ---------- MLIP: host loop, MLIP between the two jit'd halves ----------
        pre = jax.jit(parts['pre_force'])
        place = jax.jit(parts['place_dummies'])
        post = jax.jit(parts['post_force'])
        Sw = pre(S0); xw = place(Sw['x'])                 # warm-compile (discarded)
        post(Sw, xw, pe0, f0)[0]['x'].block_until_ready(); del Sw, xw
        S = S0
        for step in range(1, args.steps + 1):
            t0 = time.time()
            S = pre(S)
            x = place(S['x'])
            e, fm = provider(np.asarray(x))
            S, out = post(S, x, jnp.asarray(e), jnp.asarray(fm))
            S['x'].block_until_ready()
            dt_ = time.time() - t0
            t_md += dt_; t_md_since += dt_; steps_since += 1
            if args.compare_every and (step % args.compare_every == 0 or step == args.steps):
                compare(step, x, e, fm)
            if step % args.print_every == 0 or step == args.steps:
                _emit(row(step, float(out['pe']), float(out['ke']), float(out['hext']),
                          t_md_since / steps_since * 1000))
                t_md_since = 0.0; steps_since = 0
            if restart_dir and args.restart_every and step % args.restart_every == 0 \
                    and step < args.steps:
                save_restart(S, step)

    n_run = done if args.propagate == 'pff' else args.steps
    _emit(f"=== done: {t_md:.1f}s MD, {t_md/max(n_run, 1)*1000:.1f} ms/step avg ===")
    if restart_dir:
        if exit_code == 0:
            S_end = carry['S'] if args.propagate == 'pff' else S
            save_restart(S_end, n_run)
            _emit(f"restart: {restart_dir}  (step {n_run}; continue with --input-dir {restart_dir})")
        else:
            _emit("restart: not written (the final state is not valid)")
    if nb_summary:
        _emit(nb_summary)
    if chg_f is not None:
        chg_f.close()
    if press is not None:
        press['f'].close()
    if npt_st is not None:
        npt_st['f'].close()
    if args.propagate == 'pff' and traj is not None:
        _emit(f"# trajectory: {traj.nframes} frames -> {traj.path}")
        traj.close()
    if poisson_cfg is not None and args.propagate == 'pff':
        res = write_poisson(carry['pois'], done)
        ns = res['samples']
        if ns:
            drop = res['drop_cell']
            _emit(f"# Poisson profile ({ns} samples) -> {os.path.splitext(args.out)[0]}_poisson.csv: "
                  f"drop between the electrode interiors {drop:+.4f} V (applied {args.cpm_dv:+.4f} V, "
                  f"{(drop / args.cpm_dv - 1) * 100 if args.cpm_dv else float('nan'):+.2f} %); against "
                  f"the bulk: lower electrode {res['drop_lower']:+.4f} V, upper {res['drop_upper']:+.4f} V. "
                  f"Densities -> {os.path.splitext(args.out)[0]}_density.csv, raw sums -> _profiles.npz")
        else:
            _emit("# Poisson profile: no samples (the run ended before --poisson-start)")
    if damped and ramp_state is not None and damp_state['n']:
        _emit(f"# damped charges (rate {args.cpm_rate:g}): mean electrode potential difference "
              f"{damp_state['dv_sum'] / damp_state['n']:+.4f} V over {damp_state['n']} steps"
              + (" after the ramp" if ramp_steps > 0 else "")
              + f" (applied {args.cpm_dv:+.4f} V), max rms spread of the site potentials "
              f"{damp_state['rms_max'] * 1000:.2f} mV; "
              f"work of the charge updates W_q {damp_state['W']:+.4f} kcal/mol")
    if ramp_steps > 0 and ramp_state is not None:
        _emit(f"# voltage ramp: s = {ramp_state['s']:.4f} at the end; source work W_psi "
              f"{ramp_state['W']:+.4f} kcal/mol")
    if frozen is not None and args.propagate == 'pff':
        xe = np.asarray(carry['S']['x'])[frozen]; x0e = np.asarray(Dj['x'])[frozen]
        dxe = xe - x0e
        dxe -= np.asarray(D['box']) * np.round(dxe / np.asarray(D['box']))
        _emit(f"# electrodes: max displacement of the {int(frozen.sum())} frozen atoms over the run "
              f"{float(np.abs(dxe).max()):.3e} A, max |v| "
              f"{float(np.abs(np.asarray(carry['S']['v'])[frozen]).max()):.3e} m/s")
    if provider is not None:
        _emit(f"MLIP: {provider.ncall} evaluations, {provider.seconds/max(provider.ncall,1)*1000:.0f} ms each")
        for line in comparator.summary():
            _emit(line)
        comparator.close()
        provider.close()
    _logf.close()
    return exit_code


if __name__ == '__main__':
    sys.exit(main())
