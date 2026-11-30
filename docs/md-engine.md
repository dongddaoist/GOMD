# MD engine and driver

`python -m gomd.main_scan` is the GOMD driver. It reads an input directory once through the
reference package in `pkg/`, builds the APPLE&P-styled force field on the GPU, and integrates the
trajectory on the device in `lax.scan` chunks, with no host round trip between steps. Use it
for every run with the APPLE&P-styled polarizable force field (PFF): classical or polarizable, bulk or
electrode slab, with or without an ML potential evaluated alongside. This page covers the
ensembles, the integrator, SHAKE, lone-pair sites, the neighbor list, the on-device loop,
restarts, precision and the full option list.

## Quick start

Run from the project root. On the Windows laptop the same arguments go through
`tools/wsl_run.sh -m gomd.main_scan ...` (see [getting started](getting-started.md)).

```bash
# classical force field, ensemble from mdrun.params (NVT for md-input), 200 steps
python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg \
    --steps 200 --print-every 50 --out md-output/md_scan.out

# polarizable, NVE, 2,000 steps (1 ps at 0.5 fs), one log line every 100 steps
python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg \
    --polarizable --tolpol 1e-8 --ensemble nve \
    --steps 2000 --print-every 100 --out md-output/pol_nve.out

# continue from the restart directory the last run wrote
python -m gomd.main_scan --input-dir md-output/pol_nve_restart --ref-dir ./pkg \
    --polarizable --tolpol 1e-8 --ensemble nve \
    --steps 2000 --print-every 100 --out md-output/pol_nve_b.out
```

What to expect on `md-input` (8,716 sites): about 30–110 s of setup, then the log header and
`Initial classical PE: 3314.521…` kcal/mol for the classical run (smooth PME and the bulk
dispersion tail, both defaults; 3309.370 with `--kspace explicit`, 3414.451 with
`--reference-parity`). The polarizable run at `--tolpol 1e-8` starts at −3735.051 kcal/mol
(−3735.612 with `--kspace explicit`; [getting started](getting-started.md) lists them). The last
digit varies by about 5e-4 with the fp32 summation order. Then one line per `--print-every` steps
([GOMD_DOCUMENTATION.md §8](../GOMD_DOCUMENTATION.md)).

## How a run proceeds

1. **Setup, on the host, once.** `gomd.io.assembly_loader` runs the reference parsers and
   `setup_system` on the input directory and extracts every array the GPU needs: positions,
   velocities, masses, charges, spline tables, bonded terms, exclusions, constraints, lone-pair
   geometry, polarization data and the ensemble settings
   ([inputs and outputs](inputs-and-outputs.md)).
2. **Model.** The driver resolves the ensemble, the electrodes and slab box, the k-space method,
   the SHAKE tolerance, the neighbor-list capacities, the polarization model and, if asked, the
   constant-potential electrodes. Each decision is printed as a log line.
3. **Step 0.** One force evaluation at the input positions (cold SCF start when polarizable),
   printed as `Initial ... PE` and `Initial KE`.
4. **Warm-up.** One chunk is compiled and run, and its result is thrown away, so compile time
   does not enter `ms/step`.
5. **Chunks.** The trajectory runs as `lax.scan` chunks on the device. After each chunk the host
   checks the run's health, writes log lines, restarts and trajectory frames.
6. **End.** A timing line, the restart directory and summary lines
   (`# neighbor list: ...`, `# SCF: ...`).

## Ensembles

| `--ensemble` | What runs |
|---|---|
| `auto` (default) | the ensemble flags of `mdrun.params`: NVT or NPT if set, NVE otherwise |
| `nve` | microcanonical velocity Verlet |
| `nvt` | velocity Verlet with a Nose–Hoover chain thermostat |
| `npt` | NVT + the isotropic stochastic cell rescaling barostat (bulk runs; [NPT](#npt)) |

- **NVT** is a port of the reference thermostat: Martyna–Tuckerman–Klein chains with a 5 × 5
  Yoshida–Suzuki factorization, applied as a half step before and after the velocity-Verlet
  step. Temperature, chain length (`Num_NHC`) and `OmegaQ` come from `mdrun.params`; the chain
  masses are Q₁ = g N k T / ω² and Qᵢ = k T / ω². The chain state (`Xlogs`, `Vlogs`, `Glogs`) is
  read from `coords.inp`, so restarts continue the thermostat.
- After each NVT step the centre-of-mass velocity is removed, as in the reference. With frozen
  electrodes this is off: the fixed atoms take momentum from the mobile ones.
- The log adds `T = 2 KE / (ndof k)` and `H_ext`, the conserved extended energy
  `KE + PE + Σ ½ Qᵢ vᵢ² + g N k T ξ₁ + k T Σᵢ₌₂ ξᵢ`. Watch `H_ext` in NVT and `TE` in NVE.
- GOMD leaves out the reference's guards (clamping exp() arguments, resetting chain velocities
  on NaN, clipping the velocity scale). They never fire in a healthy run; a blow-up shows in
  `H_ext` instead.
- **NPT** is GOMD's own: the same chain plus stochastic cell rescaling, driven by the molecular
  pressure ([NPT](#npt)). The reference barostat is not ported: it is fed an invalid virial
  (pair virial set equal to the pair energy; no bonded, SHAKE or lone-pair virial). Electrode
  (EDL) runs stay NVT.
- `ndof` comes from the reference setup (3 × real atoms − constraints; 15,192 on `md-input`) and
  is reduced for frozen electrodes.

## Pressure

`--pressure-every N` evaluates the pressure every N steps of a bulk run (no electrodes; the
explicit-k Ewald sum or bulk PME). EDL runs stay at fixed volume and refuse it.

```bash
# NVT with the pressure every 50 steps (log column P_atm, md-output/run_pressure.csv)
python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg --steps 20000 \
    --print-every 1000 --pressure-every 50 --out md-output/run.out
```

**What is computed.** For each axis a = x, y, z (the box is orthorhombic)

    P_aa = (K_aa + W_aa + W_tail) / V,        P = (P_xx + P_yy + P_zz) / 3.

- **W, the molecular virial**, is −dU/dε for a box strain ε that moves the molecular centres of
  mass and keeps every molecule rigid: x_i → x_i + ε (x_i − d_i), d_i the site's offset from its
  molecule's centre of mass. Bond vectors and lone-pair offsets do not change, so the rigid bonds
  (SHAKE) and the intramolecular terms add nothing, and no constraint virial is needed.
- It is the forward-mode derivative (JAX) of an fp64 energy function of the positions and the
  box, at the step's induced dipoles held fixed. At SCF convergence the polarization energy is
  stationary in the dipoles, so their response does not enter. The derivative goes through every
  box dependence: the minimum images, the k vectors and the volume of the reciprocal sum.
- Its terms are reported apart: `pair` (the splined vdW + real-space Coulomb), `recip`
  (k-space) and `pol` (charge–dipole and dipole–dipole, real and k-space).
- **K** is the centre-of-mass kinetic term, Σ_mol M V_a² (392 molecules on `md-input`).
- **W_tail = 2 E_tail** per axis, from the dispersion tail correction (below), when it is on.

**Outputs.**
- The log column `P_atm` is the mean of the samples since the previous line.
- `<out>_pressure.csv` has every sample: `P`, `Pxx`, `Pyy`, `Pzz`, the kinetic term, each virial
  term, `P_tail` and the volume, in atm.
- The closing line `# pressure: ...` gives the mean with a standard error from 5 block means.
- `--pressure-check` adds the atomic pressure to the CSV: atoms scale, lone pairs are placed from
  them, the SHAKE constraint virial is added, and the kinetic term is Σ m v². It must agree with
  the molecular one on average (not sample by sample). It costs a second virial per sample.
  - On `md-input` over 20 ps of NVT at 0.5 fs, molecular − atomic is +2.5 ± 1.0 atm
    (classical) and +3.0 ± 1.0 (polarizable); P itself fluctuates by hundreds of atm.
  - At 1 fs the difference is +11.3 ± 0.5: it grows as dt². The atomic route carries velocity
    Verlet's bias on the fast internal modes, about (ω dt/2)² kT per mode; the molecular route
    has no internal motion. Extrapolated to dt → 0 the difference is −0.4 ± 1.1 atm.

**Cost** (RTX 5070 laptop, `md-input`, runs alternated):
- One sample, with the three diagonal components, costs 11.6 ms classical and 38 ms polarizable,
  about two steps (5.9 and 22.9 ms/step). The trace alone, which is all an isotropic barostat
  needs, costs 4.8 and 17.4 ms.
- Every 50 steps that adds 4 % to the step time: classical 5.9 → 6.15 ms/step, polarizable
  22.85 → 23.71 ms/step.
- `--pressure-check` doubles the cost per sample.

**Limits.**
- Diagonal components only (orthorhombic boxes).
- Not with `--dipole-lr on`, electrodes, or `--propagate mlip`. With PME (N3) the reciprocal
  term is the strain derivative of the PME energy itself.
- The hard cutoffs of the pair terms are not corrected beyond the dispersion tail: the
  real-space Coulomb term is screened (erfc(α r_c) ≈ 1e-4 at 12 Å), and the induced
  dipole–dipole interaction of the input format is cut at 12 Å without a taper.

### Dispersion tail correction

The vdW pair potential A exp(−B r) − C/r⁶ is cut at r_c (12 Å on `md-input`) without a shift. For a
uniform fluid beyond r_c,

    E_tail = −(2π / 3 V r_c³) Σ_{i≠j} C_ij,        P_tail = 2 E_tail / V.

- On `md-input`: E_tail = −105.08 kcal/mol, P_tail = −139.2 atm. A numerical integral of the full
  pair potential beyond r_c agrees to 6e-8; the repulsive parts beyond r_c add 6e-6 kcal/mol.
- `--dispersion-tail auto` (default) turns it on for bulk runs. E_tail is added to PE, a
  constant at fixed volume, so a bulk NVE/NVT log's PE is 105.08 kcal/mol lower than without
  it. The initial-PE line shows it.
- It is off with electrodes (slab runs have `--slab-dispersion`) and with
  `--reference-parity`; `--dispersion-tail off` turns it off.

## NPT

`--ensemble npt` runs a bulk system at constant pressure and temperature: the Nose–Hoover chain
of NVT plus **stochastic cell rescaling** (C-rescale; Bernetti & Bussi, J. Chem. Phys. 153,
114107 (2020)). The coupling is isotropic by default; semi-isotropic and anisotropic coupling
of the orthorhombic box, and fixed axes, are options ([coupling](#coupling-of-the-box-lengths)).
It works with the explicit-k Ewald sum and with PME. Electrode (EDL) runs stay NVT and refuse it.

```bash
# NPT at 1 atm (T from mdrun.params), tau_p 1 ps, a barostat move every 10 steps
python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg --ensemble npt --pressure 1 \
    --steps 200000 --print-every 2000 --out md-output/npt.out
# the same with the conserved quantity H_npt in the log (a second virial per move)
python -m gomd.main_scan ... --ensemble npt --barostat-check ...
# <P>, <V>, density and compressibility after the first 20 ps
python -m gomd.tools.npt_stats md-output/npt_npt.csv --discard 20 --log md-output/npt.out
```

**The barostat.**
- Every N_P steps (`--pcouple-every`, default 10), at the end of the step, it takes the
  molecular pressure P_int of that state, the same as [`--pressure-every`](#pressure). That is
  the trace of the molecular virial, the centre-of-mass kinetic term and the dispersion tail. It
  then draws a volume move from Eq. 5 of the paper, for ε = ln V:

      dε = −(β_T / τ_p)(P0 − P_int) h + sqrt(2 kT β_T h / (V τ_p)) R,    h = N_P dt,  R ~ N(0, 1)

- In the V form of the equation the drift has a +kT/V term. The change of variable to ε
  cancels it (Itô), so Eq. 5 has none.
- The move is applied in the next step, after the drift and before the force evaluation, so the
  forces always belong to the positions they kick.
  - Every molecule's centre of mass moves to α = exp(dε/3) times its position.
  - The molecules stay rigid: bond vectors and lone-pair offsets do not change, so SHAKE is not
    touched.
  - The box becomes α times the box, and the centre-of-mass velocities are divided by α.
- With the scaled centre-of-mass coordinates and momenta held fixed, the stationary distribution
  is the NPT one.
- The compressibility β_T (`--compressibility`) and τ_p (`--tau-p`) set only how fast the volume
  relaxes: in about τ_p β_true / β_T. The sampled ensemble does not depend on them.
- **Restarts.** The coupling steps are counted from t = 0 of the run clock, and the noise of the
  move drawn at step n is keyed by that absolute step (`--barostat-seed`). Restart segments
  therefore continue one schedule and one sequence of numbers. A move drawn at the very last step
  of a run is dropped.
- **Neighbor list.** The positions the list was built at scale with the box. A compression α
  since the build brings pairs from beyond r_list in by up to (1 − α) r_list, so the per-site
  drift trigger (0.49 Å) is lowered by (1 − α) r_list / 2.
- **Conserved quantity** (`--barostat-check`). H_ext is not conserved in NPT: the barostat
  exchanges energy with the system. `H_npt = H_ext + P0 V − Q` is, where Q sums the energy each
  move put in:
  - the exact change of the centre-of-mass kinetic energy and of the tail energy, plus P0 ΔV;
  - the rest of ΔU from the trapezoid rule on the virial trace before and after the move. This
    needs the virial again after every move, the check's extra cost.

  H_npt must then stay as flat as H_ext does in NVT.

**Options.**

| Option | Default | Meaning |
|---|---|---|
| `--pressure` | Pfix of an NPT `mdrun.params`, else 1 | target pressure P0, atm |
| `--tau-p` | 1.0 | τ_p, ps |
| `--compressibility` | 4.5e-5 | β_T given to the barostat, 1/atm (about water's) |
| `--pcouple-every` | 10 | N_P, steps between moves |
| `--barostat-seed` | 1 | seed of the barostat noise |
| `--barostat-check` | off | the virial after every move too, and the `H_npt` log column |
| `--pcouple` | `isotropic` | `isotropic`, `semiisotropic` or `anisotropic` ([coupling](#coupling-of-the-box-lengths)) |
| `--pcouple-fixed` | none (from `mdrun.params` with `--ensemble auto`) | axes that keep their length, e.g. `z` |

- `--ensemble auto` with NPT in `mdrun.params` runs NPT at its Pfix. The axes whose "Allow Box
  Rescaling?" flag is F stay fixed, and the others are coupled isotropically unless `--pcouple`
  says otherwise. The Pfix values of the free axes must be equal (one hydrostatic pressure), or
  `--pressure` must be given. OmegaW, the reference's MTK barostat frequency, is not used.
- **Refused:** electrodes, an MLIP (the server keeps a fixed cell), `--dipole-lr on`,
  `--reference-parity`, `--no-drift-rebuild`.
- **Choosing β_T and τ_p.** The volume dynamics depend only on the ratio β_T/τ_p. If the given
  β_T is far below the system's own compressibility, the volume moves sluggishly (relaxation time
  τ_p β_true/β_T) and a run gives few independent volume samples.
- **Starting far from the NPT density.** The per-step pair list grows as the box shrinks, and
  `--cut-capacity 1.10` covers about 9 % compression. Beyond that the run stops with a message
  that names the option to raise. The classical `md-input` model shrinks by 6 % from its input
  box at 296 K and 1 atm (its `coords.inp` holds a 504 K state).

**Outputs.**
- Log columns `V_A3`, `rho` (g/cm³) and `P_atm` (the mean P_int of the moves since the last
  line, over the coupled axes); `H_npt` with the check.
- `<out>_npt.csv` has one row per move: step, run-clock time, V, the box lengths, the density
  and P_int (atm). With several groups it adds each group's pressure, `P_xy_atm`, `P_z_atm` and
  so on. `python -m gomd.tools.npt_stats` reads it ([analysis tools](analysis-tools.md)).
- The closing lines give the whole-run means (`# NPT: ...`, equilibration included), the volume
  fluctuation and, with the check, the fitted slope of H_npt.
- The restart directory and every DCD frame carry the current box.
- `--pressure-every` still writes the per-axis pressure CSV, with each sample's own volume.

**Cost** (RTX 5070 laptop, `md-input`, runs alternated):

| ms/step | classical | polarizable (tolpol 1e-8) |
|---|---|---|
| NVT | 6.25 | 23.75 |
| NPT, a move every 10 steps | 6.9 (+10 %) | 25.65 (+8 %) |
| NPT + `--barostat-check` | 7.45 (+19 %) | 27.4 (+15 %) |

`--pcouple-every 20` halves the extra cost. The neighbor list rebuilds as often as in NVT.

**Validation** (classical `md-input` at 1 atm and 296.15 K; the record is in
[GOMD_DOCUMENTATION.md §4.41](../GOMD_DOCUMENTATION.md)):

| | weak coupling | strong coupling | NVT at V (1 ∓ 2 %) |
|---|---|---|---|
| τ_p, β_T given | 0.5 ps, 4.5e-5 /atm | 1 ps, 3.6e-4 /atm | — |
| length used (of the run) | 230 ps (of 250) | 145 ps (of 150) | 25 ps each (of 30) |
| ⟨P_int⟩ | +11.2 ± 6.3 atm | −1.2 ± 4.0 atm | +223 ± 21 and −89 ± 12 atm |
| ⟨V⟩, density | 97,370 ± 103 Å³, 1.2507 g/cm³ | 97,676 ± 131 Å³, 1.2468 g/cm³ | 97,677 Å³ at 1 atm from the slope |
| compressibility | 1.21e-4 ± 0.16e-4 /atm | 1.31e-4 ± 0.25e-4 /atm | 1.28e-4 ± 0.10e-4 /atm from dP/dV |
| H_npt slope | −0.039 kcal/mol/ps | −0.029 kcal/mol/ps | (NVT H_ext: −0.05) |

- The compressibility from the volume fluctuations does not depend on the coupling, and equals
  the response of plain NVT runs. That is the test that the barostat samples the right volume
  distribution.
- ⟨P_int⟩ = P0 holds by construction in a stationary run: its offset is the sum of the noise
  draws, whose 1σ is the error given (`gomd/tests/check_npt_run.py`). The +11.2 atm of the weak
  run is a −1.6σ noise sum.
- The volume decorrelates in 2–3 ps at either coupling: the liquid's own volume relaxation is
  slow. Pinning ⟨V⟩ to 0.1 % takes about 100 ps.
- The restart round trip continues one barostat schedule. Over 200 steps a restarted run's
  volume tracks the uninterrupted one to below 0.001 Å³.

- **Polarizable `md-input`** (tolpol 1e-8; τ_p 1 ps, β_T 3.6e-4 /atm), 60 ps:
  - over the last 50 ps, ⟨P_int⟩ −0.1 ± 6.8 atm, ⟨V⟩ 96,492 ± 143 Å³, density 1.2621 g/cm³,
    not converged: the volume was still falling; continued with PME (N3) it reached about
    1.276 g/cm³, and even that run (30 ps) is short for this slow liquid;
  - H_npt drifts +0.68 kcal/mol/ps, the polarizable drift at tolpol 1e-8 (H_ext of the NVT
    run that produced the start state: +0.76).

### Coupling of the box lengths

`--pcouple` chooses which box lengths move together. The box stays orthorhombic, under one
hydrostatic pressure P0.

| `--pcouple` | groups of axes | virial tangents per move |
|---|---|---|
| `isotropic` (default) | x y z together | 1 |
| `semiisotropic` | x y together, z alone | 2 |
| `anisotropic` | x, y and z each alone | 3 |

`--pcouple-fixed AXES` keeps those lengths as they are. For example, `--pcouple-fixed z` with
isotropic coupling scales x and y together. Semi-isotropic coupling fixes x and y both or
neither.

A group g of n_g axes has ε_g = Σ ln L_a over its axes and moves by

    dε_g = −(n_g β_T / 3 τ_p)(P0 − P_g) h + sqrt(2 n_g kT β_T h / (3 V τ_p)) R_g,

with P_g the mean of P_aa over the group; each of its axes scales by exp(dε_g / n_g).
- For one group of three this is Eq. 5. For x y together and z alone it is the paper's
  semi-isotropic Eqs. 9a and 9b, without surface tension.
- The stationary distribution is exp(−(H + P0 V)/kT) on the flat measure of the free lengths
  (`gomd/tests/check_barostat.py` 2b checks it on a toy).
- The volume fluctuations then still give the compressibility, when no axis is fixed.

**A liquid has no restoring force on the box shape.** Under semi-isotropic or anisotropic
coupling its lengths drift apart at constant volume, as a random walk.
- The run stops with an error if a box length falls below twice the neighbor-list radius
  (26 Å here), where the minimum-image pair terms would fail.
- These modes are for solids, interfaces and checks. Use isotropic coupling for a bulk liquid.

**Validation** (classical `md-input`, 1 atm, 296.15 K, 100 ps each; record in
[GOMD_DOCUMENTATION.md §4.42](../GOMD_DOCUMENTATION.md)):

| | semi-isotropic | anisotropic | isotropic, PME |
|---|---|---|---|
| group pressures, atm | xy +13 ± 10, z +7 ± 14 | x +2 ± 15, y +11 ± 16, z −8 ± 17 | +10 ± 7 |
| ⟨V⟩, density | 97,367 ± 123 Å³, 1.2508 | 97,118 ± 236 Å³, 1.2540 | 97,529 ± 136 Å³, 1.2487 |
| box shape over the run | Lx/Lz 1.000 → 1.032 | Lx/Lz → 0.895 | cubic |
| H_npt slope, kcal/mol/ps | −0.035 | −0.041 | −0.043 |

- The volumes agree with the isotropic explicit-k runs, and every recovered random number matches
  its generator (`check_npt_run`).
- **Cost:** semi-isotropic +14 % and anisotropic +18 % per step, against +10 % isotropic
  (classical). NPT with PME costs +5 % over NVT with PME.
- **PME against the explicit-k sum.** On `md-input` the input's k-limits (7/7/7) truncate the
  polarization energy by 10 kcal/mol (kmax 14 gives PME's energy), but they change the pressure
  by only about 6–11 atm.

## Integrator

One step, the reference `_vanilla_vv_step` plus the COM removal of its `run_simulation`
(brackets = NVT only):

```
[NHC half step] -> half kick -> drift + periodic wrap -> SHAKE -> place lone pairs
  -> forces -> SHAKE predictor-corrector (constraint force) -> half kick
  -> [NHC half step -> COM-velocity removal] -> KE, H_ext
```

- Units: positions in Å, velocities in m/s, time in fs, energies in kcal/mol, forces in
  kcal/mol/Å.
- The time step is `Delta(fs)` in `mdrun.params` (0.5 fs in `md-input` and `md-input3`);
  `--dt` overrides it and the log notes the change.
- **RESPA is not ported.** If `mdrun.params` sets `Large Steps` > 1, the driver warns and
  evaluates every force at `dt`.
- Frozen atoms (the electrodes) are not kicked, moved or thermostatted, and their velocities
  are zero ([constant potential](constant-potential.md)).
- Out-of-plane (deformation) terms are not evaluated. They are dropped on frozen electrodes; on
  mobile atoms the driver refuses the input.

Measured time-step behaviour on `md-input`, 1 ps NVE from `coords.inp` (RTX 5070 Laptop GPU;
[GOMD_DOCUMENTATION.md §5](../GOMD_DOCUMENTATION.md)):

| dt (fs) | 0.25 | 0.5 | 1.0 |
|---|---|---|---|
| polarizable: drift (kcal/mol/fs) | −0.0009 | −0.0004 | +0.0007 |
| polarizable: sd(TE) (kcal/mol) | 0.38 | 0.42 | 0.77 |
| classical: sd(TE) (kcal/mol) | 0.061 | 0.154 | 0.583 |

The classical fluctuation scales as dt². The polarizable floor of about 0.4 kcal/mol comes from
the hard 12 Å dipole–dipole cutoff of `md-input` (taper start 14.5 Å is beyond the cutoff), not
from the integrator ([polarization](polarization.md)).

### 1 fs on `md-input`

Every real bond of `md-input` is under SHAKE (7,008 constraints; the other 1,316 bonds hold
the lone-pair sites). A 1 fs step was checked against 0.5 fs on 2026-11-29. Each pair of runs
started from the same equilibrated 296 K restart, on the RTX 5070 laptop, with command buffers
on:

| | 0.5 fs | 1 fs |
|---|---|---|
| classical NVE, 20 ps: TE drift (kcal/mol/ps), sd about the fit | −0.050, 0.15 | −0.131, 0.30 |
| polarizable NVE, 10 ps, tolpol 1e-8: TE drift, sd | +1.13, 0.66 | +1.60, 1.19 |
| SCF T·μ products per step (PCG, predicted start) | 2.34 | 2.45 |
| neighbor-list rebuilds per 1,000 steps (per ps); peak drift before one; pairs missed | 58 (116); 0.53 Å; 0 | 107 (107); 0.56 Å; 0 |
| classical NVT 20 ps: ⟨P⟩ (atm) | −175 ± 15 | −161 ± 15 |
| polarizable NVT 20 ps: ⟨P⟩ (atm) | −136 ± 62 | −118 ± 53 |
| polarizable NVT, ⟨PE⟩ over 10–20 ps (kcal/mol) | −8,398 ± 25 | −8,415 |
| ms/step: classical, polarizable | 5.4, 23.0 | 5.9, 23.6 |
| **wall time per simulated ps: classical, polarizable** | **10.8 s, 46 s** | **5.9 s, 23.6 s** |

- **1 fs halves the cost per ps.** A step costs only 2–10 % more: about twice as many
  neighbor rebuilds per step, and 5 % more SCF products.
- The drift grows by 1.4–2.6× per ps but stays small. Classical TE loses 0.13 kcal/mol per ps,
  about 9 K per ns of NVE. The polarizable drift is mostly the SCF tolerance (tolpol 1e-8), and a
  thermostat removes it in NVT and NPT.
- The means agree within their errors.
  - The polarizable PE falls by about 280 kcal/mol over the 20 ps at either step: that restart had
    only 5 ps under the polarizable model.
  - So the PE comparison uses the 10–20 ps window, and it is good to about 0.3 %.
  - A tighter structural test (RDFs, diffusion) needs a longer equilibrated run.
- Use it with `--dt 1.0`, or set `Delta(fs)` in `mdrun.params`. The driver does not change the
  file's value.
- **Only with every bond rigid.** `md-input3` has no SHAKE, so its bonds are flexible; MLIP runs
  have no constraints either. Both stay at 0.5 fs.
  - With `dt` above 0.5 fs and any moving real bond unconstrained, the driver writes a `# WARNING`
    line with the number of flexible bonds and how many involve H.

## SHAKE

SHAKE holds constrained bonds at fixed length (7,008 constraints in `md-input`; `md-input3`
constrains none).

- GOMD runs SHAKE in **Jacobi form**: every constraint computes its correction from the same
  start-of-iteration positions and all corrections are added at once, inside a
  `lax.while_loop`. The reference is sequential (Gauss–Seidel). Both reach the same constraint
  surface; trajectories track each other but are not bit-identical step to step.
- Convergence test: mean over constraints of (d₀² − d²)² ≤ tol, in Å⁴.
- **Default tolerance 1e-12** (about 11 sweeps). The reference uses 1e-6: `mdrun.params` says
  1e-4, but the reference never copies it and keeps its built-in 1e-6. At 1e-6 the loop stops
  after about 2 sweeps, bond errors reach 3e-4 Å, and the SHAKE-combined force rings with a
  period of two steps, so TE alternates by ±4 kcal/mol (in the reference too). At 1e-12 the
  ringing is gone (±0.1 kcal/mol).
- `--shake-tol` sets the tolerance; `--reference-parity` uses the reference value.
- `--shake-max-iter` (100) caps the sweeps. The sweep count is not logged and hitting the cap
  does not stop the run.
- SHAKE is also applied after the drift in NVE, as in the reference. Once the positions are on
  the constraints it exits at once; it matters on step 1, where input velocities have
  components along constrained bonds.
- The log line reads `SHAKE: N constraints, tol T (reference R), max M iterations`.

Details: [GOMD_DOCUMENTATION.md §4.8](../GOMD_DOCUMENTATION.md).

## Lone-pair (dummy) sites

The APPLE&P-styled force field puts lone-pair sites on some atoms (1,316 in `md-input`, 2,000 in `md-input3`). A lone
pair is a virtual site: it carries charge only, with no polarizability and no repulsion, and its
position follows its parent atoms.

- Before every force evaluation, each site is placed from its three parent atoms by the
  reference's cross-product geometry (LpGeomType ≤ 2, the only geometry ported).
- The force on a site is passed to its parents by the chain rule of the placement formula, then
  zeroed. Placement and redistribution agree with the reference to 7e-15 and 9e-16.
- Lone pairs are not integrated: they are left out of the kicks, KE, the thermostat and `ndof`.
- Because a lone pair has no repulsion, its field on a polarizable atom is Thole-damped by
  default (`--lp-damping on`); see [polarization](polarization.md).
- An ML potential never sees lone pairs; for MLIP-only runs use a lone-pair-free system
  ([MLIP](mlip.md)).

## Neighbor list and capacities

Pair kernels work on a fixed-size, padded pair list, so the compiled step never changes shape.

- **List.** All pairs i < j within rlist = rcut + `--skin` (12 + 1 = 13 Å by default), minus the
  excluded bonded pairs, built on the GPU (fp32 all-pairs distances, two compaction passes;
  16 ms on `md-input` on the RTX 5070). With electrodes, pairs between two frozen atoms are left
  out.
- **Capacity.** One host cell-list build at setup counts the pairs; the device list holds
  `--nb-capacity` (1.25) times that. `md-input`: 3,354,520 pairs, capacity 4,193,150.
- **Rebuilds.** Every `--rebuild-every` steps (100; 0 = only on drift) at the start of a step,
  and whenever any site of the force configuration has moved more than skin/2 − 0.01 Å
  (0.49 Å) since the last build. The drift test runs on the exact positions the force sees,
  so the list holds every pair inside rcut for any dt. `--no-drift-rebuild` turns the drift
  trigger off (diagnostic only).
- **Per-step compaction.** Each step first compacts the list to pairs inside rcut + 0.05 Å into
  `--cut-capacity` (1.10) times the first count, and every pair kernel runs on that shorter
  list (2.94 M instead of 4.19 M slots on `md-input`; 1.3 ms per step, step time 32.9 → 27.8
  ms). `--cut-capacity 0` runs the kernels on the whole list.
- **Slot order of the compacted list** (`--pair-stride`, since 2026-11-29). The list is sorted by
  i, so the ~300 partners of one atom sit side by side, and the 32 threads of a GPU warp all add
  into that atom: the atomic adds serialize. With `--pair-stride 32` (default) list position p
  goes to slot (p mod S)·32 + p div S, S = capacity / 32, so neighbouring slots come from 32
  different atoms. The capacity is rounded up to a multiple of 32. Same pairs, different order:
  only the rounding of the sums changes. `--pair-stride 1` keeps list order. On its own it took
  the polarizable `md-input` step from 22.9 to 20.3 ms and the classical pair kernel from 3.0 to
  2.3 ms (RTX 5070 laptop, 2026-11-29); with the mixed-precision kernels below, see
  [precision](#precision).
- **Other lists**, sized automatically: the lone-pair damping pairs (start count within
  rcut + 1 Å, +30 % + 4,096) and, at constant potential, the electrode–electrolyte pairs
  (+30 % + 64).
- **Missed pairs.** At each rebuild the driver counts the interacting pairs the stale list was
  missing and logs a `# WARNING` if there are any. With the drift trigger on there should be
  none.

On `md-input3` at production settings (`md-output/edl_lr_v2_seg001.out`): 1,214,304 frozen–frozen
pairs left out, 7,745,001 pairs (capacity 9,681,251), 6,145,355 inside rcut + 0.05 Å (compacted
capacity 6,759,890), and 60–70 rebuilds per 1,000 steps, most on drift. A 1 ns run there used
80 % of the capacity ([GOMD_DOCUMENTATION.md §4.32](../GOMD_DOCUMENTATION.md)).

An overflow of any list stops the run (below) and the message suggests a new capacity, e.g.
`Rerun with --nb-capacity 1.43`.

## The on-device loop

- The PFF trajectory runs inside `lax.scan`: neighbor rebuild (`lax.cond`), first half of the
  step, force, second half, with no Python and no host transfer between steps.
- The chunk length is `--print-every`, or the greatest common divisor of `--print-every`,
  `--compare-every` (with an MLIP) and `--traj-every` (with a trajectory).
- Each distinct chunk length compiles once. If `--steps` is not a multiple of the chunk, the
  last, shorter chunk compiles again; pick `--steps` as a multiple of `--print-every`.
- Health checks, log lines, restart writes and trajectory frames happen at chunk ends, so a
  problem is detected up to one chunk after it occurs.
- `ms/step` in the log is the MD time per step over the print interval. MLIP comparisons are
  timed separately.
- With `--propagate mlip` the loop is a host loop instead, one round trip to the MLIP process per
  step ([MLIP](mlip.md)).
- **XLA command buffers (CUDA graphs).** On the GPU, `main_scan` adds
  `--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,CONDITIONAL,WHILE --xla_gpu_graph_min_graph_size=1`
  to `XLA_FLAGS` before JAX starts (`gomd/xla_flags.py`).
  - XLA's own defaults leave the control flow inside the scan (neighbor rebuild, SCF, barostat
    branches) and graphs under 5 kernels outside CUDA graphs. Those kernels were launched one at a
    time.
  - `--xla-command-buffers auto` (default) turns the flags on for jaxlib 0.12 or newer, the tested
    versions. `on` turns them on for any version; `off` keeps XLA's defaults.
  - A command-buffer flag you put in `XLA_FLAGS` yourself wins, and GOMD adds nothing. The log's
    second line says which applies.
  - Gain on the RTX 5070 laptop, with the same states as without the flags (2026-11-29):

    | Run | Off | On | Change |
    |---|---|---|---|
    | md-input classical NVT | 5.9 | 5.45 ms/step | −8 % |
    | classical NPT | 7.25 | 6.8 | −6 % |
    | polarizable NVT | 24.1 | 23.15 | −4 % |
    | polarizable NPT with PME | 24.8 | 23.9 | −4 % |
    | md-input3 classical at constant potential | 16.9 | 16.6 | −2 % |
    | md-input3 polarizable with long-range dipoles | 92.5 | 91.95 | −0.6 % |

    The heavier the step, the smaller the share of launch gaps.

## Restarts

- At the end of a valid run the driver writes a restart input directory, `<out>_restart` by
  default (`--restart-dir DIR` to choose it, `none` to disable). `--restart-every N` also
  rewrites it during the run, at the first chunk end after every N steps.
- It holds a new `coords.inp` (positions to 12 decimals, velocities to 9, the box of the last
  step (it changes in NPT), the Nose–Hoover chain state of an NVT or NPT run,
  `Time = ... picoseconds` advanced by the simulated time, to 6 decimals) and copies of
  `mdrun.params`, `ff.dat`, `connectivity.dat` and, if present, `temp.ramp` and `params.h`. The
  k-limits the run used are written into the copied `mdrun.params`. Writes are atomic.
- Continue with `--input-dir <out>_restart` and the same model flags. The restart directory must
  differ from the input directory. An electrode restart is already in the slab layout; give the
  same `--electrode-*` and `--slab-height` flags again ([constant potential](constant-potential.md)).
- Round trip ([GOMD_DOCUMENTATION.md §4.21](../GOMD_DOCUMENTATION.md)): positions to 1.4e-12 Å,
  velocities to 5e-10 m/s, chain state exact. Over 100 steps a restarted run tracks the
  uninterrupted one to ΔPE ≤ 0.3 and ΔH_ext ≤ 0.42 kcal/mol (chaotic divergence).
- Limits: `coords.inp` cannot hold the SHAKE part of the last force, so the first half kick uses
  the physical force (ΔKE 0.05 kcal/mol at step 1). The neighbor list and the SCF predictor
  history start fresh. In NPT a barostat move drawn at the run's last step is not carried over
  (the coupling schedule and the noise continue from the run clock).
- When a run stops on an error, the final restart is **not** written, so the last periodic one
  survives. A Ctrl-C (SIGINT) takes effect when the running chunk returns, up to one
  `--print-every` interval later, and also leaves the last periodic restart.

## Precision

JAX runs with 64-bit types enabled. The default mix:

| fp32 | fp64 |
|---|---|
| neighbor-list distance tests, per-step compaction, the splined vdW + real-space electrostatics pair kernel (`pair_splined_segsum`), the per-pair work of the induced-dipole terms on the main pair list (`--pol-precision mixed`) | bonded terms, Ewald and PME, the sums of the induced-dipole pair terms, the dipoles, SCF vectors and dot products, the polarization energy, the exclusion, 1–4 and lone-pair corrections, SHAKE, lone-pair placement, integrator, thermostat |

- The fp32 pair kernel agrees with fp64 to 1.6e-7 (energy) and 3.3e-6 (forces, relative)
  ([GOMD_DOCUMENTATION.md §4.5, §5](../GOMD_DOCUMENTATION.md)).
- **Induced dipoles, `--pol-precision mixed`** (default since 2026-11-29,
  `forces/polarization_full.py`, [GOMD_DOCUMENTATION.md §4.45](../GOMD_DOCUMENTATION.md)):
  - once per step the geometry pass takes x_j − x_i in fp64 and computes in fp32 the SCF factors,
    the real-space field factor (exact fp32 erfc instead of the reference's tables) and four
    coefficients of the induced force;
  - the real-space field, every T·μ product and the induced-force pass read those and fp32
    copies of the dipoles, and add into fp64 per-site arrays;
  - against `--pol-precision fp64` on `md-input` (self-test): forces 9.5e-7 and dipoles 3.7e-7 of
    their largest value, E_pol 8e-6 kcal/mol of 6,500;
  - NVE drift unchanged (10 ps on `md-input`: +1.11 against +1.13 kcal/mol/ps at 0.5 fs, +1.57
    against +1.60 at 1 fs; `md-input3` at 2 V: +0.183 against +0.184);
  - with `--pair-stride 32`, ms/step on the RTX 5070 laptop (NVT, alternated, 2026-11-29):

    | Run | fp64, list order | Default | Change |
    |---|---|---|---|
    | md-input polarizable NVT | 22.9 | 15.5–16.8 | −30 % |
    | polarizable NPT with PME | 23.8 | 15.6–17.4 | −30 % |
    | md-input3 polarizable at 2 V with long-range dipoles | 92.0 | 68.4 | −26 % |
    | md-input classical NVT (stride only) | 5.5 | 5.1 | −7 % |
    | md-input3 classical at 2 V (stride only) | 16.5 | 16.5 | 0 |

  - `--pol-precision fp64` (default with `--reference-parity`) is the arithmetic validated term by
    term against the reference package. The pressure's polarization term always uses fp64.
- The fp32 neighbor build can differ from the host build by pairs within fp32 rounding of rlist
  (one pair, 9e-7 Å outside 13 Å, on `coords.inp`). Such pairs lie in the skin, and every
  kernel masks by rcut.
- Polarizable runs lean on fp64. A100 and H100 have fast fp64; T4 and L4 do not. On `md-input3`
  at production settings without the long-range dipole term, a Colab L4 ran 79.9–82.3 ms/step
  against 69.5 on the RTX 5070 laptop at the same settings (1,000-step benchmark,
  [PROJECT_STATUS.md](../PROJECT_STATUS.md)).

## Log

The log (`--out`, also echoed to the terminal) starts with one line per setup decision, then a
column header and one row per `--print-every` steps:

```
NVE:  step  PE  KE  TE  [scf_it]  [electrode columns]  ms/step
NVT:  step  PE  KE  TE  T  H_ext  [scf_it]  [electrode columns]  ms/step
```

Energies in kcal/mol, T in K. `scf_it` (polarizable runs) is the mean number of SCF
matrix–vector products per step over the interval ([polarization](polarization.md)); the
electrode columns are described in [constant potential](constant-potential.md). Lines starting
with `#` are events: `# nb:` extra rebuilds on drift, `# WARNING:` and `# ERROR:` messages, the
closing summaries. The full format is in [inputs and outputs](inputs-and-outputs.md).

## When a run stops itself

These checks run at every chunk end. Each stops the run with exit code 2, prints a `# ERROR:`
line, and does not write the final restart:

| Condition | Message names | What to do |
|---|---|---|
| neighbor list overflow | `neighbor list overflow` | rerun with the suggested `--nb-capacity` |
| per-step rcut list overflow | `list of pairs inside rcut overflowed` | rerun with the suggested `--cut-capacity` |
| a site moved more than the skin between builds | `the dynamics blew up` | check the start structure, dt, the SCF |
| SCF reached `--scf-max-iter` | `the SCF hit --scf-max-iter` | see [polarization](polarization.md); `--continue-on-scf-cap` only warns |
| lone-pair damping list overflow | `lone-pair damping pair list overflowed` | continue from the last restart: the capacity is sized from the start configuration |
| electrode–electrolyte pair overflow | `electrode-electrolyte pairs overflowed` | continue from the last restart: the capacity is sized from the start configuration |

Input errors (a bad flag combination, an overflowing initial list, NPT in `mdrun.params`) stop
the driver before the run with a message.

## Options

Every option of `python -m gomd.main_scan`, checked against its argparse definitions. Options
with their own page are listed briefly here.

### Run control

| Flag | Default | Meaning |
|---|---|---|
| `--input-dir` | `.` | input directory (`coords.inp`, `mdrun.params`, `ff.dat`, `connectivity.dat`, optional `params.h`) |
| `--ref-dir` | required | the reference package (`./pkg`), used at setup |
| `--steps` | 200 | MD steps |
| `--print-every` | 50 | log interval and default chunk length |
| `--out` | `md_scan.out` | log file; other outputs are named from it |
| `--cpu` | off | force the CPU backend (debugging) |
| `--xla-command-buffers auto\|on\|off` | `auto` | XLA command buffers with control flow ([the on-device loop](#the-on-device-loop)); `auto` = on for jaxlib ≥ 0.12 |
| `--polarizable` | off | full induced-dipole force field ([polarization](polarization.md)) |

### Ensemble and integration

| Flag | Default | Meaning |
|---|---|---|
| `--ensemble auto\|nve\|nvt\|npt` | `auto` | `auto` = `mdrun.params`; `npt` = NVT + the C-rescale barostat, bulk runs ([NPT](#npt)) |
| `--pressure`, `--tau-p`, `--compressibility`, `--pcouple-every`, `--barostat-seed`, `--barostat-check` | P0 from `mdrun.params` or 1 atm, 1 ps, 4.5e-5 1/atm, 10, 1, off | the barostat ([NPT](#npt)) |
| `--pcouple isotropic\|semiisotropic\|anisotropic`, `--pcouple-fixed AXES` | isotropic, none (from `mdrun.params` with `auto`) | which box lengths move together, and which stay ([coupling](#coupling-of-the-box-lengths)) |
| `--dt` | `mdrun.params` | time step, fs |
| `--dynamic-box` | off | keep the box in the step state, so it can change during the run. NPT turns it on. Bulk runs only: refused with electrodes, a slab or an MLIP; the bulk PME pass follows the box. On its own it changes nothing physical; the trajectory equals a run without it within the GPU's run-to-run noise. |
| `--pressure-every` | 0 (off) | evaluate the pressure every N steps ([pressure](#pressure)); log column `P_atm`, `<out>_pressure.csv`. Bulk runs (explicit-k or PME) |
| `--pressure-check` | off | also the atomic pressure (with the SHAKE constraint virial) in `<out>_pressure.csv`, to check the molecular one; a second virial per sample |
| `--dispersion-tail auto\|on\|off` | `auto` | bulk C6 tail correction to PE and pressure ([dispersion tail](#dispersion-tail-correction)); `auto` = on for bulk runs, off with electrodes or `--reference-parity` |
| `--shake-tol` | 1e-12 (reference value with `--reference-parity`) | SHAKE tolerance on mean (d₀² − d²)², Å⁴ |
| `--shake-max-iter` | 100 | SHAKE sweep cap |

### Neighbor list

| Flag | Default | Meaning |
|---|---|---|
| `--skin` | 1.0 Å | rlist − rcut; must exceed 0.1 Å |
| `--rebuild-every` | 100 | scheduled rebuild interval in steps; 0 = only on drift |
| `--no-drift-rebuild` | off | rebuild only on the schedule (diagnostic; needs `--rebuild-every` > 0) |
| `--nb-capacity` | 1.25 | pair-list capacity as a multiple of the first build |
| `--cut-capacity` | 1.10 | per-step list inside rcut + 0.05 Å, as a multiple of the first count; 0 = off |
| `--pair-stride` | 32 (1 with `--reference-parity`) | slot order of that list: 32 deals it over 32 blocks so a GPU warp scatters into 32 different atoms; 1 = list order, sorted by i ([neighbor list](#neighbor-list-and-capacities)) |

### Restart

| Flag | Default | Meaning |
|---|---|---|
| `--restart-dir` | `<out>_restart` | restart input directory; `none` disables |
| `--restart-every` | 0 | also rewrite the restart every N steps; 0 = only at the end |

### Polarization and SCF ([polarization](polarization.md))

| Flag | Default | Meaning |
|---|---|---|
| `--tolpol` | `mdrun.params`, tightened to 1e-10 with the long-range dipole term and to 1e-12 with damped electrode charges when the file value is looser | SCF tolerance on max\|Δμ\|², (e·Å)² |
| `--scf-max-iter` | 50 | SCF cap, in matrix–vector products |
| `--continue-on-scf-cap` | off | only warn at the cap instead of stopping |
| `--scf-solver pcg\|jacobi` | `pcg` (`jacobi` with `--reference-parity`) | SCF solver |
| `--scf-guess predict\|cold` | `predict` with pcg, `cold` with jacobi | SCF start |
| `--pol-precision mixed\|fp64` | `mixed` (`fp64` with `--reference-parity`) | induced-dipole pair kernels: fp32 per-pair work with fp64 sums, or the reference fp64 arithmetic ([precision](#precision)) |
| `--reference-pol-forces` | off | drop the k-space charge–dipole force, as the reference |
| `--reference-parity` | off | reproduce the reference package |
| `--lp-damping on\|off` | `on` (`off` with `--reference-parity`) | Thole-damp lone-pair fields on the induced dipoles |
| `--lp-damping-a` | 2.5 | Thole constant of the lone-pair damping, c = a/α |
| `--dipole-lr auto\|on\|off` | `auto` | long-range dipole–dipole term; auto = on for polarizable electrode slab runs |
| `--dipole-beta` | 0.30 Å⁻¹ | Ewald parameter of the dipole k-space pass |

### k-space ([electrostatics](electrostatics.md))

| Flag | Default | Meaning |
|---|---|---|
| `--kspace auto\|explicit\|pme` | `auto` | auto = smooth PME, bulk too since 2026-11-29; explicit-k with `--reference-parity`, or without electrodes when `--kmax` is given. `explicit` = the reference's explicit-k sum ([electrostatics](electrostatics.md)) |
| `--kmax kx,ky,kz` | `mdrun.params` (kz scaled with `--slab-height`) | explicit-k limits; without electrodes they make `auto` pick explicit-k |
| `--pme-spacing` | 1.0 Å | PME grid spacing (sizes rounded up to 2ᵃ3ᵇ5ᶜ) |
| `--pme-order` | 6 | PME B-spline order |
| `--no-planar-term` | off | slab box without the planar dipole term (comparisons only) |

### Electrodes and constant potential ([constant potential](constant-potential.md))

| Flag | Default | Meaning |
|---|---|---|
| `--electrode-lower`, `--electrode-upper` | none | electrode atoms: `first:N`, `last:N`, `a-b` (1-based, inclusive) or indices, comma-separated |
| `--electrode-geometry flat\|snapshot` | `flat` | flatten layers and snap graphene to the ideal lattice, or keep input positions |
| `--slab-height` | none | box height in z (Å) with vacuum outside the electrodes; turns on the 2D Ewald sum |
| `--cpm-dv` | off | constant potential, Ψ_upper − Ψ_lower in V |
| `--cpm-psi-lower` | −ΔV/2 | Ψ_lower, V |
| `--cpm-ramp` | 0 ps | ramp the potentials from 0 over this time |
| `--cpm-rate` | 1.0 | electrode charge relaxation per step; 1 = exact solve |
| `--electrode-eta` | 1.979 Å⁻¹ | Gaussian width parameter of the electrode charges |
| `--slab-dispersion` | off | long-range dispersion correction for the slab |
| `--disp-bin` | 0.05 Å | z grid of `--slab-dispersion` |
| `--charge-every` | 10 | electrode charges to `<out>_charges.csv` every N steps; 0 = off |
| `--poisson-every` | 10 | Poisson and density profile sampling interval; 0 = off |
| `--poisson-start` | end of the ramp, else 1 | first step of the profile average |
| `--poisson-bin` | 0.1 Å | profile bin width |
| `--traj-every` | 0 | positions every N steps to `<out>_traj.dcd` plus `<out>_traj.pdb`; 0 = off |

### ML potential ([MLIP](mlip.md))

| Flag | Default | Meaning |
|---|---|---|
| `--mlip none\|uma\|mace\|mock` | `none` | ML potential run alongside or propagating |
| `--propagate pff\|mlip` | `pff` | which engine drives the dynamics |
| `--compare-every` | `--print-every` (with an MLIP) | evaluate the other engine every N steps |
| `--compare-out` | `<out>.compare.csv` | comparison table |
| `--mlip-model` | `uma-s-1p2p1` (UMA), `mp:medium` (MACE) | fairchem model name or checkpoint path; MACE `mp:<name>`, `off:<size>`, `omol:<name>` or a `.model` path |
| `--mlip-task` | `omol` | UMA task head |
| `--mlip-settings` | `default` | UMA: fairchem inference settings; MACE: `default`, `fp64`, `cueq`, `cueq-fp64` (optionally `+cpunl` or `+ase`) |
| `--mlip-device` | `auto` | `auto`, `cuda` or `cpu` |
| `--mlip-python` | this Python | interpreter for the MLIP server process |
| `--charge` | sum of PFF charges, rounded | total charge for UMA omol |
| `--spin` | 1 | spin multiplicity for UMA omol |

`<out>` above means the `--out` path without its extension.

## Validation and limits

- The assembled classical force field matches the reference to 6.7e-10 (energy) and 1.4e-10
  (forces); each term was checked separately and against autodiff gradients
  ([GOMD_DOCUMENTATION.md §5](../GOMD_DOCUMENTATION.md)).
- `--reference-parity` NVE classical over 20 steps is bitwise equal to the earlier,
  reference-validated engine.
- NVT, polarizable, 20 ps after 15 ps of equilibration on `md-input`: T 296.14 ± 0.05 K
  (setpoint 296.15), sd(KE) 51.31 ± 2.7 against the canonical 51.29 kcal/mol, H_ext drift
  +0.00074 kcal/mol/fs.
- The virial equals central differences of the potential energy under the same strain to
  about 1e-7 of its largest term, classical and polarizable; against the polarizable step
  energy itself, whose SCF field tabulates erfc, to 6e-6 (0.008 atm) (`gomd/tests/check_virial.py`,
  [testing and performance](testing-and-performance.md)).
- NPT (classical `md-input`, 1 atm, 296.15 K; [NPT](#npt)): the compressibility from the
  volume fluctuations, 1.21e-4 and 1.31e-4 /atm at two couplings 4× apart, agrees with
  −(ΔV/V)/ΔP from two NVT runs at ±2 % volume, 1.28e-4 ± 0.10e-4. H_npt drifts by −0.03 to
  −0.04 kcal/mol/ps, as H_ext does in NVT. Every move recorded in the run matches the equation
  and its random number to 2e-6 (`gomd/tests/check_npt_run.py`).
- Not supported: RESPA, out-of-plane terms on mobile atoms, electrodes together with an ML
  potential, NPT with electrodes (EDL runs stay NVT), anisotropic pressure coupling.
- Energy-conservation and performance numbers are collected in
  [testing and performance](testing-and-performance.md).

## See also

- [Getting started](getting-started.md): environments, pre-flight check, first runs
- [Inputs and outputs](inputs-and-outputs.md): input files, systems, log format, every output
- [Polarization](polarization.md): induced dipoles, SCF, `--reference-parity`
- [Electrostatics](electrostatics.md): Ewald, PME, slab sums
- [Constant potential](constant-potential.md): electrode runs
- [MLIP](mlip.md): ML potentials
- History and module-level detail: [GOMD_DOCUMENTATION.md §4.1–4.21, §4.19 (driver), §6,
  §7](../GOMD_DOCUMENTATION.md)
