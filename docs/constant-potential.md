# Constant potential

GOMD runs electrode | electrolyte | electrode cells: two frozen electrodes normal to z with the
electrolyte between them, in a slab box with vacuum above and below. With `--cpm-dv` the electrode
sites carry Gaussian charges that are solved every step so that each electrode sits at a set
potential (the constant-potential method), jointly with the induced dipoles when the force field is
polarizable. Use it for electric double layers: electrode charge and capacitance, the Poisson
potential across the cell, and density profiles. The included system is `md-input3`: Zn²⁺ / OTf⁻ /
Pyr14⁺ / TFSI⁻ / DME between two four-sheet graphite electrodes, 17,544 sites
([inputs and outputs](inputs-and-outputs.md)).

![The md-input3 EDL cell: (a) the input cell, periodic in z; (b) the slab box GOMD builds, with vacuum added above and below](images/system_edl.svg)

**(a)** `md-input3` as given: periodic in z with a height of 131.6 Å, so each electrode faces the
other's periodic image across the boundary. **(b)** The box GOMD builds with `--slab-height 205`,
shown at t = 493 ps of a 2 V run. The 128.2 Å stack sits in the middle with 38.4 Å of vacuum above
and below.

The extra 76.8 Å of space exists only for the 2D-Ewald equivalence:
- The 3D Ewald / PME sum in the elongated box, plus the planar dipole term 2πM_z²/V (the EW3DC
  correction), equals the slab (2D) Ewald sum.
- kmax_z is scaled with the height.
- The vacuum must be at least the pair-list radius.

See [slab layout](#slab-layout) and [electrostatics](electrostatics.md). The potential, charge and
timing data for this cell are under
[benchmarks and consistency checks](#benchmarks-and-consistency-checks).

## Quick start

Commands run from the project root. On the Windows laptop the same arguments go through
`tools/wsl_run.sh` (see [getting started](getting-started.md)).

```bash
# 2 V across md-input3, polarizable, 0.5 ps ramp, 2,000 steps of 0.5 fs
python -m gomd.main_scan --input-dir ./md-input3 --ref-dir ./pkg --polarizable \
    --electrode-lower first:1792 --electrode-upper last:1792 --slab-height 205 \
    --cpm-dv 2.0 --cpm-ramp 0.5 --slab-dispersion \
    --steps 2000 --print-every 500 --out md-output/cpm_test.out
```

At the production settings this takes about 95 ms/step on the RTX 5070 laptop. Leave out
`--polarizable` for a classical run, about 16 ms/step. The setup lines and the first log row look
like this (from the 2 V run `edl_lr_v2_seg001`, which started from a restart with a 10 ps ramp;
lines shortened):

```
electrodes: lower 1792 atoms, upper 1792 atoms, normal to z, frozen; geometry flat
  lower layer 0: 448 atoms, z 38.394 (input sd 0.000); snapped to graphene (8x14 cells, b 1.4100 A, armchair along x): ...
  ...
  inner gap (layer centres) 107.692 A; stack height 128.213 A
  slab box: z 205.000 -> 205.000 A, vacuum 76.8 A; lower electrode at z 38.39..48.66, upper 156.35..166.61; kmax_z 25 -> 25
k-space: alpha 0.23, SPME grid 36x36x216 (spacing 0.94/0.95/0.95 A), order 6; 2D Ewald (3D sum in the slab box + planar dipole term)
constant potential: Psi lower -1.0000 V, upper +1.0000 V (dV +2.0000 V); 3584 Gaussian sites, eta 1.979 1/A; electrode total
  charge +0.0000 e; A: eigenvalues 164.820..956345.7 kcal/mol/e^2, built and inverted in 7 s; ... PE below is U - Psi.q
voltage ramp: Psi = s Psi_full, s = step / 20000 up to 1 (10 ps); the log adds W_psi = int q.dPsi
Poisson profile: averaged every 10 steps from step 20000, 2050 bins of 0.1000 A -> md-output/edl_lr_v2_seg001_poisson.csv
Initial electrode charges: lower -0.256618 e, upper +0.256618 e (ramp: potentials at 0 at step 0)
  step             PE           KE             TE         T          H_ext  scf_it    Q_lower    Q_upper       dV        W_psi      H_ext+W_psi    ms/step
  1000    -10701.6510   10799.5321        97.8811    302.95     16325.9650    3.00   -0.22796   +0.22796  +0.1000       0.5389       16326.5039       94.6
```

From the original `md-input3` the slab line reads `z 131.625 -> 205.000 A ... kmax_z 16 -> 25`.

## The electrode cell

### Selecting the electrodes

`--electrode-lower SPEC --electrode-upper SPEC` (both or neither). A SPEC is a comma-separated list
of:

| Form | Selects |
|---|---|
| `first:N` | the first N sites |
| `last:N` | the last N sites |
| `a-b` | sites a to b, 1-based, inclusive |
| `i` | site i, 1-based |

Indices count every site in `coords.inp` order, lone pairs included. On `md-input3` the electrodes
are `first:1792` (sites 1–1792) and `last:1792` (15,753–17,544), four graphene sheets of 448 atoms
each.

The driver stops with a message when:

- the two specs overlap, or a spec contains a lone-pair site;
- an electrode atom is bonded to an electrolyte atom (an electrode must be whole molecules);
- an electrolyte atom is not between the lower electrode's top layer and the upper electrode's
  bottom layer, going up the box (the message asks whether lower and upper are swapped);
- an out-of-plane term involves a mobile atom (GOMD does not evaluate out-of-plane terms), or a
  SHAKE constraint joins a frozen and a mobile atom;
- an MLIP is requested (`--mlip`): electrodes are PFF-only.

The electrodes are always normal to z, the lower one below the electrolyte.

### Layers and geometry

Each electrode is unwrapped in z about its first atom and split into layers wherever consecutive z
values are more than 1 Å apart. Layers are numbered bottom to top.

`--electrode-geometry`:

- `flat` (default): every layer is put at its mean z. A layer that is a graphene sheet commensurate
  with the box (4·nx·ny atoms, rectangular cells of 3b × √3 b in either orientation) is also snapped
  in-plane onto the ideal lattice. Each atom goes to its nearest ideal site, one to one, with the
  lattice offset fitted to the layer. The fit is accepted up to an rms move of 0.3 Å.
- `snapshot`: the input positions are kept (z unwrapped).

The log prints one line per layer, ending in one of:

```
snapped to graphene (NXxNY cells, b B A, armchair along x|y): in-plane rms R A, max M A
z flattened only (not a commensurate graphene sheet)
z flattened only (rms R A > 0.3 A)
```

On `md-input3` each sheet is 8 × 14 cells with b = 1.4100 Å, armchair along x; the snap moves atoms
by 0.04–0.05 Å rms, 0.14 Å at most. A restart of a flat run is already ideal (rms 0.000).

### Slab layout

`--slab-height L` makes the box L Å tall in z and puts the stack (lower electrode | electrolyte |
upper electrode) in its middle, with vacuum above and below. Panel (b) of the figure at the top of
this page shows the result for `md-input3`. The vacuum is the extra space the 2D-Ewald equivalence
needs; nothing physical sits in it.

- Every mobile site keeps its height above the lower electrode's bottom layer, measured going up the
  old periodic box, so a stack that the input wrapped across z comes out whole. (In `md-input3` the
  lower electrode's bottom sheet sits at z = 131.3 Å of a 131.6 Å box.)
- The vacuum must be at least rlist (rcut + skin), or the run is refused. For the slab Ewald sum it
  should be much more: the error of the lateral images falls as exp(−2π·gap/Lx). `md-input3` in a
  205 Å box has a 128.2 Å stack and 76.8 Å of vacuum, which puts that error near exp(−14).
- kmax_z is scaled with the height (16 → 25 for 131.6 → 205 Å).
- The k-space sum becomes the 2D Ewald sum: the 3D sum in the tall box plus the planar dipole term.
  `--kspace auto` picks smooth PME (since 2026-11-29 in bulk too). See [electrostatics](electrostatics.md).

Without `--slab-height` the periodic input box is kept (in `md-input3` the two electrodes are then
back to back across the z boundary) with 3D Ewald and tinfoil boundaries. Fixed electrodes work
there; constant potential does not.

### Freezing

The electrodes are frozen: zero velocity, never kicked, moved or thermostatted. Because their
positions never change, GOMD leaves out everything among frozen atoms only:

- bonds, bends, torsions and out-of-plane terms among frozen atoms (on `md-input3`: 5,376 bonds,
  10,752 bends, 21,504 torsions, 10,752 out-of-plane terms);
- frozen–frozen neighbor pairs (1.21 M pairs on `md-input3`) and SHAKE constraints between frozen
  atoms.

The PE therefore excludes these constant terms. ndof loses 3 per frozen atom (46,632 → 35,880 on
`md-input3`) and the NVT centre-of-mass velocity removal is off, because the electrodes take
momentum. The last log lines report the largest displacement and speed of the frozen atoms over the
run (0 in every run so far).

## Constant potential

### How it works

- Every electrode site carries a Gaussian charge ρ(r) = q (η/√π)³ exp(−η²r²). Each step the charges q
  minimise U − Ψ·q at a fixed total electrode charge, Q = −(sum of the force-field charges), so the
  cell is neutral. At the minimum the potential at every site of an electrode equals that
  electrode's Ψ (Siepmann & Sprik, JCP 102, 511 (1995); Reed, Lanning & Madden, JCP 126, 084704
  (2007)).
- U is quadratic in q: U = ½ qᵀA q + qᵀb + (the rest). A, the electrode–electrode matrix, is constant
  because the electrodes are frozen. It is built once at startup from the real-space Gaussian pairs,
  the self terms and the k-space response of the very PME pass the dynamics uses, so the solve is
  exactly consistent with the forces. A is Cholesky-factored and its inverse kept (3,584 sites:
  103 MB, about 7 s).
- b, the potential at the electrode sites from everything else, is recomputed every step from the
  PME potential of the other charges plus a short-ranged real-space correction over the
  electrode–electrolyte pairs.
- The solve is exact and closed-form (one matrix–vector product with A⁻¹ plus the neutrality
  multiplier); the charges never lag.
- Forces are Hellmann–Feynman: the Coulomb forces at the solved charges. The PE in the log is
  U − Ψ·q, which is the conserved quantity at constant potential.
- Requirements: the electrodes, `--slab-height`, the planar term (no `--no-planar-term`) and PME
  (`--kspace auto` or `pme`). The electrode sites must have zero force-field charge.

Units: Ψ is in volts, converted with 1 V = 23.0605 kcal/mol/e. The force field's Coulomb constant is
332.08, the value of the APPLE&P-styled model (CODATA: 332.0637), so the model's volt is 5.1e-5 off
the physical one. Compare potentials within the model's units.

### Setting the potentials

- `--cpm-dv V` sets Ψ_upper − Ψ_lower. By default the lower electrode is at −V/2 and the upper at
  +V/2, so for V > 0 the lower electrode is the negative one.
- `--cpm-psi-lower` sets Ψ_lower instead; Ψ_upper is then Ψ_lower + V. In a neutral cell only the
  difference matters: (−½, +½) V and (0, 1) V give the same charges to 4e-16 e.
- For grounded electrodes give `--cpm-dv 0`. Without `--cpm-dv` the electrodes keep their
  force-field charges (zero for graphite) and the run has fixed, uncharged walls.

### Gaussian electrode charges

`--electrode-eta` (default 1.979 Å⁻¹; width 1/η) sets the Gaussian of every electrode site. It
enters A (real-space Gaussian–Gaussian pairs and the self terms), the electrode–electrolyte
real-space correction [erfc(αr) − erfc(ηr)]/r, and the Poisson profile, where each electrode charge
appears as its 1D Gaussian marginal. In k-space the Gaussians are treated as points; their width is
the exact short-ranged real-space correction.

### With induced dipoles

With `--polarizable` the electrode charges and the induced dipoles minimise one energy W(q, μ).

- q is eliminated exactly: PCG solves for the dipoles with the electrode response folded into the
  operator (one field of the electrode charges, C, and its transpose Cᵀ per product). C and Cᵀ are
  exact transposes, so the operator stays symmetric. This needs `--scf-solver pcg` (the default).
- The long-range dipole–dipole term (`--dipole-lr auto`) is on by default for polarizable slab runs.
  The APPLE&P-styled model's dipole–dipole interaction is real-space only; in a slab that misses the depolarization
  field, the dipoles overscreen, and a laterally averaged charge-separation mode costs no energy. On
  `md-input3` at 0 V the electrode charge then drifted to about −3 e over 1 ns; with the term on it
  stayed near −0.2 e over 240 ps. See [polarization](polarization.md).
- With the term on and no `--tolpol`, a `mdrun.params` tolerance above 1e-10 is tightened to 1e-10
  and the log says so (NVE at 2 V on `md-input3`: +2.4 kcal/mol/ps at 1e-9, +0.04 at 1e-10). At the
  production settings the solve takes 3.0 SCF products per step.

### Voltage ramp

`--cpm-ramp T` (ps) scales the potentials as Ψ(n) = s(n)·Ψ_full with s(n) = min(1, n·dt/T), where n
is the MD step of this run. s = 0 at the step-0 force call, so the run starts from grounded
electrodes and the double layer builds over the ramp instead of the charges jumping at step 1.

- While s changes the source does work on the system, so TE (NVE) or H_ext (NVT) is not conserved.
  The log adds `dV` (the potential difference applied at that step), `W_psi` = ∫ Ψ_full·q ds and the
  conserved sum `TE+W_psi` or `H_ext+W_psi`. After the ramp W_psi stays constant.
- The Poisson average starts at the end of the ramp unless `--poisson-start` says otherwise.
- The ramp counts from step 0 of this run, whatever the run clock says. Give it only when the run
  starts from a lower potential (a new voltage branched from a 0 V restart); leave it off when
  continuing a run that already reached its potential. The driver prints a note when a ramp is set
  and the input's clock is past 0.

### Damped charges

`--cpm-rate r` (0 < r ≤ 1, default 1 = the exact solve) reproduces the old Fortran code's scheme:
each step the charges move a fraction r of the way to the constant-potential charges,
q ← q + r(q* − q).

- Step 0 uses the exact solve, also at the start of every restart segment.
- With dipoles the target q* is taken at the predicted dipoles; the dipoles are then solved at the
  fixed new charges.
- The electrode potentials lag Ψ. The log adds `dV_el` (the actual potential difference, V), `W_q`
  (the work of the charge updates) and the conserved `TE-W_q` (or `H_ext-W_q`;
  `...+W_psi-W_q` with a ramp). `<out>_charges.csv` adds `dV_el_V` and `phi_rms_V` (the rms spread
  of the site potentials around each electrode's mean). A closing line gives the mean dV_el after
  the ramp, the largest spread and W_q.
- With dipoles and no `--tolpol` the driver uses tolpol 1e-12: at 1e-9 with a predicted start,
  TE − W_q drifts +1.4 kcal/mol per 1,000 steps, against +0.1 ± 0.2 at 1e-12. An explicit looser
  `--tolpol` gets a warning.
- On `md-input3` at 2 V and r = 0.3 the mean dV_el was 1.9960 V (polarizable) and 1.9971 V
  (classical), with a site spread of 3–4 mV.
- It is not faster: 69 ms/step at the tolpol it needs, against 65 ms/step for the exact solve
  (polarizable, before the long-range dipole term). Use it to compare with the old scheme.

### Slab dispersion

`--slab-dispersion` (needs `--slab-height`; grid `--disp-bin`, default 0.05 Å) adds the long-range
dispersion tail that the cutoff drops. In a cell that is uniform laterally but not along z, the
missing −C/r⁶ tail is not a constant. GOMD adds the laterally averaged tail energy
E = (1/2A) Σᵢⱼ Cᵢⱼ u(zᵢ − zⱼ) with u(Δ) = −(π/2) / max(Δ², rc²)² (Janeček, J. Phys. Chem. B 110, 6264
(2006)), with C₆ per vdW type pair from the force field.

- It is evaluated every step on a z grid by FFT; the force is its exact gradient, so energy is
  conserved. It is part of the PE (`Initial slab dispersion correction: ... kcal/mol (in PE)`).
- Only the −C/r⁶ tail beyond the cutoff is corrected, not the taper region or the r⁻¹² term.
- On `md-input3` it is about −398 kcal/mol and costs about 0.4 ms/step.
- It differs from WMI-MD's `surftrunc` in two ways: the density follows the sites every step
  (`surftrunc` refreshes it every 50 ps), and the force is the exact gradient (`surftrunc`'s
  missing-pair force differs by 1.4e-3 kcal/mol/Å rms on `md-input3`).
- It does not need constant potential.

## Options

The electrode and constant-potential options of `python -m gomd.main_scan`. The general options are
in [MD engine](md-engine.md).

| Flag | Default | Meaning |
|---|---|---|
| `--electrode-lower SPEC`, `--electrode-upper SPEC` | none | electrode sites; both or neither |
| `--electrode-geometry flat\|snapshot` | `flat` | flat layers (graphene snapped) or the input positions |
| `--slab-height L` | none (keep the box) | box height in z, Å; needs the electrodes; turns on the planar term |
| `--no-planar-term` | off | slab box without the planar term (comparisons only; refuses constant potential) |
| `--kspace auto\|explicit\|pme` | `auto` | auto = PME (explicit-k with `--reference-parity`); constant potential needs PME |
| `--kmax kx,ky,kz` | `mdrun.params`, kz scaled | explicit-k limits ([electrostatics](electrostatics.md)) |
| `--cpm-dv V` | off | constant potential, Ψ_upper − Ψ_lower in V; `0` for grounded electrodes |
| `--cpm-psi-lower V` | −dV/2 | Ψ_lower; Ψ_upper = Ψ_lower + dV |
| `--electrode-eta` | 1.979 | Gaussian width parameter of the electrode charges, Å⁻¹ |
| `--cpm-ramp T` | 0 | ramp Ψ linearly from 0 over T ps, counted from this run's step 0 |
| `--cpm-rate r` | 1.0 | 1 = exact solve each step; 0 < r < 1 = damped charges |
| `--slab-dispersion` | off | long-range dispersion tail for the slab (needs `--slab-height`) |
| `--disp-bin` | 0.05 | z grid of `--slab-dispersion`, Å |
| `--charge-every N` | 10 | electrode totals and layer charges to `<out>_charges.csv` (0 = off) |
| `--poisson-every N` | 10 | sample the Poisson and density profiles every N steps (0 = off) |
| `--poisson-start n` | end of the ramp, else 1 | first step of the profile average |
| `--poisson-bin` | 0.1 | profile bin width, Å |
| `--traj-every N` | 0 | DCD frame every N steps + PDB topology (0 = off) |
| `--dipole-lr auto\|on\|off` | `auto` | long-range dipole–dipole term; auto = on for polarizable slab runs |
| `--tolpol` | `mdrun.params` | SCF tolerance; tightened to 1e-10 with the long-range term, 1e-12 with damped charges |
| `--restart-every N` | 0 | also write the restart (and the profile files) every N steps |

Combinations that are refused: constant potential without the electrodes, the slab or PME; with
`--no-planar-term`, `--reference-parity` (it forces the explicit-k sum) or an MLIP; with
`--polarizable` and `--scf-solver jacobi`; `--cpm-rate` outside (0, 1]; `--slab-dispersion` without
`--slab-height`; the long-range dipole term with polarizable electrode sites.

## Log

With constant potential the log row gains columns after `scf_it` (polarizable runs):

```
step PE KE TE [T H_ext] [scf_it] Q_lower Q_upper [dV W_psi] [dV_el W_q] [conserved] ms/step
```

- `Q_lower`, `Q_upper`: electrode totals, e (equal and opposite in a neutral cell).
- `dV`, `W_psi`: with `--cpm-ramp` (kcal/mol for W_psi).
- `dV_el`, `W_q`: with `--cpm-rate` < 1.
- the conserved sum, labelled `H_ext+W_psi`, `TE-W_q`, `H_ext+W_psi-W_q` and so on, when either is
  on.
- PE is U − Ψ·q and includes the slab dispersion energy.

The setup prints the electrode layers, the slab box, the constant-potential line (potentials,
number of Gaussian sites, η, total charge, eigenvalue range of A, setup time, electrode–electrolyte
pair count and capacity) and the initial electrode charges. The closing lines give the Poisson drop
between the electrode interiors against the applied ΔV and the drop at each interface against the
bulk, the ramp's final s and W_psi, the damped-charge summary, and the frozen atoms' largest
displacement. The general format is in [inputs and outputs](inputs-and-outputs.md).

## Outputs

`<out>` is the `--out` path without its extension. Everything except the trajectory needs
`--cpm-dv`.

| File | Option | Written |
|---|---|---|
| `<out>_charges.csv` | `--charge-every` | step 0, then every N steps, flushed after each chunk |
| `<out>_poisson.csv` | `--poisson-every` | at every restart write and at the end |
| `<out>_density.csv` | `--poisson-every` | at every restart write and at the end |
| `<out>_profiles.npz` | `--poisson-every` | at every restart write and at the end |
| `<out>_traj.dcd`, `<out>_traj.pdb` | `--traj-every` | PDB at the start; a frame every N steps |
| `<out>_restart/` | `--restart-every` | every N steps and at the end ([inputs and outputs](inputs-and-outputs.md)) |

### `<out>_charges.csv`

Columns `step,time_ps,dV_V,Q_lower,Q_upper,q_lower_1,...,q_upper_n` (+ `dV_el_V,phi_rms_V` with
damped charges), in e.

- The header comment lists each layer's z, the run clock's start and the electrode area:
  `# electrode charges, e. Layers numbered bottom to top within each electrode; z (A): q_lower_1 38.394, ..., q_upper_4 166.606. ... Electrode area 1157.0127 A^2`.
- Layers are numbered bottom to top within each electrode, so the layers facing the electrolyte are
  the last lower layer and the first upper layer (`q_lower_4` and `q_upper_1` on `md-input3`). They
  carry nearly all the charge; the next layers alternate in sign with a few percent of it (the
  metallic screening pattern).
- `step` counts from this run's start; `time_ps` is the run clock, which continues across restart
  segments (it starts from `Time = ... picoseconds` in the input `coords.inp`).
- `dV_V` is the potential difference applied at that step (s·dV during a ramp).

### `<out>_poisson.csv`

The time-averaged, laterally averaged charge density and potential along z, on bins of
`--poisson-bin` covering the whole box (2,050 bins for 205 Å).

| Column | Unit | Meaning |
|---|---|---|
| `z_A` | Å | bin centre |
| `rho_e_per_A3` | e/Å³ | total charge density |
| `rho_mobile` | e/Å³ | permanent charges of the mobile sites (lone pairs included) |
| `rho_electrode` | e/Å³ | electrode Gaussians (1D marginals of the averaged charges) |
| `rho_bound` | e/Å³ | bound charge of the induced dipoles, −dP_z/dz (0 for classical runs) |
| `E_e_per_A2` | e/Å² | field, 4π ∫ρ dz from the bottom of the box (× 14.40 for V/Å) |
| `psi_V` | V | potential, −∫E dz, in model volts; ψ = 0 at z = 0 |

- The header gives the number of samples, the time window on the run clock, the sampling interval
  and the applied ΔV.
- Charges and dipoles are assigned to the two nearest bin centres linearly, which keeps each
  charge's first moment, so the potential drop does not depend on the bin width. (Nearest-bin
  assignment read 1.984 V at 2 V.)
- The drop between the electrode interiors equals ΔV in an equilibrated run: 1.998 V at 2 V over
  1 ns on `md-input3`, 1.9997–1.9999 V on single configurations in the checks.

### `<out>_density.csv`

Number densities per Å³ on the same samples and grid (× 1660.539 for mol/L):

- `n_<species>`: molecular centres of mass, per species (`n_DME`, `n_Zn2+`, `n_OTf-`, ...);
- `t_<type>`: sites of each force-field type label, lone-pair types included.

A species is the set of molecules (connected components of the bond graph, lone pairs joined to
their parent atom) with the same element counts and net charge. It is named by a known alias (Zn2+,
Li+, OTf-, TFSI-, FSI-, Pyr14+, DME, ...) or by its Hill formula and charge. The setup line lists
them (`760 molecules: DME x480, Zn2+ x40, OTf- x80, Pyr14+ x80, TFSI- x80` on `md-input3`). The
species code warns when a single-atom ion's type label and mass name different elements.

### `<out>_profiles.npz`

The raw accumulators behind both CSVs: summed point charge and induced μ_z per bin, electrode
charge per site, site counts per type, molecule counts per species and the sample count, with the
grid, the electrode layers and the time window as metadata.

- They are cumulative sums since this run's `--poisson-start`, not averages. So the files of
  several segments of one run add exactly (`merge_segments`), and the difference of two copies of
  one file, taken at two restart writes, gives the profile of the window between them.
- The format and how to use it are in [analysis tools](analysis-tools.md#reading-the-profile-sums).

### `<out>_traj.dcd` and `<out>_traj.pdb`

`--traj-every N` writes all sites (electrodes and lone pairs included) every N steps. This works
for any PFF run, not only electrode runs.

- DCD in the CHARMM/NAMD layout (little-endian, float32 coordinates, an orthorhombic unit cell per
  frame, the time step in AKMA units), which VMD and MDAnalysis read. Neither is installed here to
  cross-check; `gomd.io.trajectory.read_dcd` reads the files back.
- The header's frame count is rewritten after every frame, so a run that stops early leaves a
  readable file. The first step in the header is on the run clock, so frames line up across
  segments.
- Frames are taken at steps N, 2N, ... of the run (no step-0 frame), so segments join without
  duplicates. A frame is 12 bytes per site: 0.21 MB on `md-input3`, 0.2 GB per ns at one frame per
  ps.
- The PDB is the topology at the start: residue names from the species (ZN, LI, NA, MG, OTF, TFSI,
  FSI, PYR, DME; otherwise the first four characters of the species name), GRA for electrode sites,
  residue number = molecule (0 for the electrodes), atom name = the type label, element from the
  mass (blank for lone pairs).

## Production workflow

A nanosecond of `md-input3` takes about two days on the laptop, so production runs are chains of
restart segments.

### Segments and restarts

1. Name every segment `<run>_segNNN` (for example `edl_lr_v0_seg001`) and give each its own
   `--out`: a rerun with the same `--out` overwrites the log and every output file.
2. Write a restart every N steps with `--restart-every` (10 ps = 20,000 steps at 0.5 fs). The
   restart directory `<out>_restart/` is rewritten in place each time, together with the Poisson,
   density and profile files. A session that dies loses at most N steps.
3. Continue from the newest restart with `--input-dir <out>_restart` and a new segment name. Repeat
   every electrode and constant-potential option: the restart holds positions, velocities, the
   thermostat state, the slab box and the run clock, not the driver options. Leave `--cpm-ramp` off.
4. Keep `--restart-every` and `--traj-every` multiples of `--print-every`. The loop runs in chunks
   of gcd(`--print-every`, `--traj-every`) steps and writes restarts at chunk ends, at the first end
   at or past each multiple.

```bash
# first segment: 0 V from md-input3, 100 ps, restart every 10 ps, a frame every 1 ps
python -m gomd.main_scan --input-dir ./md-input3 --ref-dir ./pkg --polarizable \
    --electrode-lower first:1792 --electrode-upper last:1792 --slab-height 205 \
    --cpm-dv 0 --slab-dispersion \
    --steps 200000 --print-every 1000 --restart-every 20000 --traj-every 2000 \
    --out md-output/edl_lr_v0_seg001.out

# next segment: the same options from the newest restart
python -m gomd.main_scan --input-dir ./md-output/edl_lr_v0_seg001_restart --ref-dir ./pkg --polarizable \
    --electrode-lower first:1792 --electrode-upper last:1792 --slab-height 205 \
    --cpm-dv 0 --slab-dispersion \
    --steps 200000 --print-every 1000 --restart-every 20000 --traj-every 2000 \
    --out md-output/edl_lr_v0_seg002.out
```

To check the join, compare the `Initial ... PE` and `Initial electrode charges` lines with the
previous segment's log row at the restart step (for example PE −10,576.097 kcal/mol and Q_lower
−0.2566 e at the 0 V → 2 V branch).

### Branching a voltage

Start another voltage from an equilibrated 0 V restart with a ramp and a new run name:

```bash
python -m gomd.main_scan --input-dir ./md-output/edl_lr_v0_seg001_restart --ref-dir ./pkg --polarizable \
    --electrode-lower first:1792 --electrode-upper last:1792 --slab-height 205 \
    --cpm-dv 2.0 --cpm-ramp 10 --slab-dispersion \
    --steps 200000 --print-every 1000 --restart-every 20000 --traj-every 2000 \
    --out md-output/edl_lr_v2_seg001.out
```

The Poisson average of that segment starts at the end of the ramp (step 20,000). Its later segments
continue from `edl_lr_v2_segNNN_restart` without a ramp.

### Colab cell 12

Cell 12 of `GOMD_colab.ipynb` runs the same workflow on Colab (run cells 1–3 first). It copies
`gomd/`, `pkg/` and `md-input3/` to the VM and writes to `md-output/` on Drive. The electrodes
(`first:1792`, `last:1792`), the 205 Å slab, the 0.5 fs step, `--print-every 1000` and
`--charge-every 10 --poisson-every 10` are fixed in the cell.

| Setting | Default | Meaning |
|---|---|---|
| `EDL_MODE` | `benchmark` | `benchmark`: 1,000 steps from `md-input3` with no restart or profile output; prints ms/step and hours per ns for this GPU. `segment`: one production segment |
| `EDL_RUN` | `v0` | run name; files are `md-output/edl_<run>_segNNN.*` |
| `EDL_START` | `md-input3` | input of the first segment: `md-input3`, or a path in the project such as `md-output/edl_lr_v0_seg001_restart` |
| `EDL_DV` | 0.0 | `--cpm-dv`, V |
| `EDL_RAMP_PS` | 0.0 | `--cpm-ramp`, first segment only (ignored, with a note, when continuing) |
| `EDL_SEGMENT_PS` | 50.0 | segment length, ps |
| `EDL_RESTART_PS` | 10.0 | restart interval, ps |
| `EDL_POLARIZABLE` | True | `--polarizable` |
| `EDL_DISPERSION` | True | `--slab-dispersion` |
| `EDL_TRAJ_EVERY` | 2000 | `--traj-every`, steps |
| `EDL_EXTRA` | `''` | extra driver flags, space-separated |

In `segment` mode the cell continues from the newest `md-output/edl_<run>_segNNN_restart` (by
modification time) or, if there is none, starts from `EDL_START`. It numbers the new segment one
past the existing `edl_<run>_segNNN.out` files. Re-run the cell once per Colab session. Copy a
restart made on the laptop into Drive `md-output/` before the cell can continue from it. To branch
2 V there: `EDL_RUN = 'lr_v2'`, `EDL_START = 'md-output/edl_lr_v0_seg001_restart'`, `EDL_DV = 2.0`,
`EDL_RAMP_PS = 10`.

### Merging

Join the segments of one run with `merge_segments`, giving `--skip-ps` to leave out equilibration:

```bash
python -m gomd.tools.merge_segments md-output/edl_lr_v2_seg001 md-output/edl_lr_v2_seg002 \
    --out md-output/edl_lr_v2 --skip-ps 473
```

Profiles are summed per segment, so run equilibration and production as separate segments (or cut
a window from profile snapshots). See [analysis tools](analysis-tools.md).

### Stopping a run

- SIGINT (Ctrl+C in the terminal that runs the driver, or `kill -INT <pid>`) takes effect only when
  the running jitted chunk returns, up to `--print-every` steps later (about 95 s at 1,000 steps).
- The driver then exits without a final restart or profile write. The restart and the
  Poisson/density/profile files stay as of the last restart write. The charges file and the DCD go
  on to the stop; `merge_segments` drops what lies past the last saved state.
- So stop right after a restart write. When the log row of a step that is a multiple of
  `--restart-every` appears, the restart and profile files for that step are already on disk.
  Continue from that restart.
- A run started through `tools/wsl_run.sh` writes into WSL `~/gomd_run/md-output` and copies new
  files back to `md-output/` when it ends. If that copy does not happen, copy them by hand
  ([getting started](getting-started.md)).

### Timing

`md-input3` at the production settings: polarizable, constant potential (exact solve), NVT 300 K,
dt 0.5 fs, 205 Å slab, PME 1 Å / order 6, slab dispersion, lone-pair damping.

| Run | GPU | ms/step | h per ns |
|---|---|---|---|
| production settings with the long-range dipole term (the slab default; tolpol 1e-10, 3.0 SCF products/step) | RTX 5070 laptop | 94.8 | 52.7 |
| the same with `--dipole-lr off` | RTX 5070 laptop | 69.5 | 38.6 |
| the same with `--dipole-lr off` | Colab L4 | 79.9–82.3 | 44.9 |
| classical, constant potential at 2 V, NVE, no dispersion | RTX 5070 laptop | 15.7 | 8.7 |

The full set of configurations is charted under
[benchmarks and consistency checks](#benchmarks-and-consistency-checks).

The L4 with the long-range term and the A100 are not measured yet; cell 12's benchmark measures
whichever GPU it runs on (the term is on there by default). At 94.8 ms/step a 10 ps restart
interval is about 32 minutes and a 100 ps segment about 5.3 hours. The laptop GPU switches between
clock states, so compare timings only between runs made back to back. Sources:
[GOMD_DOCUMENTATION.md §4.26 and §4.36](../GOMD_DOCUMENTATION.md) and the Colab benchmark in
`PROJECT_STATUS.md` item 1b.

### Judging equilibration

- Watch the electrode charge with `edl_check` while the run goes ([analysis tools](analysis-tools.md)).
- Judge a plateau from a linear fit of Q_lower over the whole post-ramp period, with block errors
  corrected for autocorrelation and checked at several block lengths. A short second-half test can
  pass while the charge still creeps: in a 2 V run, the second-half test gave +0.21 ± 0.42 me/ps
  while the post-ramp fit gave −0.46 ± 0.22 me/ps, about −0.5 e/ns.
- Also look at the potential profile across the bulk, in windows from profile snapshots. In an
  equilibrated cell ψ is flat in the middle of the gap; a slope that persists there means the cell
  is not equilibrated, or that the electrolyte's structure holds a potential the averages have not
  sampled out.
- The fluctuation (differential) capacitance is meaningful only once Q is stationary: a drift
  inflates ⟨δQ²⟩.

## Benchmarks and consistency checks

All data on this page are from `md-input3`. The figures are made by
`python -m gomd.tools.docs_figures --which checks`, which reads the runs in `md-output/` and prints
the drops it reads off the profiles ([analysis tools](analysis-tools.md#docs_figures)).

### The potential across the cell

![Time-averaged Poisson potential across the md-input3 cell at 0 V and 2 V, with and without the long-range dipole term](images/edl_potential.svg)

ψ(z) is the laterally averaged Poisson potential of all charges: the mobile site charges, the
Gaussian electrode charges and the bound charge of the induced dipoles. It is averaged over each
run's window.

- **The drop between the electrode interiors equals the applied ΔV.** It is the same check the
  driver runs on its own profile at every restart.

  | Run | Window | Applied ΔV | Poisson drop |
  |---|---|---|---|
  | 2 V, long-range dipole term (`edl_lr_v2_seg001`) | 273–493 ps | 2 V | 1.9997 V |
  | 2 V, real-space dipoles only (`edl_v2_seg001`) | 1,013–2,003 ps | 2 V | 1.9980 V |
  | 0 V, long-range dipole term (`edl_lr_v0_seg001`) | 23–263 ps | 0 | −0.0001 V |
  | 0 V, real-space dipoles only (`edl_v0_seg002`) | 163–1,003 ps | 0 | −0.0015 V |

- **Without the long-range dipole term** (`--dipole-lr off`), the bulk is strongly structured.
  ψ swings by about 1.5–2.5 V across the electrolyte at both voltages. The slab over-polarizes
  because the real-space-only dipole–dipole interaction has no depolarization field
  ([polarization](polarization.md#long-range-dipoledipole-term)).
- **With the term** (the slab default):
  - At 0 V the bulk is flat to within about ±0.2 V. The electrolyte sits 0.37 V above both
    electrodes, a symmetric surface potential.
  - At 2 V the regions next to each electrode are flat. About 1.2 V still lies across the middle
    50 Å of the gap after 220 ps.
  - This middle drop does not shrink between 50–100 ps windows. Its cause is not settled
    ([judging equilibration](#judging-equilibration); GOMD_DOCUMENTATION.md §4.38).

### The electrode charge

![Lower-electrode charge against time at 0 V and 2 V, with and without the long-range dipole term](images/edl_charge.svg)

- **At 0 V from the same start**, the real-space-only model separates charge across the cell. It
  reaches −2.75 e by 250 ps and about −3.0 e by 1 ns. With the long-range term, Q_lower stays at
  −0.1 to −0.23 e, and the electrolyte dipole M_z stays at −13 to −30 e·Å, against +68 to
  +264 e·Å without the term.
- **At 2 V**, the long-range model goes from −0.23 to −0.61 e through the ramp and the next
  10 ps. It then creeps at about −0.5 ± 0.2 e/ns, to −0.71 e when it was stopped at 230 ps. The
  real-space-only model moves by −0.6 e within 35 ps, then creeps at −0.36 e/ns to −4.05 e at
  1 ns.
- **Neutrality.** Q_upper = −Q_lower in every row: the electrodes together stay neutral.

### Timing

![ms per step for md-input3 configurations on the RTX 5070 laptop and a Colab L4, with the old Fortran code](images/edl_benchmark.svg)

The long-range dipole term costs +36 % on the laptop. About 6 ms of that comes from the tighter SCF
tolerance (1e-10) it needs. The L4 has not been timed with the term on, and the A100 has not been
timed at all. The [timing](#timing) table above gives the hours per ns for production planning.

### Consistency checks at a glance

| Check | Expected | Result | Where |
|---|---|---|---|
| Equipotential electrodes | the same φ − Ψ on every electrode site | to 5.6e-9 V, against the exact 2D Ewald reference | `check_cpm.py` |
| Empty capacitor at 1 V | A·ΔV/(4πd) = 0.059371 e | 0.059559 e (+0.32 %; finite Gaussian width) | `check_cpm.py` |
| Image charge of +1 e at d/4 | −0.75 / −0.25 e | −0.7508 / −0.2492 e | `check_cpm.py` |
| Poisson drop, single configuration at 2 V | 2 V | 1.9999 V (classical), 1.9997 V (polarizable), 1.9998 V (long-range term) | `check_cpm.py`, `check_cpm_pol.py` |
| Electronic screening at 2 V, long-range term | ε∞ ≈ 2 | the drop is 3.92 V with the dipoles left out of ρ, 1.9998 V with them | `check_cpm_pol.py --dipole-lr on` |
| Poisson drop, time averages | ΔV | 1.9997 / 1.9980 V at 2 V; −0.0001 / −0.0015 V at 0 V | production runs, above |
| Forces with charges (and dipoles) re-solved | −dW/dx | 6e-8 kcal/mol/Å (charges); 1.1e-5 relative (charges and dipoles, also with the long-range term) | `check_cpm.py`, `check_cpm_pol.py`, `check_polforce_fd.py` |
| Coupled solve | = alternating solve | charges to 5e-9 e | `check_cpm_pol.py` |
| Voltage ramp work | TE + W_psi conserved | through 0 → 2 V, TE −10.26, W_psi +11.46, TE + W_psi +0.02 kcal/mol | `check_cpm_p4.py` |
| NVE with the long-range term, 2 V | no drift | +0.04 kcal/mol/ps at tolpol 1e-10 (+2.4 at 1e-9) | GOMD_DOCUMENTATION.md §4.36 |
| NVT production | H_ext (+ W_psi) flat | +0.065 kcal/mol/ps over 230 ps at 0 V with the term; −312 kcal/mol/ns over 1 ns at 2 V without | production logs |
| Dipoles feel the Poisson field | E_felt ≈ E_tot + P/(3ε₀) | 2 V, 273–493 ps: E_felt −0.009, E_tot −0.016 V/Å (without the term −1.55 against +0.02) | `felt_field` |
| Slab dispersion | = direct O(N²) sum | 3e-6; forces = −dE/dz to 3.5e-5 | `check_cpm_p5.py` |
| Damped charges | the exact solution as their fixed point; work matches the energy | 2e-10 relative with dipoles | `check_cpm_p5.py` |

The scripts are described in [testing and performance](testing-and-performance.md); the checks are
recorded in GOMD_DOCUMENTATION.md §4.26–4.29 and §4.35–4.38.

## Validation and limits

Checks (scripts in `gomd/tests/`; details in [testing and performance](testing-and-performance.md)
and the development record):

- `check_cpm.py`: on every electrode site φ − Ψ is the same to 5.6e-9 V under the exact 2D Ewald
  reference; gauge invariance; Hellmann–Feynman forces equal finite differences with the charges
  re-solved (6e-8 kcal/mol/Å); the empty `md-input3` capacitor at 1 V holds 0.059559 e against
  A·ΔV/(4πd) = 0.059371 e (+0.32 %); a +1 e charge at d/4 between grounded electrodes induces
  −0.7508 / −0.2492 e (images: −0.75 / −0.25); Poisson drop 1.9999 V at 2 V.
- `check_cpm_pol.py`: the coupled solve equals an alternating solve (charges to 5e-9 e); forces equal
  −dW/dx with charges and dipoles re-solved (1.1e-5 relative); Poisson drop 1.9997 V at 2 V. With
  `--dipole-lr on`: 1.9998 V, and 3.92 V when the dipoles are left out of ρ (ε∞ ≈ 2).
- `check_cpm_p4.py`: the ramp identity dW/ds = −Ψ_full·q (4.6e-7); the layer charges add up to the
  totals; the scan's Poisson accumulator equals a direct profile (1.5e-13 V); NVE through a 0 → 2 V
  ramp: TE falls 10.26 kcal/mol, W_psi = 11.46, TE + W_psi moves +0.02.
- `check_cpm_p5.py` (13 checks): damped charges have the exact solution as a fixed point, and their
  logged work matches the energy change at fixed positions (2e-10 relative with dipoles); slab
  dispersion equals the direct O(N²) sum (3e-6) with forces = −dE/dz
  (3.5e-5).
- `check_outputs_p6.py`: species, DCD round trip bit for bit, histograms against numpy, and segment
  sums that add exactly.
- In production (1 ns NVT at 2 V without the long-range term) H_ext + W_psi drifted
  −312 kcal/mol/ns (−1.1e-4 kJ/mol/ps per atom) and the Poisson drop was 1.998 V. With the term,
  H_ext drifted +0.065 kcal/mol/ps over 230 ps of NVT at 0 V.

Limits:

- Two flat, frozen electrodes normal to z. No flexible or moving electrodes.
- Electrode sites must have zero force-field charge, and must not be polarizable with the
  long-range dipole term.
- Constant potential needs the slab box, the planar term and PME. It does not run with
  `--reference-parity`, an MLIP or the explicit-k sum. NPT is not supported in GOMD.
- The electrode–electrolyte pair list holds 1.3 × the initial count + 64 pairs. An overflow stops
  the run; there is no option to raise it.
- A⁻¹ takes n_e² × 8 bytes (103 MB for 3,584 sites) and is rebuilt at the start of every segment.
- Profiles are accumulated per segment; cut inside a segment only with profile snapshots.
- A run that stops on an error (exit code 2: SCF cap, blow-up guard, list overflow) writes no
  restart, but it still writes its profile files at the end, including the failed chunk. Their time
  window then runs past the last good restart. Leave that segment's profiles out of a merge, and
  check its charge rows against the restart time.
- Potentials are in the model's volts (5.1e-5 off the physical volt).

## See also

- [Analysis tools](analysis-tools.md): `merge_segments`, `edl_check`, `felt_field`, profile sums
- [Polarization](polarization.md): the induced dipoles and the long-range dipole–dipole term
- [Electrostatics](electrostatics.md): slab Ewald and PME
- [Inputs and outputs](inputs-and-outputs.md): `md-input3`, restart directories, the log
- [MD engine](md-engine.md): the driver and its general options
- History and full validation: [GOMD_DOCUMENTATION.md §4.23–4.32 and §4.36–4.37](../GOMD_DOCUMENTATION.md)
  (fixed electrodes, slab Ewald, PME, constant potential, coupling to the dipoles, production
  outputs, damped charges and slab dispersion, the long-range dipole term in production);
  `PROJECT_STATUS.md` item 1b for the production runs.
