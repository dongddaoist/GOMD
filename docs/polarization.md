# Polarization

`--polarizable` turns on the full APPLE&P-styled polarizable force field: every polarizable atom
carries an induced dipole, solved self-consistently at every MD step, and the polarization
energy and its exact forces are added to the classical force field. This page explains the
model, the SCF solvers and their tolerance, the deliberate departures from the reference code,
the Thole damping of lone-pair fields, and the long-range dipole–dipole term used in electrode
slabs. The APPLE&P-styled force field is polarizable, so production runs use `--polarizable`; without it
GOMD runs the fixed-charge (classical) part of the force field only.

![The bulk polarizable system md-input: the whole periodic box, and one Li⁺ with its neighbours, lone-pair sites and induced dipoles](images/system_bulk.svg)

Both panels are ball-and-stick models. The bonds are the force field's (from `connectivity.dat`),
and each lone-pair site is linked to its atom in magenta. **(a)** The bulk system `md-input`: LiFSI
in F5DEE in a 46.96 Å periodic box, 8,716 sites (7,400 atoms and 1,316 lone-pair sites).
**(b)** One Li⁺ with every molecule that has a site within 7.5 Å of it. The arrows are the induced
dipoles from one SCF solve at the input configuration. Every atom
is polarizable here; the lone-pair sites (magenta) carry charge but no polarizability. Made with
`python -m gomd.tools.docs_figures --which bulk`.

## Quick start

Run from the project root. On the Windows laptop the same arguments go through
`tools/wsl_run.sh -m gomd.main_scan ...` (see [getting started](getting-started.md)).

```bash
# bulk md-input, polarizable NVE, 1 ps; PCG solver with a predicted start (defaults)
python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg \
    --polarizable --tolpol 1e-8 --ensemble nve \
    --steps 2000 --print-every 100 --out md-output/pol_nve.out

# the same run as the reference package computes it
python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg \
    --polarizable --tolpol 1e-8 --ensemble nve --reference-parity \
    --steps 2000 --print-every 100 --out md-output/pol_nve_ref.out
```

`md-input/mdrun.params` sets the SCF tolerance to 1e-4, which leaves the polarization energy
about 19 kcal/mol unconverged; give `--tolpol 1e-8` for bulk runs. Electrode slab runs
(`md-input3`) need no `--tolpol`: see [the tolerance table](#scf-tolerance-tolpol).

## How it works

Each polarizable site i (polarizability αᵢ, in Å³) gets an induced dipole μᵢ (e·Å):

    μᵢ = αᵢ ( Eᵢ(charges) + Σⱼ Tᵢⱼ μⱼ )

- **E(charges)** is the electric field of the permanent charges (e/Å²), with the same Ewald
  split as the energy: real-space erfc part, reciprocal (k-space) part, and the corrections for
  excluded and 1-4 pairs. 1-4 charge–dipole terms are scaled by the factor in `mdrun.params`.
- **Tᵢⱼ** is the dipole–dipole tensor with **Thole damping**: λ₃ = 1 − exp(−c₁r³) and
  λ₅ = 1 − exp(−c₁r³)(1 + c₁r³), with c₁ per pair of site types from the force field. A pair
  with a non-polarizable site gets c₁ = 10⁶, i.e. no damping.
- In the APPLE&P-styled model the dipole–dipole sum is **real space only**, within the cutoff (12 Å), with an
  optional cubic taper τ(r) from `Taper Start` (in `mdrun.params`) to the cutoff. `md-input`
  sets the taper start at 14.5 Å, beyond the cutoff, so its dipole–dipole terms stop abruptly
  at 12 Å; `md-input3` tapers over 11.5–12 Å.
- Energy: E_pol = −½ C Σᵢ Eᵢ(charges)·μᵢ, with C = 332.08 kcal·Å/(mol·e²). The PCG solver logs
  the variational form −½ C Σ (E·μ + μ·r), equal to it at convergence and accurate to second
  order in the dipole error before it (r is the residual of the dipole equation).
- Forces are −dE_pol/dx at the converged dipoles (E_pol is stationary in μ there, so μ is held
  fixed): the pair terms, the exclusion and 1-4 corrections, the k-space charge–dipole term
  (below), and, when on, the lone-pair damping and long-range dipole terms, each in closed form
  or by autodiff at fixed μ.

Charges, polarizabilities, Thole constants and scaling factors come from the input files through
the reference setup; nothing is hard-coded ([inputs and outputs](inputs-and-outputs.md)).

## SCF solvers

The dipoles solve the linear system A μ = E with A = diag(1/α − arf) − T on the polarizable
sites (arf is the reaction-field term, 0 in both shipped systems). `niter`, the cost unit, is
the number of T·μ products.

| | `pcg` (default) | `jacobi` |
|---|---|---|
| Method | preconditioned conjugate gradient, preconditioner 1/A_ii | the reference iteration μ ← α (E + T μ + arf μ) |
| Stop when | max over sites of \|αᵢ rᵢ\|² ≤ tolpol, on the current residual r = E − A μ | max over sites of \|Δμᵢ\|² ≤ tolpol between iterations |
| Default start | `predict` | `cold` (μ = 0) |
| Warm start | safe: the test measures the equation itself | unsafe: from a biased start it can stop at a wrong fixed point (E_pol ~24 kcal/mol off from a 1 % bias); the driver warns |
| Energy | variational, second-order accurate | −½ C E·μ |
| Needed by | constant potential with dipoles, `--dipole-lr` | `--reference-parity` (default there) |

Both tests use the same number: the PCG test is the size of the step the next Jacobi iteration
would take, so a tolpol means the same for both solvers.

**Predicted start** (`--scf-guess predict`): the SCF starts from μ_pred = 3(μ₁ − μ₂) + μ₃, the
dipoles of the last three steps. At step 0 the solve is cold and all three slots are seeded with
its result. A restart begins a fresh history.

**Polarization catastrophe.** If p·A·p ≤ 0 during PCG (A no longer positive definite: a
catastrophe or a breakdown), the solve stops at once and reports niter = `--scf-max-iter`,
which the driver treats as hitting the SCF cap.

Measured on `md-input`, polarizable NVE over 2,000 steps at tolpol 1e-8 (RTX 5070 Laptop GPU;
[GOMD_DOCUMENTATION.md §5, §7](../GOMD_DOCUMENTATION.md)):

| Solver | T·μ products per step | sd(TE), kcal/mol | TE drift, kcal/mol/fs |
|---|---|---|---|
| Jacobi, cold start | about 10 | 0.43 | −0.0010 |
| PCG, predicted start (default) | 2.34 | 0.42 | −0.0004 |
| PCG, predicted start, tolpol 1e-6 | — | 0.42 | +0.0016 (use 1e-8) |

At the time this took the step from 103.0 to 60.5 ms; with later kernel work the default
polarizable step on `md-input` is 21.6 ms. At a tight tolerance PCG and Jacobi give the same
dipoles to 8.4e-13 (relative) in 17 instead of 32 products (`python -m gomd.selftest`).

## SCF tolerance (tolpol)

tolpol is the stopping threshold on max |Δμ|², in (e·Å)². The value used is printed in the
`polarization: ENABLED (...)` log line.

| Situation | tolpol used |
|---|---|
| `--tolpol X` given | X, always |
| otherwise | `Polarization Tol.` from `mdrun.params` (`md-input`: 1e-4; `md-input3`: 1e-9) |
| ... with the long-range dipole term on and the file value above 1e-10 | **1e-10** (log: `long-range dipole term: tolpol ... -> 1e-10`) |
| ... with damped electrode charges (`--cpm-rate` < 1) and the file value above 1e-11 | **1e-12** ([constant potential](constant-potential.md)) |

- The two automatic tightenings only replace the `mdrun.params` value, never an explicit
  `--tolpol`. The damped charges' one is applied first, so with both it is 1e-12.
- With `--tolpol` above 1e-11 and damped charges the driver warns that the energy drifts.
- Any tolpol above 1e-6 gets a warning: on `md-input` a cold Jacobi SCF stops after 4
  iterations at 1e-4 and the initial PE is −3611.537 instead of −3630.603 kcal/mol (converged
  at 1e-10; the reference gives −3630.602 at the same tolerance).
- Recommended: **1e-8** in bulk (about 2.3 products per step), the automatic **1e-10** in a slab
  with the long-range dipole term (3.00 products per step on `md-input3`).

## SCF cap

`--scf-max-iter` (default 50) caps the T·μ products per step. If any step reaches it, the
dipoles did not converge (a polarization catastrophe or a collapsing contact), and by default
the driver:

- prints `# ERROR: the SCF hit --scf-max-iter 50 before tolpol at step N ...`,
- stops the run with exit code 2,
- does not write the final restart, so the last periodic restart (`--restart-every`) is the
  last good state.

`--continue-on-scf-cap` turns this into a single `# WARNING` and the run goes on with
unconverged forces. Use it only to diagnose.

## The k-space charge–dipole force

E_pol contains the reciprocal-space field of the charges acting on the dipoles, so −dE_pol/dx
has a term C ∂/∂x [Σᵢ μᵢ·E_recip,i(x)] at fixed μ. The reference package leaves it out (a TODO
there), which makes its polarizable forces non-conservative. GOMD includes it by default:

- It is computed in closed form from the shared explicit-k tables, or by autodiff through the
  same PME pass that gives the SCF field ([electrostatics](electrostatics.md)).
- On `md-input` it has rms 0.19 and max 3.2 kcal/mol/Å.
- Polarizable NVE at tolpol 1e-10, SHAKE 1e-12: drift **+0.13 kcal/mol/fs without it, +0.006
  with it** ([GOMD_DOCUMENTATION.md §4.14, §5](../GOMD_DOCUMENTATION.md)).
- `--reference-pol-forces` drops it, to reproduce the reference forces.

## Reference parity

`--reference-parity` reproduces the reference package `pkg/`. It sets:

| Setting | GOMD default | With `--reference-parity` |
|---|---|---|
| SCF solver and start | `pcg`, `predict` | `jacobi`, `cold` (an explicit `--scf-solver` / `--scf-guess` still wins) |
| SHAKE tolerance | 1e-12 | the reference value, 1e-6 (unless `--shake-tol`) |
| k-space charge–dipole force | on | off (`--reference-pol-forces`) |
| lone-pair damping | on | off |
| k-space method | auto (smooth PME, bulk included, since 2026-11-29) | explicit-k; `--kspace pme` is refused |
| long-range dipole term | auto | off; `--dipole-lr on` is refused |
| pair-kernel arithmetic | `--pol-precision mixed` (fp32 per pair, fp64 sums) | `fp64` |
| slot order of the per-step pair list | `--pair-stride 32` | 1 (list order) |

Because constant potential needs PME and, with dipoles, the PCG solver, `--reference-parity`
cannot be combined with `--cpm-dv`; it is for bulk and fixed-charge runs. Against the
reference on the 8,716-site system, GOMD's charge field matches to 1.4e-15, the dipoles to
2.8e-15, E_pol to 1.2e-11 and the induced forces to 8.0e-9 (relative, reference forces)
([GOMD_DOCUMENTATION.md §5](../GOMD_DOCUMENTATION.md)).

## Lone-pair Thole damping

Lone-pair sites carry charge but no polarizability and no repulsion, and the reference applies no
Thole damping to them. A lone pair's field on a polarizable atom is then bare Coulomb at any
distance, and nothing stops the attraction between the charge and the dipole it induces. On
`md-input3` a Zn²⁺ drives a TFSI⁻ nitrogen lone pair onto a sulfonyl oxygen of the same ion every
4–11 ps, and the undamped run blows up.

With `--lp-damping on` (the default) the field at polarizable site i from a lone-pair charge qⱼ
is multiplied by λ₃ = 1 − exp(−c r³) with **c = a/αᵢ**, so it stays bounded (it falls to q c r
as r → 0).

- `--lp-damping-a` sets a; **default 2.5**, the user's choice after this comparison at the
  `md-input3` start ([GOMD_DOCUMENTATION.md §4.31](../GOMD_DOCUMENTATION.md)):

  | a | E_pol change | field reduction at 1.0 / 1.4 / 2.0 Å (H, α 0.35; O, α 1.0) |
  |---|---|---|
  | 0.2 (the dipole–dipole value) | +1,356 kcal/mol (9 %) | H 57 / 21 / 1 %; O 82 / 58 / 20 % |
  | 1.0 | +24 kcal/mol | H 5.7 / 0 / 0 %; O 37 / 6.4 / 0 % |
  | **2.5** | **+0.21 kcal/mol** | H 0.1 / 0 / 0 %; O 8.2 / 0.1 / 0 % |

  At 2.5 the damping acts only below about 1.2 Å, where nothing sits in normal configurations. A
  larger a confines it to shorter range.
- It is a change of the force field, applied everywhere: the SCF field, the energy and the
  forces (exact gradient), in bulk and with constant-potential electrodes. It only acts when the
  system has lone pairs.
- The (lone pair, polarizable site) pairs within 6 Å are compacted from the neighbor list every
  step into a list sized at the start (+30 % + 4,096); an overflow stops the run.
- `--lp-damping off` (or `--reference-parity`) restores the reference's undamped fields.

Measured: on `md-input3` at production settings (2 V, NVT 300 K, dispersion correction) 20 ps ran
with no event, where the undamped model blew up at 4 and 11 ps; 69.5 ms/step against 64 without
damping and dispersion. Bulk `md-input` NVE over 2,000 steps: drift −2.0e-4 kcal/mol/step against
−1.8e-4 undamped. Forces match −dE/dx by finite differences to 6e-5 relative, checked at
a = 0.2 (`gomd/tests/check_lp_damping.py`).

## Long-range dipole–dipole term

### Why a slab needs it

The APPLE&P-styled model computes the dipole–dipole interaction in real space only, out to 12 Å. In a periodic
bulk box with tinfoil boundaries that is the model, validated against the reference. In an
electrode | electrolyte | electrode slab it is not enough:

- When the electrolyte polarizes along z, its dipoles leave a bound charge (−∇·P) at the
  interfaces. That bound charge makes a field that opposes the polarization, the
  **depolarization field** (−P/ε₀ for the laterally averaged mode).
- This field comes from dipoles far away, beyond any cutoff. A real-space-only sum never sees it,
  so each dipole feels the full field of the free charges (electrodes and ions).
- The electrolyte therefore **over-polarizes**: in the 0 V and 2 V runs the bound charge cancelled
  the free charge almost completely (P/ε₀ = 1.03 E_free, where ε∞ ≈ 2 would give about 0.5), and
  the dipoles in the bulk felt −1.32 V/Å (0 V) and −1.55 V/Å (2 V) where the total field is about
  +0.03 V/Å.
- The charge-separation mode across the cell then costs no electrostatic energy. Ions drift apart
  unopposed, and the electrode charge grows even at 0 V, to about ±3 e over 1 ns. The EDL
  observables of such runs are artifacts ([GOMD_DOCUMENTATION.md §4.32](../GOMD_DOCUMENTATION.md)).

The fix is a full dipole Ewald sum for the far field, keeping the APPLE&P-styled model's short range unchanged.

### What it adds

    T_LR = T_kspace(β) + T_self + T_planar − Σ_(listed pairs, r < rc) τ(r) T_erf(r) − Σ_(excluded polarizable pairs) T_erf(r)

- T_erf = T_bare − T_erfc(β) is the long-range part of the bare dipole tensor at Ewald
  parameter β (`--dipole-beta`).
- The k-space part runs on the same PME grid as the charges, with its own β, once per SCF
  product; the self term is 4β³/(3√π); the planar term (slab only) adds the dipoles' Σμ_z to the
  slab correction ([electrostatics](electrostatics.md)).
- The erf part is removed inside the cutoff, weighted by the APPLE&P-styled model's taper τ, and from the
  polarizable pairs the neighbor list excludes (31,520 on `md-input3`). Inside the taper start
  the total is the APPLE&P-styled model's tensor to round-off; across the taper it goes smoothly over to the full
  tensor; beyond the cutoff it is the bare tensor up to T_erfc(r ≥ rc).
- The force is the exact gradient of the dipole energy at fixed μ (closed form on the pairs,
  autodiff through the PME stencils).

Deep in a uniformly polarized cubic-lattice slab the full sum gives the Lorentz field
−(8π/3)P; the APPLE&P-styled model's 12 Å sphere gives exactly 0, and the APPLE&P-styled model + T_LR restores −(8π/3)P
([GOMD_DOCUMENTATION.md §4.33](../GOMD_DOCUMENTATION.md)).

### When it is on

| `--dipole-lr` | Effect |
|---|---|
| `auto` (default) | **on** for polarizable runs with electrodes in a slab box (`--electrode-*` and `--slab-height`); **off** in bulk, with electrodes in a periodic box, and with `--reference-parity` |
| `on` | on; needs PME (the default; not `--kspace explicit`) |
| `off` | the APPLE&P-styled model alone, bit-identical to the code before the term existed |

Requirements when on (the driver stops otherwise): PME (the default `--kspace auto` or `pme`), `--scf-solver pcg`, no reaction
field (arf = 0), and no polarizable electrode atoms. In a slab with `auto`, asking for
`--kspace explicit` or `--scf-solver jacobi` therefore stops with an error; add
`--dipole-lr off` to run them.

Two models are kept on purpose, because bulk and EDL are distinct systems: the APPLE&P-styled model as validated
(real-space dipole–dipole) is the bulk default, the APPLE&P-styled model + full dipole Ewald the electrode default.
On bulk `md-input` switching the term on changes E_pol by +2.37 kcal/mol (0.034 %), the
polarization forces by 1.1 % rms and the dipoles by 1.5 % rms, which is why it stays off there
([GOMD_DOCUMENTATION.md §4.35](../GOMD_DOCUMENTATION.md)).

### β and accuracy

`--dipole-beta` (default **0.30 Å⁻¹**) balances two errors on the default 1 Å / order-6 PME grid
(`md-input3`): the remainder beyond the 12 Å cutoff (about 1e-6 of the dipole field at 0.30, 1e-8
at 0.35) and the PME error of the dipole pass (about 1.5e-5 of the dipole field at 0.30, 7e-5 at
0.35). PME error of T_LR alone, 300 random dipoles on `md-input3`
([GOMD_DOCUMENTATION.md §4.34](../GOMD_DOCUMENTATION.md)):

| β (Å⁻¹), grid, order | field, rel rms | force, rel rms |
|---|---|---|
| 0.35, 1.0 Å, 6 | 1.2e-3 | 2.7e-2 |
| 0.35, 0.7 Å, 6 | 1.5e-4 | 4.5e-3 |
| 0.35, 1.0 Å, 8 | 9.8e-5 | 2.2e-3 |
| **0.30, 1.0 Å, 6** | **2.9e-4** | **6.4e-3** |
| 0.25, 1.0 Å, 6 | 5.5e-5 | 1.3e-3 |

T_LR is a small part of the whole dipole field, and the forces are exact gradients of the PME
energy, so energy conservation does not depend on this error.

### Tolerance and cost

The long-range coupling makes the forces more sensitive to where the SCF stops. NVE at 2 V on
`md-input3`, 1 ps from the same state (RTX 5070 Laptop GPU;
[GOMD_DOCUMENTATION.md §4.36](../GOMD_DOCUMENTATION.md)):

| tolpol | TE slope, kcal/mol/ps | SCF products per step | ms/step |
|---|---|---|---|
| 1e-9 | +2.42 | 2.37 | 88.5 |
| **1e-10** (automatic) | **+0.04** | 3.00 | 94.3 |
| 1e-11 | +0.04 | 3.47 | 99.3 |
| 1e-12 | −0.02 | 4.00 | 105 |

For comparison, the APPLE&P-styled model alone at 1e-9 drifts +0.3 kcal/mol/ps. At production settings on `md-input3` (polarizable,
constant potential, NVT, dispersion correction, lone-pair damping, 0.5 fs) the step costs
**94.8 ms with the term against 69.5 ms without, +36 %**: 52.7 instead of 38.6 hours per ns on the
RTX 5070 laptop. About 6 ms of the 25 ms difference is the tighter tolerance. The Colab L4 has not
been measured with the term on.

### What it changes

On `md-input3` at 0 V, starting from the same state ([GOMD_DOCUMENTATION.md §4.36,
§4.37](../GOMD_DOCUMENTATION.md)):

| | the APPLE&P-styled model alone | + full dipole Ewald |
|---|---|---|
| lower electrode charge, 13–23 ps (e) | −0.73 ± 0.13, growing | −0.06 ± 0.03 |
| lower electrode charge, 243–253 ps (e) | −2.73 | −0.22 |
| field the bulk dipoles feel, Σμ_z/Σα (V/Å) | −0.69 (total field +0.016) | +0.006 (total field +0.003) |

The bulk fields are 60–150 Å means over different windows (the APPLE&P-styled model alone 3–175 ps, the term on
13–23 ps).

- With the term on, the electrode charge and the electrolyte's dipole moment no longer grow
  together, and the bulk dipoles feel the macroscopic field.
- At 2 V the Poisson potential drop is 1.9998 V for 2 V applied; leaving the dipoles out of the
  charge density gives 3.92 V, so the electronic screening is a factor of about 2 (ε∞ ≈ 2)
  ([GOMD_DOCUMENTATION.md §4.35](../GOMD_DOCUMENTATION.md)).
- Analysis tools for these checks (`gomd.tools.edl_check`, `gomd.tools.felt_field`) are described
  in [analysis tools](analysis-tools.md).

## Outputs

Polarization adds to the log ([MD engine](md-engine.md#log)):

- setup lines: `lone-pair fields on the induced dipoles: Thole-damped (c = 2.5/alpha ...)`,
  `induced dipole-dipole: APPLE&P, real space only` or `... + full dipole Ewald (k-space on the PME
  grid, beta 0.3 1/A, self, planar; ...)`, and
  `polarization: ENABLED (full induced-dipole SCF each step, pcg solver, predict start, tolpol ...,
  max 50 iterations; with k-space charge-dipole force)`;
- `Initial polarizable PE: ... (SCF: N T.mu products, E_pol ...)`;
- the `scf_it` column: mean T·μ products per step over the print interval. A jump in it explains
  a step in PE when tolpol is loose;
- the closing line `# SCF: X T.mu products per step on average`.

In electrode runs the induced μ_z enters the Poisson profile ([constant potential](constant-potential.md)).

## Validation and limits

- Against the reference: charge field 1.4e-15, dipoles 2.8e-15, E_pol 1.2e-11, induced forces
  8.0e-9 (relative; [GOMD_DOCUMENTATION.md §5](../GOMD_DOCUMENTATION.md)). These are the
  `--pol-precision fp64` path.
- The default `--pol-precision mixed` against fp64 on `md-input`, tolpol 1e-12, lone-pair damping
  on (self-test): forces 9.5e-7 and dipoles 3.7e-7 of their largest value, E_pol 8e-6 kcal/mol.
  Term by term (`gomd/tests/bench_pol_mixed.py`): real-space field 3e-6 max / 3e-7 rms, one T·μ
  product 7e-7 / 2e-7, the induced-force pair term 4e-7 / 3e-7 (relative)
  ([MD engine](md-engine.md#precision)).
- Induced forces against −dE_pol/dx by finite differences: 8.5e-4 relative, limited by the
  tabulated erfc of the reference (4.7e-4 with the long-range term on;
  `gomd/tests/check_polforce_fd.py`).
- With the long-range term and constant potential at 2 V, forces equal −dW/dx with charges and
  dipoles re-solved to 1.1e-5 relative (`gomd/tests/check_cpm_pol.py`).
- `md-input` has a hard dipole–dipole cutoff (taper start beyond the cutoff), so each pair crossing
  12 Å makes E_pol jump by about 1e-4 kcal/mol: an NVE noise floor of about 0.38 kcal/mol over 1 ps,
  with no systematic drift.
- Not supported with the long-range term: a reaction field, polarizable electrode atoms, the
  Jacobi solver, explicit-k Ewald.

## See also

- [MD engine](md-engine.md): the driver, the log, the full option list
- [Electrostatics](electrostatics.md): the k-space passes the field and the dipole term use
- [Constant potential](constant-potential.md): the coupled solve of electrode charges and dipoles
- [Testing and performance](testing-and-performance.md): `gomd.selftest` SCF checks, timings
- History: [GOMD_DOCUMENTATION.md §4.11–4.14 (solvers, field, forces), §4.31 (lone-pair
  damping), §4.32–4.38 (long-range dipole term), §6](../GOMD_DOCUMENTATION.md)
