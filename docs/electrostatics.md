# Electrostatics

GOMD computes the Coulomb interactions of the APPLE&P-styled force field with an Ewald sum: a short-range
real-space part inside the 12 Å cutoff and a long-range reciprocal-space (k-space) part. The
k-space part has two methods, smooth particle-mesh Ewald (PME, the default) and the explicit-k
sum of the reference code (`--kspace explicit`), and a slab mode for electrode
cells that turns the 3D sum into a 2D one. This page explains each piece, when it is used, its
options, and the accuracy recorded for each setting.

## Quick start

Run from the project root. On the Windows laptop the same arguments go through
`tools/wsl_run.sh -m gomd.main_scan ...` (see [getting started](getting-started.md)).

```bash
# bulk: smooth PME, 1 A grid, order 6 (the default)
python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg \
    --polarizable --tolpol 1e-8 --steps 200 --out md-output/bulk_pme.out

# bulk with the reference's explicit-k sum (k-limits of mdrun.params) instead
python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg \
    --polarizable --tolpol 1e-8 --kspace explicit --steps 200 --out md-output/bulk_ewald.out

# electrode slab: 205 A box, 2D Ewald (PME + planar term), chosen automatically
python -m gomd.main_scan --input-dir ./md-input3 --ref-dir ./pkg --polarizable \
    --electrode-lower first:1792 --electrode-upper last:1792 --slab-height 205 \
    --steps 200 --out md-output/slab.out
```

The log states the method in one line, for example
`k-space: alpha 0.23, SPME grid 36x36x216 (spacing 0.94/0.95/0.95 A), order 6; 2D Ewald (3D sum in
the slab box + planar dipole term)`.

## How it works

The Ewald sum splits each charge's interaction with a Gaussian of width set by α (the Ewald
splitting parameter, `Alpha` in `mdrun.params`, 0.23 Å⁻¹ in both shipped systems):

    E_elec = E_real (erfc, r < rcut) + E_recip (k-space) − E_self + E_excl

- **Real space.** The erfc(αr)/r part is pre-tabulated by the reference setup together with the
  van der Waals terms, as quintic splines in r², and evaluated on the neighbor-list pairs inside
  rcut (12 Å) by the fp32 pair kernel ([MD engine](md-engine.md#precision)).
- **Self term** C α Σ qᵢ² / √π, a constant.
- **Exclusion correction.** Bonded (excluded) pairs have no real-space interaction, so the erf
  part the k-space sum puts between them is removed. It uses the reference's
  Abramowitz–Stegun erfc polynomial, so it matches the reference bit for bit.
- **Reciprocal space.** Explicit-k or PME, below. One k-space pass per step serves every user:
  the classical energy and force, the charge field that drives the induced-dipole SCF, and the
  k-space charge–dipole force ([polarization](polarization.md)).
- C = 332.08 kcal·Å/(mol·e²), the reference value (332.0716 gives a ~0.4 kcal/mol self-energy
  error).

## Choosing the k-space method

| `--kspace` | Method |
|---|---|
| `auto` (default) | smooth PME, in bulk and with electrodes; explicit-k with `--reference-parity`, or in a run without electrodes when `--kmax` is given |
| `explicit` | explicit-k Ewald with the `mdrun.params` k-limits (or `--kmax`) |
| `pme` | smooth PME |

- PME has been the bulk default since 2026-11-29: on `md-input` 1.0 Å / order 6 is faster
  (−29 % classical, −11 % polarizable) and about 1,000 times more accurate than the input's
  7/7/7 ([accuracy and cost](#accuracy-and-cost)). Until then explicit-k was the bulk default.
- Explicit-k is still fully supported: it is the reference code's k-space and matches it to
  round-off. In bulk it shifts the energies by its truncation error (on `md-input` E_recip
  −8.1 kcal/mol, E_pol +11.1).
- Constant potential (`--cpm-dv`) and the long-range dipole–dipole term (`--dipole-lr on`) need
  PME; the driver stops if they get explicit-k.
- `--reference-parity` picks explicit-k and refuses `--kspace pme`.

## Explicit-k Ewald

The reference's k-space sum, reproduced exactly.

- **k-vectors.** Half-space integer vectors (kx, ky, kz) inside the ellipsoid
  (kx/kx_max)² + (ky/ky_max)² + (kz/kz_max)² ≤ 1. The limits are `Maximum K Vector` in
  `mdrun.params` (7 7 7 in `md-input`: 709 vectors), overridden by `--kmax kx,ky,kz`.
- **Tables.** cos and sin of k·r for every site and k, built once per step and factorized per
  axis, so each site needs only (kx range + ky range + kz range) angles. Structure factors,
  field, energy, force and the charge–dipole gradient are matrix products on that table.
- **Cost** is O(N n_k) in time and memory. That limits it on large slabs: on `md-input3` in the
  205 Å slab a converged set (8/8/35, 4,645 vectors) keeps several 652 MB fp64 tables and does
  not fit an 8 GB GPU in a polarizable step.
- Matches the reference to 3e-14 (energy) and 4e-14 (forces); the shared pass equals the three
  separate passes and autodiff to 1e-14 relative ([GOMD_DOCUMENTATION.md §4.7,
  §4.7b](../GOMD_DOCUMENTATION.md)).

## Smooth PME

Smooth particle-mesh Ewald (Essmann et al., J. Chem. Phys. 103, 8577 (1995)) spreads the charges
on a grid with cardinal B-splines and does the k-space convolution with FFTs: O(N p³ + G log G)
time and O(N p³ + G) memory, for N sites, order p and G grid points.

- `--pme-spacing` (default **1.0 Å**) sets the largest grid spacing. Each grid size is the
  smallest integer ≥ L/spacing whose prime factors are 2, 3 and 5, so the actual spacing is a
  little finer; the log prints it.
- `--pme-order` (default **6**) is the B-spline order. Every grid size must be at least the
  order.
- The force is q E, exactly −∂E/∂x of the PME energy. The charge–dipole gradient is the autodiff
  of Σ μ·E through the same discrete pipeline, so it is exactly consistent with the field the SCF
  uses.
- The pass also returns the potential at every site and accepts new charges per call, which the
  constant-potential electrodes need. Gaussian electrode charges enter k-space as points; their
  width is an exact short-range real-space correction, −erfc(ηr)/r
  ([constant potential](constant-potential.md)).
- With the long-range dipole–dipole term, a second influence function with its own Ewald
  parameter (`--dipole-beta`) runs the dipoles through the same grid
  ([polarization](polarization.md#long-range-dipoledipole-term)).
- `--kmax` has no effect on PME. In a run without electrodes, giving it makes `--kspace auto` pick explicit-k.

## Slab (2D) Ewald

An electrode | electrolyte | electrode cell is periodic in x and y only. `--slab-height H`
(needs the electrodes) builds the slab box:

- The box becomes H tall in z, with the electrode stack in the middle and vacuum above and
  below. The vacuum must be at least rlist (rcut + skin), or the driver stops; the 2D sum needs
  much more (below). For `md-input3`, H = 205 Å gives a 128.2 Å stack and 76.8 Å of vacuum.
- The explicit-k limit kz is scaled with the box, ceil(kz × H / Lz) (7/7/16 becomes 7/7/25 on
  `md-input3`).
- The 3D sum in this taller box gets the **planar dipole correction** of Yeh and Berkowitz
  (EW3DC; Hu, JCTC 2014, eq 19):

      E_planar = 2π M_z² / V,   M_z = Σᵢ qᵢ zᵢ,   field −4π M_z / V along z

  It is added to the energy, to the charge field (so the classical force, the SCF field and the
  charge–dipole energy all carry it) and to the charge–dipole gradient. With the long-range
  dipole–dipole term on, the induced dipoles' Σμ_z enters it too; with it off, only the charges'
  M_z does (the APPLE&P-styled model has no k = 0 dipole–dipole term).
- This is the 2D Ewald sum done with the trapezoid rule in k_z. Its error falls as
  exp(−2π · gap / Lx), with the gap the vacuum thickness and Lx the lateral box length. On
  `md-input3` (Lx 33.8 Å, gap 76.8 Å) that is about exp(−14).
- z must be continuous across the stack: no atom wraps in z. The electrodes keep the electrolyte
  between them, so the slab layout guarantees it.
- `--no-planar-term` keeps the slab box but drops the correction (3D Ewald with tinfoil
  boundaries), for comparisons only; constant potential refuses it.

Validated against an exact 2D Ewald sum (numpy reference `gomd/forces/ewald2d_ref.py`,
`gomd/tests/check_ewald2d.py`; 184 sites in a 12 × 13 Å cell): the exact sum is independent of α
to 2e-15, and the 3D sum + planar term converges to it as the gap grows
([GOMD_DOCUMENTATION.md §4.24](../GOMD_DOCUMENTATION.md)):

| vacuum gap | 18 Å | 24 Å | 36 Å | 48 Å |
|---|---|---|---|---|
| max force error | 5e-7 | 3e-8 | 7e-11 | 2e-13 |

Without the planar term the error stays at 6e-2.

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--kspace auto\|explicit\|pme` | `auto` | k-space method (table above) |
| `--kmax kx,ky,kz` | `mdrun.params`, kz scaled with `--slab-height` | explicit-k limits, three positive integers; without electrodes it makes `auto` pick explicit-k |
| `--pme-spacing` | 1.0 Å | largest PME grid spacing; sizes rounded up to 2ᵃ3ᵇ5ᶜ |
| `--pme-order` | 6 | PME B-spline order |
| `--slab-height` | none (periodic input box) | slab box height in z, Å; turns on the planar term; needs the electrodes |
| `--no-planar-term` | off | slab box without the planar term (comparisons only) |
| `--dipole-beta` | 0.30 Å⁻¹ | Ewald parameter of the dipole k-space pass ([polarization](polarization.md)) |

Set in `mdrun.params`, not on the command line: the cutoff (`Cutoff Radius`, 12 Å), the Ewald
α (`Alpha`) and the default k-limits (`Maximum K Vector`). The k-limits a run used are written
into its restart directory's `mdrun.params`, so a continued slab run keeps the scaled kz (read
back with the input's kz, the 205 Å slab started 9.2 kcal/mol off;
[GOMD_DOCUMENTATION.md §4.21](../GOMD_DOCUMENTATION.md)).

## Accuracy and cost

**PME against converged explicit-k** (`gomd/tests/check_pme.py`, 300 random charges, slab and
bulk): at 0.5 Å / order 8 they agree to 4e-9 (energy) and 5e-10 (field), and the error falls
steadily with spacing and order. Force = −∇E to 8e-14. On `md-input`, PME 1.0 Å / order 8 equals
explicit-k 14/14/14 to 3e-7 (self-test check 8b).

**The `md-input3` slab** (205 Å box, α 0.23, against explicit-k 11/11/66; GPU time of one pass with
energy, force and the charge–dipole gradient on the RTX 5070 Laptop GPU;
[GOMD_DOCUMENTATION.md §4.24, §4.25](../GOMD_DOCUMENTATION.md)):

| k-space | force error rms / max (kcal/mol/Å) | electrode potential error rms / max | GPU pass |
|---|---|---|---|
| explicit 7/7/25 (input, scaled) | 0.035 / 0.40 | 3.4 / 10.6 mV | 20–40 ms |
| explicit 8/8/35 | 0.0022 / 0.036 | 0.18 / 0.60 mV | 70–84 ms |
| explicit 9/9/45 | 0.0001 / 0.0015 | 0.004 / 0.015 mV | does not fit 8 GB |
| PME 2.0 Å, order 6 (18×18×108) | 0.0009 / 0.021 | 0.014 / 0.077 mV | 2.7 ms |
| PME 1.5 Å, order 6 (24×24×144) | 0.0001 / 0.0026 | 0.002 / 0.016 mV | 2.9 ms |
| **PME 1.0 Å, order 6 (36×36×216), default** | **< 1e-4 / 0.0002** | **0.0001 / 0.0008 mV** | **3.5 ms** |
| PME 1.0 Å, order 8 | < 1e-4 / < 1e-4 | ~0 | 5.6 ms |

- For scale: the real-space cutoff error at α 0.23 and 12 Å is roughly 0.005 kcal/mol/Å
  (Kolafa–Perram estimate; erfc(α r_c) = 9.5e-5). The default PME grid is well below it; with
  explicit-k, 8/8/35 is the balanced choice (`--kmax 8,8,35`), if memory allows.
- Whole MD step, `md-input3` polarizable NVE with fixed electrode charges: 44 ms/step with PME
  against 57–67 with explicit 7/7/25 ([GOMD_DOCUMENTATION.md §7](../GOMD_DOCUMENTATION.md)).
- Bulk `md-input`, polarizable, 2026-11-18: about even, 22.5–24.4 ms/step with PME against 21.7
  with explicit-k (one standalone pass 2.6 against 3.6 ms). The laptop GPU switches between two
  clock states, so compare timings only within a run or in alternating runs.
- **Bulk `md-input` re-timed 2026-11-29**, after the fp32 pair kernels made the rest of the step
  cheaper (equilibrated 296 K restarts, NVT, two alternated rounds; errors from
  `gomd/tests/kspace_bulk.py` against PME 0.5 Å / order 8, induced dipoles converged to 1e-12):

  | k-space | E_recip error | E_pol error | force error, rms / max | classical | polarizable |
  |---|---|---|---|---|---|
  | explicit 7/7/7, 709 vectors (bulk default) | −8.07 | +11.15 | 0.015 / 0.144 | 5.1, 5.1 | 14.9, 15.0 |
  | explicit 9/9/9, 1,535 vectors | −0.45 | +0.51 | 0.0013 / 0.011 | | |
  | **PME 1.0 Å, order 6 (48³)** | −0.0009 | +0.0012 | < 5e-5 / 1e-4 | **3.6, 3.6** | **13.3, 13.2** |
  | PME 1.5 Å, order 6 (32³) | −0.014 | +0.021 | 1e-4 / 9e-4 | 3.5, 3.6 | 14.2, 12.9 |
  | PME 1.5 Å, order 8 (32³) | −0.0009 | +0.0014 | < 5e-5 / 1e-4 | 3.7, 3.7 | 17.1, 14.8 |
  | PME 2.0 Å, order 8 (24³) | −0.025 | +0.027 | 1e-4 / 0.0013 | 3.7, 3.7 | 15.7, 14.2 |

  Energies in kcal/mol, forces in kcal/mol/Å, step times in ms/step. The force error is that of
  the k-space plus the induced force, so of the whole force: the real-space terms do not depend
  on the k-space setting.
  - Explicit 7/7/7 truncates the sum where exp(−k²/4α²) is still 0.01. Its force error is three
    times the real-space cutoff error above; the field at the sites is off by 2.5 % rms, the
    dipoles by 0.17 % rms.
  - PME 1.0 Å / order 6 is about 1,000 times closer to converged and faster: −29 % classical,
    −11 % polarizable (20,000-step NVE: 13.16 against 14.88 ms/step). The coarser grids at order
    8 are as accurate but not faster in the whole step.
  - NVE drift over 10 ps with PME: polarizable at 0.5 fs +0.97 kcal/mol/ps (1.0 Å / order 6) and
    +0.30 (1.5 Å / order 8), against +1.11 with explicit k; classical at 1 fs −0.109 (1.5 Å /
    order 8) against −0.133.
  - On that basis PME 1.0 Å / order 6 became the bulk default the same day (`--kspace explicit`
    keeps the explicit-k sum; [GOMD_DOCUMENTATION.md §4.46, §4.47](../GOMD_DOCUMENTATION.md)).
- `gomd/tests/kspace_convergence.py` produces these tables for other settings (one setting per
  process with `--cache`: the WSL VM has 7 GB of RAM).

## Validation and limits

- Explicit-k, self-energy and exclusion correction reproduce the reference to 3e-14, 5e-10 and
  4e-12 (energy) ([GOMD_DOCUMENTATION.md §5](../GOMD_DOCUMENTATION.md)).
- The slab sum matches the exact 2D Ewald sum; the GPU pass equals the numpy reference to
  2e-13 kcal/mol/Å.
- NVE in the slab with PME (polarizable, 200 fs): TE within ±1 kcal/mol.
- Orthorhombic boxes only. The real-space sum uses the minimum image in all three directions,
  which is why the slab vacuum must be at least rlist.
- Bulk runs have a pressure and NPT with either the explicit-k sum or PME
  ([MD engine](md-engine.md#pressure)). In NPT the PME grid sizes stay fixed while the box
  changes; the influence function and the grid scaling follow the box. Slab runs have no
  virial and stay at fixed volume.
- The explicit-k sum at the input's k-limits (7/7/7 on `md-input`, α = 0.23) is not fully
  converged: on one `md-input` configuration its virial differs from PME's by 17 kcal/mol, 11 atm.

## See also

- [Polarization](polarization.md): the charge field, the k-space charge–dipole force, the
  long-range dipole–dipole term
- [Constant potential](constant-potential.md): electrode charges, Gaussian widths, the Poisson
  profile
- [MD engine](md-engine.md): the driver and the full option list
- [Testing and performance](testing-and-performance.md): `check_pme`, `check_ewald2d`, timings
- History: [GOMD_DOCUMENTATION.md §4.7, §4.7b (explicit-k, shared pass), §4.24 (slab), §4.25
  (PME)](../GOMD_DOCUMENTATION.md)
