# Analysis tools

Three command-line tools read the outputs of [constant-potential](constant-potential.md) runs:
- `merge_segments` joins the restart segments of one run and reports charges, capacitances and
  potential drops.
- `edl_check` follows a run, running or finished, in time blocks against a reference.
- `felt_field` asks which field the induced dipoles respond to.

A fourth, `npt_stats`, reads bulk [NPT](md-engine.md#npt) runs (below).

All three work on output prefixes: the `--out` path without `.out`, for example
`md-output/edl_lr_v2_seg001`. The profile sums behind the Poisson and density files can also be
read directly from Python.

Commands run from the project root. On the Windows laptop the same arguments go through
`tools/wsl_run.sh` (see [getting started](getting-started.md)). All three run in the GOMD
environment.

`edl_check` and `felt_field` also load the system through `pkg/` for the site charges and
polarizabilities. `edl_check` does this on the CPU (it sets `JAX_PLATFORMS=cpu` unless that is
already set), so it can run beside a GPU job. `felt_field` does not set it, so set
`JAX_PLATFORMS=cpu` yourself while a run holds the GPU.

## merge_segments

Joins the segments of one run (one voltage) and prints the electrode-charge statistics, the
capacitances and the Poisson drops.

```bash
python -m gomd.tools.merge_segments SEG1 SEG2 ... --out PREFIX \
    [--skip-ps T] [--blocks 5] [--temp 300] [--bulk-halfwidth 10] [--dcd]
```

| Argument | Default | Meaning |
|---|---|---|
| `SEG1 SEG2 ...` | | segment prefixes in time order (a trailing `.out` is accepted) |
| `--out PREFIX` | required | prefix of the merged files |
| `--skip-ps T` | 0 | statistics over charge rows with time ≥ T (run clock, ps); profiles from segments whose first sample is at or after T |
| `--blocks` | 5 | number of blocks for the block errors |
| `--temp` | 300 | temperature for the differential capacitance, K |
| `--bulk-halfwidth` | 10 | the bulk is the middle 2 × this of the gap, Å |
| `--dcd` | off | also join the trajectories |

Each segment needs `SEG_charges.csv` and `SEG_profiles.npz`; the driver's defaults
(`--charge-every 10 --poisson-every 10`) write both. `--dcd` also needs `SEG_traj.dcd` and
`SEG_traj.pdb`.

### What it joins

- **Each segment counts up to its last saved state:** the `t_last` of its `_profiles.npz`, which
  the driver writes at every restart and at the end.
  - Charge rows and DCD frames after it are dropped, with a message.
  - The reason: a segment whose session died was continued from that restart, so its later output
    is an abandoned branch.
- **Boundary duplicates** are dropped: a continuation's step-0 row has the same time as the
  previous segment's last row.
- The charge files must have the same columns.
- **Profiles** are the sum of the segments that have samples and whose first sample is at or after
  `--skip-ps` (to within one sample interval).
  - The other segments are listed as `left out`.
  - A segment's sums cannot be cut. So run equilibration and production as separate segments, or
    cut windows from snapshots ([below](#time-windows-from-snapshots)).
  - All summed segments must share the same z grid.
- **Trajectory** (`--dcd`): frames on the run clock, with no duplicates and no frames past each
  segment's saved state. The PDB is copied from the first segment.
- **A failed segment's profiles run past its restart.** A run that stops with exit code 2 (SCF
  cap, blow-up guard, list overflow) writes no restart, but still writes its profile files at the
  end, including the failed chunk. Leave such a segment's profiles out of a merge.

### Outputs

- `PREFIX_charges.csv`: rows on the run clock.
- `PREFIX_profiles.npz`: the summed accumulators.
- `PREFIX_poisson.csv` and `PREFIX_density.csv`.
- `PREFIX_traj.dcd` and `.pdb`, with `--dcd`.
- `PREFIX_summary.txt`: everything printed.

The CSV formats are those of a single run ([constant potential](constant-potential.md#outputs)).

### What it prints

- Per segment: the charge rows kept and their time range, and any rows dropped.
- Over t ≥ `--skip-ps`: for `Q_lower`, `Q_upper` and every layer, the mean, sd and block error (sd
  of the block means / √blocks).
- σ = (Q_upper − Q_lower)/2 / A in μC/cm² (1 e/Å² = 1602.18 μC/cm²), with its block error.
- The integral capacitance of the cell, σ/ΔV, with ΔV from the last row.
- The differential capacitance ⟨δQ²⟩/(k_B T A) from the variance of Q_upper (Scalfi et al.,
  JCP 153, 174704 (2020)), with an error from the per-block variances.
- From the summed profiles:
  - the drop between the electrode interiors, against the applied ΔV;
  - the drop of each electrode against the bulk;
  - the integral capacitance of each interface, σ/|drop|.

The drops are defined on ψ(z) of `PREFIX_poisson.csv`:

- ψ of an electrode is its mean over the electrode's interior: all layers but the one facing the
  electrolyte, ± 0.25 Å (or the only layer, if there is one).
- ψ_bulk is the mean over |z − z_mid| ≤ `--bulk-halfwidth`, with z_mid halfway between the two
  inner layers.
- `drop across the cell` = ψ_upper − ψ_lower, which should equal ΔV.
- `lower electrode` = ψ_lower − ψ_bulk and `upper` = ψ_upper − ψ_bulk. Each is positive when the
  electrode is above the bulk.

### Reading the numbers

This example is from a 1 ns 2 V run with the APPLE&P-styled model's real-space-only dipole–dipole interaction
(`md-output/edl_v2_equil_summary.txt`). That model overscreens in a slab, so these are not EDL
results; the example only shows the format:

```
charge statistics over t >= 1753 ps: 50001 rows (1753.000..2003.000 ps), dV +2.0000 V, electrode area 1157.0127 A^2, 5 blocks
  Q_lower      mean -4.05097 e  sd 0.06064  block error 0.01775
  ...
  q_lower_3    mean +0.22290 e  sd 0.00334  block error 0.00097
  q_lower_4    mean -4.26268 e  sd 0.06382  block error 0.01868
  ...
  sigma (upper - lower)/2 = +5.6096 +- 0.0174 uC/cm^2
  integral capacitance of the cell sigma/dV = 2.8048 +- 0.0087 uF/cm^2
  differential capacitance <dQ^2>/(k_B T A) = 0.1970 +- 0.0080 uF/cm^2 (T 300 K; <dQ^2> 3.677e-03 e^2)
profiles: md-output/edl_v2_seg001 left out (198001 samples from t = 1013.000 ps)
```

- **Screening pattern.** The layer facing the electrolyte (`q_lower_4`) carries more than the
  total, and the next layer carries a few percent of the opposite sign. This is the pattern of a
  metal screening the charge.
- **Charge at 0 V.** σ/ΔV counts all of the electrode charge as caused by ΔV. If the cell holds
  charge at 0 V (an asymmetric electrolyte does), subtract the 0 V run's σ:
  C = (σ_V − σ_0)/ΔV. For the run above that gives about 0.72 μF/cm² instead of 2.80.
- **Differential capacitance.** ⟨δQ²⟩/(k_B T A) is valid only when Q is stationary over the window.
  A drift inflates the variance.
- **`left out`.** This run was one segment whose profile average starts at 1013 ps, before
  `--skip-ps 1753`, so no profile was merged. Split equilibration from production, or use snapshot
  windows.
- **Block error.** It assumes the blocks are independent. With 5 blocks over a slowly relaxing
  double layer it can be optimistic; see [judging a plateau](#judging-a-plateau).

## edl_check

A progress check on an electrode run, running or finished, against a reference run from the same
start. The reference can be, for example, the same model without a fix, or the previous voltage.

```bash
python -m gomd.tools.edl_check PREFIX [--ref REF1,REF2] [--block 20] [--edl 10] \
    [--input-dir md-input3] [--ref-dir pkg] [--no-traj]
```

| Argument | Default | Meaning |
|---|---|---|
| `PREFIX` | | the run's output prefix |
| `--ref` | none | reference prefixes, comma-separated, in time order: segments of one run, with a later one winning where they overlap. A merged prefix works too. |
| `--block` | 20 | block length, ps, on the run clock |
| `--edl` | 10 | width of the layer next to each electrode, Å |
| `--input-dir` | `md-input3` | the system the run came from, for the site charges (any restart of the run works) |
| `--ref-dir` | `pkg` | the reference package |
| `--no-traj` | off | charges only: no system load, no trajectory |

It reads `PREFIX_charges.csv` and, when both exist, `PREFIX_traj.dcd` and `PREFIX_traj.pdb`. A DCD
that is still being written is read up to its last complete frame, so the tool works on a live
run. The inner-layer heights come from the header of the charges file. Without them, it falls back
to the `md-input3` values, 48.661 / 156.353 Å.

### What it prints

From the 2 V run `edl_lr_v2_seg001` (long-range dipole term on, ramp 263–273 ps), shortened:

```
md-output/edl_lr_v2_seg001: t 263.000..493.500 ps (46101 charge rows); electrode inner layers z 48.661 / 156.353 A; layers 10 A; blocks 20 ps
  block (ps)        Q_lower (e)      M_z (e A) run    net q near lower, upper (e) run
    263.0-283.0      -0.495        -36.3      +0.95  -0.21
    283.0-303.0      -0.608        -44.2      +1.08  -1.34
    ...
    483.0-493.5      -0.707        -59.1      +0.71  -0.65

  molecules with their centre within 10 A of the lower / upper electrode, block means
  block (ps)                   ZN           OTF           PYR          TFSI
    263.0-283.0      0.0/ 0.0    2.0/ 1.2    7.6/ 7.8    6.0/ 6.3
    ...

  run, second half (378.2..493.5 ps): Q_lower mean -0.7055 e, sd 0.0423; trend +0.21 +- 0.42 me/ps (5 sub-blocks)
```

The columns, per block (the last one may be partial). With `--ref`, the reference value follows
the run's after a `/`.

- **Q_lower** (e): the block mean from the charges file.
- **M_z** (e·Å): the dipole of the electrolyte's permanent charges about the mid-plane between the
  inner layers. Lone pairs are included; induced dipoles are not.
- **net q near lower, upper** (e): the permanent charge of the mobile sites within `--edl` Å of
  each inner layer, by site z.
- **Ion counts**: for each residue name in the PDB except GRA (electrode) and DME (solvent), the
  number of molecules whose centre is within `--edl` Å of the lower / upper electrode. The centre
  is the mean z of the molecule's sites, lone pairs included. (The density CSV uses the centre of
  mass instead.)

Then two summary lines:

- **Second-half trend**: a linear fit of 5 sub-block means of Q_lower over the second half of the
  run, with the error from the fit residuals, in me/ps (= e/ns). It needs at least 50 charge rows
  in that half.
- With `--ref`: the reference's Q_lower mean over the run's time span, and the mean of its last
  200 rows in that span.

### Reading the numbers

- **Q_lower** should level off at fixed ΔV.
  - On `md-input3` at 0 V with the long-range term, the 10 ps block means were −0.19 to −0.23 e
    from 133 ps on.
  - The real-space-only model fell from −1.1 to −2.75 e over the same times.
  - That gap between the run and the reference is what confirmed the fix.
- **M_z** moves with Q. If Q and M_z grow together, the electrolyte is separating charge across the
  cell (the slab artifact of the real-space-only model). When both are flat, the bulk is stable.
- **Net charge near an electrode** is the double layer's counter-charge, usually opposite in sign
  to that electrode's charge. It swings by about ±1 e between blocks as single ions cross the layer
  boundary, so read its trend, not single blocks.
- **Ion counts** change in steps of one molecule. A lasting step marks an ion entering or leaving
  the layer; at 0 V, one OTf⁻ joined the upper layer at about 195 ps. Slow drifts here can outlast
  a flat Q.
- **The second-half trend** is coarse.
  - Its resolution is ±0.4–0.6 me/ps over 100–200 ps on `md-input3`, and it does not correct for
    autocorrelation.
  - In the example above it passed (+0.21 ± 0.42 me/ps) while the charge was still creeping at
    about −0.5 e/ns.
  - Use it as a quick look, and judge the plateau [as below](#judging-a-plateau).

## felt_field

Which field do the induced dipoles respond to? For a polarizable electrode run, it compares, slab
by slab across the bulk, the field the dipoles feel with the Poisson fields.

```bash
python -m gomd.tools.felt_field PREFIX [--input-dir md-input3] [--ref-dir pkg] \
    [--zmin 60] [--zmax 150] [--slab 5]
```

| Argument | Default | Meaning |
|---|---|---|
| `PREFIX` | | a prefix with `PREFIX_profiles.npz` and `PREFIX_poisson.csv` from the same sums (a run, a merge, or a window) |
| `--input-dir` | `md-input3` | the system, for the polarizability of each site type |
| `--ref-dir` | `pkg` | the reference package |
| `--zmin`, `--zmax` | 60, 150 | the bulk range, Å: the middle of the `md-input3` gap, whose inner layers are at 48.7 and 156.4 Å |
| `--slab` | 5 | slab width, Å |

### What it prints

Per slab, in V/Å:

| Column | Meaning |
|---|---|
| `E_felt` | Σμ_z / Σα: the mean field the dipoles feel (μ = α E_local), from the accumulated μ_z and the per-type site counts |
| `E_tot` | the total laterally averaged (Poisson) field |
| `E_free` | the field of the electrode and permanent charges alone |
| `P/eps0` | the polarization from the bound charge, P_z/ε₀; E_tot = E_free − P/ε₀ |
| `E_tot+P/(3eps0)` | the Lorentz local field: what E_felt should be with correct electrostatics |

Then, over `--zmin`–`--zmax`:

- the four mean fields;
- `P/eps0 / E_free`, the screening ratio. Since E_tot = E_free − P/ε₀, ε∞ = 1 / (1 − ratio). For
  ε∞ ≈ 2 the ratio is about 0.5.
- χ′ = 4πΣα/V, the polarizability density (0.73–0.74 on `md-input3`);
- the near-field factor, (E_felt − E_free) / (P/ε₀): the share of their own polarization that the
  dipoles feel;
- `with the depolarization field: P/eps0 = chi' E_free / (1 + chi' (1 - near))`: the ratio, and
  its ε∞, that the measured near field would give if the depolarization field −P/ε₀ were added.

### What to expect

| | `--dipole-lr off` (APPLE&P-styled, real-space dipole–dipole) | `--dipole-lr on` (the slab default) |
|---|---|---|
| E_felt against E_tot | far apart: −1.32 (0 V) and −1.55 V/Å (2 V), against +0.03 and +0.02 | close: +0.006 against +0.003 (0 V, 13–23 ps); −0.009 against −0.016 (2 V, 273–493 ps) |
| P/eps0 / E_free | about 1.03: the bound charge cancels the free charge, leaving no net screening field | about 0.5 for ε∞ ≈ 2; 0.29 measured at 2 V, where the bulk field is only about 0.02 V/Å |
| near-field factor | about +0.38: the dipoles miss their depolarization field | negative (the continuum value is −2/3), and noisy in a weak bulk field (−2.1 at 2 V) |
| last line | about 0.51 E_free (ε∞ ≈ 2.0): what the long-range term would give | counts the depolarization twice; ignore it and use 1 / (1 − ratio) |

- **Sources.** The off column is from the 1 ns runs at 0 and 2 V. The on column is from 20 ps at
  0 V and from the 2 V run (see
  [GOMD_DOCUMENTATION.md §4.32, §4.36 and §4.38](../GOMD_DOCUMENTATION.md)).
- **At 0 V with the term on,** there is no bulk field to screen, so the ratios are ratios of
  noise.
- **Even at 2 V,** the bulk field is small and single slabs swing by ±0.1 V/Å. So ε∞ from the
  ratio is poorly determined: about 1.4 for 273–493 ps.
- **The controlled check stands.** With the term on, the Poisson drop of a 2 V configuration is
  1.9998 V, and 3.92 V with the dipoles left out of ρ, so ε∞ ≈ 2
  (`gomd/tests/check_cpm_pol.py --dipole-lr on`).

## Reading the profile sums

`<out>_profiles.npz` holds the raw accumulators of the Poisson and density profiles. They are
cumulative sums since the run's `--poisson-start`, rewritten at every restart write and at the end.

| Key | Shape | Content |
|---|---|---|
| `q` | (nbin,) | point charge per z bin, summed over samples (e) |
| `p` | (nbin,) | induced μ_z per bin (e·Å; zeros for classical runs) |
| `qe` | (n_e,) | charge of each electrode site (e) |
| `n` | () | number of samples |
| `nt` | (ntype, nbin) | site counts per force-field type label |
| `ns` | (nspecies, nbin) | molecular centre-of-mass counts per species |
| `meta_dz`, `meta_nbin`, `meta_area` | | bin width (Å), bin count, Lx·Ly (Å²) |
| `meta_eta`, `meta_ze` | | the electrode Gaussian η (Å⁻¹) and the electrode sites' z |
| `meta_lower_layers_z`, `meta_upper_layers_z` | | electrode layer heights |
| `meta_t_first`, `meta_t_last`, `meta_every`, `meta_dt_fs` | | the sampled window on the run clock, and the sampling interval |
| `meta_dv`, `meta_polarizable` | | the applied ΔV, and whether μ_z was accumulated |
| `meta_species`, `meta_group_labels` | | row names of `ns` and `nt` |

Bin k covers z = [k, k+1)·dz from the bottom of the box. Charges, dipoles and counts are assigned
linearly to the two nearest bin centres (cloud-in-cell).

Functions:

- `gomd.profiles_io.load_sums(paths)` sums the files of several segments (same grid) and returns
  `(sums, meta)`, with the time window spanning all of them.
- `gomd.profiles_io.write_profiles(prefix, sums, meta, bulk_halfwidth=10.0)` writes
  `prefix_poisson.csv` and `prefix_density.csv`. It returns a dict with `samples`, `drop_cell`,
  `drop_lower`, `drop_upper` and `psi_bulk`, plus the grid and potential (`zc`, `psi`).
- `gomd.profiles_io.save_sums(path, sums, meta)` writes an `.npz` in the same format. It imports
  JAX.
- `gomd.poisson.profile_binned(dz, qsum, musum, zg, qg, area, eta)` turns averaged sums into
  `(zc, rho, E, psi, parts)`, with the mobile, electrode and bound densities in `parts`.
- `gomd.poisson.profile(z, q, area, gauss=mask, eta=1.979, mu_z=None)` gives the same profile for a
  single configuration (heights, charges, a mask of the Gaussian sites, optional μ_z).

The field E is in e/Å² (Gaussian units, 4π∫ρ dz); multiply it by 332.08 / 23.0605 = 14.40 to get
V/Å. ψ is in model volts, with ψ = 0 at z = 0.

```python
from gomd.profiles_io import load_sums
from gomd.poisson import profile_binned

sums, meta = load_sums(['md-output/edl_lr_v2_seg001_profiles.npz'])
n = sums['n']
zc, rho, E, psi, parts = profile_binned(float(meta['dz']), sums['q'] / n, sums['p'] / n,
                                        meta['ze'], sums['qe'] / n, float(meta['area']),
                                        eta=float(meta['eta']))
```

### Time windows from snapshots

Because the sums are cumulative, the difference of two copies of one run's `_profiles.npz` is the
profile of the window between them. The driver does not keep old copies. Copy the file after each
restart write; a small loop that runs `cp` on the file whenever its modification time changes is
enough. Then, with the two copies (the file names below are examples):

```python
from gomd.profiles_io import load_sums, save_sums, write_profiles

a, meta_a = load_sums(['snaps/profiles_t373.npz'])    # sums up to t = 373 ps
b, meta_b = load_sums(['snaps/profiles_t473.npz'])    # sums up to t = 473 ps
win = {k: b[k] - a[k] for k in b}                     # samples in 373..473 ps
meta = {k: v for k, v in meta_b.items() if k != 'n_files'}
meta['t_first'] = float(meta_a['t_last'])
save_sums('md-output/v2_373_473_profiles.npz', win, meta)   # for felt_field
res = write_profiles('md-output/v2_373_473', win, meta)
print(res['samples'], res['drop_cell'], res['drop_lower'], res['drop_upper'])
```

This is how the 2 V run's potential in the middle of the gap was followed in 50–100 ps windows.
The drop ψ(117.5–127.5 Å) − ψ(67.5–77.5 Å) stayed at +1.23–1.28 V over 273–473 ps, so the bulk
still held a potential slope.

## Judging a plateau

`edl_check`'s second-half test is a quick look. To decide that Q has levelled off:
- Fit Q_lower over the whole period since the end of the ramp, using block means.
- Correct the error for the lag-1 autocorrelation of the residuals.
- Check that the answer is the same for several block lengths.

```python
import numpy as np

def read_q(prefix):
    rows = [l for l in open(prefix + '_charges.csv') if not l.startswith('#')]
    cols = rows[0].strip().split(',')
    a = np.array([[float(v) for v in l.split(',')] for l in rows[1:]])
    return a[:, cols.index('time_ps')], a[:, cols.index('Q_lower')]

t, q = read_q('md-output/edl_lr_v2_seg001')
t_start = 273.0                                    # end of the ramp on the run clock
for block in (10.0, 20.0, 40.0):                   # ps
    edges = np.arange(t_start, t[-1] + 1e-9, block)
    tc = np.array([t[(t >= lo) & (t < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])])
    qb = np.array([q[(t >= lo) & (t < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])])
    X = np.vstack([tc - tc.mean(), np.ones_like(tc)]).T
    coef, *_ = np.linalg.lstsq(X, qb, rcond=None)
    r = qb - X @ coef
    se = np.sqrt(r @ r / (len(qb) - 2) / np.sum((tc - tc.mean()) ** 2))
    rho = max(0.0, float(np.corrcoef(r[:-1], r[1:])[0, 1]))
    se *= np.sqrt((1 + rho) / (1 - rho))
    print(f"{block:g} ps blocks ({len(qb)}): trend {coef[0] * 1e3:+.2f} +- {se * 1e3:.2f} me/ps")
```

A fit of this kind over 273–493 ps of the 2 V run gave −0.46 ± 0.22, −0.48 ± 0.16 and
−0.40 ± 0.20 me/ps for 10, 20 and 40 ps blocks (`md-output/edl_lr_v2_seg001_analysis.txt`). That
is a creep of about −0.5 e/ns, which the second-half test did not resolve. Look at the potential
across the bulk as well: in an equilibrated cell, ψ is flat in the middle of the gap.

## docs_figures

Draws the figures in the README and these pages as SVG files, using numpy alone (no plotting
package is needed).

```bash
python -m gomd.tools.docs_figures [--which all|bulk|edl|mlip|checks] [--out docs/images] \
    [--ref-dir pkg] [--md-output md-output] [--bulk-input md-input] [--edl-input md-input3] \
    [--mlip-bulk md-input2/system.xyz] [--mlip-cluster md-input2/sphere_2000.xyz]
```

| `--which` | Writes | Needs |
|---|---|---|
| `bulk` | `system_bulk.svg`: `md-input` as ball and stick (the force field's bonds; lone pairs linked to their atoms), and one Li⁺ with its neighbours and induced dipoles (one PCG solve to 1e-10) | `md-input`, `pkg/`; about a minute on the CPU |
| `edl` | `system_edl.svg`: the `md-input3` input cell next to the slab box, with the added vacuum annotated | `md-input3`, and the last frame of `md-output/edl_lr_v2_seg001_traj.dcd` |
| `mlip` | `system_mlip.svg`: `system.xyz` and `sphere_2000.xyz` as ball and stick, with bonds inferred from distances (covalent radii × 1.2; molecules made whole across the periodic box) | `md-input2/` |
| `checks` | `edl_potential.svg`, `edl_charge.svg`, `edl_benchmark.svg` | the `_poisson.csv` and `_charges.csv` files of the 0 V and 2 V runs in `--md-output` |

The `checks` figures also print what they read off the profiles: the drop across the cell, the
drop at each electrode against the bulk, and the drop across the middle of the gap. The timing
chart uses the recorded values cited in its footer.

How the models are drawn:
- They are orthographic, with spheres and bond halves drawn back to front together, so a bond
  passes correctly in front of or behind its atoms.
- The sphere shading darkens with depth.
- The bulk and MLIP figures are ball and stick; the EDL figure is space-filling.
- Site radii are drawing sizes, not force-field radii.

## npt_stats

Statistics of a bulk [NPT](md-engine.md#npt) run from its `<out>_npt.csv` (one row per barostat
move). It runs on the host only (numpy), so it can run beside a GPU job.

```bash
# after the first 20 ps; with the log for the slope of H_npt and H_ext
python -m gomd.tools.npt_stats md-output/npt_npt.csv --discard 20 --log md-output/npt.out
# restart segments of one run, joined in time order
python -m gomd.tools.npt_stats md-output/npt_a_npt.csv md-output/npt_b_npt.csv --discard 20
```

| Argument | Default | Meaning |
|---|---|---|
| `CSV ...` | | `_npt.csv` files, joined in the order given |
| `--discard` | 0 | ps dropped from the start of the run clock (equilibration) |
| `--blocks` | 10 | number of blocks for the standard errors |
| `--T` | 296.15 | temperature for the compressibility, K |
| `--log` | none | the runs' `.out` logs, consecutive segments; fits the slopes of `H_npt` and `H_ext` |
| `--dt` | 0.5 | time step of the logs, fs |

It prints:
- ⟨P_int⟩ and ⟨V⟩ with standard errors from the block means, and the density;
- the integrated autocorrelation time of V, and the number of independent samples it implies;
- the compressibility from the volume fluctuations, β_T = ⟨δV²⟩ / (kT ⟨V⟩), in 1/atm, with a
  standard error from the block variances;
- with `--log`, the slope of `H_npt` (kcal/mol/ps). It must be as small as the `H_ext` slope
  of an NVT run. `H_ext` itself drifts in NPT.
- for semi-isotropic or anisotropic runs, each group's pressure (`P_xy`, `P_z`, ...), and,
  when the shape changed, the mean box lengths and how Lx/Lz and Ly/Lz moved.

Reading the numbers:
- ⟨P_int⟩ should equal the target pressure within its error. The instantaneous pressure swings
  by hundreds of atm, so it takes tens of ps to pin ⟨P⟩ to a few atm.
- β_T needs many independent volume samples: its relative error is about √(2/N_independent).
- β_T must not depend on `--tau-p` or `--compressibility`; those set only how fast V moves.

Example: the 250 ps classical `md-input` run at τ_p 0.5 ps, 1 atm
([MD engine](md-engine.md#npt)), with its first 20 ps dropped:

```
md-output/n2_cls_tp05_npt.csv: 46000 samples every 5 fs over 230.00 ps (t 51.505..281.500 ps; first 20 ps dropped)
  P_int      +11.22 +- 5.20 atm   (std 128.0; tau_int 179 fs)
  V         97369.62 +- 102.70 A^3  (std 689.29; tau_int 3.108 ps, 37 independent samples)
  density 1.25071 +- 0.00132 g/cm^3
  beta_T = <dV^2>/(kT <V>) = 0.0001209 +- 1.6e-05 1/atm  (T 296.15 K, 10 blocks)
  H_ext: slope -0.0692 kcal/mol/ps over 225.0 ps (range -244582.850..-244561.348)
  H_npt: slope -0.0387 kcal/mol/ps over 225.0 ps (range -244579.482..-244569.739)
```

- With 37 independent volume samples, the block errors are themselves uncertain by about
  √(2/37) ≈ 25 %.
- The error of ⟨P_int⟩ is better taken from `gomd/tests/check_npt_run.py`: the 1σ of the noise
  sum, 6.3 atm here.

## See also

- [Constant potential](constant-potential.md): the runs these tools read, the output formats and
  the production workflow
- [Polarization](polarization.md): the long-range dipole–dipole term that `felt_field` checks
- [Inputs and outputs](inputs-and-outputs.md): every output file
- History: [GOMD_DOCUMENTATION.md §4.30](../GOMD_DOCUMENTATION.md) (outputs and `merge_segments`),
  §4.32 (`felt_field` and the diagnosis it made), §4.37 (`edl_check` and the early-stop check),
  §4.38 (the 2 V branch)
