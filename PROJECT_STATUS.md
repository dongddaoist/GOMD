# GOMD — project status

_GOMD (GPU-accelerated Open MD): a from-scratch JAX/GPU engine for polarizable force
fields, inputs currently in the APPLE&P-styled format (example: LiFSI in F5DEE, 8,716 sites = 7,400 atoms + 1,316
lone-pair sites), now also graphite electrodes at constant potential
(`md-input3`, 17,544 sites). Platforms: an RTX 5070 Laptop GPU under local WSL
(`tools/wsl_run.sh`, env `gomd`) and Google Colab GPUs (`GOMD_colab.ipynb`);
the code still keeps to the Python 3.8 grammar of the older OSC Pitzer V100
environment. The reference
Python package in `pkg/` is the ground truth; each milestone is checked against
it, and where GOMD departs from it on purpose the difference is a switch
(`--reference-parity`)._

This file records what is DONE and what is OPEN so the project can be resumed
cold. Technical detail lives in `GOMD_DOCUMENTATION.md`.

---

## Roadmap

1. Efficient MD engine (classical + polarizable)  — DONE
2. Constant-potential EDL simulations             — task 3: P0–P5 done and validated
                                                    2026-11-18/19 (engine side);
                                                    open questions in OPEN 1b
3. ML replaces the polarization SCF               — not started (SCF seam is ready)
4. Full ML/MM                                     — MLIP provider DONE (UMA alongside the
                                                    PFF, or driving the dynamics);
                                                    hybrid regions not started

---

## DONE

| Milestone | Result |
|-----------|--------|
| M1 scaffold | pytree state, velocity Verlet (scaffold code since retired) |
| M2 classical engine | splined pair, bonded, explicit-k Ewald, Jacobi SHAKE, lone-pair sites; PE 6.7e-10, F 1.4e-10 vs reference |
| M3 polarization in the loop | field 1.4e-15, dipoles 2.8e-15, E_pol 1.2e-11, induced forces 8.0e-9; initial PE −3611.5363 vs −3611.5355 |
| M4 performance | on-device neighbor list, `lax.scan` loop, fp32 `segment_sum` pair kernel, PCG + predicted SCF start, PME |
| M5 ensembles + MLIP | NVT (Nose–Hoover chain) matching the reference; MLIP provider (UMA via fairchem, own process; validated on a Colab L4); PFF/MLIP comparison; Colab runner; `gomd.selftest` |
| M6 constant potential (P0–P3) | fixed electrodes, slab Ewald (EW3DC), PME, constant-potential charges, coupled to the induced dipoles; see OPEN 1b |
| Task 4 virial + NPT (N0–N2, 2026-11-27/28) | molecular virial (strain derivative at fixed dipoles), pressure, bulk dispersion tail; C-rescale NPT for bulk runs (EDL stays NVT); compressibility from ⟨δV²⟩ = dP/dV; see OPEN 2 |

Speed on the RTX 5070 Laptop GPU (2026-11-17 to 11-19; the GPU has two clock
states, so compare runs made back to back):

| System | Force field | ms/step |
|--------|-------------|---------|
| `md-input` (8,716 sites) | classical | **6.6** |
| `md-input` | polarizable, PCG + predict, tolpol 1e-8 | **21.6** (103 at the start of 2026-11-17) |
| `md-input3` (17,544 sites, slab, PME) | classical, constant potential 2 V | **15.7** |
| `md-input3` | polarizable, fixed electrode charges | **44** |
| `md-input3` | polarizable, constant potential 2 V | **64** (69 before P4) |

The old Fortran code ran `md-input3` at about 225 ms/step on 40 MPI ranks. The
V100 figures in earlier versions of this file (9.2 / 56 ms/step) were the
engine before 2026-11-16 and are kept only as history
(`GOMD_DOCUMENTATION.md` §7).

Key fixes along the way: the 800 ms/step was the ~4.5 s host neighbor build,
not the force kernels; SHAKE must constrain against the post-drift position;
the SCF field needed the 1-4 Q-μ fold-in (it was ~23% off); polarization forces
must mask skin pairs; the torsion force had two sign errors (fixed
2026-11-09); the SHAKE tolerance and the missing k-space charge–dipole force
(fixed 2026-11-16, see change log) were the remaining energy-conservation
errors.

---

## OPEN (priority order)

0. **Task 1 (2026-11-17): efficiency + ensemble validation.** The self-test
   passes locally, 12/12, including the two new SCF checks:
   - PCG = Jacobi: dipoles to 8.4e-13, in 17 vs 32 T·μ products;
   - warm start from a 1%-biased guess: PCG ends +0.0006 kcal/mol from
     converged after 3 products, Jacobi −0.19 after 4.

   Built in this task:
   - `gomd/profile_step.py` (Colab cell 10): per-phase GPU profile, stale
     neighbor-list check, Jacobi vs PCG SCF table.
   - PCG SCF solver (`--scf-solver pcg`, `--scf-guess predict`).
   - Neighbor-list drift trigger, overflow stop, missed-pair count.

   The first profile on the local RTX 5070 is in, and PCG + predict passed a
   2,000-step NVE check and is now the default (see the change log). Next,
   in this order:
   1. ~~A longer NVE run with PCG + predict, then make it the default.~~ Done.
   2. ~~A faster neighbor build.~~ Done: 186 → 16 ms; 60.5 → 46.2 ms/step.
   3. ~~A scatter-free or compacted pair layout.~~ Done: padding dropped +
      per-step rcut compaction; 46.2 → 27.8 ms/step.
   4. ~~One shared reciprocal-space pass.~~ Done and validated, but
      27.8 → 27.6 ms/step: XLA was already sharing the work.
      ~~Kernel-level trace of the fused step.~~ Done (`gomd/tests/trace_step.py`).
      ~~`pol_forces` erfc/exp~~ now from the reference tables: 27.6 → 21.6 ms/step.
      Remaining levers, from the trace:
      - merging the pair scatters, ~13 ms over ~10 passes;
      - fewer, larger k-space matmuls, ~4 ms.
   5. ~~Ensemble validation.~~ Done (see the change log):
      - NVE drift is negligible, and constrained-bond velocities are ~0.
      - The polarizable fluctuation has a dt-independent floor from the hard
        μ-μ cutoff in this input.
      - NVT gives T and canonical KE fluctuations exactly.
      - Induced forces = −∇E_pol.
      - Equipartition is pending an equilibrated configuration.
   6. ~~**Restart output.**~~ Done: `--restart-dir` / `--restart-every`
      write a ready-to-use input directory, and Colab cell 4 has
      `INPUT_DIR` / `RESTART_EVERY`. Next:
      - equilibrate in chained runs (ns scale), then repeat the
        equipartition test;
      - trajectory output is still missing.
   5. Ensemble validation: NVE timestep halving, NVT KE fluctuations and
      per-element temperatures, velocity along constrained bonds.

   Colab cell 10 on the L4 then gives the production numbers.
1. **Validate UMA on a Colab GPU** (task 2). Use `gomd.mlip_md` (Colab
   cell 11) on `md-input2/sphere_2000.xyz`; the 7,400-atom box does not fit
   a 40 GB A100. First run (2026-11-18, L4, `high-precision`; see the change
   log):
   - ~~runs, memory, ms per evaluation~~: fits the L4, 583 ms/step;
   - ~~energy resolution~~: ~1e-3 kcal/mol, not the fp32 step;
   - ~~forces vs the energy~~: consistent within that noise. The check is
     now a 4-point stencil at 0.01 Å, so the next run gives a clean number.

   - ~~first NVT~~: run (1 ps), and it exposed two driver issues:
     the thermostat ran in fp32 (H_ext drift) and chain 1 rang. Both are
     fixed (fp64; chain 3 by default), checked on the mock.

   - ~~NVT, fixed driver~~ (1 ps, chain 3, fp64): H_ext drift +2e-5
     kcal/mol/fs; T 295.0 K with sd 5.45 K, the canonical value being 5.40.
   - ~~restart continuity~~: across two hand-offs KE carries over exactly
     and PE to 4e-4 / 8e-4 kcal/mol. That is UMA's noise from one process to
     the next; positions are written with 12 decimals.

   - ~~NVE dt test~~: from the 296 K NVT restart, sd(TE) 0.0851 / 0.0214
     kcal/mol at 0.5 / 0.25 fs, a ratio of 3.98 (dt²); drift ≤ 2e-5
     kcal/mol/fs.

   **Task 2 validated on the cluster** (2026-11-18). The scorecard is in
   `GOMD_DOCUMENTATION.md` §5. Optional follow-ups:
   - `default` (TF32) vs `high-precision`: speed and energy noise;
   - omc vs omol;
   - the periodic 7,400-atom box. It needs more than 40 GB as run; the
     `lowmem` / `lowmem-fp64` settings, with activation checkpointing,
     are untested.
   - Notebook clean-up, with the Colab tab closed:
     - cell 5: its own `INSTALL_UMA` switch, VM cache by default, and a
       check that the checkpoint file is real;
     - cell 11: expose `--temp`, `--nhc-chain` and `--fd-h`.
1b. **Constant potential** (task 3, started 2026-11-18).
   The old Fortran constant-potential code is on a NAS that is currently
   disconnected. The design follows Siepmann & Sprik 1995 and Reed, Lanning
   & Madden 2007, with 2D Ewald per Hu 2014.

   **Requirements (user):**
   - fixed electrodes along z by default; the lower one negative, the upper
     one positive;
   - charge on the electrode sites;
   - a Poisson potential profile along z;
   - control over the rate of charge adjustment;
   - 2D Ewald instead of 3D;
   - polarization and constant potential must work together (in OpenMM the
     AMOEBA force could not be combined with a constant-potential setup).

   **Design:**
   - Gaussian charges on the electrode sites (η ≈ 1.979 Å⁻¹, to be tested).
   - Electrode charges q and induced dipoles μ minimize one energy.
     Forces are Hellmann–Feynman: −∂U/∂R at fixed q and μ.
   - q–μ couplings use one shared kernel in both directions, so the joint
     matrix stays symmetric.
   - Per step, q is eliminated with A⁻¹, inverted once (3,584 sites →
     103 MB), and the existing PCG runs on μ with (α⁻¹ − T) − C A⁻¹ Cᵀ.
   - Neutrality comes from a Lagrange multiplier.
   - 2D Ewald is computed as the trapezoid (EW3DC-equivalent) form in the
     existing explicit-k pass, plus the planar dipole term. It is validated
     against the exact pairwise 2D Ewald on small systems.
   - The Poisson profile includes the dipoles' bound charge. Its total drop
     must equal ΔV.

   **Phases:**
   - ~~P0 fixed electrodes~~: done, see the change log and doc §4.23.
   - ~~P1 slab electrostatics~~: done, see doc §4.24.
     - Planar dipole term on the GPU; exact 2D Ewald and trapezoid
       references with Gaussian charges.
     - k-space measured on `md-input3`: 7/7/25 gives 0.035 kcal/mol/Å force
       error and 3.4 mV rms on the electrode potentials; 8/8/35 gives 0.002
       and 0.2 mV. 8/8/35 needs more than the laptop's 8 GB (Colab, or a
       leaner k-space pass, P4).
     - The Gaussian sites are in the numpy references only. The GPU pass
       gets them in P2, with per-step electrode charges.
   - ~~P2 constant potential without polarization~~: done, doc §4.26.
     - Exact per-step solve with A⁻¹ built from the dynamics' own PME;
       `main_scan --cpm-dv`.
     - All 7 checks pass:
       - constant potential under the exact reference to 6e-9 V;
       - gauge invariance;
       - forces and Hellmann–Feynman forces;
       - capacitor within 0.32 %; image split within 0.1 %;
       - Poisson drop = ΔV within 0.16 %.
     - NVE at 2 V conserves U − Ψ·q + KE.
   - ~~P3: coupling with polarization~~: done, doc §4.27.
     - One energy in q and μ: q is eliminated exactly inside PCG on the
       dipoles, and C and Cᵀ are exact transposes (vjp).
     - Checks: coupled = alternating solve; the dipole equation holds against
       an independent field; forces = −dW/dx with re-solves (1e-5); Poisson
       drop with dipoles 2.0031 V at 2 V (1.9997 V since P4's linear bin
       assignment).
     - NVE at 2 V conserves energy, at about 69 ms/step (64 since P4).
   - ~~PME~~ (moved ahead of P2 at the user's request): done, doc §4.25.
     Smooth PME is the k-space with electrodes. At the 1.0 Å / order 6
     default the force error is <1e-4 kcal/mol/Å and the electrode potential
     error 0.1 µV, for 3.5 ms. The slab runs at 44 ms/step on the laptop.
   - P4: production features, doc §4.28 (2026-11-19):
     - ~~ΔV ramp~~ `--cpm-ramp PS`: Ψ = sΨ_full, s from 0 at step 0 to 1. The
       log adds the source's work W_psi = ∫Ψ_full·q ds and TE + W_psi, which
       stays conserved: on `md-input3` (classical, 2 V over 0.1 ps) TE falls
       6.7 kcal/mol, W_psi = 6.06, and TE + W_psi stays within ±0.8.
     - ~~charge output~~ `<out>_charges.csv` (`--charge-every`, 10): Q_lower,
       Q_upper and every layer's charge; the layer facing the electrolyte
       holds nearly all of it.
     - ~~Poisson tool~~ time-averaged in the scan (`--poisson-every`, 10;
       from the end of the ramp), `<out>_poisson.csv`, drop vs ΔV in the log.
       Charges are assigned to the bins linearly: nearest-bin assignment gave
       1.984 V at 2 V; linear gives 1.9998 V (polarizable, 61 samples).
     - ~~speed of the coupled solve~~: 69 → 64 ms/step (fixed charges: 44).
       The gain is the padded slots of the electrode–electrolyte pair list,
       which all scattered into atom 0. They are now dropped, and one Schur
       application costs 3.1 ms instead of 6.2. Restricting the PME
       part to the electrode sources and the polarizable targets is exact
       but changes MD speed by less than the noise. The remaining ~20 ms is
       ~3.6 Schur applications per step, the floor of an exact solve.
     - Checks: `gomd/tests/check_cpm_p4.py` 5/5; `check_cpm` 7/7 and
       `check_cpm_pol` 4/4 re-run; self-test 15/15.

   **Questions answered by the user (2026-11-19):**
   1. Charge update in the old code: **damped relaxation**: each step the
      charges move a fraction ("rate") of the way to the constant-potential
      solution, q ← q + rate·(q* − q). GOMD keeps the exact solve as the
      default and adds this as an option (P5).
   2. Frozen geometry flat by default; `--electrode-geometry snapshot` keeps
      the input.
   3. Slab dispersion tail correction: **add it** (P5). Correction found while
      reading the old code: `WMI-MD.f` has it (`surftrunc`, Janeček-type
      slab tail energy and missing-pair force per vdW type and z slice,
      3,600 slices, refreshed every `P2up` = 50 ps). It is on only with
      `lprofile`, the 4th flag of `mdrun.params` line 1, and run4-resize has
      it **off** (`.false. .true. .false. .false.`). So P5 makes it opt-in.
   4. 2D Ewald: the EW3DC form (3D sum in the slab box + planar term) is
      accepted.
   5. Bulk k-space default: **keep the explicit-k sum** (reference parity);
      PME stays available with `--kspace pme`.

   - ~~P5~~ (approved and done 2026-11-19, doc §4.29):
     - `--cpm-rate r`: damped charges, q ← q + r(q* − q).
       - The target is the constant-potential solution at the predicted
         dipoles. The dipoles are then solved at the fixed new charges.
       - The log adds dV_el (actual electrode potential difference), W_q
         (work of the updates) and `TE-W_q`.
       - The work term averages the electrodes' external potential over two
         steps, which also covers velocity Verlet's cross term. A first
         version without it drifted by 15–40 % of W_q.
       - With dipoles it needs tolpol 1e-12: at 1e-9 with a predicted start,
         TE − W_q drifts +1.4 kcal/mol per 1,000 steps, against +0.1 ± 0.2
         at 1e-12. The driver defaults to 1e-12 in this mode.
       - Not faster than the exact solve (69 vs 65 ms/step polarizable; the
         proposal's ~45 was wrong). It exists to reproduce the old scheme.
     - `--slab-dispersion`: Janeček/`surftrunc` tail energy, evaluated every
       step on a 0.05 Å grid by FFT, with its exact gradient as the force.
       - This changed from the proposal: `surftrunc` freezes the density
         for 50 ps and uses the missing-pair force, which is not the
         gradient of its energy.
       - Same energy (−397.6 kcal/mol on `md-input3`, +0.025 % vs
         `surftrunc`); forces differ by 1.4e-3 kcal/mol/Å rms.
       - +0.4 ms/step; energy conserved.
     - Checks: `gomd/tests/check_cpm_p5.py` 13/13.
   - **P6: production EDL runs, plan agreed with the user 2026-11-19:**
     - Choices (user): ΔV = 0, 1, 2 V; per voltage 1 ns equilibration +
       3 ns production; benchmark Colab first; no RESPA (single 0.5 fs
       step, as the old run: `Multiple3 1 1` = multimed, multibig).
     - Settings: `md-input3` (run4-resize), polarizable APPLE&P, NVT 300 K
       (mdrun.params thermostat), dt 0.5 fs, slab 205 Å, PME 1 Å / order 6,
       exact constant-potential solve (`--cpm-rate 1`), tolpol 1e-9,
       η 1.979 Å⁻¹, `--slab-dispersion` on (the user asked for it; the old
       run had it off), 10 ps ramp for 1 and 2 V.
     - Cost: 64 ms/step on the laptop ≈ 36 h per ns. 12 ns in all ≈ 18
       laptop-days serial. With the three voltages in parallel (Colab, or
       Colab + laptop), wall time is about 1.5 days (0 V equilibration)
       plus about 6 days.
     - **P6-0, prerequisites (engine and tools, before any production):**
       1. species density profiles: the time-averaged number density per
          atom type and per species (Zn²⁺, OTf⁻, Pyr14⁺, TFSI⁻, DME,
          lone-pair sites apart), accumulated in the scan like the Poisson
          profile, written to `<out>_density.csv`;
       2. trajectory output for PFF runs (`--traj-every`, binary frames of
          the mobile sites, e.g. every 1 ps ≈ 0.2 GB/ns), for Zn²⁺ solvation
          and orientation analysis later;
       3. segment-friendly output: the Poisson and density files carry raw
          sums and sample counts. The charge-file time continues from the
          restart's clock. Add `gomd/tools/merge_segments.py`, which joins
          the segments of one voltage (charges, Poisson, density) and
          reports mean Q, σ, ⟨δQ²⟩ and block errors;
       4. NVT with constant potential: a 20 ps polarizable NVT check at 2 V
          (T at 300 K, H_ext + W conserved). All constant-potential MD so
          far was NVE;
       5. Colab: a benchmark cell (1,000 steps of the production settings)
          and a production cell that chains restart segments
          (`GOMD_colab.ipynb`, edited only with the Colab tab closed).
       - Progress 2026-11-19: items 1–3 are written (`species.py`,
         `profiles_io.py`, `io/trajectory.py`, `tools/merge_segments.py`;
         doc §4.30). Check `gomd/tests/check_outputs_p6.py`. The Colab cell
         is drafted; it goes into the notebook when its tab is closed.
       - **Found:** in md-input3's `ff.dat` the type `Zn 1` has mass 55.845
         amu, which is iron's (Zn is 65.38). Equilibrium averages
         (charges, densities, Poisson profiles) do not depend on masses;
         Zn²⁺ dynamics do (velocities scale with 1/√m, about 8 %). The old
         runs used the same file. The species code names single-atom ions
         from the label and warns. `ff.dat` is unchanged: the user decides.
       - **Blow-up in the 20 ps NVT check (item 4), 2026-11-19:**
         - At 2 V (polarizable, dispersion on), segment A ran normally to
           about 10.8 ps (T ≈ 300 K, H_ext steady). Then the SCF hit its
           cap, the ether O1 of one DME (with its two lone pairs, 8 Å from
           the negative electrode) moved 53 Å in z in under 1 ps, and the
           thermostat froze the rest (T → 0, H_ext → 7e10).
         - The driver only warned. It wrote the broken restart and the
           second segment continued from it, so those NVT statistics are
           invalid.
         - The driver now stops with exit 2, without writing a restart,
           when the SCF hits `--scf-max-iter` (opt out:
           `--continue-on-scf-cap`) or a site moves more than the skin
           between builds.
         - The 1 ps frames before it show only routine contacts (H/Lp ···
           Lp at 1.25–1.5 Å; nearest Zn²⁺ 9 Å). Lone-pair sites have no
           repulsion against anything (APPLE&P: they are charge only). The
           run4-resize input is itself only 3 ps into the old run, so this
           force field has no record of long stable runs on this system.
         - **Diagnosed** (capture run, then a per-step rerun from its last
           good restart, which reproduced it at the same step):
           - a Zn²⁺ bound to a sulfonyl O of one TFSI⁻ (Zn–O 1.8 Å, in the
             bulk 24 Å from the electrode) pulls on that TFSI's nitrogen
             lone pair Lp2 (charge only, 1.4 Å from N, no repulsion);
           - S–N–S opens 108° → 147° over 60 steps, and Lp2 sweeps onto the
             Zn-bound O of its own molecule (1.21 → 0.68 → 0.16 Å);
           - the lone pair's field on the polarizable O is undamped: Thole
             c1 = 10⁶ whenever one site is non-polarizable, in GOMD, the
             Python reference and the Fortran alike. So the charge–induced-
             dipole attraction (−1/r² … −1/r⁴) has no floor and runs away
             (Lp2, N1 and O=2 accelerate e-fold per step);
           - it is a force-field instability, reproduced exactly, and not
             tied to the electrodes. Probes ruled out H→Lp, Zn→O=, Thole
             catastrophes between dipoles and degenerate lone-pair
             geometry.
         - **Fix (user's choice 2026-11-19): Thole-damp the lone-pair
           fields** on the induced dipoles, c = a/α_i (`--lp-damping`, on by
           default; `--reference-parity` turns it off; doc §4.31).
           - The user then chose a = 2.5 over a = 0.2. At the start
             configuration a = 0.2 raises E_pol by +1,356 kcal/mol (9 %:
             many normal lone-pair fields at 1.3–2.5 Å weakened); a = 2.5 by
             +0.21, damping only below ~1.2 Å.
           - Both carry the reproduced collapse through (4,000 steps from 1
             ps before it, T ≈ 300 K, H_ext flat).
           - Check `gomd/tests/check_lp_damping.py` passes.
           - **Item 4 done:** the 20 ps NVT check passes with it.
             - No event in 40,000 steps; T 300 ± 4 K; H_ext drift −1.5e-4
               kcal/mol/step (bulk NVE −2.0e-4 vs −1.8e-4 undamped).
             - The restart join is seamless; Poisson drop 1.999 V.
             - 69.5 ms/step at production settings, ≈39 h per ns on the
               laptop.
             - The charge is still rising after 20 ps (the planned 1 ns of
               equilibration is needed).
       - **Item 5 done (2026-11-20):** cell 12 of `GOMD_colab.ipynb` runs
         electrode benchmarks and chained production segments (doc §8).
         Inserted with the tab closed; every code cell parses. The previous
         notebook was unchanged since 2026-11-18 and is kept as a scratch
         backup.
       - **P6-0 is complete.** Next is P6-1: the user runs cell 12 in
         benchmark mode on a Colab A100 and an L4.
     - **P6-1, benchmark:** 1,000 steps on a Colab A100 and an L4.
       - 2026-11-20, user, cell 12: **Colab L4 79.9–82.3 ms/step ≈ 44.9 h
         per ns** (`md-output/edl_benchmark_NVIDIA_L4_20261120-162304.out`).
         Laptop RTX 5070 at the same settings: 69.5 ms/step ≈ 38.6 h per ns.
         An A100 could not be allocated; re-benchmark when one is.
       - Placement (proposed):
         - 0 V on the laptop: one 1 ns equilibration segment (~1.6 days),
           then 3 ns of production (~4.8 days).
         - 1 V and 2 V on Colab L4, branched from the 0 V restart at 1 ns:
           segments of 200 ps (~9 h each), 20 per voltage (~7.5 days each).
         - Total ≈ 21 GPU-days; wall time ≈ 1.6 days, then ~15 with one
           Colab session at a time (~8 with two).
         - Run names `edl_v0`, `edl_v1`, `edl_v2`, so the laptop and Colab
           outputs merge alike.
     - **P6-2 started 2026-11-20:** `edl_v0_seg001`, the 0 V 1 ns
       equilibration, runs on the laptop, started in the user's Terminal tab
       through `tools/wsl_run.sh`.
       - Settings: 2,000,000 steps; restart every 10 ps, trajectory every
         1 ps.
       - 69.9 ms/step, so about 39 h.
       - Its outputs stay in WSL `~/gomd_run/md-output` until it finishes,
         then are copied to `md-output/` (restart included).
       - Next: 1 V and 2 V on Colab cell 12 from
         `md-output/edl_v0_seg001_restart`, and 0 V production from the same
         restart.
       - **Interrupted 2026-11-20 at 20:11 (Windows time) by a laptop
         crash:**
         - Bugcheck 0x19C, WIN32K_POWER_WATCHDOG_TIMEOUT: a display power
           change timed out in the graphics driver while the GPU was fully
           loaded. It was not a GOMD error; the log is clean to its last
           line.
         - The run reached step 338,000 (t = 172 ps on the run clock) at
           70 ms/step. The last restart is at step 320,000 (t = 163 ps,
           160 ps simulated); 9 ps lost.
         - The partial segment and its restart are copied to `md-output/`.
           merge_segments trims seg001 to 163 ps (its last saved state).
       - **0 V is not symmetric in this system:**
         - Q_lower grew −0.30 → −2.55 e by 120–160 ps and is levelling off
           (−2.38, −2.55, −2.51 in the last three 10 ps windows),
           σ ≈ 3.5 μC/cm².
         - It is the electrodes mirroring the electrolyte's own dipole,
           M_z 4 → 234 e·Å (−M_z/d = −2.17 e from the point charges alone).
         - The run4-resize start has an asymmetric composition: 14 Zn²⁺ in
           the lower half vs 26 in the upper, and OTf⁻ mostly in the upper
           half. With image charges the two interfaces form different
           double layers.
         - Zn²⁺ diffusion (a few Å per ns) cannot even out the halves of a
           108 Å gap. The 0 V run therefore measures this system's built-in
           offset, not a symmetric potential of zero charge.
       - **Resumed 2026-11-20 on the laptop** (user's choice; the screen is
         to be kept on): `edl_v0_seg002`.
         - It starts from `md-output/edl_v0_seg001_restart` (t = 163 ps)
           and runs 1,680,000 steps to t = 1,003 ps. Started in the
           Terminal tab.
         - It is a clean continuation: Q ±2.4996 e, T 298 K, H_ext
           16,213.3. At 69.0 ms/step it takes about 32 h.
       - **0 V equilibration done 2026-11-22** (seg002: 1,680,000 steps,
         67.7 ms/step, no errors, no missed pairs). Merged as
         `md-output/edl_v0_equil_*` (seg001 trimmed at 163 ps).
         - Q_lower in 100 ps windows: −1.37, −2.52, −2.71, −2.70, −2.82,
           −2.85, −2.95, −2.99, −3.07, −3.04 e. It levels off at about
           −3.0 e: over 603–1,003 ps, −3.014 e, block error 0.024, i.e.
           σ = 4.17 μC/cm² at 0 V (the composition offset). The sheet
           facing the electrolyte holds −3.17 e, the next one +0.17 e.
         - Poisson: cell drop −0.0015 V; each electrode 0.744 V below the
           bulk.
       - **P6-3: 2 V started 2026-11-22 on the laptop** (the user asked to
         start 2 V; the laptop was free and is faster than the L4):
         `edl_v2_seg001`.
         - It starts from `md-output/edl_v0_seg002_restart` (t = 1,003 ps)
           with a 10 ps ramp, then 1 ns of equilibration (2,000,000 steps).
         - At step 1,000: dV 0.1 V, Q_lower −3.055 e, H_ext + W_psi
           15,950.36 (0 V ended at 15,950.28). At 68.2 ms/step it takes
           about 38 h.
         - A first launch used `--cpm-ramp 0.01` (ps), a 20-step ramp. It
           was stopped during setup and relaunched with `--cpm-ramp 10`.
         - Open: 0 V production (3 ns) and 1 V. Either can go to Colab
           cell 12 meanwhile: `EDL_RUN = 'v0'` continues from
           `edl_v0_seg002_restart` as seg003; `EDL_RUN = 'v1'` needs
           `EDL_START = 'md-output/edl_v0_seg002_restart'`, `EDL_DV = 1.0`
           and `EDL_RAMP_PS = 10`.
       - **P6-3: 2 V equilibration done 2026-11-24** (`edl_v2_seg001`:
         2,000,000 steps to t = 2,003 ps, 68.3 ms/step, no errors, no missed
         pairs; neighbour list peak 80 %, compacted list 91 %).
         - The copy back to Drive failed at the very end: Git Bash lost
           `tools/wsl_run.sh` on G: ("No such device"). The outputs were
           copied by hand. Merged as `md-output/edl_v2_equil_*`
           (statistics over t ≥ 1,753 ps).
         - Energy: H_ext + W_psi drifts −312 kcal/mol/ns, the same as at 0 V
           (−316), i.e. −1.1e-4 kJ/mol/ps per atom. T 300.03 ± 2.24 K. The
           ramp's work is W_psi = +150.25 kcal/mol.
         - Poisson: cell drop +1.998 V (−0.10 %).
         - Q_lower has not levelled off: −3.56 e just after the ramp, −3.79 e
           at 1,503–1,553 ps, −4.05 e at 1,753–2,003 ps (block error
           0.018). It still moves at −0.36 e/ns over the last 250 ps.
           Against 0 V, ΔQ ≈ −1.04 e, Δσ ≈ 1.44 μC/cm², cell C ≈ 0.72 μF/cm²
           so far. The merge summary's σ/ΔV = 2.80 μF/cm² includes the 0 V
           offset.
         - **Finding: the induced dipoles have no long-range dipole–dipole
           field** (doc §4.32).
           - The APPLE&P dipole–dipole interaction is real-space only (12 Å,
             taper), while charge–dipole goes through Ewald. In bulk with
             tinfoil boundaries that is the model. In the slab, the dipoles
             never feel the field of their own bound charge, the
             depolarization field −P/ε₀.
           - Evidence, from the runs' own profiles: in the bulk (60–150 Å),
             the dipoles feel −1.32 V/Å (0 V) and −1.55 V/Å (2 V), i.e.
             Σμ_z/Σα. The Poisson field there is +0.03 and +0.02 V/Å. The
             bound charge cancels the free charge (electrodes + ions) to
             within ±10 % across the whole cell: P/ε₀ = 1.03 × E_free.
           - In numbers: the polarizability density gives χ′ = 4πΣα/V = 0.74,
             and the truncated sum adds +0.38 P/ε₀. So P/ε₀ =
             0.74 E_free/(1 − 0.28) = 1.03 E_free, above 1. The laterally
             averaged charge-separation mode then costs no electrostatic
             energy (marginally unstable). Correct electrostatics
             (−P/ε₀ + P/3ε₀) gives P/ε₀ = 0.51 E_free, i.e. ε∞ ≈ 2.0, as
             expected for these liquids.
           - Likely consequences: the ±5.3 e ionic imbalance between the two
             halves is not penalized, so the 0 V electrode charge (±3 e) and
             its slow growth, and the still-drifting 2 V charge, are
             probably artifacts. The run4-resize starting composition may be
             one too, if the old CPM Fortran truncated μμ in the same way.
           - Not an implementation bug: GOMD matches the reference and the
             base Fortran (`WMI-MD.f`: Ewald `reciprocal` and `recipQmu`,
             with real-space μμ in `interch`), and the energy is
             conserved. The model's truncation fails in this geometry.
           - Proposed fix (needs the user's go-ahead): add the long-range
             dipole field. That means dipoles in the PME (k-space μμ, self
             term, M_z including Σμ_z in the planar term), minus the erf
             part for pairs within the cutoff, so the APPLE&P short range
             stays as it is. It costs one more PME pass per SCF product
             (estimate +15–25 % per step). Validate on a polarizable slab
             (ε∞ ≈ 2 in the bulk), with bulk parity of the short range and
             energy conservation, then restart 0 V from
             `edl_v0_seg002_restart`.
         - **Production (0 V 3 ns, 1 V, 2 V) is on hold** until the user
           decides on the fix.
     - **P7 plan: long-range dipole–dipole electrostatics** (planned
       2026-11-24 at the user's request; not started).
       - **Goal.** The induced dipoles feel the full field of the other
         dipoles: the 2D-periodic (slab) or 3D tinfoil (bulk) dipole sum.
         APPLE&P's short range (Thole, 12 Å, taper 11.5–12 Å, exclusions)
         stays exactly as it is.
       - **Formulation.** Ewald split of the dipole tensor,
         T_bare = T_erfc(β) + T_erf(β). The long-range term added to the
         APPLE&P T is
             T_LR = T_kspace(β) + T_self + T_planar − Σ_(pairs r < rc) T_erf(r),
         where:
         - T_kspace: the dipoles in the PME. Spread μ·∇θ on the existing
           grid, the same FFT and influence function with a dipole β, and
           gather the field −∇θ·φ_g.
         - T_self = +(4β³/3√π) μ_i, which removes each dipole's own
           Gaussian.
         - T_planar = −(4π/V) Σμ_z on every dipole (slab only). The charges'
           cross term is already there; Σμ_z has no position dependence,
           so it adds no force.
         - The erf subtraction runs over the listed pairs inside rc and over
           the excluded pairs (1-2, 1-3, which are not in the neighbour
           list). Inside rc the total is then APPLE&P's T to round-off;
           beyond rc it is the bare tensor up to the T_erfc(β r > βrc)
           remainder.
         - β for the dipoles is chosen separately from the charges' 0.23
           (about 0.35, so βrc ≈ 4.2 and the remainder is ≲ 1e-5). It is
           measured against the grid's PME error in P7-2.
       - **Where it goes.**
         - `polarization_full.geometry`: fold −T_erf into the per-pair
           factors (`tfact`, `three_zf_l5`, rc-masked). The PCG product
           then costs nothing extra for the listed pairs. The polarizable
           sites' PME stencils are also built here, once per step (as
           `cpm.prep_coupling` does).
         - `polarization_full.scf`: compose T_LR (k-space + self + planar +
           excluded-pair erf) with the CPM Schur term through the existing
           `extra_op` hook. The coupled solve, the damped solve and the
           plain SCF all get it. The operator stays symmetric, as PCG
           needs. Requires `--scf-solver pcg` and arf = 0.
         - Forces: COULOMB · ½ ∂/∂x [μ·T_LR(x)·μ] at fixed μ, by jax.grad
           (the exact gradient, as with the lone-pair damping).
         - `pme.py`: add `spread_dipoles` and a second influence array for
           the dipole β. The explicit-k bulk path refuses the option (it
           needs `--kspace pme`).
         - Flag `--dipole-lr on|off`. `--reference-parity` forces off.
       - **Decisions (user, 2026-11-24):** "Keep APPLE&P", and keep the full
         Ewald version too, because bulk and EDL are two distinct systems.
         - The short range is APPLE&P's in both models. Only the long-range
           dipole term differs.
         - Two models, both kept and selectable:
           - APPLE&P as validated (dipole–dipole real-space only): the
             default for bulk runs, matching the reference.
           - APPLE&P + full dipole Ewald (T_LR): the default for electrode
             (slab) runs.
         - `--dipole-lr on|off` overrides either default; bulk with it on
           needs `--kspace pme`.
         - Restart for P7-4: not answered. Planned from the md-input3
           original (the same start as the first 0 V run); confirm at P7-4.
           P7-3's `md-output/p7_v0_lr20ps_restart` (t = 23 ps, term on,
           from that same start) is also available.
       - **Cost.** One restricted PME pass (polarizable sites only) per PCG
         product, about 2.6 per step, plus one gradient pass for the forces.
         Estimate +10–25 % per step (68 → 75–85 ms/step on the RTX 5070).
         Measured in P7-3: +36 %, 94.8 ms/step at tolpol 1e-10.
       - **Phases.**
         - **P7-0, reference.** A numpy dipolar Ewald in
           `forces/ewald2d_ref.py`: explicit k + real erfc + self + planar.
           Checks:
           - β-independence of the total dipole–dipole energy on random
             dipoles, 3D tinfoil and slab;
           - the slab sum against the exact 2D Ewald, with each dipole as a
             ±q pair (d = 1e-4 Å) through the P1-validated charge routines.
           - **Done 2026-11-24, all pass** (`gomd/tests/check_dipole_ewald_ref.py`,
             17 s on the CPU; log `md-output/check_dipole_ewald_ref.txt`).
             New in `ewald2d_ref.py`: `dipole_B`, `dipole_real`,
             `dipole_recip`, `dipole_self`, `dipole_planar`, `dipole_ewald`,
             `dipole_lr` (T_LR) and `dipole_direct_lateral`.
             - Gradients: F = −dU/dx and E = −dU/dμ match finite differences
               to 1e-10 relative, for the full sum and for T_LR alone.
             - β-independence (0.30 / 0.40 / 0.50) to 1e-14: slab (EW3DC)
               and 3D tinfoil; energy, field and forces.
             - The slab sum equals the direct 2D lattice sum (bare tensor
               over the lateral images, continuum tail, r_max 6,000 Å) to
               6e-9 (U), 5e-9 (E), 2e-11 (F). The planned ±q-pair route was
               dropped: its q²/d cancellation limits it to about 1e-5, which
               a direct sum on single dipoles showed was its own error.
             - The APPLE&P split: bare T inside rc (excluded pairs out) +
               T_LR = full − excluded − T_erfc(r ≥ rc), to 6e-15.
             - The remainder T_erfc(r ≥ 12 Å), max |E| relative to the full
               field: β 0.23: 1.0e-4; 0.30: 8.3e-7; **0.35: 1.1e-8**; 0.40:
               7.0e-11. So β ≈ 0.35 for the dipoles, pending the PME error
               at that β in P7-2.
             - Physics: in a uniformly polarized simple-cubic slab
               (a = 3.1 Å), deep inside the full sum gives the Lorentz field
               −(8π/3)P to 1e-10. APPLE&P's 12 Å sphere gives exactly 0 (no
               depolarization, the §4.32 defect). APPLE&P + T_LR gives
               −(8π/3)P to 2e-8.
         - **P7-1, engine.** The pieces above, plus a log line and a
           `stats` entry.
           - **Done 2026-11-24** (doc §4.34).
             - `pme.py`: `spread_dipoles` and `potential_grid_dip`, with
               `dipole_beta`.
             - `polarization_full.py`: `dipole_lr` covers the erf folded into
               the pair factors, `lr_field` composed into the PCG's
               `extra_op`, and `force_lr`.
             - `main_scan.py`: `--dipole-lr auto|on|off` (auto = on for
               polarizable electrode runs) and `--dipole-beta`, with the
               log line and the refusals.
           - Spot check against the P7-0 reference on md-input3
             (`tests/spot_dipole_lr_pme.py`): the operator is symmetric to
             1e-15. The PME difference falls with grid, order and β, so it is
             discretization. At β 0.30 on the production grid it is about
             1.5e-5 of the dipole field, beside a 1e-6 cutoff remainder.
             Default β changed to 0.30 (0.35 gives a 7e-5 PME error).
           - Smoke test, 200 steps at 0 V from `edl_v0_seg002_restart`:
             - Off reproduces E_pol −28,363.58 kcal/mol.
             - On: E_pol −20,402.51 kcal/mol. Q_lower flips from −2.95 e to
               +0.83 e within 10 fs, then +1.00 e at 100 fs. That is the sign
               correct electrostatics predicts for M_z ≈ +307 e·Å.
             - H_ext is steady in both. On runs at about 91 ms/step against
               69–83 off (timing in P7-3).
         - **P7-2 found and fixed (2026-11-24): the taper.** md-input3 has
           APPLE&P's dipole taper on (11.5–12 Å). With an unweighted erf
           subtraction the total fell to 0 at rc and jumped to T_erf beyond
           it, a hole over the taper region and an energy jump at rc. T_LR
           now subtracts τ(r)·T_erf for the listed pairs, both in the SCF
           factors and in the force (with the −u τ′ d/r term). The same is
           in the reference (`taper=` in `dipole_real` / `dipole_lr`).
         - **P7-2, unit checks** (`tests/check_dipole_lr.py`):
           - the PME T_LR·μ against the P7-0 reference on md-input3 (field
             rms ≤ 1e-5 relative);
           - two dipoles at r < rc give exactly APPLE&P's T, and at r > rc
             the bare tensor;
           - operator symmetry ⟨a, T b⟩ = ⟨T a, b⟩;
           - forces against finite differences of the total energy;
           - `--dipole-lr off` reproduces the current numbers bit-for-bit;
           - the bulk md-input change in E_pol and forces with it on
             (reported, not a pass/fail);
           - NVE at 2 V over 1 ps, energy conserved as in P3.
           - **Done 2026-11-24, all pass** (doc §4.35; logs in `md-output/`).
             - Against the reference: the field differs by 1–3e-5 of the
               whole dipole field, the T_LR forces by 2–5e-3 of T_LR (PME
               error). The 12-molecule set exercises 574 excluded pairs.
               The planned two-dipole test is covered by this and by the
               P7-0 split identities.
             - β 0.25 / 0.35: the engine follows the model's own β change
               (1.2e-4 / 3.7e-6 of the field) to the PME error. Symmetric to
               1e-14.
             - `check_cpm_pol --dipole-lr on`: all four pass. FD forces
               match to 1.1e-5. The Poisson drop is 1.9998 V, and leaving
               the dipoles out of ρ gives 3.92 V (ε∞ ≈ 2).
             - `check_polforce_fd --dipole-lr on` (bulk): 4.7e-4, against
               8.5e-4 with it off (the tabulated erfc).
             - Off is bit-identical (CPU) to the rebuilt pre-P7 code: slab,
               CPM coupled solve and bulk.
             - Bulk with it on: E_pol +0.034 %, polarization forces 1.1 %
               rms; it stays off there by default.
             - NVE at 2 V: −0.02 kcal/mol/ps at tolpol 1e-12 (4.0 SCF
               products, 105 ms/step). At 1e-9 it is +2.4 kcal/mol/ps
               (2.37 products, 88.5 ms/step), from the SCF stop and not
               relaxation (the next ps gives the same). Off: +0.3–0.5.
               The driver defaulted to tolpol 1e-12 with the term on; P7-3
               lowered that to 1e-10.
         - **P7-3, physics check and timing.**
           - Static: the dipoles solved with T_LR on the 0 V configuration.
             `felt_field`-style analysis of that single frame should give
             P/ε₀ ≈ 0.5 E_free (ε∞ ≈ 2), against 1.03 now.
           - Dynamic: 20 ps NVT at 0 V from the restart chosen below.
             Expected: the ±5.3 e ionic imbalance and Q_lower (−3.0 e) relax
             on a ps–100 ps scale. Watch the 0 V Q(t) and M_z.
           - Timing at production settings on the laptop.
           - **Done 2026-11-24** (doc §4.36; `md-output/p7_v0_lr20ps_*`,
             `p7_v0_lr20ps_analysis.txt`, `p7_nve2v_on_tol1e-1*.out`,
             `p7_static_screening.txt`).
             - SCF tolerance, NVE at 2 V with the term on (kcal/mol/ps):
               1e-9 +2.4, 1e-10 +0.04, 1e-11 +0.04, 1e-12 −0.02. **The
               driver default with the term on is now tolpol 1e-10**
               (`--tolpol` overrides).
             - Static, one frame (`edl_v0_seg002_restart`): T_LR supplies
               −0.655 P/ε₀ of depolarization (continuum −2/3), and the
               dipoles answer the charges' field with ε∞ ≈ 2.0. But that
               frame's ion structure, frozen under APPLE&P alone, still puts
               −0.39 V/Å extra charge field on the polarizable sites. So a
               single frame cannot show the macroscopic screening; the
               dynamics has to.
             - Dynamic, 20 ps NVT at 0 V from md-input3 against the first
               20 ps of `edl_v0_seg001` (same start):
               - Q_lower over 13–23 ps: **−0.06 ± 0.03 e with the term**,
                 against −0.73 ± 0.13 e and still falling (−0.92 at 23 ps)
                 without it.
               - Electrolyte M_z stays at 0 ± 8 e·Å with the term, against
                 +4 → +63 e·Å without it.
               - Bulk E_felt +0.006 V/Å (E_tot +0.003) with the term,
                 against −0.69 without it.
               - So the 0 V ±3 e of P6 was the §4.32 artifact.
               - ε∞ cannot be measured at 0 V, because there is no bulk
                 field. P7-2's 2 V Poisson check (ε∞ ≈ 2) stands; P7-4's
                 1 V / 2 V runs will give the time average.
             - **Timing: 94.8 ms/step** on the laptop (3.00 SCF products),
               +36 % over APPLE&P alone. That is **52.7 h/ns**, against
               38.6. Colab L4 with the term on is not measured yet.
         - **P7-4, restart P6** with the new electrostatics: 0 V 1 ns
           equilibration, then the 1 V / 2 V branches and production as
           planned, with the time re-estimated from P7-3. The 0 V and 2 V
           runs made so far (`edl_v0_*`, `edl_v2_*`) are kept as the
           "before" comparison.
           - **Started 2026-11-25.** The user chose the start: P7-3's
             `p7_v0_lr20ps_restart` (t = 23 ps, term on, from md-input3).
             New runs are named `edl_lr_v<V>_seg<NNN>`, so `EDL_RUN = 'lr_v1'`
             etc. fits the Colab cell's segment pattern.
           - **0 V equilibration `edl_lr_v0_seg001`**, on the laptop in the
             Terminal tab "edl_lr_v0 seg001 (0 V, dipole LR)":
             - 1,960,000 steps, t 23 → 1,003 ps, so 1 ns with the term on
               from md-input3, on the same clock as `edl_v0_equil`.
             - `--dipole-lr on`, tolpol 1e-10 (the default with the term),
               restart every 10 ps, trajectory every 1 ps.
             - It is launched with `wsl.exe` directly, not `tools/wsl_run.sh`:
               robocopy stalled once during P7, and the WSL code was checked
               against Drive first. **So the outputs stay in WSL
               `~/gomd_run/md-output` and must be copied to Drive by hand**
               (the Colab cell looks for restarts there).
             - Restart continuity checked: PE −10,252.609 against −10,252.610
               at the end of P7-3, and Q_lower −0.0571 e. 94.0 ms/step.
             - About 51.6 h; due about 2026-11-27 13:30 CST.
           - **Early stop (the user, 2026-11-25: the laptop time is too
             long; verify the fix before completion and stop early if it
             is confirmed).**
             - Tool: `python -m gomd.tools.edl_check PREFIX --ref
               md-output/edl_v0_seg001,md-output/edl_v0_seg002`. It works
               on a run still being written; `read_dcd` now stops at the
               last complete frame. Per block it prints Q_lower, the
               electrolyte M_z and the net charge within 10 Å of each
               electrode, run against reference, plus ion counts in those
               layers and the second-half Q trend.
             - The old run (APPLE&P alone, same start), as the reference:
               - 103–123 ps: Q_lower −2.40 e, M_z +180 e·Å.
               - It reaches its −3.0 e / +325 e·Å plateau by about 500 ps.
               - Its near-electrode ion counts move over several hundred ps.
             - **Checkpoints:**
               - t = 73 ps (step 100,000, about 12:40 CST 2026-11-25),
                 where the old run had −1.8 e and +121 e·Å.
               - t = 123 ps (step 200,000, about 15:15 CST).
             - **Fix confirmed if, at 123 ps:**
               - the 10 ps block means of Q_lower stay within ±0.3 e and
                 the second-half trend is consistent with 0;
               - M_z stays within ±50 e·Å with no trend.
               These differ from the old run by more than 2 e and 150 e·Å,
               about 20 times the run's block noise.
             - Then stop at that restart. The ion layers may still be
               settling slowly (the old run's moved over hundreds of ps),
               so whatever branches from there should start with an
               `edl_check` of its first ~100–200 ps, and that stretch may
               be dropped from the averages.
             - First look at 33.5 ps: Q_lower −0.13 e against −1.10 e
               (old), M_z −14 against +68 e·Å.
             - **Checked at t = 254 ps (2026-11-25 21:45 CST): the fix is
               confirmed** (`md-output/edl_lr_v0_seg001_check.txt`).
               - The planned checkpoint watcher never fired: its pattern
                 needed a space before the step number, and 6-digit steps
                 have none.
               - Q_lower, 10 ps blocks: −0.10 to −0.23 e over 23–254 ps.
                 The old run fell from −1.10 to −2.75 e over the same times.
               - Second half (138–254 ps): −0.208 ± 0.031 e, trend
                 −0.20 ± 0.11 me/ps. The old run's trend at the same stage
                 was −4.8 me/ps, and on its plateau −0.37. The block means
                 have been flat at −0.19 to −0.23 since 133 ps.
               - M_z: −13 to −30 e·Å, flat at −26 ± 3 since 133 ps. The old
                 run went +68 → +264.
               - Both criteria hold at 123 ps and at 254 ps.
               - Ion counts within 10 Å of each electrode stay within ±1
                 molecule. The one step: OTf⁻ at the upper electrode, 3 → 4
                 at about 195 ps.
               - Where the small residual Q (−0.2 e) comes from is not
                 known. The uneven composition of the two halves is one
                 candidate; this run cannot tell.
               - NVT H_ext +0.065 kcal/mol/ps; 91.8 ms/step.
             - **Stopped 2026-11-25 22:19 CST, at the user's go-ahead.**
               - The stop came right after the step-480,000 restart write:
                 SIGINT at 22:17, which takes effect when the current
                 1,000-step chunk returns.
               - **0 V start for what follows:
                 `md-output/edl_lr_v0_seg001_restart`, t = 263.000 ps**
                 (240 ps with the term on from md-input3).
               - The Poisson, density and profile files are written at
                 every restart, so they cover 23–263 ps (48,000 samples).
                 The charges and trajectory run on to 263.5 ps, past the
                 saved state.
               - Everything is copied to Drive `md-output/`.
               - Saved: about 41 h of the planned 51.6 h.
           - **2 V branch `edl_lr_v2_seg001`** (the user's choice,
             2026-11-25), on the laptop in the Terminal tab
             "edl_lr_v2 seg001 (2 V, dipole LR)":
             - Started about 22:31 CST from `edl_lr_v0_seg001_restart`
               (t = 263 ps).
             - `--cpm-dv 2.0 --cpm-ramp 10 --dipole-lr on`, tolpol 1e-10.
               Up to 2,000,000 steps (t = 1,263 ps, about 52 h), with the
               intent to stop early on a plateau.
             - Poisson average from the end of the ramp (step 20,000).
               Restart every 10 ps, trajectory every 1 ps.
             - Continuity: the initial PE −10,576.097 kcal/mol and Q_lower
               −0.2566 e equal the 0 V run's step 480,000. 94.7 ms/step.
             - Reference, APPLE&P alone (`edl_v2_seg001`, branched at
               1,003 ps): Q_lower −2.96 → −3.55 e within 35 ps of the
               branch, then a slow creep at −0.36 e/ns to −4.05 e at 1 ns.
             - **Stop criteria:**
               - Q_lower and M_z 10 ps block means flat over at least the
                 last 100 ps;
               - second-half Q trend consistent with 0 and below 1 me/ps
                 (1 e/ns);
               - at least 100 ps after the ramp.
             - Then `felt_field` on the stopped run's profiles gives ε∞
               under 2 V.
             - Checkpoints: t = 373 ps (step 220,000, about 04:20 CST
               2026-11-26; a background watcher runs `edl_check` there) and
               t = 473 ps (step 420,000, about 09:35).
             - **Checkpoint t = 373 ps (2026-11-26 04:13): not at the stop.**
               - Q_lower 10 ps blocks: −0.384 (ramp), then −0.606, −0.609,
                 −0.607, −0.639, −0.655, −0.678, −0.685, −0.688, −0.688,
                 −0.660 e. It drifted −0.08 e over 273–343 ps and has been
                 flat only since about 323 ps (50 ps, not 100).
               - M_z follows it: −44 → −56, then −48 e·Å.
               - Second-half trend +0.24 ± 0.39 me/ps. This passes, but its
                 resolution of ±0.4 e/ns would not catch the old run's
                 −0.36 e/ns creep.
               - Ion counts within 10 Å of each electrode are as at 0 V. No
                 Zn²⁺ is there, the lower electrode holds 2.0 OTF, and PYR and
                 TFSI stay at about 8 and 6.
               - ΔQ for +2 V is −0.45 e (from −0.23). That is
                 0.30 μF/cm² for the cell (A = 1,157 Å²). It is only about
                 twice the 0.16 μF/cm² of a gap filled with an ε∞ = 2
                 dielectric.
               - **The Poisson profile (273–373 ps) is not screened in the
                 middle.**
                 - ψ is flat at 55–75 Å (+0.65 V) and at 120–155 Å
                   (+1.9 to 2.0 V).
                 - In between, it rises 1.2–1.3 V over about 50 Å
                   (about 26 mV/Å).
                 - The EDLs take only 0.64 V (lower) and 0.03 V (upper).
                 - The 0 V run's bulk (23–263 ps) is flat to within
                   ±0.2 V; the same band difference there is +0.18 V.
                 - Shape and sign match a charging transient: screening
                   layers at both walls, depletion layers at their edges,
                   and the field held in a middle that has not yet
                   conducted. An equilibrated conductor cannot hold a 1.2 V
                   bulk drop.
                 - A 100 ps average may still carry slow ion-structure
                   noise. In the 0 V run, whole-molecule charge below
                   planes in the bulk wanders by ±2–4 e over 100 ps.
                 - If the middle discharges at the same EDL capacitances,
                   Q_lower would grow to roughly −1.4 e. At
                   ≲ 1 e/ns of ionic current (D ~ 1e-11 m²/s), that
                   takes about 1 ns or more.
               - A background job (`p75_snap.sh`) keeps a copy of the
                 cumulative `_profiles.npz` after every restart write, in
                 WSL `md-output/edl_lr_v2_seg001_snaps/`.
                 - Differences of these copies give ψ over time windows
                   (`p75_win.py`, in the session scratchpad).
                 - Proposed extra stop criterion: the middle drop
                   ψ(117.5–127.5 Å) − ψ(67.5–77.5 Å) in the latest 50 ps
                   window is down to the 0 V level (≲ 0.2–0.3 V), together
                   with flat Q.
                 - The user is to decide.
             - **Checkpoint t = 473 ps (2026-11-26 09:29): still not a
               plateau.**
               - The rule as written passes: the second-half trend is
                 +0.14 ± 0.58 me/ps and ≥ 100 ps have passed since the ramp.
                 But that test is too coarse.
               - Over all 200 ps since the ramp, the Q_lower fit gives
                 −0.49 ± 0.2 me/ps (−0.5 e/ns). It is the same with 10, 20
                 and 40 ps blocks, with the error corrected for
                 autocorrelation.
                 - Means: 273–373 ps −0.651 e, 373–473 ps −0.703 e.
                 - That is a creep like the old run's −0.36 e/ns.
                 - For comparison, the 0 V run over 63–263 ps gives
                   −0.36 ± 0.05 me/ps (−0.17 → −0.21 e).
               - 10 ps blocks over 373–473 ps: −0.670 … −0.763 … −0.656 …
                 −0.708 e, with slow swings of ±0.05 e. M_z runs −47 to
                 −65 e·Å.
               - **The middle drop does not move.** ψ(117.5–127.5) −
                 ψ(67.5–77.5) is +1.225 V (273–373 ps), +1.281 V (373–423)
                 and +1.241 V (423–473). The profile repeats bin by bin
                 to within about 0.1 V.
               - **Zn²⁺/OTf⁻ structure:**
                 - 31 of the 40 Zn²⁺ and about half the OTf⁻ sit at
                   95–135 Å.
                 - None of either is within 10 Å of the upper electrode.
                 - The per-slab counts are the same at 0 V and 2 V,
                   e.g. Zn 10.7 / 11.4 at 115–125 Å.
                 - The middle drop lies across the edge of that region.
               - **Ion mobility:** z MSD of molecular centres at 273–473 ps.
                 - Pyr14⁺ and TFSI⁻: 1.8–2.0 Å² in 200 ps,
                   D_z ≈ 4–5e-11 m²/s, roughly diffusive.
                 - Zn²⁺ and OTf⁻: 0.6–0.8 Å², caged.
                 - DME: 3.9e-10 m²/s.
                 - The 0 V values are the same.
               - **Puzzle:** with Pyr/TFSI that mobile, linear response
                 under 24 mV/Å should drift each about 0.9 Å in 200 ps. That
                 would move about 0.7 e and shrink the drop. Neither
                 happens.
                 - So the middle drop is either not a field that drives
                   the ions (a structural potential tied to the frozen
                   Zn²⁺/OTf⁻ arrangement), or long-range transport is far
                   slower than the 200 ps MSD suggests.
                 - Not resolved. The "middle drop back to the 0 V level"
                   test proposed at 373 ps may never pass, so it is
                   withdrawn as a stop test; the drop is still reported.
               - **felt_field** on 273–473 ps, 60–150 Å:
                 - E_felt −0.010, E_tot −0.016, E_free −0.024 V/Å, and
                   P/ε₀ = 0.30 E_free (old model 1.03; ideal for ε∞ = 2
                   is 0.5).
                 - The dipoles now feel about the Poisson field: the
                   depolarization field is present at 2 V, as intended.
                 - ε∞ from the ratio is ≈ 1.4, poorly determined, because
                   the bulk field is small and slab values swing by
                   ±0.1 V/Å. P7-2's controlled check (≈ 2) stands.
             - **Stopped 2026-11-26 10:35 CST at the user's request**
               ("Stop at next restart").
               - SIGINT went out at 10:33:51, after the restart write at
                 step 460,000 (10:32:15); the driver exited at 10:35:34.
               - **2 V restart: `md-output/edl_lr_v2_seg001_restart`,
                 t = 493.000 ps.**
               - Profiles cover 273–493 ps (44,001 samples). The charges
                 and trajectory run on to 493.5 ps, past the saved state.
               - Final figures, 273–493 ps:
                 - Q_lower over the last 100 ps: −0.706 e, sd 0.042.
                 - Post-ramp trend: −0.46 ± 0.22 me/ps (10 ps blocks),
                   −0.48 ± 0.16 (20 ps), −0.40 ± 0.20 (40 ps).
                 - Middle drop: +1.23, +1.28 and +1.24 V in the windows
                   273–373, 373–423 and 423–473 ps.
                 - felt_field: P/ε₀ = 0.29 E_free, E_felt −0.009 against
                   E_tot −0.016 V/Å.
               - So the 2 V state at 493 ps is the fast response: Q_lower is
                 still creeping at about −0.5 e/ns, and the bulk holds a
                 1.2 V drop. It is not an equilibrated EDL.
               - On Drive `md-output/`: `edl_lr_v2_seg001` .out,
                 _charges.csv, _density.csv, _poisson.csv, _profiles.npz,
                 _traj.dcd, _traj.pdb, the _restart directory, `_snaps/`
                 (profile sums at every restart from 373 ps),
                 `_check.txt` (the 473 ps and final edl_check) and
                 `_analysis.txt` (trend fits, windowed ψ, species slabs,
                 MSD, felt_field).
               - Laptop time used: about 12 h of the planned 52 h.
               - Next to decide: the 0 V production and the 1 V run, and
                 whether and where to continue 2 V from this restart.
                 Open question: what holds the 1.2 V middle drop.
           - **Time re-estimate** (94.8 ms/step on the laptop = 52.7 h/ns).
             - Colab L4 is not measured with the term on. Scaled from 81
               ms/step by the laptop's +36 %, it is about 110 ms/step, 61 h/ns.
             - After the 0 V equilibration, as P6 planned:
               - 0 V production, 3 ns: 158 h on the laptop.
               - 1 V and 2 V, each a 10 ps ramp + 1 ns + 3 ns: 211 h each
                 on the laptop, or about 246 h each on L4. A 200 ps segment
                 is about 12 h on L4 (100 ps about 6 h).
             - Laptop alone: about 630 h (26 days). With 0 V on the laptop
               and 1 V / 2 V in parallel on Colab: about 10–11 days after
               the equilibration.
             - Decide at the end of the 0 V equilibration: where 1 V / 2 V
               run, the segment length, and whether production stays at
               3 ns. The Colab cell 12 benchmark (1,000 steps) turns the term
               on by itself (auto: electrodes + slab), so it measures L4
               with the term whenever run.
         - Optional: if the NAS with the old constant-potential Fortran
           comes back, check how it treated μμ in the slab.
     - **P6-2, 0 V:** from the run4-resize configuration (the electrodes
       flattened and the slab built automatically). NVT at 0 V with
       constant potential: 1 ns of equilibration, then 3 ns of production.
       Checks: Q ≈ 0 on average; bulk densities and the Poisson profile
       stationary in 200 ps blocks.
     - **P6-3, 1 V and 2 V:** each branches from the 0 V state at 1 ns,
       runs the 10 ps ramp, 1 ns of equilibration (Q(t) on a plateau), then
       3 ns of production. The two run in parallel.
     - **P6-4, analysis:**
       - Q(t) per electrode and layer, σ = Q/A;
       - integral capacitance σ/ΔV, and per interface from the Poisson
         drops against the bulk;
       - differential capacitance from ⟨δQ²⟩/k_BT;
       - the potential of zero charge from 0 V;
       - species density profiles and Zn²⁺ solvation at the negative
         electrode;
       - block-averaged errors (5 blocks of 600 ps).
2. **Virial and NPT (task 4, requested 2026-11-27).** Compute the virial
   (pressure tensor) and add NPT as a new `--ensemble npt`. EDL runs
   (electrodes, slab, constant potential) stay NVT. The user used a
   Nosé–Hoover barostat before and is open to others.
   - **State of the code** (survey 2026-11-27):
     - The box is a setup-time constant. It is not in the scan carry. The
       explicit-k and PME k-space factors (V, 2π/L, grid moduli), the
       polarization parts (`box`, `el`), slab dispersion and the
       constant-potential matrices all bake it into closures. Only the pair
       kernels take `box` as an argument.
     - Lone-pair offsets are fixed lengths, so they do not scale with the box.
     - SHAKE acts on positions only (no RATTLE). Its combined-force formula
       assumes plain velocity Verlet.
     - Neither GOMD nor the reference applies a bulk dispersion tail
       correction. The reference declares `ptrunc`, but it stays 0.
     - The reference NPT is an anisotropic MTK (log-box) barostat with a
       Nose–Hoover chain. It is fed an invalid pressure:
       - the pair virial is set to the pair energy;
       - the bonded, SHAKE and lone-pair virials are missing;
       - the Ewald tensor is never reset;
       - the polarization virial is scalar and lacks the k-space Q–μ part;
       - the pressure is stale by half a step.
       Its Ewald and exclusion tensors (pkg/ewald.py:214-235, 314-323) are
       usable analytic references.
     - `mdrun.params` line 4 holds Pfix (atm), the rescale and average flags
       and OmegaW (1/fs). md-input asks for isotropic coupling at 1 atm. The
       loader exposes none of these.
   - **Proposed design.**
     - **Virial from a strain derivative.** Take jax.grad of an fp64
       potential energy U(x, box) with respect to a 3×3 strain, at fixed
       induced dipoles. That is exact for the variational polarization energy
       at convergence (Hellmann–Feynman), and the lone pairs are placed inside
       U. It covers every bulk term without per-term formulas: pair, bonded,
       explicit-k reciprocal, exclusion correction and polarization, including
       the k-space Q–μ term and lone-pair damping. Each term is also checked
       against an analytic tensor or finite differences.
     - **Molecular virial and molecular scaling.** The strain moves molecular
       centres of mass; bond vectors and lone-pair offsets stay as they are.
       So SHAKE needs neither a constraint virial nor re-constraining after a
       box move. The kinetic part uses the centre-of-mass kinetic energy. The
       atomic virial, with the SHAKE constraint term, is computed for the
       comparison check only.
     - **Barostat, to be chosen by the user.**
       - Recommended: **stochastic cell rescaling, "C-rescale"** (Bernetti &
         Bussi, JCP 153, 114107 (2020)), isotropic first.
         - It samples the NPT ensemble correctly, including volume
           fluctuations, and relaxes fast without oscillation.
         - It keeps the existing Nose–Hoover chain thermostat.
         - It needs the pressure only every `--pcouple-every` steps
           (default 10), and its effective energy gives a conservation check.
       - Alternative: **Nosé–Hoover (MTK) barostat**, as in the reference.
         - It is deterministic, with a barostat momentum and mass W.
         - It needs the pressure every step and a reworked integrator
           (coupled chain and barostat, exp-scaled drift).
         - The positions-only SHAKE and its combined-force formula must be
           redone for the box velocity.
     - **The box joins the step state for bulk runs.** The explicit-k factors
       are recomputed from it each step; the integer k set does not depend on
       the box. Polarization, bonded, lone-pair, SHAKE and neighbor code take
       the traced box.
     - **Neighbor-list trigger.** Add the cumulative scaling since the last
       build to the drift test: compression brings pairs in by
       (1 − μ)·rlist. The in-cut capacity margin of 1.10 (about 3 % linear
       compression) stays an option.
     - **Restart and trajectory** write the current box (DCD per frame).
     - **Log:** P (atm) at each print step, plus V and density in NPT. NPT
       adds the barostat's conserved quantity.
     - **Refusals:** NPT with electrodes, slab or constant potential ("EDL
       stays NVT"), with an MLIP (fixed cell in the server), with
       `--reference-parity`, and with `--kspace pme` until a later phase.
     - **`--ensemble auto`** with `npt` in `mdrun.params` uses GOMD's NPT
       with Pfix (atm) and the isotropy flags. The loader exposes Pfix,
       OmegaW and the flags.
   - **Phases** (each validated before the next, with the user's go-ahead):
     - **N0 — the box in the step state, no physics change.**
       - Bulk classical and polarizable NVE/NVT trajectories must be
         identical to the current code to round-off over 1,000 steps.
       - ms/step unchanged within 2 %.
       - EDL runs untouched.
     - **N1 — virial and pressure** (all bulk ensembles; `--pressure-every`).
       - The molecular-virial trace against finite-difference dU/dV under
         molecular scaling (classical and polarizable `md-input`; target
         relative 1e-6).
       - The pair and Ewald tensors against r⊗f and the reference's analytic
         Ewald tensor.
       - Molecular and atomic pressures agree on average over 20 ps of NVT.
       - Cost per pressure evaluation.
     - **N2 — the barostat (isotropic) and `--ensemble npt`.**
       - Options: `--pressure` (atm), `--tau-p` (ps), `--compressibility`,
         `--pcouple-every`.
       - Checks on `md-input` NPT at 1 atm, 296 K, classical and polarizable:
         ⟨P⟩ = P0 within error; a stable density; the conserved-quantity
         drift; and the compressibility from ⟨δV²⟩, which must not depend on
         τ_p (two runs).
       - Restart round trip with the current box; timing overhead.
     - **N3 (optional)** — anisotropic or semi-isotropic coupling, PME in NPT,
       and the other barostat if the user wants both.
   - **Decisions (the user, 2026-11-27):**
     1. Barostat: **C-rescale** (isotropic first). MTK is not planned unless
        asked for.
     2. **Bulk dispersion tail correction, on by default.**
        - It is the standard C6 correction to energy and pressure for the
          truncated vdW, using the C6 terms the slab correction already uses.
        - `--dispersion-tail on|off`; on for bulk runs, never with a slab
          (which has its own correction).
        - It goes into N1: the energy and pressure terms, checked against a
          direct numerical integral of the C6 tail. The log reports it apart.
        - It also changes the logged PE of bulk NVE/NVT runs by a constant
          (V fixed). `--dispersion-tail off` restores reference parity, and
          `--reference-parity` turns it off.
   - **N0 done 2026-11-27** (GOMD_DOCUMENTATION.md §4.39). The box can live in
     the step state (`make_md_step(dynamic_box=True)`, driver
     `--dynamic-box`, bulk only).
     - The k-space factors, polarization stages, classical forces, lone pairs,
       SHAKE and the neighbor list take a traced box.
     - The default path is unchanged in code. GPU trajectories differ from
       the old code only within the GPU's own run-to-run noise (0.0007–0.004
       kcal/mol in PE after 1,000 steps).
     - On the CPU, `--dynamic-box` gives identical rows.
     - Timing is unchanged (6.3, 31.4 and 94 ms/step for classical,
       polarizable and EDL), and the self-test passes 15/15.
   - **N1 done 2026-11-28** (GOMD_DOCUMENTATION.md §4.40). New `gomd/virial.py`.
     - **Virial:** the molecular virial is the forward-mode strain derivative of
       an fp64 U(x, box) at fixed dipoles. The polarization field uses the exact
       erfc for it.
     - **Driver options:**
       - `--pressure-every N` adds the log column `P_atm` and
         `<out>_pressure.csv`;
       - `--pressure-check` adds the atomic pressure with the SHAKE virial;
       - `--dispersion-tail auto|on|off`: on for bulk, E_tail −105.08
         kcal/mol in PE, P_tail −139.2 atm on `md-input`.
     - **Checks** (`gomd/tests/check_virial.py`, all pass):
       - against central differences of the step energy: 8e-8 classical;
         6e-6 polarizable, 1.2e-7 with the exact erfc;
       - the molecular/atomic identity: exact (4e-16);
       - pair r ⊗ f and the reference's Ewald tensor: 2e-14 and 2e-15;
       - tail against quadrature: 6e-8.
     - Self-test 17/17 (new check 9).
     - **Cost:** 11.6 / 38 ms per sample (classical / polarizable, three
       axes), 4.8 / 17.4 ms for the trace alone; +4 % at every 50 steps.
     - **Molecular vs atomic pressure, 20 ps NVT** (296 K, from equilibrated
       restarts): +2.5 ± 1.0 atm classical, +3.0 ± 1.0 polarizable (P about
       −175 and −136 atm). At dt = 1 fs it is +11.3 ± 0.5, so it grows as dt²:
       velocity Verlet biases the atomic route's fast internal modes, which
       the molecular route does not see. Extrapolated to dt → 0: −0.4 ± 1.1.
     - The atomic and affine bonded virial comes from the bonded forces
       (Σ dᵢFᵢ): the jvp of the bend/torsion energy gave NaN once in 4,000
       samples at 1 fs.
   - **N2 done 2026-11-28** (GOMD_DOCUMENTATION.md §4.41), at the user's
     "Yes, start N2". New `gomd/barostat.py`.
     - **Barostat:** isotropic C-rescale (paper Eq. 5 in ε = ln V, Itô; the
       V form's kT/V term cancels).
       - Every `--pcouple-every` steps (10) the molecular virial trace gives
         P_int at the end of the step.
       - The move is applied in the next step after the drift, before the force.
       - Molecular scaling (`virial` `scale`): rigid molecules, centres of mass
         and box × α, centre-of-mass velocities / α.
       - Coupling schedule and noise keyed by the absolute step, so restart
         segments continue one sequence. Restart `Time` is now written to 6
         decimals.
     - **Neighbor list:** the build positions scale with the box; the drift
       trigger is lowered by (1 − α_cum) r_list / 2 under compression.
     - **Driver:** `--ensemble npt` (and `auto` with NPT in `mdrun.params`,
       isotropic Pfix), `--pressure`, `--tau-p` (1 ps), `--compressibility`
       (4.5e-5/atm), `--pcouple-every`, `--barostat-seed`, `--barostat-check`
       (H_npt).
       - Log `V_A3 rho P_atm [H_npt]`, `<out>_npt.csv`. Restart and DCD carry
         the current box.
       - Refused with electrodes, MLIP, PME, `--dipole-lr on`,
         `--reference-parity`, `--no-drift-rebuild`.
     - **Tools:** `gomd/tools/npt_stats.py`, `gomd/tests/check_barostat.py`,
       `gomd/tests/check_npt_run.py`; self-test check 10 (19/19).
     - **Checks:**
       - molecular scaling exact (7e-15 Å);
       - the C-rescale step samples a toy's exact NPT distribution at three
         (τ_p, β_T), and a kT/V control fails at z +34;
       - forced compression: 0 pairs missed with the trigger term, 149k
         without;
       - restart round trip: V tracks to < 0.001 Å³ over 200 steps;
       - every recorded move's noise recovered to 2e-6.
     - **Classical `md-input`, 1 atm, 296.15 K:**
       - the input box shrinks 6 % (in tension at 296 K);
       - ρ 1.2507 / 1.2468 g/cm³ at two couplings 4× apart;
       - compressibility from ⟨δV²⟩ 1.21e-4 and 1.31e-4/atm, against
         1.28e-4 ± 0.10e-4 from dP/dV of NVT at ±2 % volume;
       - ⟨P_int⟩ +11 ± 6 and −1 ± 4 atm;
       - H_npt −0.03 to −0.04 kcal/mol/ps.
     - **Polarizable `md-input`** (tolpol 1e-8), 60 ps:
       - ⟨P_int⟩ −0.1 ± 6.8 atm, ρ 1.2621 g/cm³ (not converged: still contracting;
         about 1.276 after 30 ps more with PME, N3);
       - H_npt +0.68 kcal/mol/ps, the tolpol-1e-8 drift of NVT (+0.76);
       - noise recovered to 1.5e-6.
     - **Cost:** +10 % classical, +8 % polarizable per step (+19 / +15 % with
       the check).
   - **N3 done 2026-11-28** (GOMD_DOCUMENTATION.md §4.42), at the user's
     "Yes, start N3". The MTK barostat was not asked for and is not built.
     - **Coupling:** `--pcouple isotropic|semiisotropic|anisotropic` and
       `--pcouple-fixed AXES`, under one hydrostatic P0.
       - A group of n_g axes moves by dε_g = −(n_g β_T/3τ_p)(P0 − P_g) dt +
         sqrt(2 n_g kT β_T/(3Vτ_p)) dW, derived from the flat measure on the
         lengths. n_g = 3 is Eq. 5; {x y}, {z} is the paper's 9a/9b.
       - The virial costs one forward-mode tangent per group.
       - `mdrun.params` rescale flags F become fixed axes.
       - The run stops if a length falls below 2 r_list: a liquid's shape is
         free under these modes.
     - **PME in NPT and in the pressure:** `pme.tables(x, box=)` recomputes the
       influence function and the grid scaling from the box; the grid stays.
       `--dipole-lr on` stays refused.
     - **Checks:**
       - `check_barostat`: the group toy reproduces the exact length
         distributions (with the Jacobian ℓ^(n−1)) for every mode; per-axis
         scaling exact; PME at a traced box = a rebuilt pass; the PME virial =
         finite differences to 5e-10.
       - Self-test check 8c (20/20).
       - `check_npt_run` per group.
     - **Runs** (classical `md-input`, 1 atm, 100 ps each, from the N2 end):
       - semi-isotropic: ρ 1.2508, P_xy +13 ± 10, P_z +7 ± 14 atm, Lx/Lz →
         1.032;
       - anisotropic: ρ 1.2540, P_x/P_y/P_z within 1σ of 1 atm, Lx/Lz → 0.895
         (a liquid's free shape);
       - PME isotropic: ρ 1.2487, β_T 1.31e-4/atm;
       - H_npt −0.035 to −0.043 kcal/mol/ps in all three;
       - noise recovered to ≤ 2e-6 everywhere.
     - **Polarizable PME** (30 ps): ρ 1.2765. N2's explicit-k polarizable
       density (1.2621) had not converged; its volume was still falling. PME
       and kmax 7 differ by only 5.6 atm on one configuration.
     - **Cost** (ms/step):
       - classical NVT 6.65; NPT isotropic 7.3, semi-isotropic 7.6, anisotropic
         7.85; PME NVT 6.6, PME NPT 6.95;
       - polarizable NVT 25.4, NPT 27.2, PME NVT 23.85, PME NPT 25.05.
   - **Next:** task 4 is complete unless the user wants more (for example the
     MTK barostat, or surface tension in the semi-isotropic mode).
3. **Contracting SCF solver.** Converged E_pol needs tolpol ≈ 1e-8 (about 12
   Jacobi iterations instead of 4). ASPC warm starts would cut that, but are
   unsafe with the Jacobi step-change test. The reference's own warm-start
   SCF drifts its logged PE by +0.04 kcal/mol per step from a fresh
   evaluation. *2026-11-17, done:* PCG with a residual test, the
   variational energy and a predicted start is the default. It matches
   Jacobi's dipoles to 4.9e-14 and its 2,000-step NVE drift, with 2.3 T·μ
   products per step instead of 10.
4. **Profile on the GPU** with the new defaults (SHAKE ~11 sweeps, k-space
   charge–dipole force by autodiff, tighter tolpol), per phase. FFT-PME waits
   for this profile. *2026-11-17:* the profiler is in (`gomd.profile_step`,
   Colab cell 10) and has not been run yet.
5. ~~**Polarization force check.**~~ Done 2026-11-17:
   `gomd/tests/check_polforce_fd.py` checks the total induced force against
   −dE_pol/dx by finite differences (8.5e-4 relative, table-limited), with
   the taper on and off. It runs on the GPU, separately from the CPU
   self-test.
6. **Hybrid PFF/MLIP** (subtractive ONIOM region first), multiple time
   stepping with an MLIP correction, ML replacement of `solve_scf`.
7. Smaller items:
   - ~~The on-device neighbor list drops pairs silently past its capacity.~~
     2026-11-17: the build returns its pair count; an overflow stops the run.
   - RESPA (Large Steps > 1) is not ported; the driver warns.
   - The reference ignores the SHAKE tolerance in `mdrun.params` (it uses a
     hard-coded 1e-6).

---

## How to run

Google Colab: put the project at `My Drive/GOMD/code/GOMD` (with `pkg/`),
open `GOMD_colab.ipynb`, choose a GPU runtime and run the cells in order.
For UMA, add the Colab secret `HF_TOKEN` with access to `facebook/UMA`.

Command line, from the project root (folder containing `gomd/`, `pkg/`,
`md-input/`):

    python -m gomd.main_scan --input-dir ./md-input --ref-dir ./pkg \
        --steps 200 --print-every 50 --polarizable --tolpol 1e-8 \
        --out md-output/md_scan_polarizable.out
    # + --ensemble nve|nvt (default: mdrun.params)
    # + --mlip uma --compare-every 50            PFF dynamics, UMA alongside
    # + --mlip uma --propagate mlip               UMA dynamics, PFF alongside
    # + --reference-parity                        reproduce the reference pkg
    python -m gomd.selftest --input-dir ./md-input --ref-dir ./pkg
    python -m gomd.profile_step --input-dir ./md-input --ref-dir ./pkg \
        --polarizable --tolpol 1e-8 --out md-output/profile.txt
    # main_scan extras: --scf-solver pcg --scf-guess predict --skin 1.0
    #                   --no-drift-rebuild --nb-capacity 1.25

`--cpu` forces the CPU backend for debugging only.

Locally on the Windows laptop: WSL Ubuntu, micromamba env `gomd` (Python
3.12, jax 0.12 with CUDA 12, numpy, scipy, numba), RTX 5070 with 8 GB. G: is
not mounted inside WSL, so run from Git Bash in the project root:

    tools/wsl_run.sh -m gomd.selftest --input-dir ./md-input --ref-dir ./pkg
    tools/wsl_run.sh -m gomd.profile_step --input-dir ./md-input --ref-dir ./pkg \
        --polarizable --tolpol 1e-8 --out md-output/profile_local.txt

The script mirrors gomd/, pkg/ and md-input/ into `~/gomd_run` in WSL, runs
there, and copies md-output/ back.

---

## Change log

### 2026-11-29 — smooth PME is the default k-space sum, bulk included
At the user's "PME as default and make it still support explicit k" (doc §4.47).
- `--kspace auto` = PME 1.0 Å / order 6 everywhere. Explicit-k comes with `--kspace explicit`,
  with `--reference-parity`, or in a run without electrodes when `--kmax` is given.
- The bulk log line names the way back to explicit-k. The test helpers (`build_md`, `trace_step`,
  `profile_step`) default to PME too.
- Initial PE on `md-input`: classical 3314.5213 (explicit 3309.3696, parity 3414.4507);
  polarizable at 1e-8 −3735.0505 (explicit −3735.6122).
- Checked: NPT, pressure, the EDL cell, `--kmax`, the parity refusal, `check_restart` ALL OK,
  selftest 21/21. Docs updated. `GOMD_colab.ipynb` not edited. Nothing committed.

### 2026-11-29 — bulk k-space re-timed: PME against explicit k
At the user's "Re-time PME vs explicit k" (doc §4.46).
- Accuracy against PME 0.5 Å / order 8 (new `gomd/tests/kspace_bulk.py`, equilibrated
  `md-input`): the default explicit 7/7/7 is off by −8.07 kcal/mol in E_recip and +11.15 in
  E_pol, with a total-force error of 0.015 rms / 0.14 max kcal/mol/Å. PME 1.0 Å / order 6 is
  off by about 0.001 kcal/mol and 1e-4 kcal/mol/Å.
- ms/step, alternated: classical 5.1 → 3.6 (−29 %), polarizable 14.9 → 13.2 (−11 %) with PME
  1.0 Å / order 6. Coarser order-8 grids are as accurate but not faster.
- NVE drift with PME: polarizable +0.97 (explicit +1.11), classical 1 fs −0.109 (−0.133).
- `trace_step` takes `--kspace`, `--pme-spacing`, `--pme-order`.
- The default was not changed in this step (explicit k in bulk, the user's choice of 11-19);
  the next entry switches it at the user's request. Nothing committed.

### 2026-11-29 — speed-ups 3 and 4: fp32 polarization pair kernels, strided pair order
At the user's "Yes, 3 and 4" (doc §4.45).
- **Strided slot order** of the per-step compacted pair list (`main_scan --pair-stride`, default
  32): a GPU warp now scatters into 32 different atoms instead of one. Same pairs, new order.
- **fp32 polarization pair kernels with fp64 sums** (`--pol-precision mixed`, default; `fp64`
  and stride 1 with `--reference-parity`). fp64 differences, fp32 per-pair math, fp64 per-site
  sums; PCG, energy and k-space stay fp64.
- **Item 4 changed shape.** Fusing the last SCF product with the force pass is not worth it: the
  forces need the final dipoles, which exist only after that product's reduction. Instead the
  geometry pass precomputes four induced-force coefficients, and the force pass reads them.
- Against fp64: forces 9.5e-7, dipoles 3.7e-7 of the largest, E_pol 8e-6 kcal/mol (new selftest
  check 6b, 21/21). NVE drift unchanged (+1.11 vs +1.13 at 0.5 fs, +1.57 vs +1.60 at 1 fs,
  EDL +0.183 vs +0.184 kcal/mol/ps).
- ms/step, alternated: md-input polarizable 22.9 → 15.5–16.8 (−30 %), NPT/PME 23.8 → 15.6–17.4,
  classical 5.5 → 5.1, EDL with long-range dipoles 92.0 → 68.4 (38.0 h per ns), EDL classical
  unchanged.
- New `gomd/tests/bench_pol_mixed.py`, `gomd/tests/kernel_prof.py`. Nothing committed.

### 2026-11-29 — speed-ups 1–3: command buffers default, 1 fs on md-input, GPU neighbor list for MACE
The user chose items 1 and 2 first, then the GPU neighbor list (doc §4.44).
- **Command buffers.** New `gomd/xla_flags.py`; `main_scan --xla-command-buffers auto|on|off`
  (default `auto` = on for jaxlib ≥ 0.12). Every mode ends in the same state as without them.
  Gains: classical NVT −8 %, NPT −6 %, polarizable NVT and NPT/PME −4 %, EDL classical −2 %, EDL
  polarizable −0.6 %.
- **1 fs on md-input** (every bond rigid).
  - Drift: classical NVE −0.131 vs −0.050 kcal/mol/ps; polarizable +1.60 vs +1.13.
  - SCF 2.45 vs 2.34 products per step; 0 missed pairs.
  - NVT pressure and PE agree within error.
  - Wall time per ps halves (classical 5.9 s, polarizable 23.6 s).
  - The input's 0.5 fs is unchanged (`--dt 1.0`). `main_scan` warns for dt > 0.5 fs with
    flexible bonds (md-input3: 11,280, 6,400 to H).
- **GPU neighbor list for MACE** (`gomd/mlip/server.py: gpu_neighborhood`, default on CUDA,
  `+cpunl` for mace's).
  - The same edges as mace's list; forces within 1.6e-14 in fp64.
  - MPA-0 medium 74.8–77.0 ms/step (CPU list 87.5, OpenMM-ML 87.2–89.7); OMAT-0 small 60.0–62.8
    (OpenMM-ML 73.4–73.5). So GOMD is 13–18 % faster than OpenMM-ML with the same model.
- Selftest 20/20. Nothing committed.

### 2026-11-29 — MACE backend and the MLIP rows of the OpenMM comparison
At the user's "Yes, install" (PyTorch and MLIP packages):
- **New env `mlip` in WSL:** PyTorch 2.12.1 (CUDA 12.9), OpenMM 8.5.2, openmm-torch 1.5.1,
  openmm-ml 1.7, mace-torch 0.3.17, cuEquivariance 0.14. OpenMM 8.6's openmm-torch needs CUDA 13,
  which driver 577.03 does not support. The `gomd` and `openmm` envs are untouched.
- **UMA not run locally:** there is no Hugging Face login in WSL.
- **Code:**
  - `gomd/mlip/server.py` has a `mace` backend. It calls the raw model directly, as OpenMM-ML
    does; `+ase` in the settings goes through mace's ASE calculator instead. Settings: `default`,
    `fp64`, `cueq`, `cueq-fp64`.
  - Each eval reply carries the model's own time, and `mlip_md` reports it.
  - `--mlip mace` in `mlip_md` and `main_scan`; the default model depends on the backend.
  - `gomd/tests/check_mace_routes.py`, plus `benchmarks/openmm/omm_ml_mace.py` and
    `mace_breakdown.py`.
- **Checks (2,002-atom cluster):**
  - fp64 forces = −∇E to 4.2e-4 / 5.4e-4 kcal/mol/Å;
  - direct = ASE route to 1e-12 in energy and 1.3e-8 in force;
  - GOMD and OpenMM-ML agree on the initial energy to fp32 rounding;
  - selftest 20/20.
- **Results** (ms/step at 0.5 fs, float32 with cuEquivariance, alternated):
  - MACE-MPA-0 medium: GOMD 90.3 / 93.2, OpenMM-ML 87.6 / 92.8;
  - MACE-OMAT-0 small: GOMD 75.5–79.2, OpenMM-ML 74.4–74.7;
  - through the ASE route GOMD took 95.5;
  - so with an MLIP the two engines are at parity: the model and mace's CPU neighbor list are
    over 98 % of the step in both.
- **The two laptop crashes this day were the benchmark, not updates.**
  - Both were bugcheck 0x20001 (HYPERVISOR_ERROR), at 11:01 and 13:45, each within a minute of
    OpenMM-ML starting MACE on the 7,400-atom box.
  - That box needs 8.2 GiB, and under WSL the excess spills into shared memory.
  - At the user's request the laptop MLIP work now uses only the 2,002-atom cluster. The
    benchmark scripts cap PyTorch at 0.85 of the GPU, and the server keeps expandable segments,
    which fail cleanly instead of spilling.
- **Not run:**
  - MACE-OMOL-0 extra-large: about 18 times MPA-0 medium's features per atom, so tens of GiB;
  - MACE without cuEquivariance (runs out of memory on the cluster);
  - `main_scan --mlip mace` (md-input is 7,400 atoms).

### 2026-11-29 — head-to-head with OpenMM 8.6.1 on the RTX 5070 laptop
At the user's request: OpenMM installed in its own WSL env (`openmm`; GOMD's env untouched).
- New `benchmarks/openmm/`: export scripts (gomd env), `omm_port.py` (an OpenMM port of GOMD's
  classical model, matching its energy to 2e-5), and the batch.
- Results (docs/testing-and-performance.md, "GOMD against OpenMM on the same GPU"), ms/step at
  0.5 fs:
  - classical `md-input`: GOMD 6.6, OpenMM 1.16;
  - polarizable: GOMD APPLE&P 25.5, OpenMM induced dipoles 5.9, Drude 1.2;
  - EDL fixed-charge constant potential: GOMD 16.55, OpenMM 3.17;
  - EDL polarizable: GOMD 69 / 93, OpenMM Drude 9.4;
  - induced dipoles with constant potential: refused by OpenMM.
- Profile: gathers and scatters dominate; 2.1–2.7 ms/step of launch gaps.
- XLA command buffers cut the step by 15 % (classical) and 6 % (polarizable), same trajectories.
  Not yet the default.
- MLIP: not measured locally (no PyTorch or MLIP installed). Done later the same day (entry
  above: MACE, parity with OpenMM-ML).

### 2026-11-28 — task 4, N3: coupled box lengths, PME in NPT
**Code:**
- `barostat.coupling_groups`, `make_crescale(coupling=, fixed=)`: the group
  equation; a (G,) noise draw for several groups.
- `virial.virial(dirs=)`: one forward-mode tangent per group.
- `make_md_step`: per-group and per-axis barostat state, and a switch branch
  per group. `forces/pme.py`: `tables(x, q, box=)`, with the factors from the
  box.
- PME refusals lifted for bulk runs (in the virial, the step and the driver).
- Driver:
  - `--pcouple`, `--pcouple-fixed`;
  - `mdrun.params` rescale flags become fixed axes;
  - per-group CSV columns, box lengths to 8 decimals;
  - a stop when a box length falls below 2 r_list.
- Tools: `check_npt_run --pcouple/--pcouple-fixed`; `npt_stats` adds groups and
  the box shape.
- `check_barostat` 2b, 2c and 4; self-test check 8c (20 checks).

**Docs:**
- md-engine.md: the "Coupling of the box lengths" subsection and its validation;
  PME in pressure and NPT.
- inputs-and-outputs.md, getting-started.md, electrostatics.md,
  testing-and-performance.md, analysis-tools.md, README.
- GOMD_DOCUMENTATION.md §4.42.
- The N2 polarizable density is marked as not converged.

### 2026-11-28 — task 4, N2: C-rescale barostat, `--ensemble npt`
**Code:**
- New `gomd/barostat.py` (`make_crescale`, `crescale_delta`, density and
  compressibility helpers).
- `virial.make_virial` gains `scale`, the molecular scaling of the move.
- `make_md_step(barostat=, baro_nb_bound=)`:
  - the move between the drift and the force;
  - `carry['baro']`;
  - the compression term in the drift trigger;
  - one virial evaluation per step through `lax.switch`;
  - outputs `vol`, `box`, `p_int`, `hnpt`.
- Driver: `--ensemble npt` and its options, NPT from `mdrun.params`, the NPT
  log columns, `<out>_npt.csv`, closing NPT lines. Restart and DCD carry the
  current box; the pressure CSV takes each sample's volume.
- Loader: `ensemble` exposes `Pfix`, `box_rescale`, `OmegaW`, `flag4`.
- `io/restart.py` writes `Time =` to 6 decimals.
- New `gomd/tools/npt_stats.py`, `gomd/tests/check_barostat.py`,
  `gomd/tests/check_npt_run.py`; self-test check 10 (19 checks).

**Docs:**
- md-engine.md: an "NPT" section (barostat, options, outputs, cost,
  validation) and the restart and option rows.
- inputs-and-outputs.md: the `mdrun.params` barostat line, the NPT columns,
  `<out>_npt.csv`, exit codes.
- analysis-tools.md: `npt_stats`.
- testing-and-performance.md: check 10, `check_barostat`, `check_npt_run`,
  NPT cost and scorecard.
- getting-started.md: the NPT error messages.
- README: the Ensembles row.
- GOMD_DOCUMENTATION.md §4.41, plus §1, §2, §4.18, §4.19, §6 and §9.

### 2026-11-28 — task 4, N1: virial, pressure, bulk dispersion tail
**Code:**
- New `gomd/virial.py`:
  - `make_virial` gives the molecular, atomic and affine virial per term as
    the strain derivative of an fp64 energy at fixed dipoles, plus the kinetic
    and constraint parts;
  - `dispersion_tail`.
- `pol_field._field_pairs_exact`, and `polarization_full` `field_exact`: the
  SCF field with the exact erfc, for the virial.
- The loader exports `vdw_A` and `vdw_B`.
- `make_md_step(disp_tail=, virial=, pressure_every=, pressure_atomic=,
  pressure_diag=)`: the pressure is sampled inside the scan.
- Driver: `--pressure-every`, `--pressure-check`, `--dispersion-tail`, the
  `P_atm` log column, `<out>_pressure.csv`, the initial and closing pressure
  lines.
- **The PE of bulk runs now includes E_tail** (−105.08 kcal/mol on
  `md-input`); `--dispersion-tail off` or `--reference-parity` removes it.
- New `gomd/tests/check_virial.py`. Self-test check 9 (17 checks).

**Docs:**
- md-engine.md: a "Pressure" section, the dispersion tail, and the options.
- inputs-and-outputs.md: the column, the CSV and the summary lines.
- testing-and-performance.md: check 9 and `check_virial`.
- README: the feature rows.
- GOMD_DOCUMENTATION.md §4.40.

(N0, 2026-11-27, the box in the step state: §4.39 and OPEN item 2.)

### 2026-11-26 — user-facing docs; development record brought up to date
**Docs (no code changes):**
- New `README.md` and `docs/`: getting-started, inputs-and-outputs,
  md-engine, polarization, electrostatics, constant-potential,
  analysis-tools, mlip, testing-and-performance.
  - Every option and default in them was checked against the argparse
    definitions.
  - They copy nothing from `ff.dat`.
- `GOMD_DOCUMENTATION.md` refreshed to match the code:
  - §1 status and timings, including the long-range dipole term;
  - §2 layout;
  - §4.18 self-test checks 8 and 8b;
  - §4.19 options: `--dt`, the tolpol rules, what `--reference-parity`
    switches, the restart name, the chunk length, that electrode outputs
    need `--cpm-dv`, SIGINT;
  - §4.20 heading; §4.21 atomic writes;
  - notes on superseded statements in §4.23, §4.24, §4.26, §4.35, §4.36 and
    §4.37, and the felt_field ε∞ reading in §4.38;
  - §6 gaps: UMA status, departures from the reference, the slab
    depolarization issue, PME, trajectory output, stopping and failed runs,
    small behaviours;
  - §8 UMA cache, setup times, expected PE;
  - §9 roadmap.
- `md-input` description corrected at the user's word: the solvent is
  F5DEE (C₆H₉F₅O₂), not PEO. The system is 36 LiFSI in 320 F5DEE.
- **Figures:** a new `python -m gomd.tools.docs_figures` draws SVGs with
  numpy only, into `docs/images/`.
  - `system_bulk`: md-input, with one Li⁺ shell, lone pairs and the induced
    dipoles of one PCG solve.
  - `system_edl`: the md-input3 input cell (periodic, 131.6 Å) next to the
    205 Å slab box, with the 76.8 Å vacuum annotated as the space added for
    the 2D-Ewald (EW3DC) equivalence.
  - `system_mlip`: system.xyz and sphere_2000.xyz.
  - `edl_potential`: ψ(z) at 0 V and 2 V, with the long-range term on and
    off. Poisson drops: 1.9997 / 1.9980 V at 2 V; −0.0001 / −0.0015 V at
    0 V.
  - `edl_charge` and `edl_benchmark`.
- The figures were added to the README (new "Systems" section) and to
  polarization, mlip, constant-potential and inputs-and-outputs.
  constant-potential.md gains a "Benchmarks and consistency checks" section
  with a table of the checks; analysis-tools.md documents `docs_figures`.
- `gomd/species.py` names C6H9F5O2 `F5DEE` (PDB residue `F5D`).
- 2026-11-27, at the user's request: `system_bulk` and `system_mlip` redrawn as
  ball and stick, with bonds and spheres depth-sorted together.
  - Bulk: the 7,008 bonds from `connectivity.dat`, plus 1,316 lone-pair links.
  - MLIP: bonds inferred from distances (covalent radii × 1.2). This gives
    exactly 7,008 bonds for `system.xyz` and 1,894 for the cluster.
  - The EDL figure stays space-filling.
- **Naming:** the input format is called the "APPLE&P-styled format" (the
  user's choice). APPLE&P was the worked example, and a new input format is
  planned. Applied in README, docs/ and the headers of this file and the
  development record. Historical entries are unchanged.

### 2026-11-19 — constant potential P5: damped charges (old code's "rate"), slab dispersion
**Code:**
- `cpm.damped_solve`, `cpm.potential_q`;
- `make_md_step(cpm_rate=..., slab_disp=...)`; the carry gains `q_e` and
  `phi_ext` in damped mode;
- `forces/slab_dispersion.py` (grid energy + autodiff force; numpy
  references `reference_energy` and `surftrunc_energy_force`);
- the loader adds `vdw_type`, `vdw_C6` and `c6_charge_pairs`;
- driver flags `--cpm-rate`, `--slab-dispersion`, `--disp-bin`, with the
  log columns dV_el, W_q and `TE-W_q`;
- tolpol defaults to 1e-12 for damped charges with dipoles.

**Checks:** `gomd/tests/check_cpm_p5.py` 13/13 (doc §4.29). `check_cpm` 7/7,
`check_cpm_pol` 4/4 and `check_cpm_p4` 5/5 re-run; self-test 15/15.

**Findings while validating:**
1. The first work term held the dipole potential at q_n. That misses the
   dipoles' response (6.3 % at fixed positions) and velocity Verlet's cross
   term ½(F(q_n) − F(q_{n−1}))·ΔR, which together drifted TE − W_q by
   15–40 % of W_q. Averaging the external potential over two steps fixes
   both. A per-step decomposition with exact jumps and forces at q_{n−1}
   agrees to 5e-7 kcal/mol rms (classical) and 1.5 % (polarizable).
2. With dipoles at tolpol 1e-9 a residual +1.4 kcal/mol per 1,000 steps
   remained. It vanishes at 1e-12 and with a cold start. It is the
   predictor-correlated SCF error; the exact coupled solve does not show it.
3. Not faster with dipoles: polarizable damped is 69 ms/step at 1e-12
   (60 at 1e-9), against 65 for the exact solve.
4. Reading `WMI-MD.f` showed that run4-resize had `surftrunc` off
   (`lprofile` .false.).
5. The force-consistent tail correction differs from `surftrunc`'s force by
   1.4e-3 kcal/mol/Å rms (`surftrunc`'s missing-pair force from layers
   within rc double-counts the cutoff boundary term).

### 2026-11-19 — constant potential P4: ramp, charge and Poisson output, faster coupling; docs re-timed
**Code:**
- `cpm.solve / charge_terms / step / coupled_solve` take a potential scale;
  `make_md_step(cpm_ramp_steps=...)` sets s = min(1, step / N) and reports
  `psi_scale`; `main_scan --cpm-ramp PS` logs `dV`, `W_psi` and `TE+W_psi`
  (or `H_ext+W`).
- Per-layer electrode charges in the step (`cpm_layer_id`), written with the
  totals to `<out>_charges.csv` (`--charge-every`, 10).
- Time-averaged Poisson accumulation in the scan carry (`poisson=`, linear
  bin assignment); `poisson.profile_binned`; `<out>_poisson.csv` and the
  drop vs ΔV in the log (`--poisson-every`, 10; `--poisson-start`;
  `--poisson-bin`, 0.1 Å). `poisson.profile` now also assigns linearly.
- Cross-pair padding: unused slots of the electrode–electrolyte list hold
  out-of-range indices, and the gathers whose transposes are scatters use
  `mode='fill'`, so no scatter piles zeros into atom 0.
- Restricted PME for the electrode–dipole coupling (`pme.stencil / spread /
  potential_grid / field_from_grid`, `cpm.prep_coupling`, `cpm.cfield`;
  `cpm.cfield_full` keeps the full-pass form).

**Checks:** new `gomd/tests/check_cpm_p4.py` 5/5:
- restricted coupling = full pass to 5e-15;
- dW/ds = −Ψ·q to 4.6e-7;
- layer sums exact;
- Poisson accumulator = `poisson.profile` to 2e-13 V;
- TE + W_psi flat through a ramp (+0.02 vs W_psi 11.46 kcal/mol).

`check_cpm` 7/7 (Poisson drop now 1.9999 V), `check_cpm_pol` 4/4 (1.9997
V), self-test 15/15.

**MD** (`md-input3`, 2 V, NVE, 0.2 ps):
- classical, 0.1 ps ramp: TE + W_psi within ±0.8 kcal/mol, 16.0 ms/step.
- polarizable, 0.05 ps ramp: TE + W_psi within 3631.2–3632.6 kcal/mol,
  time-averaged Poisson drop 1.9998 V, 64 ms/step (69 before; 44 with fixed
  charges).

**Docs:** the V100 timings (9.2 / 56 ms/step, pre-2026-11-16 engine) were
still the headline numbers in both files. They are replaced by the RTX 5070
numbers (bulk 6.6 / 21.6 ms/step, slab and constant-potential runs) and kept
as history in doc §7. The M6 milestone and the roadmap are brought up to date.

### 2026-11-19 — constant potential P3: electrode charges coupled to induced dipoles
**Code:**
- `gomd/cpm.py`:
  - the per-step pieces are split (`prep`, `solve`, `charge_terms`);
  - `cfield` is C, the field of the electrode charges (PME + real-space
    Gaussian part), with Cᵀ taken by `jax.vjp`;
  - `dq_from_phi` gives Ã⁻¹ on the fixed-charge subspace;
  - `edip_energy_real` gives the real-space electrode–dipole energy;
  - `coupled_solve` eliminates q exactly and runs PCG on
    (α⁻¹ − arf − T − C Ã⁻¹ Cᵀ) μ = E_ff + C q₀.
- `solve_scf_pcg(extra_op=...)` (static).
- `make_md_step(pol_parts=...)` and `main_scan --polarizable --cpm-dv`.

**Checks** (`gomd/tests/check_cpm_pol.py`, `md-input3` at 2 V, all pass):
- coupled = alternating solve (11 PCG products vs 57 alternations);
- dipole residual vs an independently built field, 5.8e-7;
- forces = −dW/dx with q and μ re-solved, 1.1e-5 relative;
- Poisson drop 2.0031 V with the dipoles' bound charge (6.76 V without).
- The P2 checks and the bulk self-test (15/15) are unchanged.

**Debugging note:** the first force check failed by up to 60 % for every
variant, with or without electrodes and with or without dipoles. The default
pair kernel sums its energy in fp32 over 7.7 M pairs (steps of ~5e-4
kcal/mol), so finite differences at 1e-4 Å see only rounding; its forces
equal the fp64 ones. Every fp64 classical term passes finite differences to
≤1.2e-6. The check now uses the fp64 kernel.

**MD** (polarizable, 2 V, NVE, 200 fs):
- TE within ±0.9 kcal/mol, with 2.60 PCG products per step;
- electrode charges ±0.43–0.51 e (±0.21 e without polarization);
- about 69 ms/step (44 without constant potential).

### 2026-11-18 — constant potential P2: electrode charges at fixed potential
**Code:**
- `gomd/cpm.py` (doc §4.26):
  - Gaussian electrode charges, solved exactly each step:
    q = A⁻¹(Ψ − b), with a Lagrange multiplier for neutrality.
  - A is built once from real-space Gaussian pairs, the self terms and the
    dynamics' own PME response.
  - b is the PME potential of the electrolyte plus the real-space
    electrode–electrolyte pairs.
  - A second PME pass gives the forces. The PE is U − Ψ·q.
- `gomd/poisson.py`: the laterally averaged Poisson profile, including the
  induced-dipole bound charge.
- `main_scan --cpm-dv / --cpm-psi-lower / --electrode-eta`; the log gains
  Q_lower and Q_upper. Not yet with `--polarizable`, which is P3.

**Checks** (`gomd/tests/check_cpm.py`, all pass):
- potential constant under the exact reference to 5.6e-9 V;
- gauge (−½, +½) vs (0, 1) V to 4e-16 e;
- forces vs reference to 7.5e-6;
- force = −dW/dx with re-solved charges to 6e-8;
- empty capacitor +0.32 % of A·ΔV/(4πd), with the inner layer carrying
  105 % and the layers behind it alternating;
- image split 0.7508 / 0.2492 (theory 0.75 / 0.25);
- Poisson drop 2.0033 V at 2 V applied.
- The first run of check 1 failed at 5e-5 V because the test used the
  physical V·Å/e while the model's Coulomb constant is 332.08. The test now
  uses model units.

**MD:** `md-input3` at 2 V, NVE: U − Ψ·q + KE within ±0.8 kcal/mol over
200 fs. The electrode charges grow ±0.164 → ±0.23 e as the double layer forms.
15.7 ms/step (classical), against 16.4 without constant potential: no
measurable cost.

### 2026-11-18 — smooth PME
**Code:** `gomd/forces/pme.py` (doc §4.25) is SPME with the shared k-space
interface.
- force = q E, the exact gradient;
- `qmu_grad` by autodiff of Σ μ·E through the same pipeline;
- `phi` at every site, and per-call charges, for the constant-potential
  electrodes.

`main_scan --kspace auto|explicit|pme`: `auto` gives PME with electrodes and
explicit otherwise. `--reference-parity` keeps explicit.

**Checks:**
- `gomd/tests/check_pme.py`: PME = converged explicit-k to 4e-9 at a fine
  grid; force = −∇E to 8e-14; `qmu_grad` = analytic to 3e-9.
- Self-test check 8b (bulk): 3e-7. The self-test is now 15/15.

**On the `md-input3` slab:**
- PME 1.0 Å / order 6 is about 300× more accurate than explicit 7/7/25 and
  20× more than 8/8/35: force <1e-4 vs 0.035 / 0.002 kcal/mol/Å; electrode
  φ 0.1 µV vs 3.4 / 0.2 mV.
- It takes 3.5 ms per pass vs 20–84 ms, which brings the polarizable NVE
  step down to 44 ms (from 57–67).
- NVE is conserved.

**Bulk:** PME and explicit 7/7/7 are about even (the pass is 2.6 vs 3.6 ms;
the full step is within the laptop GPU's clock noise).

**Also found:** Gaussian electrode charges can enter k-space as points, with
their width as an exact short-ranged real-space correction. So PME needs no
special electrode handling, and electrode-site potentials are defined up to a
uniform constant, which neutrality removes.

### 2026-11-18 — constant potential P1: slab electrostatics (2D Ewald)
- **References** (`gomd/forces/ewald2d_ref.py`, fp64 numpy, point and Gaussian
  charges): the exact 2D Ewald sum, and the 3D sum in a vacuum-padded box plus
  the planar dipole term. Both give the energy, the potential at each site and
  the forces.
- **GPU:** `recip_shared` slab mode adds the planar term to the energy, the
  field (hence the SCF and the charge–dipole energy) and `qmu_grad`.
  `main_scan --slab-height` turns it on. New options: `--no-planar-term` and
  `--kmax`.
- **Checks** (`gomd/tests/check_ewald2d.py`, all pass):
  - exact sum independent of α to 2e-15;
  - analytic Gaussian pair energies to the predicted image term;
  - trapezoid → exact as exp(−2π·gap/Lₓ), reaching 2e-13 at a 48 Å gap,
    while it stays at 6e-2 without the planar term;
  - GPU = numpy to 2e-13; force = −∇E; `qmu_grad` = autodiff.
  - Bulk self-test still 14/14.
- **k-space on the `md-input3` slab** (`gomd/tests/kspace_convergence.py`):
  - the input's α 0.23 with kmax scaled to 7/7/25 leaves a force error of
    0.035 kcal/mol/Å rms (0.40 max) and 3.4 mV rms (10.6 mV max) on the
    electrode-site potentials;
  - 8/8/35 cuts these to 0.002 and 0.2 mV, below the real-space cutoff's
    error, but it runs out of memory in a full step on the 8 GB laptop
    GPU.
- **NVE, 200 fs, slab with planar term:** TE in the same ±1 kcal/mol band as
  before.

### 2026-11-18 — constant potential P0: fixed electrodes, graphite cell `md-input3`

**Input:** `md-input3/` is the user's interface run (`~/run4-resize` in WSL),
copied unchanged with a README:
- 17,544 sites: 3,584 graphite C in two electrodes of 4 sheets each,
  480 DME, 40 Zn(OTf)₂, 80 Pyr14TFSI;
- box 33.84 × 34.19 × 131.6 Å; the inner sheets are 107.7 Å apart;
- the old run was NVT at 300 K with no SHAKE, flexible sheets, and the two
  electrodes back to back across the z boundary.
- The Fortran `WMI-MD.f` in that folder has no constant-potential code. Its
  z slicing is the slab dispersion tail correction `surftrunc`.

**Loading fixes in `pkg`:**
- `params.h` raises the hard-coded array limits;
- Fortran `1.d-14` / `1.0d-9` literals in `mdrun.params` are accepted;
- `md-input` behaves exactly as before.

**`gomd/electrodes.py`** and `main_scan --electrode-lower/--electrode-upper/
--electrode-geometry/--slab-height` (doc §4.23):
- the electrodes are selected, flattened (graphene snapped to the ideal
  lattice) and frozen;
- an optional slab box adds vacuum outside the electrodes;
- terms among frozen atoms only are dropped, and so are frozen–frozen
  neighbor pairs;
- ndof becomes 46632 → 35880;
- the driver now refuses out-of-plane terms on mobile atoms, which GOMD
  never evaluated.

Restarts copy `params.h` and keep a scaled kmax_z. `main_scan --dt` was added.

**Results** (RTX 5070, polarizable, tolpol 1e-9):
- **Check script:** `gomd/tests/check_electrodes.py` all pass. The bulk
  self-test is still 14/14, and the bulk restart test still passes.
- **Frozen atoms:** moved 0 Å with zero velocity in every run.
- **Neighbor list:** 1.54 M frozen–frozen pairs left out (periodic box),
  leaving 7.75 M.
- **Speed:** 57 ms/step in the periodic box, 67 ms/step in the 205 Å slab
  (kmax_z 25). The old Fortran took about 225 ms/step on 40 MPI ranks.
- **NVE, 200 fs:** TE within ±1 kcal/mol (dt 0.5 fs) and ±0.4 (dt 0.25 fs),
  with no drift.
- **NVT from 313 K** (the electrolyte's temperature over its own 35,880
  dof):
  - H_ext fell 2.4 kcal/mol over 90 fs while about 1,000 kcal/mol of heat
    was removed; at dt 0.25 fs it fell 0.35.
  - So this is the thermostat's time-step error under strong heat flow, not
    the freezing. Bulk `md-input` cooling from 503 K shows it too: −3.0 per
    4,100 kcal/mol of heat removed. It is larger here because this input
    has no SHAKE.
- **Slab restart round trip:** the continuation tracks the uninterrupted run
  to 0.005 kcal/mol in PE, KE and H_ext.

### 2026-11-18 — UMA on Colab: what failed, and a 2,000-atom cluster

**UMA attempts on `md-input2/system.xyz` (7,400 atoms), in order:**
1. **Model load failed.** huggingface_hub's cache uses symbolic links, and
   Drive stored them as 79-byte text files. Fix: cache on the VM
   (`UMA_CACHE_ON_DRIVE` off).
2. **L4, `default` (= nitro):** out of memory at 21 of 22 GB on the first
   force evaluation.
3. **A100-40, `high-precision`:** first failed to import, because Colab's
   `MPLBACKEND` is unknown to the UMA venv. Fixed in the server (Agg).
4. **A100-40, `high-precision` again:** two evaluations completed:
   - PE −208,180,776.6 kcal/mol (−1219.94 eV/atom), |F| rms 18.7 kcal/mol/Å,
     ΣF 2.9e-4;
   - the same configuration twice gives identical E;
   - the third evaluation ran out of memory at 37.2 GB. The server now sets
     `expandable_segments`.
5. **A100-40, `default`:** out of memory at 38.7 GB on the first evaluation.
   Fairchem's presets turn activation checkpointing off. The server now also
   offers `lowmem` / `lowmem-fp64`, untested on fairchem.

**Energy resolution:** at |E| ≈ 2×10⁸ kcal/mol an fp32 sum can only resolve
~25 kcal/mol, so it decides whether finite-difference and NVE energy checks
are possible. Answered on the cluster below: the energy is resolved.

**Smaller system** (`gomd/io/make_subsystem.py`, user request: complete
molecules, real atoms only):
- `md-input2/sphere_2000.xyz`: a cluster in vacuum, R 18.56 Å, 2,002 atoms
  in 108 complete molecules (86 solvent, 11 Li⁺, 11 FSI⁻), neutral,
  pbc F F F. Closest contact between molecules 1.845 Å.
- The periodic `cube` variant overlapped at its faces (0.089 Å), so it was
  discarded.
- `pbc=False` is supported in `mlip_md`, the client and the mock.
- Mock NVE on the cluster: sd(TE) scales as dt²; forces = −∇E to 1.5e-4.

**First UMA run on the cluster** (`md-output/mlip_md_uma_nve_20261118-151039.out`;
Colab L4, uma-s-1p2p1 omol, `high-precision`, NVE, 200 steps of 0.5 fs):
- **Fits the 22 GB L4. 583 ms per evaluation**, ≈ 74 ps/day at 0.5 fs.
  Model load 9 s.
- **Initial state:** PE −57,078,476.47 kcal/mol (−1236.34 eV/atom),
  |F| rms 18.66 kcal/mol/Å, ΣF 2.1e-4. The same configuration twice gives
  identical E.
- **Energy is resolved to ~1e-3 kcal/mol**, not the fp32 step of 6.8 kcal/mol
  at that |E|. The residual roughness is the fp32 network itself.
  - Probe: ΔE = −|F|·s + ½k s², with k fitted from the 0.01 Å point. At
    1e-4 / 1e-3 Å the misfit is 1.7e-3 / 8.3e-4 kcal/mol at the start and
    5.1e-4 / 1.1e-5 at the end. It does not grow with s, so it is noise,
    not a wrong slope.
  - **Forces = −∇E within that noise.** With 2-point differences at
    h = 1e-3 Å the errors were 0.002–1.2 kcal/mol/Å (rms 0.4), which is
    ε/2h for ε ≈ 1e-3. That shows as "max rel diff 1.8e-1".
  - The check is now a 4-point stencil at h = 0.01 Å (`--fd-h`): truncation
    O(h⁴), noise ~0.1 kcal/mol/Å. On the mock: 7e-7, vs 1.5e-4 before.
- **NVE:** after the start-up, TE sd is 0.18 kcal/mol about its fit while KE
  swings over 230 kcal/mol. The drift, −0.0024 kcal/mol/fs, is not
  significant over 90 fs.
- **Start-up transient:** within the first 5 fs PE falls 366 kcal/mol and T
  rises 353 → 414 K, then settles at a 398 K mean; TE shifts −0.9 kcal/mol.
  That time is a quarter of an X–H vibration, so it is the bonds relaxing
  from the PFF's constrained lengths, with no bond velocity to start. The
  source state is also hot: 503.7 K over the PFF's constrained dof, at
  t = 1.5 ps of a 296.15 K NVT run. A UMA NVT equilibration should come
  before production or a dt-scaling test.

**First UMA NVT** (`md-output/mlip_md_uma_nvt_20261118-153123.out`; 2,000 steps
of 0.5 fs at 296.15 K, chain 1, OmegaQ 0.01, from the NVE restart; 602
ms/step):
- **The 4-point force check now resolves the forces:** max abs diff 0.044
  and 0.088 kcal/mol/Å at the start and end, vs up to 1.2 with 2 points.
  The relative diffs, 1e-3 to 7e-2, are larger only on the small
  components. Forces = −∇E to the energy's own noise.
- **T rang instead of settling:** 387 → 219 → 373 → 248 K, at the
  thermostat's own period (~600 fs for OmegaQ 0.01 1/fs). It averaged
  283 K with sd 46 K, and the thermostat removed 1,766 kcal/mol of heat.
- **H_ext fell 3.9 kcal/mol** (−0.0021 kcal/mol/fs), mostly while heat was
  being removed.

**Driver bug found from it, fixed in `gomd/mlip_md.py`:**
- **What was wrong:** `mlip_md` never enabled `jax_enable_x64`, so the
  thermostat (JAX, on the CPU) ran in fp32 and rounded v and the chain
  state every half step. `main_scan`, `profile_step` and `selftest` all
  enable it.
- **How it showed on the mock (cluster, 1 ps):** H_ext drift −0.0014 /
  −0.0022 kcal/mol/fs at dt 0.5 / 0.25 fs, not falling with dt. That is
  ~ −6e-4 kcal/mol per step. The 7,400-atom mock NVT of 2026-11-17
  (−0.004) had the same cause. NVE never used JAX and is unaffected.
- **After the fix:** +2e-5 / +1e-5 kcal/mol/fs, and sd(H_ext) 0.046 /
  0.011 kcal/mol, a ratio of 4.0, which is dt².
- **Chain length now defaults to 3.** With 1, the thermostat rings: sd(T)
  23.8 K vs 5.9 K with 3, the canonical value being 5.4 K (mock, 1 ps,
  same mean T). With 3 the H_ext drift is −0.00000.
- **Fresh chain on a length change:** a restart whose chain has another
  length starts a fresh chain, and the log says so.

**Second UMA NVT, fixed driver** (`md-output/mlip_md_uma_nvt_20261118-160311.out`;
1 ps at 296.15 K, chain 3, fp64, from the first NVT's restart):
- **H_ext drift +0.00002 kcal/mol/fs**, sd 0.089 kcal/mol about the fit,
  the same as the mock.
- **T rose 273 → ~296 K in ~350 fs, then held:** mean 295.02 K, sd 5.45 K,
  the canonical value being 296.15·√(2/6003) = 5.40 K.
- **Restart continuity:**
  - KE carries over exactly across both hand-offs (NVE → NVT → NVT).
  - PE carries over to 4e-4 and 8e-4 kcal/mol: UMA's noise between
    processes, since positions are written with 12 decimals.
- **The thermostat cost 57 ms/step on Colab** (644 vs 587 ms/step for the
  MLIP). The chain's unrolled scalar updates were dispatched one op at a
  time. Now `jax.jit`, compiled once: on the mock, chain 3 went from 19.4 to
  1.1 ms/step with identical results, and a resume reads the chain state.

**NVE time-step test** (`md-output/mlip_md_uma_nve_20261118-162854.out`,
`-163545.out`; both from the second NVT's restart at 296 K, 200 fs each):

| dt | steps | sd(TE) about the fit | drift | TE mean − initial |
|----|-------|----------------------|-------|-------------------|
| 0.5 fs | 400 | 0.0851 kcal/mol | +0.00002 kcal/mol/fs | −0.048 |
| 0.25 fs | 800 | 0.0214 kcal/mol | −0.00001 kcal/mol/fs | −0.021 |

- **The ratio is 3.98, which is dt².** UMA's energy noise, ~1e-3 kcal/mol,
  sets no floor at these step sizes.
- **No start-up shift from an equilibrated start.** The first NVE's
  −0.0024 kcal/mol/fs was its non-equilibrium relaxation.
- **Restart continuity:** both runs start from KE 1768.7403, exactly the
  NVT's last step. PE matches to 1.2e-3 and 1.0e-3 kcal/mol.
- **613 ms per evaluation**, NVE, L4.

### 2026-11-17 — task 2 started: lone-pair-free system + MLIP-only MD driver

MLIP runs are tested separately from the PFF, on systems without lone pairs.

- **`md-input2/`** (built once with `python -m gomd.io.make_lp_free`):
  - `system.xyz`: the `md-input` `coords.inp` state with the 1,316
    lone-pair sites removed, in extended XYZ. That is 7,400 atoms,
    H2880 Li36 C1920 N36 O784 F1672 S72, cubic 46.9566 Å, periodic.
  - It holds exactly what UMA takes (elements, positions, cell, pbc,
    charge 0, spin 1), plus velocities (m/s), masses and `site`, the index in
    the source system.
  - No connectivity and no force field. Read back exactly. Its velocities are
    a 344.7 K state over 3N − 3 = 22,197 dof, the same state that counts
    as 503.7 K over the PFF's 15,192 constrained dof.
  - A README records the provenance.
- **`gomd/io/xyz.py`**: extended-XYZ read/write (ASE-compatible layout,
  velocities in m/s).
- **`gomd/mlip_md.py`**: MD driven by the MLIP alone, from an XYZ:
  - velocity Verlet in the PFF integrator's units, with no constraints;
  - NVE, or NVT with the same Nose–Hoover chain module;
  - COM momentum removed;
  - `--fd-check N` checks the forces against finite differences of the
    energy, at the start and at the end;
  - `<out>_restart.xyz` carries the chain state, plus an optional
    trajectory.
  - The MLIP server and client are reused unchanged.
- **Colab cell 11** runs it on `md-input2` with UMA (after cell 5) or the
  mock.
- **Mock-MLIP validation (local):**
  - NVE drift ≤ 7e-5 kcal/mol/fs; sd(TE) 0.035 / 0.139 / 0.572 at
    dt 0.25 / 0.5 / 1.0 fs, ratios 4.0 and 16.5, which is dt².
  - Forces vs finite differences: 2.1e-4, the truncation error for
    h = 1e-3 Å.
  - NVT 2,000 steps: mean T 296.0 K.
  - The restart carries KE exactly and the chain state. The mock's own
    springs are rebuilt from whatever frame it first sees, so continuity
    across a restart has to be checked with UMA.
- **Not done yet: UMA itself.** It needs a fairchem environment, access to
  the gated `facebook/UMA` model, and enough GPU memory for 7,400 atoms.
  The doc warns a 15 GB T4 may not suffice; the local RTX 5070 has 8 GB.

### 2026-11-17 — restart output

- **Writer:** `gomd/io/restart.py` writes `coords.inp` from the input
  `coords.inp` as a template, so every site keeps its label and charge type:
  - positions are written with 12 decimals and velocities with 9;
  - the Nose–Hoover chain state is written for NVT runs;
  - all sites are wrapped into [0, L), and `Time` is advanced.
  It also copies the other inputs, so the next run is `--input-dir <restart dir>`.
- **`main_scan`:** `--restart-dir` (default `<out>_restart`, `none` to
  disable) and `--restart-every N`. Nothing is written after an overflow.
- **Colab cell 4:** `INPUT_DIR` (continue from a restart folder in
  `md-output/`) and `RESTART_EVERY` (default 10,000). Cell 6 prints the
  restart folder to use next.
- **Round trip** (`gomd/tests/check_restart.py`, polarizable NVT, 100 + 100
  steps):
  - read back through the reference parser: positions 1.4e-12 Å, velocities
    5e-10 m/s, chain state exact;
  - the continued run tracks the uninterrupted one: ΔPE 0.0002 at step 1 and
    0.14 at step 100; ΔH_ext 0.05 → 0.42 kcal/mol.
  - The step-1 offset is the SHAKE part of the last force, which
    `coords.inp` cannot hold.
- **End to end:** a 100-step run with `--restart-every 50`, then 50 steps
  from its restart. The second run starts with the same KE, PE within
  5e-4 kcal/mol, and H_ext continuing the first run's trend.

### 2026-11-17 — ensemble validation (NVE, NVT, constraints, induced forces)

Tools: `gomd/tests/ensemble_check.py` (`nve` / `nvt`; observables computed
on the GPU) and `gomd/tests/check_polforce_fd.py`. Reports are in
`md-output/ensemble_*.txt`. Everything starts from `coords.inp` on the RTX
5070.

**Induced forces = −∇E_pol** (finite differences on 8 atoms × 3 components,
tight SCF): max relative difference 8.5e-4, set by the piecewise-linear erfc
table. The taper on (rtaper 10 Å) agrees equally well. This closes OPEN item
5. The one outlier is a pair 7e-5 Å from rcut that the ±1e-4 Å displacement
carries across the cutoff: E_pol jumps there by ~1e-4 kcal/mol. The check
now detects such crossings and leaves them out.

**NVE, 1 ps per timestep, polarizable (tolpol 1e-8, PCG + predict):**

| dt | TE drift (kcal/mol/fs) | sd(TE) | sd(TE)/sd(KE) |
|---|---|---|---|
| 0.25 fs | −0.0009 | 0.384 | 3.1e-3 |
| 0.5 fs | −0.0004 | 0.420 | 3.4e-3 |
| 1.0 fs | +0.0007 | 0.770 | 6.2e-3 |

- **Drift:** negligible, with no trend in dt.
- **Fluctuation:** it does **not** scale as dt². A floor of ~0.38 kcal/mol
  is set by the hard dipole–dipole cutoff at 12 Å. The input has
  rtaper 14.5 > rcut 12, so no taper applies, in the reference too, and each
  pair crossing the cutoff makes E_pol jump by ~1e-4 kcal/mol.
- **Classical runs scale as dt²:** sd(TE) 0.061 / 0.154 / 0.583
  (ratios 2.5 and 9.6 against an ideal 4 and 16).
- **With a taper** (`--rtaper 10`): the floor is gone (0.056 / 0.162 /
  0.633), but a small dt-dependent drift appears (+0.0025 kcal/mol/fs at
  0.5 fs). Not adopted; the taper also changes the model.
- **Velocity along constrained bonds:** 0.000% of KE at every dt; rms
  0.2 / 1.0 / 4.0 m/s, scaling as dt². The SHAKE predictor–corrector keeps
  velocities consistent with the constraints, so no RATTLE step is needed and
  ndof is right.
- **ndof:** all 7,008 real bonds are constrained (21 per solvent molecule, 8
  per FSI⁻, no rings), so ndof = 320·45 + 36·19 + 36·3 = 15,192, as used.

**NVT, polarizable:** 15 ps equilibration, then 20 ps production.

| check | result |
|---|---|
| mean T | 296.14 ± 0.05 K (Tset 296.15) |
| sd(KE) | 51.31 ± 2.7 kcal/mol vs canonical √(ndof/2)·k·Tset = 51.29 (ratio 1.000) |
| H_ext drift | +0.00074 kcal/mol/fs (~0.4 kJ/mol/ns per atom) |

The classical NVT gives T 296.14 ± 0.11 K and an sd(KE) ratio of
1.12 ± 0.08, with H_ext drift −0.00004.

**Equipartition** (molecular center-of-mass temperature against T):
**not testable yet, because the system is still relaxing.**
- In NVT production, solvent T_com is 315 K (polarizable) and 316 K
  (classical), against T = 296 K.
- But PE is still falling by 6.6 and 4.5 kcal/mol/ps, and the gap closes over
  the run: polarizable solvent T_com goes 324 → 296 K over the ten 2-ps
  blocks, while the internal T rises 293.6 → 296.0 K.
- The gap persists in an NVE continuation (classical: solvent 305 against an
  internal 291.5 K), so it is not the thermostat.
- The 503 K `coords.inp` state is far from equilibrium. The relaxation
  energy goes into intermolecular motion, and the global thermostat cools
  every mode equally.
- Repeat the test from an equilibrated configuration. That needs restart
  output, which GOMD does not write yet.

**Also found:** the reference `dtau_func` = (r − ro)(r − rtaper)²/tauden is
not the derivative of its own `tau_func`. GOMD now implements the taper with
the true derivative (r − rtaper)(r − ro)/tauden, verified against
finite differences. It is inactive for this input.

### 2026-11-17 — induced-force pair term uses the reference erfc/exp tables

- The reference `compute_pol_forces` (`pkg/polarization.py:505`) evaluates
  erfc(αr) and exp(−α²r²) from the 16,384-knot tables in `ewald_tables.py`,
  as the SCF field does. GOMD's port had used exact fp64 `erfc`.
- `pol_forces(..., erfc_tab, exp_tab, dx_inv)` now uses those tables (via
  `pol_field._tab_lookup`), and `polarization_full` passes them.
- `gomd/tests/bench_polforces.py`, against exact fp64:
  - tables: max |ΔF| 2.7e-7 kcal/mol/Å (1e-8 of the largest force);
    7.91 → 5.81 ms;
  - fp32 transcendentals: 10× the error for the same speed, so not used.
- **Kernel trace:** the induced-force block went from 17.2 to 12.8 ms, and
  total kernel time from 38.9 to 34.6 ms.
- **2,000-step NVE: 27.6 → 21.6 ms/step.** Drift fit −0.00036 kcal/mol/fs
  and TE sd 0.42, both unchanged; PE within 0.003 kcal/mol of the previous
  run over 1,000 steps. Self-test 14/14.
- Polarizable step on the RTX 5070 today: 103 → **21.6 ms** (4.8×), at the
  same tolpol and the same energy conservation.

### 2026-11-17 — kernel-level trace of the fused step

`gomd/tests/trace_step.py`:
- builds the step as `main_scan` does;
- records 20 steps of the `lax.scan` with the JAX profiler;
- maps every GPU kernel to its HLO op, its name path (jit names plus the new
  `gomd_*` named scopes, which cost nothing at run time) and its source line.

XLA command buffers (CUDA graphs) hide the individual kernels, so the tool
turns them off (`--command-buffers` keeps them). That adds ~3 ms/step of
launch gaps: 4.3 ms off against 1.4 ms on.

Report: `md-output/trace_polarizable_RTX5070.txt`. Polarizable NVE, PCG +
predict, tolpol 1e-8. The laptop GPU was in a slower state here: 41.6 ms/step
wall, 38.9 ms of kernels, 328 launches per step. Shares of kernel time:

| block | ms | share | main kernels |
|---|---|---|---|
| induced forces | 17.2 | 44% | `pol_forces` pair fusion 8.4 (exact fp64 erfc/exp per pair); its scatters 4.7; k-space Q–μ matmuls 3.0 + 0.9 |
| SCF | 5.5 | 14% | T·μ scatters 4.7 (2.25 products/step) |
| classical | 5.3 | 14% | pair kernel 2.7, scatter 1.7 |
| k-space tables | 3.2 | 8% | cos/sin + S(k) 1.8, matmuls 1.2 |
| SCF field | 2.9 | 8% | scatters 2.0 |
| geometry | 1.6 | 4% | |
| neighbor rebuild | 1.1 | 3% | 2 rebuilds in 20 steps |
| compaction / SHAKE / lone pairs | 0.9 | 2% | |

Levers, largest first:
1. **The `pol_forces` pair fusion (8.4 ms)** evaluates erfc and exp exactly
   in fp64 for 2.9 M pairs, and fp64 is 7–9× slower than fp32 on this GPU.
   The SCF field already uses the 16,384-knot erfc/exp table, and the
   reference's force routine uses a fine erfc table too. Using the table, or
   fp32 transcendentals, here should save most of the 8.4 ms.
2. **Pair scatters (~13 ms)**: about ten passes per step. Precision does not
   matter (fp32 is as slow); the number of passes does. The classical and
   induced pair forces could share one scatter.
3. **k-space matmuls (~4 ms)** are memory-bound fp64 (nat × 709) passes.
   Merging them into fewer, larger passes should save 1–2 ms.

### 2026-11-17 — one shared k-space pass (correct, but no real speedup)

`forces/recip_shared.py` builds cos/sin(k·r) once per step and derives all
three reciprocal-space terms from it:
- the classical energy and force;
- the SCF field;
- the k-space Q–μ force, now in closed form instead of `jax.grad` of the
  field pass.

The table itself is factorized as exp(ik·r) = exp(ik_x t_x) exp(ik_y t_y)
exp(ik_z t_z). That needs 38 cos/sin evaluations per site instead of 709,
plus two complex multiplies per (site, k).

- **Agreement** with the separate passes (self-test check 8, 14/14):
  energy 9e-16, force 9e-15, field 7e-15, Q–μ force 2e-15.
- **Timed one evaluation at a time:** 16.0 → 6.0 ms (2.7×).
- **In the fused MD step:** 27.8 → 27.6 ms/step. XLA had already shared most
  of the common work inside the one jit'd step, so the separate-pass timings
  overstated the opportunity. The change stays: it is validated, and it
  drops the autodiff backward pass.
- Conservation is unchanged (drift −0.00035 kcal/mol/fs, TE sd 0.42), and PE
  stays within 0.001 kcal/mol of the previous run for 1,000 steps.
- Classical NVE, 2,000 steps: 6.6 ms/step on the RTX 5070; drift +0.00016
  kcal/mol/fs, TE sd 0.15.

**Lesson:** per-phase timings of separately jit'd pieces no longer predict
the fused step. The next profile has to time GPU kernels inside the fused
step, from an XLA/JAX profiler trace.

### 2026-11-17 — pair kernels: padding dropped, per-step rcut compaction

`gomd/tests/bench_pairs.py` timed one T·μ product on the RTX 5070 in several
layouts.
- The padded `(0,0)` slots were the problem: 838 K zeros added into atom 0 in
  every pair scatter.
- Sending them to a dropped index halved the product, 6.78 → 3.59 ms.
- A prefix-sum (scatter-free) layout reached about the same, 3.50 ms; a
  sorted `segment_sum` gave nothing (6.87); a dense full neighbor table was
  slower (9.06).

Two changes followed, each checked against a 2,000-step NVE run:

1. **Padding dropped** in every pair scatter: `town_product`,
   `_field_pairs_tab` (also drops pairs outside the cut), `pol_forces`, and
   the classical pair kernels. 46.2 → **32.9 ms/step**.
2. **Per-step compaction** (`compact_pairs`, `--cut-capacity 1.10`).
   - `force_fn` cuts the rlist list to the pairs inside rcut + 0.05 Å
     (2.67 M of 3.35 M; 2.94 M slots instead of 4.19 M).
   - Every pair kernel runs on that list. The margin covers both the fp32
     and the fp64 rcut tests.
   - An overflow stops the run, as for the neighbor list. The peak was 91%
     of capacity.
   - The compaction itself costs 1.3 ms. 32.9 → **27.8 ms/step**.

Conservation was unchanged at every stage (drift fit −0.00036 kcal/mol/fs,
TE sd 0.42). PE stayed within 0.001 kcal/mol of the previous run for 1,000
steps. The self-test passes 13/13.

Today's progress on this GPU, polarizable NVE, 2,000 steps, tolpol 1e-8,
same energy conservation throughout:

| configuration | ms/step |
|---|---|
| Jacobi, cold start (morning) | 103.0 |
| PCG + predicted start | 60.5 |
| + fast neighbor build | 46.2 |
| + padding dropped | 32.9 |
| + per-step rcut compaction | **27.8** (3.7×) |

Profile after both changes (`md-output/profile_polarizable_RTX5070_20261117b.txt`,
one evaluation each, compacted list):
- T·μ product 2.5 ms (was 9.2); field real-space 3.6 (12.8); induced-force
  pair term 7.8 (22.3); geometry 2.4 (4.8); classical pair 2.5 (8.0).
- The three reciprocal-space passes (Ewald 4.7, field 4.8, k-space Q–μ force
  5.7) now make up the largest group, about 15 ms.
- The small kernels each show a ~1.3 ms floor when timed alone, which is
  launch and sync latency; they are cheaper inside the fused step.
- The laptop clocks vary: the profiler's own MD section read 46 ms/step right
  after the 2,000-step run measured 27.8. Use the standalone runs for
  comparisons.

### 2026-11-17 — neighbor build 11.7× faster

- `build_neighbor_ondevice_count` was rewritten in two passes:
  1. candidates inside rlist are compacted, and rejected ones dropped through
     an out-of-range scatter slot;
  2. exclusions are removed on the ~3.4 M compacted keys, with int32 keys,
     and the list is compacted again.
- The old build sent every rejected candidate (about 73 M per build) to one
  dummy slot. That serialized the scatter.
- RTX 5070: **16 ms per build instead of 186 ms**. The output is element for
  element identical to the old build (`gomd/tests/bench_neighbor.py`), and
  overflow is still reported.
- 2,000-step polarizable NVE (PCG + predict, 1e-8): **46.2 ms/step instead of
  60.5**. It made the same 159 rebuilds, and the drift fit matches to five
  digits. PE stays within 0.0005 kcal/mol of the old-build run for 1,000
  steps. Rebuilds now cost ~1.3 ms/step.
- Versus the Jacobi cold-start 1e-8 run at the start of the day (103 ms/step),
  the step is now 2.2× faster on this GPU, with the same energy conservation.
- Self-test check 7 is new: the on-device build equals the host build. The
  one difference is a pair 9e-7 Å outside rlist, kept by fp32 rounding, which
  the old build had too. 13/13 pass.

### 2026-11-17 — PCG + predicted start is the default SCF

Three 2,000-step (1 ps) polarizable NVE runs from `coords.inp` on the RTX
5070. Logs are `md-output/nve_check_*.out`. Drift is a linear fit of TE from
step 10; "block" compares the means of the first and last tenth.

| run | drift kcal/mol/fs (fit / 2nd half / block) | TE sd | T·μ per step | ms/step |
|---|---|---|---|---|
| Jacobi, cold, 1e-8 | −0.0010 / +0.0008 / −0.00003 | 0.43 | 9.99 | 103.0 |
| PCG, predict, 1e-8 | −0.0004 / +0.0014 / +0.0005 | 0.42 | 2.34 | 60.5 |
| PCG, predict, 1e-6 | +0.0016 / +0.0034 / +0.0025 | 0.42 | 2.00 | 58.6 |

- PCG + predict at 1e-8 conserves energy as well as Jacobi and is 1.7×
  faster per step.
- The TE fluctuation is the same in all three runs, so it comes from the
  integrator (0.5 fs, 503 K start), not the SCF.
- PCG at 1e-6 drifts slightly upward and saves only 3%, so 1e-8 is the
  setting to use.
- All three runs rebuilt 159 times in 2,000 steps (139 on drift) and missed
  0 pairs. At ~186 ms per build, rebuilds are ~15 ms of the 60 ms step: the
  next target.

Defaults now:
- `main_scan`: `--scf-solver pcg --scf-guess predict`. `--reference-parity`
  falls back to Jacobi + cold start. `tolpol` still comes from
  `mdrun.params` unless `--tolpol` is given.
- Colab cell 4: `TOLPOL = 1e-8`, `SCF_SOLVER = pcg`, `SCF_GUESS = predict`.
- `profile_step`: `--scf-solver pcg`, with the predicted start in section 4.

### 2026-11-17 — first profile (local RTX 5070 Laptop, 8 GB)

Report: `md-output/profile_polarizable_RTX5070_20261117.txt`. Smoke test:
`md-output/smoke_pcg_predict_nve_100.out`. Laptop clocks vary, so read the
times as relative; the same MD step ran at 84–145 ms.

- **The old 100-step rebuild was not safe.** One list built at step 0:
  - after 25 steps (12.5 fs, from the 503 K start) a site has already moved
    0.73 Å, more than skin/2;
  - after 100 steps it has moved 1.47 Å, and 139 pairs inside rcut are
    missing from the list; 2,423 by step 200.
  - With the drift trigger, the smoke test rebuilt 8 times in 100 steps and
    missed 0 pairs.
- **The neighbor build is now a cost.** It takes 186 ms (about 1.9 steps).
  At one rebuild every ~12 steps that is ~15 ms/step, so a faster build is
  needed.
- **PCG halves the SCF cost** (cold start, T·μ products per solve):

  | tolpol | Jacobi | PCG |
  |---|---|---|
  | 1e-8 | 10 | 5 |
  | 1e-10 | 12 | 7 |
  | 1e-12 | 15 | 8 |

  - Energy error against the converged answer: Jacobi at 1e-4 (the
    `mdrun.params` value) is +19.07 kcal/mol; PCG is +0.006 at 1e-6
    (4 products) and +0.0002 at 1e-8.
  - With `--scf-guess predict` in MD: 2.25 products per step at 1e-8.
  - The two references agree to 4.9e-14 in μ.
- **Where the time goes** (one evaluation each, ms):

  | phase | ms |
  |---|---|
  | SCF, Jacobi 1e-8 (10 × ~9 ms products) | 89 |
  | induced force, main pair term | 22 |
  | field, real-space pairs | 13 |
  | three reciprocal-space passes | 28 |
  | classical pair kernel | 8 |
  | geometry | 5 |

- **Pair work is padded.** The kernels process 4.19M slots for 2.64M
  in-cutoff pairs (1.59×).
- **The scatter dominates a T·μ product.** A scatter of 2 × capacity rows
  alone takes 7.9 ms of the product's ~9 ms. `segment_sum` is no faster
  (7.8 ms), and fp32 hardly helps (6.8 ms). On this GPU the lever is fewer
  pairs or a scatter-free layout (full list, row reduction), not precision.
- fp64 is 7.4× slower than fp32 for elementwise math.
- Short NVE (100 steps, PCG + predict, tolpol 1e-8): TE 3971.30 → 3971.26,
  ±0.12. Too short to judge drift.

### 2026-11-17 — profiler, PCG SCF, neighbor-list checks (task 1)

**What the last L4 run showed.** This is
`md-output/gomd_polarizable_auto_20261117-170648.out`: polarizable NVT, 20,000
steps, tolpol 1e-4 from `mdrun.params`, 75.9 ms/step.
- H_ext steps up and down by about 34 kcal/mol, and the steps track ms/step:
  - about 67–71 ms/step goes with an H_ext near −251,480;
  - about 75–79 ms/step goes with an H_ext near −251,515.
- So the SCF flips between 4 and 5 Jacobi iterations, and each iteration moves
  E_pol by tens of kcal/mol. One iteration costs about 8 ms on the L4.
- Between the flips, H_ext drifts by −0.004 to −0.014 kcal/mol/fs.
- The input velocities start at T = 503 K, and the one-link chain with
  OmegaQ 0.01/fs takes several ps to settle near 296 K.

**Neighbor list.** The old rule was a fixed rebuild every 100 steps (50 fs)
with a 1 Å skin, with no check that the list was still valid.
- Now `scan_body` also rebuilds when any site has moved more than
  skin/2 − 0.01 Å since the last build. The test runs after the drift, on the
  exact force-evaluation positions, so it holds for any dt.
- The scheduled rebuild stays at the start of the step, as before.
- The first build now uses the placed lone-pair sites.
- Every rebuild counts the pairs inside rcut that the stale list was missing:
  count(fresh) − count(stale) at the same positions.
- The build returns its true pair count. An overflow stops the run, and the
  message gives the `--nb-capacity` to use.
- `--no-drift-rebuild` restores the fixed-interval rule. The missed-pair count
  then shows whether 100 steps was safe.
- The reference itself rebuilds on drift (`driftmax`, `pkg/main.py:698`).

**PCG SCF** (`solve_scf_pcg`, `--scf-solver pcg`):
- Solves A·μ = E with A = diag(1/α − arf) − T, using a diagonal preconditioner.
- Same stopping metric as the reference, max|α·r|² ≤ tolpol, but applied to the
  true residual. That makes a warm start safe (`--scf-guess predict`: quadratic
  extrapolation, history seeded with μ0).
- A cold start skips the product A·0.
- The logged energy is the variational −½E·μ − ½μ·r. It equals −½E·μ at
  convergence and has a second-order error before it.
- Jacobi stays the default until the profiler's section 5 and an NVE run
  validate PCG.

**Profiler** (`gomd/profile_step.py`, Colab cell 10), in five sections:
1. fp64/fp32 and scatter throughput.
2. List vs in-cutoff pair counts. The polarization kernels run over the whole
   padded capacity.
3. Every force phase timed on its own.
4. The scan step without rebuilds, plus drift and missed pairs at each
   checkpoint.
5. Jacobi vs PCG at tolpol 1e-4 … 1e-12 against tight references.

**Also:**
- `polarization_full.make_polarization_parts` exposes each stage.
- The polarization function returns `(E_pol, f_pol, μ, {'niter'})`.
- The log has an `scf_it` column (T·μ products per step) and warns when the
  SCF hits `--scf-max-iter`.
- `--skin` and `--nb-capacity` flags.

The Jacobi arithmetic is unchanged: `town_product` is the old inner function,
moved to module level.

### 2026-11-16 — NVT, MLIP (UMA), Colab, two energy-conservation fixes

None of the three uploaded tarballs had MLIP, Colab or ensemble code (the last
was byte-identical to the Nov 9 release), so these were built on the Nov 9
engine.

**NVT.** `gomd/thermostat.py` ports the reference Nose–Hoover chain (MTK,
5 × 5 Yoshida–Suzuki):
- Half steps around velocity Verlet, chain state restarted from `coords.inp`,
  SHAKE after the drift, COM-velocity removal each step as the reference.
- `--ensemble auto` follows `mdrun.params` (NVT for this input); NPT is
  refused with the reason. T and the conserved H_ext are logged.
- Half step vs the reference: 1.4e-14 relative (chains of 1 and 3).
- 10-step polarizable NVT trajectory vs the reference (tight tolerances, same
  forces): KE agrees to 2.4e-3 kcal/mol, and the fresh PE at the same
  positions agrees to 7e-3.
- The reference's *logged* PE drifts from its own fresh evaluation by
  +0.04 kcal/mol per step (0.42 after 10 steps), most likely from its
  warm-started SCF.
- The reference's clamp / NaN-reset / [0.1, 10] scale-clip guards are left
  out on purpose.

**MLIP.** UMA support lives in `gomd/mlip/`:
- `server.py` runs the MLIP in its own process, optionally from a separate
  virtual environment. fairchem-core 2.25 pins torch 2.13 and numpy < 2.5,
  and PyTorch and JAX must not share a process or GPU memory pool.
- `client.py` exposes `MLIPProvider(x) → (E kcal/mol, F kcal/mol/Å)`; only
  real atoms are sent, and elements come from the masses.
- `compare.py` logs PFF-vs-MLIP agreement: energy-difference drift, force
  RMSE / MAE / max / relative error / cosine, and per-element RMSE.
- Driver modes:
  - `--mlip uma|mock --compare-every N`: the PFF drives the dynamics in the
    on-device scan; the MLIP is evaluated at the same configuration every N
    steps.
  - `--propagate mlip`: the MLIP drives the dynamics (one host round trip per
    step), the PFF is evaluated alongside, and NVE/NVT work the same way.
- `mock`, a numpy elastic network, tests the path without fairchem.

**Energy-conservation fixes** (CPU, 0.5 fs, from step 2):

| Run | Conserved-energy behaviour |
|-----|---------------------------|
| classical NVE, Nov 9 (SHAKE 1e-6) | TE alternates ±4 kcal/mol every step; −0.05 kcal/mol/fs on even steps |
| classical NVE, SHAKE 1e-12 | ±0.1 fluctuation, −0.002 kcal/mol/fs over 20 fs |
| polarizable NVE, tolpol 1e-10, SHAKE 1e-12, reference forces | +0.13 kcal/mol/fs |
| same + k-space charge–dipole force | +0.006 kcal/mol/fs |
| polarizable NVT, same defaults | H_ext +0.005 kcal/mol/fs (TE −28 kcal/mol from the thermostat) |
| classical NVT, defaults | H_ext −0.013 kcal/mol/fs over 20 fs |

1. *SHAKE tolerance.* The reference ignores the `mdrun.params` value (1e-4)
   and uses 1e-6, at which the Jacobi loop stops after ~2 sweeps, leaving
   bond errors up to 3e-4 Å. The SHAKE-combined force then rings with period
   two steps, about 20 kcal/mol/Å on the heavy atoms, and TE swings ±4 kcal/mol
   (the reference too). Printing every 10 steps had hidden this. The default
   is now 1e-12 (~11 sweeps).
2. *k-space charge–dipole force.* E_pol includes the reciprocal-space charge
   field, but the reference forces omit its gradient (`compute_recipQmu` is a
   TODO in `pkg/`). GOMD now adds it exactly, with `jax.grad` at fixed μ
   (rms 0.19 kcal/mol/Å). Its power, −0.095 kcal/mol/fs, matches the drift it
   removes.
3. *SCF tolerance.* Not changed (it is an input), but the driver now warns:
   `tolpol` 1e-4 from `mdrun.params` leaves E_pol 19 kcal/mol unconverged
   (initial PE −3611.54 vs −3630.60 converged; the reference gives −3630.60
   at the same tight tolerance). `--tolpol 1e-8` is converged.
4. SHAKE after the drift now also runs in NVE, as in the reference. At the
   reference tolerance it is a no-op, so `--reference-parity` NVE is
   bit-identical to the Nov 9 engine.

**Colab.** `GOMD_colab.ipynb` was rewritten for Drive `My Drive/GOMD/code/GOMD`:
- Finds the project under `MyDrive` or `My Drive`, accepting `GOMD\code\GOMD`.
- Checks the layout and the torsion fix.
- Checks GPU and JAX in a subprocess; the notebook kernel never imports JAX.
- Builds an optional UMA environment (`uv`, fairchem, Hugging Face token
  from Colab secrets, model cached on Drive).
- Writes logs straight to `md-output/` on Drive and keeps a run history in
  `md-output/colab_runs.csv`.
- Plots the run and offers the self-test.

**Also:** `gomd.selftest` (OPEN item 4 of Nov 9); new flags `--tolpol`,
`--scf-max-iter`, `--shake-tol`, `--shake-max-iter`, `--reference-pol-forces`,
`--reference-parity`; `gomd.__version__` = 0.5.0.

### 2026-11-09 — torsion force fixed (energy drift root cause)

The NVE drift (~36 kcal/mol per fs) was a bug in the analytic torsion force,
present in both `gomd/forces/bonded.py` and the reference `pkg/forces.py`:
- Two sign-convention errors in the dφ/dx formulas: the dihedral sign
  (`−rij·n`) and the j/k coefficients (written for r_kj = x_k − x_j while the
  code uses rjk = x_j − x_k). The energy is even in φ, so energies were always
  right; the Fortran uses a different route, so this was a Python porting
  error.
- Fixed in both files: torsion force vs autodiff 5.6e-12, fixed reference vs
  GOMD 3.9e-14.
- Every earlier run had non-conservative torsion forces, so re-check any
  production data from `pkg/`.

### 2026-11-06 — clean version, renamed to GOMD

Package `md_jax/` → `gomd/`, folder → `GOMD/`, documentation rewritten.
Generated files, superseded drivers, one-off tests and unused reference scripts
were removed; every remaining `.py` is reachable from `gomd/main_scan.py`,
`gomd/selftest.py` or `pkg/main.py`.

### Earlier — M3 and M4

On-device neighbor list, `lax.scan` loop, segsum pair kernel (M4); full
polarizable force field wired into the loop (M3). See
`GOMD_DOCUMENTATION.md` §4 and §7.
