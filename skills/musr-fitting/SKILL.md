---
name: musr-fitting
description: >-
  Lessons, checklists and known pitfalls for muon spin rotation/relaxation (muSR) data
  reduction and fitting, mainly with the pymusr Python package (also relevant to
  musrfit-style analyses). Covers reading TRIUMF MUD files, building asymmetries
  (alpha/beta convention, binning, backgrounds, t0), calibrating alpha and the full
  asymmetry with weak TF, ZF fits of ordered magnets (counting precession frequencies,
  cosine vs Bessel line shapes, fast early relaxation), LF decoupling and spin dynamics
  (Kubo-Toyabe, static powder functions for broad internal fields, strong-collision and
  Redfield models), global fits, profile-chi2 errors, model selection and systematic
  errors. Use when analysing, fitting or interpreting muSR data, or writing muSR analysis code.
---

# muSR fitting

These are lessons learned the hard way. Follow them unless the user says otherwise.
The package is `pymusr` (`pip install -e .` from its repository; `import pymusr as pm`). If an
`examples.md` file is in this folder, it holds worked examples and dataset-specific notes.

## 0. Before fitting

- Ask, or find out from the data, which runs are wTF, ZF and LF, at what temperatures and fields, and which runs belong to fine temperature scans.
- Read the experiment's own logbook notes; temperature drift and changes to the setup matter.
- Ask whether the user has earlier fits (for example from musrfit). Use them as a starting point and for comparison, not as ground truth.
- Keep every analysis as a script whose outputs go into per-analysis folders (`results/wtf`, `results/zf`, `results/lf`, ...). Write a parameter table (txt), a JSON file with everything needed to redraw the figures, and figures with residuals.
- Ask before committing to interpretation choices (sample vs instrument, which model to publish), and record each decision.

## 1. Data and asymmetry

- **TRIUMF MUD:** `pm.read_run("file.msr")`. Independent variables (magnet currents, temperatures) are in `run.meta["ind_vars"]`.
  - At TRIUMF the header field is the *longitudinal* Hall probe. A weak TF from a transverse coil can read about 0 G in the header, so identify wTF runs by the coil current (for example `/Lampf_Y` for the LAMPF spectrometer at M20).
- **Asymmetry convention (musrfit):** A = (α f − b)/(αβ f + b). The TRIUMF default pair is f = `Back`, b = `Forw`.
  - Fit the *raw* asymmetry, with α and β as model parameters; pymusr does this.
  - Never rescale the data by α before fitting: that correlates the errors and the parameters.
- **Rebinning:** sum the counts, then form the asymmetry. Averaging asymmetries is biased at low counts. Join fine early bins and coarse late bins with `pm.concat`.
- **Bin averaging:** average the model over each bin (`n_sub=4–8`)
  - when relaxation is fast compared with the bin width;
  - when precession is fast in fine bins (a 10 MHz cosine in 10 ns bins loses about 2%). `oscillations` lines are averaged exactly (analytically) whenever `n_sub > 1`.
- **Summing runs:** add histograms (`pm.sum_runs`), not asymmetries.
- **t0:** the header t0 is a DAQ setting, typically known to about 1 bin.
  - χ² cannot pick t0 or the bin width, because shifting them changes the binned data themselves. Evaluate them as systematics by refitting (`pm.systematics.t0_variants`).
  - Start early-time fits 1–2 bins after t0 (for example t_min = 0.01 µs).
  - Look at the raw counts around t0 in both histograms: a detector veto or dead window can depress one histogram for several ns after t0 (seen as an asymmetry spike), and the header t0 of one histogram can be off by a few bins. Start at the header good bin and override a wrong t0 explicitly.

## 2. Calibration

- **Calibrate α and A_tot with a weak TF (20–50 G)** in a phase where the whole signal precesses: the paramagnetic phase, or a reference sample (`pm.calibration.calibrate_alpha_wtf`).
- **α changes with the LF field** (the positron trajectories change). Calibrate it at every LF field, for example with paramagnetic LF runs fitted globally with A_tot shared and α per field. Then pick it with `alpha_for_field`.
- **Fix α in ZF and LF fits:** it is degenerate with any non-relaxing amplitude. Fix A_tot as well when the signal has components that dephase within the dead time or the first bin.
- **α drifts during a multi-day experiment** (changes of ~1% between days have been seen). Calibrate it per epoch from wTF runs interspersed in the temperature scans, and carry ±σ_α as a systematic.
- **A_tot can depend on temperature even in the paramagnetic phase** (an ~10% gradual loss between room temperature and ~50 K has been seen). Normalize volume fractions to a reference measured close to the temperatures of interest, and record the discrepancy.
- **Transferring α(B_L) to fields measured only near a transition:** do not fix A_tot there, because an LF-induced loss of signal masquerades as a shift of α. Instead fix α at the fields calibrated elsewhere, share A_tot among the LF runs at that temperature, and fit α only at the new field. Quote the spread between the hypotheses as a systematic. At large LF (3–4 kG at LAMPF), α can fall by tens of percent.
- **Early fast relaxation:** an early relaxation in the paramagnetic phase can come from the instrument (an efficiency transient after t0) or from the sample (short-range correlations, a fast-relaxing fraction).
  - Test it: does it grow on approaching T_N? Does it decouple in LF? Is there a reference (Ag) run?
  - The user decides the interpretation. Do not silently add an instrumental term.
- **Amplitudes:** bound them below at 0, and enforce the sum rule (Σ amplitudes = A_tot) when A_tot is fixed.

## 3. Zero field, ordered magnets

- **Baseline:** a low-temperature ZF spectrum typically has precession lines, a fast fraction (unresolved large or broad fields that dephase within a few bins), an intermediate relaxation, and a slowly relaxing ~1/3 tail.
  - Without an intermediate non-oscillating term, overdamped fake frequencies appear near transitions.
  - A single stretched exponential for the whole non-oscillating part often runs to β at its lower bound. That is a sign the model needs two terms.
- **Searching:** free-phase cosine fits get stuck in local minima.
  - Search with φ = 0 as well as with φ free.
  - Use multiple starts: the previous temperature's frequencies, earlier fits, and FFT peaks of the residuals.
  - Do backward elimination (drop each line in turn from the n-line fit) and forward addition. `pm.LineSearch` automates both, together with the selection rule below.
  - A common time offset (`oscillations(..., time_shift=True)`) absorbs a t0 error for all lines at once, instead of free per-line phases.
  - Narrow, undamped lines at harmonics of the accelerator RF are suspect: check them with `pm.selection.flag_rf_lines` and against a paramagnetic or reference run.
- **Number of lines:** use χ² tests (`pymusr.selection`), not 2σ amplitudes. A strongly damped line's amplitude correlates with the fast fraction, so its marginal error is large even when the line is clearly needed.
  - **First line:** the look-elsewhere correction applies. With 0.5–12 MHz in a 1.5 µs window there are about 23 trials, so p = 0.01/23 gives Δχ² > 18.0 for 3 parameters.
  - **Further lines found by a band search:** apply the same look-elsewhere threshold. A second or third line found by scanning the band has as many chances to match noise as the first; with only 11.34 for further lines, narrow artifacts get accepted.
  - **Lines tracked from a neighbouring temperature** (within ~15% in frequency): Δχ² > 11.34 (p = 0.01, 3 parameters). Test every line against the best (n−1)-line fit seeded with that line dropped, because the remaining lines can migrate. `pm.LineSearch` implements these rules.
  - **Seed a temperature scan from both sides of a transition.** A scan seeded only from the low-T side can miss a line that the tracked threshold would accept when seeded from the other side.
  - **Track against the branch, not only the neighbour.** Where temperature steps are coarse or a branch moves quickly (near T_N, or across a second transition), a line can shift by more than the ~15% window between measured points. It then counts as "new" in both scan directions. Fit ν(T) of the branch where it is well determined. Test the line at the extrapolated frequency (tracked threshold, and all drop costs). Profile its amplitude with ν and λ fixed to get an upper limit when it is not detected.
  - **Each line must also** have a determined frequency (Δν/ν < 10%, or a closed profile interval), not sit at a bound, and be underdamped (ν ≥ ~0.4 λ).
  - **Exact thresholds:** if needed, fit simulated null spectra.
- **Frequency errors:** for heavily damped lines the covariance error is inflated by the ν–φ correlation. Use the profile-χ² interval (`pm.profile`, `pm.profile_interval`).
- **Line shape:** in ZF, a discrete commensurate field gives cos(2πνt) with **phase 0**. A free phase has no physical meaning; it absorbs line-shape and t0 effects.
  - If the free phase stays within about ±30° and fixing it costs Δχ² of only a few, use φ = 0.
  - If it moves far from 0 (> ~40°), the field distribution is broad and skewed: use J0(2πν_max t) (`oscillations(n, "bessel")`), the powder line shape for a sinusoidally modulated (incommensurate) field. Here ν_max is the *edge* of the distribution, so mark it differently from cosine frequencies in ν(T) plots.
  - Report Δχ² against φ = 0 and against a free phase.
- **Wipe-out of oscillations:** check whether the signal fraction is lost (too fast to resolve, i.e. large fields or broad distributions) or redistributed into relaxing components.
- **Fake lines in the paramagnetic phase:** a non-exponential early relaxation can produce one heavily damped low-frequency "line" (λ comparable to 2πν) that passes the χ² thresholds. Accept ZF lines above the ordering temperature only if wTF shows a static volume fraction.
- **Branch ratios:** follow the ratios of frequencies of different lines vs T. Constant ratios mean one order parameter seen at several sites; changing ratios mean a T-dependent structure or overlapping sites. Fit ν(T) per branch before sharing T_N and β.

## 4. Longitudinal field

- **Static decoupling:** for a local field of magnitude b, the long-time polarization goes from 1/3 (B_L ≪ b) to 1 (B_L ≫ b), as P∞(B_L/b) (`pm.models.p_inf`).
  - If 1 kG restores only part of the polarization, some muons see fields of several kG. They may be unresolved in ZF and appear only as the fast fraction.
- **Models:**
  - Nuclear dipolar fields: the static LF Gaussian Kubo–Toyabe (`kubo_toyabe_lf`, closed form).
  - Ordered magnets with resolved lines plus broad fields: static powder functions over field-magnitude distributions, using `static_powder` or `PowderBasis` for fast fits. A Gaussian magnitude distribution and a Maxwellian usually fit equally well, so the data establish the field scale, not the shape.
- **Fit the scan globally:** ZF plus all LF runs at one temperature, with α per field and shared physical parameters (`pm.fit_global`, `"alpha#<field>"` group keys). Quote bounds from 2σ profiles.
- **Dynamics:**
  - **Strong collision** (`strong_collision`, `kubo_toyabe_dynamic`): an applied field can only *reduce* the relaxation. If ν is free per field and grows with B_L, the model is ruled out.
  - **Fast-fluctuation (Redfield)** limit: λ(B) = 2Δ²ν/(ν² + γ²B²). Fit λ against B_L for ν and the fluctuating field Δ/γ. A rate that barely decouples by 1 kG means ν ≳ 10⁸ s⁻¹.
  - **Field-independent tail relaxation:** not slow fluctuation of the whole local field. It comes from a fast, small-amplitude process, or from static inhomogeneity.
- **Calibration entanglement:** if α_LF was calibrated on the same runs, the slow-part parameters at that temperature are partly tied to the calibration. Say so.
- **Two fluctuation channels:** if λ(B_L) drops quickly at low field and then flattens, fit a Redfield term plus a field-independent constant: fast exchange fluctuations (constant) plus a slow component (Redfield ν, Δ). A single Redfield term then fails badly.
- **Field-induced static magnetism:** compare the amplitude visible after the first ~30 ns in a fixed LF with the ZF value vs T. An LF-only loss above T_N shows field-induced quasi-static fields (e.g. field-stabilised FM clusters).

## 5. Errors and reporting

- Report the statistical error (unscaled covariance, or a profile interval) and the systematic error separately.
  - **Systematic:** the largest change within each family of refits, added in quadrature over families (`pm.systematics.refit_variants`). Typical families: bin width (half and double), t_min (later start), α ± 1σ, t0 shifts.
- Check χ²_r per run and per field in global fits, look at the residuals, and flag parameters at bounds.
- Compare nested models with Δχ² (and AIC/BIC for non-nested ones). State the Δχ² in the write-up.
- **"Same spectrum?" tests between runs** (field history, reproducibility): fit them jointly with the parameters of interest shared, but keep amplitudes that are degenerate with α (the non-relaxing tail) per run. Otherwise small α differences between epochs give huge, spurious Δχ². Start the joint fit from each run's own best fit.
- Low-statistics runs analysed without seeds can lose lines (n drops), a selection artifact rather than physics. Check against a template fit with the line shapes fixed.
- **Plots:** data with error bars, the model averaged over the bins, residuals. Use distinct symbols for different line shapes or model classes. Show runs with known problems (such as temperature drift) faded rather than silently dropped.

## 6. Interpreting

- **Frequencies to fields:** B = ν/γ_μ, with γ_μ/2π = 0.01355388 MHz/G.
- **Relaxation to field widths:** Δ = γ_μ σ_B. A fast ZF relaxation λ with no oscillation implies σ_B ~ λ/γ_μ, which LF must confirm.
- **Muon sites:** several frequencies usually mean several sites (or several magnetic environments). DFT muon-site calculations are the standard way to assign them.
- **Neutron and X-ray comparison:** μSR is local and sensitive to fluctuations from 10⁴ to 10¹¹ s⁻¹. Diffraction and diffuse scattering are energy-integrated, so they cannot tell static from dynamic disorder.
