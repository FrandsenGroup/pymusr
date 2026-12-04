# Changelog

## 0.1.0 (2026-12-03)
First release.
- Pure-Python TRIUMF MUD (`.msr`) reader; facility-independent `Run` / `Histogram` containers (`Run.from_arrays` for other formats).
- Asymmetry from histogram pairs (musrfit alpha/beta convention, rebinning by summed counts, background with RF-period windows, exact error propagation, mixed binning with `concat`).
- Models: TF, ZF relaxation, static Gaussian/Lorentzian Kubo-Toyabe, closed-form static LF Kubo-Toyabe, general static powder functions for arbitrary field distributions in LF (`static_powder`, `PowderBasis`), strong-collision dynamics (product-integration Volterra solver), Redfield rates, multi-line precession (cos, cos with phase 0, Bessel J0).
- Fitting: single-run and global fits with shared parameters, fits to the raw asymmetry with alpha/beta as parameters, bin-averaged models, multi-start fits, profile-chi2 scans and intervals.
- Model selection (chi2 tests with a look-elsewhere correction), systematics by refitting variants (binning, time window, alpha, t0), wTF alpha calibration.
