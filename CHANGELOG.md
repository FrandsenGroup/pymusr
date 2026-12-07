# Changelog

## 0.2.1 (2026-12-06)
- Viewer: `pymusr-view --check` and `pymusr-view` recognise a common Windows failure and say how to fix it: a venv
  made from a conda Python whose environment contains conda's own Qt loads that Qt instead of the one in pip's
  PySide6/PyQt6 ("DLL load failed ... procedure could not be found"). Other "DLL load failed" errors get a
  general hint. New helpers `viewer.diagnostics.conda_qt_conflict` and `qt_import_hint`.
- README: install from PyPI (`pip install "pymusr[gui]"`), and a note on installing with conda on Windows.

## 0.2.0 (2026-12-06)
New: interactive viewer `pymusr-view` (`pip install "pymusr[gui]"`), `pymusr.spectra` (Fourier spectrum, integrated
asymmetry), automated ZF line search (`pymusr.linesearch`), `sum_runs` and exact bin averaging of precession lines.
Behaviour change: `histogram_pair` / `build_asymmetry` given only one of forward and backward now complete the pair
(previously the given title was ignored).

- `sum_runs(runs)`: add the histograms of several runs (checks binning, t0 and good ranges; event-weighted
  temperature; `meta["summed_runs"]`).
- `models.oscillations(..., time_shift=True)`: one time offset `dt` common to all lines (absorbs a t0 error
  without per-line phases).
- Exact bin averaging of precession lines: models may provide `binned(t, width, n_sub, **p)`, which the fitter
  uses when `n_sub > 1`. `oscillations` averages cosine lines with exponential damping analytically, so fast
  lines in coarse bins are no longer distorted by sub-sampling (a 100 MHz line in 1.5625 ns bins with
  `n_sub=2` was off by ~1% of its amplitude); Bessel and Gaussian-damped lines and the baseline are still
  sub-sampled.
- New module `pymusr.linesearch` (`LineSearch`, `LineSearchResult`): automated search for ZF precession lines
  (forward addition from residual-spectrum peaks and seeds, backward refinement) and selection by chi2
  thresholds with the look-elsewhere correction for every band-searched line, a plain threshold for lines
  tracked from neighbouring temperatures, per-line drop costs and an underdamping requirement.
- `selection.rf_harmonics` and `selection.flag_rf_lines`: flag narrow lines at harmonics of the accelerator RF.
- New interactive viewer `pymusr.viewer` (`pymusr-view` command; extra `pymusr[gui]`). It shows two panels side by side with asymmetry and Fourier spectra. Each panel has its own window and binning (sliders and text fields), overlays with vertical offsets, per-run α (default 1), run loading by number and data export. Its Qt-free core, `pymusr.viewer.core`, provides `binned_asymmetry`, `fourier_spectrum` (amplitude-normalised, with gaps allowed), `parse_run_numbers` and `find_run_files`.
- Viewer histogram window: raw counts with draggable t0, good-range and background markers (or typed values). Edits are per-run overrides that propagate to the asymmetry panels, with reset to file values and copy to other runs. `viewer.core.apply_overrides` and `histogram_info` were added.
- `background_level(counts, range, ns_per_bin, rf_period_ns)`: the background estimate of `build_asymmetry`, now public (no change in results).
- Viewer maintenance:
  - `pymusr-view --check` (environment report and headless self-test, including a simulated mouse drag), `--version` and `--reset-layout`. The check warns about packages loaded from the per-user site-packages folder or `PYTHONPATH`.
  - `histogram_pair(run, forward, backward)` is now public; the viewer uses no private pymusr functions.
  - The viewer works with matplotlib toolbar modes given as strings (old versions) or as enums (new versions).
  - CI: headless viewer tests on Linux, Windows and macOS with PySide6 and PyQt6, a job at the minimum versions (`constraints/gui-minimum.txt`), and a weekly scheduled run.
- New module `pymusr.spectra`:
  - `fourier_spectrum` (moved from `pymusr.viewer.core`; unchanged);
  - `integrate_asymmetry` and `integrated_asymmetry_scan`, which compute the integral and mean of the asymmetry over a time window, with errors, for one run or a series of runs.
- `with_histogram_settings(run, settings)` and `check_histogram_settings` in `pymusr.run`: apply or validate t0, good range and background changes. They replace `viewer.core.apply_overrides`, and invalid values now raise ValueError.
- `default_pair(titles)`. `histogram_pair` / `build_asymmetry` given only one of forward and backward now complete it with the other member of the default pair. Previously the given title was silently ignored.
- Viewer:
  - integrated-asymmetry window: plots against temperature, field or run number, follows the panel settings, and exports a table;
  - Analysis menu (Ctrl+H histograms; Ctrl+Shift+1/2 integration);
  - `ViewerWindow.add_runs(runs)`;
  - exports record the histogram pair and changed histogram settings.
- Viewer code structure:
  - `app.py` is split into `widgets`, `panels`, `histograms`, `integration` and `app`.
  - The run model (`RunEntry`, with validated α and overrides), the pair and histogram information, display rebinning and the export formats moved to the Qt-free `viewer.core`.
  - Tests check that `core` imports no GUI, and that the GUI modules use the library only through `core`.
- README: fixed a broken line in the `LineSearch` example.

## 0.1.1 (2026-12-05)
First release on PyPI (`pip install pymusr`). No changes to the analysis code.
- Tested on Python 3.9-3.14 on Linux, Windows and macOS (GitHub Actions).
- Packaging: the version is defined once (`pymusr.__version__`); license metadata in the current
  standard form (`license = "MIT"`, `license-files`); release workflow that publishes to PyPI.

## 0.1.0 (2026-12-03)
First release.
- Pure-Python TRIUMF MUD (`.msr`) reader; facility-independent `Run` / `Histogram` containers (`Run.from_arrays` for other formats).
- Asymmetry from histogram pairs (musrfit alpha/beta convention, rebinning by summed counts, background with RF-period windows, exact error propagation, mixed binning with `concat`).
- Models: TF, ZF relaxation, static Gaussian/Lorentzian Kubo-Toyabe, closed-form static LF Kubo-Toyabe, general static powder functions for arbitrary field distributions in LF (`static_powder`, `PowderBasis`), strong-collision dynamics (product-integration Volterra solver), Redfield rates, multi-line precession (cos, cos with phase 0, Bessel J0).
- Fitting: single-run and global fits with shared parameters, fits to the raw asymmetry with alpha/beta as parameters, bin-averaged models, multi-start fits, profile-chi2 scans and intervals.
- Model selection (chi2 tests with a look-elsewhere correction), systematics by refitting variants (binning, time window, alpha, t0), wTF alpha calibration.
