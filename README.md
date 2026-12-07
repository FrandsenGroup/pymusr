# pymusr

[![tests](https://github.com/FrandsenGroup/pymusr/actions/workflows/tests.yml/badge.svg)](https://github.com/FrandsenGroup/pymusr/actions/workflows/tests.yml)

Pure-Python reduction and fitting of muon spin rotation / relaxation (μSR) data.

pymusr reads raw positron histograms, builds asymmetry spectra, and fits them with
zero-, longitudinal- and transverse-field models. It supports single-run and global fits,
statistical model selection, and systematic-error estimates. It needs only NumPy and SciPy
(matplotlib is optional, for plots), with no compiled extensions and no external converters.

It follows the conventions of [musrfit](https://lmu.web.psi.ch/musrfit/user/html/index.html)
for the detector balance α and β, so parameters can be compared directly with musrfit results.

## Installation

```bash
pip install pymusr              # library
pip install "pymusr[plot]"      # with plotting
pip install "pymusr[gui]"       # with the interactive viewer (pymusr-view)
# latest development version
pip install "pymusr[gui] @ git+https://github.com/FrandsenGroup/pymusr.git"
# development
git clone https://github.com/FrandsenGroup/pymusr.git && cd pymusr && pip install -e ".[dev]"
```

Python ≥ 3.9. Install pymusr in its own environment (conda or venv), not in the system or per-user Python.

**Windows with Anaconda/Miniconda:** use a conda environment, not a venv made from a conda Python:

```bash
conda create -n pymusr python=3.12
conda activate pymusr
pip install "pymusr[gui]"
pymusr-view --check
```

A venv made from a conda Python whose environment contains conda's own Qt (for example after `conda install pyqt`
or `pyside6`) loads that Qt instead of the one in pip's PySide6, and the viewer fails with "DLL load failed …
The specified procedure could not be found". `pymusr-view --check` recognises this and says so.

## Quick start

```python
import pymusr as pm
from pymusr.models import kubo_toyabe_gauss, multiply, exp_relax

run = pm.read_run("data/012345.msr")            # TRIUMF MUD file
print(run.summary())

# 1. calibrate alpha with a weak-TF run in the paramagnetic phase
wtf = pm.build_asymmetry(pm.read_run("data/012340.msr"), bin_ns=10, t_max=10)
cal = pm.calibration.calibrate_alpha_wtf(wtf)
alpha = pm.Param(cal.values["alpha"], fixed=True)          # fix alpha in ZF / LF fits

# 2. fit a ZF spectrum: fine bins early, coarse bins late, model averaged over each bin
asym = pm.concat(pm.build_asymmetry(run, bin_ns=10, t_max=1.5),
                 pm.build_asymmetry(run, bin_ns=100, t_min=1.5, t_max=10))
model = multiply(kubo_toyabe_gauss, exp_relax)             # A0 KT(Delta) exp(-f1_lam t)
res = pm.fit_asymmetry(asym, model,
                       {"A0": pm.Param(0.2, bounds=(0, 0.3)), "Delta": pm.Param(0.1, bounds=(0, 10)),
                        "f1_lam": pm.Param(0.01, bounds=(0, 10))},
                       alpha=alpha, n_sub=8)
print(res.report())

from pymusr.plotting import plot_fit
plot_fit(res, t_max=8)
```

More complete scripts are in [`examples/`](examples):
- `wtf_calibration.py`: calibrate α and the full asymmetry.
- `zf_oscillations.py`: count the ZF precession frequencies with χ² tests.
- `lf_global_kt.py`: global fit of a ZF + LF field scan.

## Conventions

| quantity | unit |
|---|---|
| time | µs (bin centres, relative to t0) |
| field | G |
| rates, Δ, ν | µs⁻¹ |
| frequency | MHz |
| phase | degrees |

- Asymmetry (musrfit): A = (α f − b)/(αβ f + b), with f and b the "forward" and "backward" histograms. For TRIUMF the default pair is f = `Back`, b = `Forw`, which gives a positive initial asymmetry for surface muons.
- **Fits are made to the raw asymmetry** (f − b)/(f + b). α and β are fit parameters (`alpha`, `beta_asym`) that enter through musrfit's transform, so the data errors are pure counting statistics.
- Rebinning sums counts before forming the asymmetry. Errors include the uncertainty of the background estimate. Background windows are cut to a whole number of accelerator RF periods.
- `Histogram.t0` is a 0-based, fractional bin index. Bin j is centred at (j − t0) × bin width.

## What is included

**Reading data (`pymusr.io`, `pymusr.run`)**
- `read_run(path)` dispatches on the file extension. TRIUMF MUD (`.msr`) is implemented in pure Python, including packed histograms, VAX doubles and independent variables (magnet currents, temperatures) in `run.meta["ind_vars"]`.
- `Run.from_arrays(...)` builds a run from any histograms, so data from other facilities can be used now. Readers for PSI and ISIS formats would be welcome contributions.
- `sum_runs([run1, run2, ...])` adds the histograms of runs taken under the same conditions.
- `with_histogram_settings(run, {"Back": {"t0": 624.0, "good": (630, 15000), "bkg": (50, 600)}})` returns a copy of the run with t0, good range or background changed and validated, e.g. to use settings chosen in the viewer in a script. `check_histogram_settings` performs the validation alone.

**Asymmetry (`pymusr.asymmetry`)**
- `build_asymmetry`, `concat` (mixed binning), `alpha_transform` / `alpha_correct`, `estimate_alpha_from_counts`, `background_level` (the background estimate `build_asymmetry` uses, with the bins actually used after RF-period shortening).
- `histogram_pair(run, forward, backward)` gives the pair actually used: the default pair, or the given titles. If only one is given, the other member of the default pair completes it. `default_pair(titles)` returns the default pair.

**Model-free summaries (`pymusr.spectra`)**
- `fourier_spectrum(t, a, ...)`: the Fourier amplitude spectrum, normalised so that a line a·cos(2πνt) gives a peak of height ≈ a. It offers Gaussian, exponential or no apodization, and allows gaps in the time grid.
- `integrate_asymmetry(t, a, da, width, t_min, t_max)` returns the integral Σ A·Δt over the bins whose centres lie in the window, together with the mean asymmetry over the window and propagated errors.
- `integrated_asymmetry_scan(runs, bin_ns, t_min, t_max, alpha=...)` does the same for many runs, with their temperature and field. Uses include following a transition (loss of asymmetry in a weak TF or ZF) or a decoupling curve without fitting.

**Models (`pymusr.models`)**: each model is `f(t, **params)` with `.params` and `.defaults`.
- **Building blocks:** `model` decorator, `combine` (sums, with optional shared parameters such as a common phase), `multiply` (relaxation factors), `rename`.
- **TF:** `tf_exp`, `tf_gauss`, `tf_stretched`, `tf_exp_gauss`, `precession`.
- **ZF:**
  - relaxation: `exponential`, `gaussian`, `stretched_exp`, plus dimensionless `*_relax` factors and `constant`;
  - static `kubo_toyabe_gauss` and `kubo_toyabe_lorentz`;
  - ordered powders: `powder_order` (cosine) and `powder_order_bessel` (incommensurate);
  - `oscillations(n, shape="cos0"|"cos"|"bessel", baseline=..., time_shift=False)`, n precession lines plus any baseline, optionally with one common time offset `dt`. Cosine lines are averaged over each bin exactly when `n_sub > 1`.
- **LF and dynamics:**
  - `lf_kt_static` / `kubo_toyabe_lf`: static Gaussian Kubo–Toyabe in a longitudinal field, in closed form (Hayano et al., PRB 20, 850 (1979)), evaluated stably with the Faddeeva function.
  - `static_powder`, `p_inf`, `PowderBasis`: static powder functions for *any* distribution of local-field magnitudes in an applied LF (helpers `maxwell_weights`, `gaussian_weights`, `lorentzian_kt_weights`). Use these when the internal fields of an ordered magnet only partly decouple.
  - `strong_collision`, `kt_dynamic` / `kubo_toyabe_dynamic`: strong-collision dynamics for any static function. The Volterra solver uses product integration, so it stays accurate in the fast-fluctuation limit.
  - `redfield_rate`, `redfield_exp`: fast-fluctuation relaxation.

**Fitting (`pymusr.fitting`)**
- `fit_asymmetry` (with `n_sub` bin averaging), `fit_multistart`, `phase_scan_fit`.
- `fit_global` with shared parameters, including group sharing such as `"alpha#LF1000"`.
- `profile` and `profile_interval` for profile-χ² errors and bounds, which matter for heavily damped frequencies and parameters at bounds.
- `fft_spectrum` and `fft_peaks` for starting values.
- `FitResult` provides `report()`, χ², dof, p-value, AIC/BIC, scaled errors, correlations and corrected data.

**Model selection (`pymusr.selection`)**
- `chi2_threshold`, `independent_frequencies` (look-elsewhere correction for the first frequency) and `select_n`.
- `rf_harmonics`, `flag_rf_lines`: narrow lines at harmonics of the accelerator RF are suspect (check them against a paramagnetic or reference run).

**Line search (`pymusr.linesearch`)**
- `LineSearch(asym, baseline, base_params, alpha=...)`: automated search for ZF precession lines and selection of their number by χ² tests:

  ```python
  base = pm.models.combine(pm.models.exponential, pm.models.exponential, prefixes=("F_", "L_"))
  ls = pm.LineSearch(asym, base, {"F_lam": pm.Param(20, False, (0, 300))}, alpha=pm.Param(0.95, True),
                     n_sub=4, time_shift=True, f_band=(1, 100), t_window=0.5)
  res = ls.run(n_max=4, seeds=lines_from_neighbouring_temperature)
  print(res.n, res.lines, *res.notes, sep="
")
  ```

**Interactive viewer (`pymusr.viewer`)**
- `pymusr-view [files...]` (or `python -m pymusr.viewer`) opens a Qt window in the spirit of the BEAMS plotting panel. It needs `pip install "pymusr[gui]"` (PySide6 and matplotlib; PyQt6 also works).
- **Two panels side by side**, each with the asymmetry on top and its Fourier amplitude spectrum below. Each panel has its own time window and bin width, set by sliders or by typing (the bin is rounded to a whole number of raw bins, and the actual width is shown).
- **Overlays:** all checked runs are overlaid, with a vertical offset per panel (separately for the time and Fourier spectra) and optional normalisation of the spectra.
- **Spectrum options:** the y range can be automatic or fixed, and the frequency axis can be in MHz or gauss. Apodization can be none, Gaussian or exponential, with time constant τ.
- **α:** it is 1 by default (raw asymmetry). It can be set per run in the run table (double-click), or for several selected runs at once.
- **Loading runs:** open files, drag them onto the window, or type run numbers (`12303, 12310-12315`) for a data folder. The histogram pair (forward f, backward b) is chosen at the top of the run pane: automatically (TRIUMF: f = Back, b = Forw) or from any histograms in the files, with a swap button.
- **Layout:** the window opens sized to the screen it is on, and the panes can be resized with the splitters. The **View** menu hides or shows the run list (Ctrl+L) and either panel (Ctrl+1, Ctrl+2); Ctrl+0 refits the window to the screen. On small screens the window starts maximised, with the run list hidden if needed. The window size, position, pane sizes and visibility are remembered between sessions; a remembered layout that no longer fits the screen is replaced by the default.
- **Saving:** the displayed data (binned asymmetry and spectra) can be exported to text, and figures saved from the toolbar.
- **Histogram window** (double-click a run, or *Histograms…*): shows the raw counts of each histogram with t0, the good (usable) range and the background range.
  - Zoom with the bin-range fields, the zoom buttons or the toolbar; choose a log or linear counts axis.
  - Drag the markers or type values. The changes are stored as per-run overrides (the files are not changed), and the asymmetry panels redraw at once.
  - The window reports the background level exactly as the asymmetry uses it (including shortening to whole RF periods), the time range the asymmetry pair uses, and the t0 difference between the two histograms.
  - Settings can be reset to the file values, or copied to the same histogram in the selected or all runs. Modified runs are marked `*` in the run table.
- **Installation check and bug reports:** `pymusr-view --check` prints the versions in use (Python, Qt binding and Qt, matplotlib, numpy, scipy) and runs a self-test of the viewer without opening a window. `pymusr-view --version` prints only the versions, and `pymusr-view --reset-layout` forgets the remembered window layout. The check also warns when packages are loaded from outside the environment, i.e. from the per-user site-packages folder or from `PYTHONPATH`. Python prefers those to the environment's own packages, so an old PyQt5 or matplotlib left there by another program can silently break things. Please include the output of `--check` in bug reports.
- **Supported versions:** Python ≥ 3.9 with PySide6 ≥ 6.4 or PyQt6 and matplotlib ≥ 3.7 (oldest tested combination: Python 3.9, numpy 1.24, scipy 1.10, matplotlib 3.7.0, PySide6 6.4.0.1). Continuous integration tests the viewer, headless, on Linux, Windows and macOS with both bindings, and also at the oldest supported versions (`constraints/gui-minimum.txt`). A weekly run catches breakage from new releases of the dependencies. The viewer uses only public Qt and matplotlib APIs, through matplotlib's binding-neutral `qt_compat` layer. Its dependencies are the scientific stack plus one Qt binding, and it is installed with pip like any package. To keep it working, install pymusr in its own environment (conda or venv) rather than in the system or per-user Python.
- **Integrated asymmetry** (*Integrate…* in a panel, or the **Analysis** menu):
  - It integrates the asymmetry of the selected runs (or the shown runs, or all runs) over the panel's time window at the panel's bin width, with each run's α and histogram settings.
  - It plots the integral (or the mean asymmetry over the window) against temperature, field or run number, and lists the values in a table.
  - It follows changes in the panel, the run table and the histogram window.
  - *Export…* writes a text table, readable with `numpy.loadtxt`. Its header records the window, bin and histogram pair, and notes record runs with changed histogram settings.
- **Code structure:**
  - The muSR analysis is in the library (`pymusr.asymmetry`, `pymusr.spectra`, `pymusr.run`).
  - `pymusr.viewer.core` holds the viewer's session model without Qt: loaded runs with α and validated histogram overrides, the histogram and pair information, and the export formats.
  - The Qt modules (`widgets`, `panels`, `histograms`, `integration`, `app`) contain only widgets and drawing, and reach the library only through `core`. The tests enforce this layering.

**Systematics (`pymusr.systematics`)**
- `refit_variants` refits families of variants (bin width, time window, α ± σ, t0 shifts via `t0_variants`). The largest change in each family is added in quadrature.

**Calibration (`pymusr.calibration`)**
- `calibrate_alpha_wtf`, `save_calibration` / `load_calibration`, and `alpha_for_field`, which picks the calibrated α for each LF field.

## Good practice (short version)

1. Calibrate α and the full asymmetry from a weak-TF run in which the whole signal precesses. Calibrate again at every LF field, because α changes with the field.
2. **Fix α in ZF and LF fits.** It is degenerate with any non-relaxing amplitude.
3. Bound amplitudes at ≥ 0. Average models over bins (`n_sub`) when relaxation is fast compared with the bin width, or precession is fast in fine bins.
4. Choose the number of components with χ² tests, not with 2σ amplitudes. Correct the first frequency for the look-elsewhere effect.
5. In ZF, a discrete (commensurate) field gives a cosine with phase 0. A free phase that moves far from 0 indicates a broad, skewed field distribution: use the Bessel line shape.
6. Evaluate t0 and binning systematics by refitting. χ² cannot choose them, because they change the data.
7. In LF, the strong-collision model only allows an applied field to *reduce* relaxation. If a fitted ν grows with field, the model is ruled out.

## Testing

```bash
pip install -e ".[dev]"
pytest
PYMUSR_TEST_MSR=/path/to/run.msr pytest tests/test_real_data.py   # optional check on a real file
```

If pytest hangs at start-up because of an unrelated plugin, run `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest`.

## Contributing

Issues and pull requests are welcome. Most useful are readers for other facilities' formats
(PSI `.bin`/`.mdu`, ISIS NeXus), more models, and checks against musrfit. Please add a test with
every new model, for example limiting cases or agreement with a numerical powder average.

## Acknowledgments

Many thanks are due to Alec Petersen, the primary developer of the python-based muSR analysis
framework BEAMS (https://github.com/FrandsenGroup/beams), which served as a springboard for
this package.

## Citing

See [`CITATION.cff`](CITATION.cff).

## License

MIT; see [`LICENSE`](LICENSE).
