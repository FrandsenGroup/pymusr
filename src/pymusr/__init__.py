"""pymusr: muon spin rotation/relaxation (muSR) data reduction and fitting in pure Python.

Quick start::

    import pymusr as pm
    run = pm.read_run("run.msr")
    asym = pm.build_asymmetry(run, bin_ns=10, t_max=10)
    res = pm.fit_asymmetry(asym, pm.models.kubo_toyabe_gauss, alpha=pm.Param(0.95, fixed=True))
    print(res.report())
"""
from . import models, selection, systematics, calibration, linesearch, spectra
from .asymmetry import (Asymmetry, alpha_correct, alpha_transform, background_level, build_asymmetry, concat,
                        default_pair, estimate_alpha_from_counts, histogram_pair)
from .constants import GAMMA_MU, GAMMA_MU_RAD, TAU_MU, field_to_freq, freq_to_field
from .fitting import (FitResult, GlobalFitResult, Param, fit_asymmetry, fit_global, fit_multistart, fft_peaks,
                      fft_spectrum, phase_scan_fit, profile, profile_interval)
from .io import read_run, read_mud
from .linesearch import LineSearch, LineSearchResult
from .run import Histogram, Run, check_histogram_settings, sum_runs, with_histogram_settings
from .spectra import IntegratedAsymmetry, fourier_spectrum, integrate_asymmetry, integrated_asymmetry_scan

__version__ = "0.2.1"
