"""
Calibration of alpha (detector balance) and the full asymmetry from a weak transverse field
(wTF) run, plus saving / loading calibrations.

In ZF and LF, alpha is degenerate with any non-relaxing amplitude, so it must be fixed
from a calibration: a wTF run (field of order 20-50 G) in a phase where the full
asymmetry precesses (paramagnet, or a reference sample such as Ag). Repeat it for every
LF field, because the longitudinal field changes the positron trajectories and hence alpha.
"""
from __future__ import annotations

import json
from typing import Dict, Optional

import numpy as np

from .asymmetry import Asymmetry
from .fitting import FitResult, Param, fft_peaks, phase_scan_fit
from .constants import GAMMA_MU
from .models import tf_exp


def calibrate_alpha_wtf(asym: Asymmetry, model=tf_exp, params: Optional[Dict[str, Param]] = None,
                        B_guess: Optional[float] = None, **fit_kw) -> FitResult:
    """Fit a wTF spectrum with alpha free. Returns the FitResult (values['alpha'], values['A0'], ...).

    B_guess : field in G (default: from the FFT peak; for TRIUMF data the header field is the
              longitudinal field, so give the TF coil field if the FFT is ambiguous)
    """
    if B_guess is None:
        pk = fft_peaks(asym, k=1, f_max=20.0)
        B_guess = pk[0] / GAMMA_MU if pk else 30.0
    p = {"A0": Param(0.2, False, (0.0, 0.5)), "B": Param(B_guess, False, (0.0, np.inf))}
    for n in model.params:
        if n not in p and n != "phi":
            lo = 0.0 if n in ("lam", "sigma") else -np.inf
            p[n] = Param(model.defaults[n], False, (lo, np.inf))
    p.update(params or {})
    return phase_scan_fit(asym, model, p, alpha=Param(1.0, False, (0.2, 5.0)), **fit_kw)


def save_calibration(path: str, **values):
    """Write a calibration (alpha, alpha_err, A_tot, ..., plus any notes) to JSON."""
    def conv(v):
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        return v
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({k: conv(v) for k, v in values.items()}, fh, indent=2)


def load_calibration(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def alpha_for_field(cal: dict, B: float, zero_field_below: float = 20.0):
    """Pick (alpha, alpha_err) for applied field B from a calibration dict of the form
    {"alpha": a, "alpha_err": da, "alpha_LF": {"100": [a, da], "1000": [a, da], ...}}:
    the zero-field value below ``zero_field_below`` G, else the nearest calibrated LF field."""
    if abs(B) < zero_field_below or not cal.get("alpha_LF"):
        return cal["alpha"], cal.get("alpha_err", 0.0)
    k = min(cal["alpha_LF"], key=lambda s: abs(float(s) - abs(B)))
    a = cal["alpha_LF"][k]
    return (a[0], a[1]) if isinstance(a, (list, tuple)) else (a, 0.0)
