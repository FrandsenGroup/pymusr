"""
Choosing the number of components (e.g. precession frequencies) with chi2 tests.

For nested least-squares models, adding k parameters that are not needed lowers chi2 by
an amount that follows a chi2 distribution with k degrees of freedom. A component is kept
if it lowers chi2 by more than the threshold for a chosen false-alarm probability p.

Look-elsewhere effect: for the *first* oscillating component the null hypothesis is "no
precession", and the frequency is free over a band. A fitted frequency then has many
chances to match a noise fluctuation, and Wilks' theorem does not hold because the
frequency is undefined when the amplitude is zero. A simple correction (Bonferroni) divides
p by the number of independent frequencies in the band, about bandwidth x time window
(the Fourier resolution is 1 / window), times an oversampling factor. Example: 0.5-12 MHz
in a 1.5 us window gives ~ 11.5 x 1.5 x 4/3 = 23 trials, and p = 0.01 / 23 with three
parameters per line (amplitude, frequency, damping) gives a threshold of Delta chi2 = 18.0.
Once one line is established, further lines are tested at p without the correction
(Delta chi2 = 11.34 for three parameters at p = 0.01), so this is a conventional, slightly
lenient choice. Simulated null spectra give the exact threshold if one is needed.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from scipy import stats


def chi2_threshold(n_params: int, p: float = 0.01, trials: float = 1.0) -> float:
    """Delta chi2 needed for n_params extra parameters at false-alarm probability p / trials."""
    return float(stats.chi2.isf(p / trials, n_params))


def independent_frequencies(f_min: float, f_max: float, t_window: float, oversample: float = 4.0 / 3.0) -> int:
    """Approximate number of independent frequencies (MHz band, window in us) for the
    look-elsewhere correction."""
    return max(1, int(round((f_max - f_min) * t_window * oversample)))


def select_n(chi2_by_n: Dict[int, float], params_per_component: int = 3, p: float = 0.01,
             trials_first: float = 1.0, drop_cost: Optional[Dict[int, float]] = None, verbose: bool = False):
    """Choose the number of components from the best chi2 at each n.

    chi2_by_n    : {n: chi2 of the best fit with n components}, n = 0, 1, 2, ...
    trials_first : look-elsewhere trials for the first component (see independent_frequencies)
    drop_cost    : optional {n: chi2(best n-1 fit) - chi2(n fit)} where the n-1 fit is seeded
                   from the n fit with each component removed in turn. If given, every
                   component of the accepted model must also pass this test, which guards
                   against a new line that only re-arranges the existing ones.

    Rule: going up from n_acc = 0, accept n if chi2(n_acc) - chi2(n) exceeds the threshold for
    params_per_component * (n - n_acc) parameters (with the look-elsewhere correction when
    n_acc = 0), and drop_cost[n] (if given) exceeds the threshold for one component.
    Returns (n, notes).
    """
    ns = sorted(chi2_by_n)
    n_acc, notes = 0 if 0 in chi2_by_n else ns[0], []
    for n in ns:
        if n <= n_acc:
            continue
        k = params_per_component * (n - n_acc)
        thr = chi2_threshold(k, p, trials_first if n_acc == 0 else 1.0)
        d = chi2_by_n[n_acc] - chi2_by_n[n]
        if d < thr:
            notes.append(f"n={n}: dchi2 vs n={n_acc} = {d:.1f} < {thr:.1f}")
            continue
        if drop_cost is not None and n in drop_cost:
            thr1 = chi2_threshold(params_per_component, p, trials_first if n == 1 else 1.0)
            if drop_cost[n] < thr1:
                notes.append(f"n={n}: weakest component costs only {drop_cost[n]:.1f} < {thr1:.1f}")
                continue
        notes.append(f"n={n}: accepted (dchi2 {d:.1f} > {thr:.1f})")
        n_acc = n
    if verbose:
        print("\n".join(notes))
    return n_acc, notes


# ------------------------------------------------------------------ accelerator RF artifacts

def rf_harmonics(lab_or_period_ns, nu_max: float = 200.0) -> np.ndarray:
    """Harmonics k f_RF (MHz, k = 1, 2, ...) of the accelerator RF up to nu_max.

    lab_or_period_ns : a lab name known to :data:`pymusr.constants.RF_PERIOD_NS` (e.g. "TRIUMF",
                       43.37 ns -> 23.06 MHz; "PSI", 19.75 ns -> 50.63 MHz) or the RF period in ns.
    """
    from .constants import RF_PERIOD_NS
    if isinstance(lab_or_period_ns, str):
        key = lab_or_period_ns.upper()
        if key not in RF_PERIOD_NS:
            raise KeyError(f"unknown lab '{lab_or_period_ns}'; known: {sorted(RF_PERIOD_NS)}")
        period = RF_PERIOD_NS[key]
    else:
        period = float(lab_or_period_ns)
    f_rf = 1e3 / period
    return f_rf * np.arange(1, int(np.floor(nu_max / f_rf)) + 1)


def flag_rf_lines(freqs: Sequence[float], lab, tol_mhz: float = 1.0, widths: Optional[Sequence[float]] = None,
                  nu_max: float = 1000.0):
    """Flag fitted lines that lie within tol of an accelerator RF harmonic.

    freqs  : line frequencies (MHz); lab : lab name or RF period in ns (see :func:`rf_harmonics`)
    widths : optional damping rates lam (1/us) of the lines. A line is then flagged only if it is
             also narrow, i.e. its half width lam / (2 pi) is below tol_mhz (RF pick-up is a
             nearly undamped signal; a broad line that happens to overlap a harmonic is not).
    Returns a list of (flagged, nearest harmonic in MHz, distance in MHz) per line.

    Beam-correlated (RF) structure in the histograms that survives the background subtraction can
    give narrow, nearly undamped pseudo-lines at harmonics of the RF frequency. A narrow line near
    a harmonic should be checked against a reference measurement (a paramagnetic run, or a
    non-magnetic sample such as silver) with the same binning and fit range before it is
    interpreted as an internal field.
    """
    h = rf_harmonics(lab, nu_max)
    out = []
    for j, nu in enumerate(freqs):
        k = int(np.argmin(np.abs(h - nu)))
        d = float(abs(h[k] - nu))
        flag = d <= tol_mhz
        if widths is not None:
            flag = flag and float(widths[j]) / (2 * np.pi) < tol_mhz
        out.append((bool(flag), float(h[k]), d))
    return out
