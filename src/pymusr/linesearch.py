"""
Automated search for precession lines in zero-field spectra of ordered magnets.

Model (true asymmetry, see :func:`pymusr.models.oscillations`)::

    sum_i a_i G(2 pi nu_i (t - dt)) R_i(t)  +  baseline(t)

with G = cos ("cos0", phase 0 at the common time origin dt), cos with a free common phase
("cos") or J0 ("bessel"). ``dt`` is a single time offset shared by all lines (optional); it
absorbs a t0 error without giving each line its own unphysical phase.

Search
------
* Forward addition: the (n-1)-line fit plus one new line started at each of the largest peaks
  of the weighted Fourier spectrum of its residuals, for several dampings; extra starts can be
  given as ``seeds`` (lines found at a neighbouring temperature, for example).
* Backward refinement: every n-line fit with one line removed and the rest refitted is used as
  a start for n - 1 (catches lines that migrate when a new one is added), repeated until no
  fit improves.

Selection (``select``)
----------------------
Going up from n_acc = 0, n lines are accepted over n_acc if

* chi2(n_acc) - chi2(n) exceeds the threshold for 3 parameters (amplitude, frequency, damping)
  at false-alarm probability p, with the look-elsewhere correction (number of independent
  frequencies in ``f_band`` over ``t_window``, :func:`pymusr.selection.independent_frequencies`)
  for a line found in the band search, and without it for a line *tracked* from ``tracked``
  frequencies (within the relative tolerance ``track_tol``);
* every line of the n-line model costs more than its own threshold (same rule) when dropped
  and the others refitted;
* every line is underdamped (2 pi nu > lam), so that it is an oscillation and not a relaxation
  in disguise.

The look-elsewhere correction is applied to every band-searched line, not only the first: a
second or third line found by scanning the band has as many chances to match noise as the first.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .asymmetry import Asymmetry
from .fitting import FitResult, Param, fit_asymmetry
from .models.zf import oscillations
from .selection import chi2_threshold, independent_frequencies

Line = Tuple[float, float, float]   # (amplitude, frequency in MHz, damping in 1/us)


def lines_of(res: FitResult, n: int) -> List[Line]:
    """The n lines (a, nu, lam) of a fit made with :func:`pymusr.models.oscillations`."""
    return [(res.values[f"a{i}"], res.values[f"nu{i}"], res.values[f"lam{i}"]) for i in range(n)]


def residual_spectrum(res: FitResult, f_min: float = 0.5, f_max: float = 100.0, t_max: float = np.inf,
                      n_freq: int = 1500):
    """Weighted direct Fourier amplitude of the fit residuals (works for non-uniform bins).
    Returns (frequencies in MHz, amplitude)."""
    a = res.asym
    m = a.t <= t_max
    t, w = a.t[m], a.width[m]
    r = a.a[m] - res.model_raw(t, w)
    wt = 1.0 / a.da[m] ** 2
    f = np.linspace(f_min, f_max, n_freq)
    s = np.abs(np.exp(-2j * np.pi * np.outer(f, t)) @ (r * wt)) / wt.sum()
    return f, s


def residual_peaks(res: FitResult, k: int = 5, **kw) -> List[float]:
    """Frequencies (MHz) of the k largest local maxima of :func:`residual_spectrum`."""
    f, s = residual_spectrum(res, **kw)
    pk = np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
    pk = pk[np.argsort(-s[pk])][:k]
    return [float(f[i]) for i in pk]


@dataclass
class LineSearchResult:
    n: int                              # selected number of lines
    lines: List[Line]                   # lines of the selected fit, sorted by frequency
    fit: FitResult                      # selected fit
    fits: Dict[int, FitResult]          # best fit for each n
    chi2_by_n: Dict[int, float]
    notes: List[str] = field(default_factory=list)
    info: Dict[int, dict] = field(default_factory=dict)


class LineSearch:
    """Search for and select precession lines in one asymmetry spectrum.

    asym        : the spectrum (fine early bins; e.g. pm.concat of fine and coarse parts)
    baseline    : non-oscillating model (e.g. combine(exponential, exponential, prefixes=...));
                  its parameter names must not clash with a{i}, nu{i}, lam{i}, phi, dt
    base_params : {name: Param} for the baseline
    alpha, beta : Params passed to fit_asymmetry (fix alpha in ZF)
    shape, damping : line shape and damping, see :func:`pymusr.models.oscillations`
    n_sub       : bin averaging (>= 2: cosine lines are averaged exactly over each bin)
    time_shift  : fit a common time offset dt (bounded by dt_bounds, us); dt_fixed fixes it
    nu_bounds, lam_bounds, a_max : bounds for the line parameters
    f_band, t_window : band (MHz) and window (us) of the residual-spectrum search; they also
                  set the look-elsewhere number of trials
    p           : false-alarm probability; track_tol : relative frequency tolerance for tracking
    k_peaks, lam_starts : residual peaks tried per step and starting dampings for a new line
    """

    def __init__(self, asym: Asymmetry, baseline: Callable, base_params: Dict[str, Param], alpha: Param = None,
                 beta: Param = None, shape: str = "cos0", damping: str = "exp", n_sub: int = 4,
                 time_shift: bool = False, dt_bounds: Tuple[float, float] = (-0.002, 0.002),
                 dt_fixed: Optional[float] = None, nu_bounds: Tuple[float, float] = (0.5, 200.0),
                 lam_bounds: Tuple[float, float] = (0.0, 200.0), a_max: float = 0.3,
                 f_band: Tuple[float, float] = (0.5, 100.0), t_window: float = 1.0, p: float = 0.01,
                 track_tol: float = 0.15, k_peaks: int = 5, lam_starts: Sequence[float] = (1.0, 5.0, 20.0)):
        self.asym, self.baseline, self.base_params = asym, baseline, dict(base_params)
        self.alpha, self.beta, self.shape, self.damping, self.n_sub = alpha, beta, shape, damping, n_sub
        self.time_shift = time_shift or dt_fixed is not None
        self.dt_bounds, self.dt_fixed = dt_bounds, dt_fixed
        self.nu_bounds, self.lam_bounds, self.a_max = nu_bounds, lam_bounds, a_max
        self.f_band, self.t_window, self.p, self.track_tol = f_band, t_window, p, track_tol
        self.k_peaks, self.lam_starts = k_peaks, tuple(lam_starts)
        self.trials = independent_frequencies(f_band[0], f_band[1], t_window)
        self.thr_new = chi2_threshold(3, p, self.trials)
        self.thr_track = chi2_threshold(3, p)
        self.best: Dict[int, FitResult] = {}

    # ---------------------------------------------------------------- fitting
    def fit(self, lines: Sequence[Line], base_vals: Optional[dict] = None, dt: float = 0.0,
            phi: float = 0.0) -> FitResult:
        """Fit with the given starting lines (a, nu, lam); baseline starts from base_vals if given."""
        n = len(lines)
        m = oscillations(n, self.shape, self.damping, baseline=self.baseline, time_shift=self.time_shift)
        p = {}
        lo, hi = self.lam_bounds
        for i, (a, nu, lam) in enumerate(lines):
            p[f"a{i}"] = Param(float(np.clip(a, 1e-4, self.a_max)), False, (0.0, self.a_max))
            p[f"nu{i}"] = Param(float(np.clip(nu, *self.nu_bounds)), False, self.nu_bounds)
            p[f"lam{i}"] = Param(float(np.clip(lam, lo + 1e-3, hi * 0.99)), False, self.lam_bounds)
        for k, v in self.base_params.items():
            start = base_vals[k] if (base_vals and k in base_vals and not v.fixed) else v.value
            p[k] = Param(start, v.fixed, v.bounds)
        if self.time_shift:
            if self.dt_fixed is not None or n == 0:
                p["dt"] = Param(self.dt_fixed if self.dt_fixed is not None else 0.0, True)
            else:
                p["dt"] = Param(float(np.clip(dt, *self.dt_bounds)) * 0.99, False, self.dt_bounds)
        if self.shape == "cos" and n:
            p["phi"] = Param(phi, False, (-180.0, 180.0))
        return fit_asymmetry(self.asym, m, p, alpha=self.alpha, beta=self.beta, n_sub=self.n_sub)

    def _refit(self, lines, ref: FitResult):
        return self.fit(lines, {k: ref.values[k] for k in self.base_params}, ref.values.get("dt", 0.0),
                        ref.values.get("phi", 0.0))

    def search(self, n_max: int = 4, seeds: Optional[Sequence[Line]] = None, verbose: bool = False):
        """Best fit for n = 0 .. n_max lines (forward addition, then backward refinement).

        seeds : lines (a, nu, lam) to try as starts, e.g. from a neighbouring temperature; they are
                de-duplicated (5 %), ordered by amplitude, and the first n are tried for each n.
        """
        sl: List[Line] = []
        for L in sorted(seeds or [], key=lambda x: -x[0]):
            if all(abs(L[1] - M[1]) / M[1] > 0.05 for M in sl):
                sl.append(tuple(L))
        self.best = {0: self.fit([])}
        for n in range(1, n_max + 1):
            prev = self.best[n - 1]
            prev_lines = lines_of(prev, n - 1)
            peaks = residual_peaks(prev, k=self.k_peaks, f_min=self.f_band[0], f_max=self.f_band[1],
                                   t_max=self.t_window)
            starts = [prev_lines + [(0.02, f, lam)] for f in peaks for lam in self.lam_starts]
            if len(sl) >= n:
                starts.append(sl[:n])
            bestn = None
            for s in starts:
                try:
                    r = self._refit(s, prev)
                except (ValueError, np.linalg.LinAlgError, RuntimeError):
                    continue
                if bestn is None or r.chi2 < bestn.chi2:
                    bestn = r
            if bestn is None:
                break
            self.best[n] = bestn
            if verbose:
                print(f"  n={n}: chi2 = {bestn.chi2:.1f} (dchi2 = {prev.chi2 - bestn.chi2:.1f})")
        self._refine(verbose)
        return self.best

    def drop_costs(self, n: int):
        """chi2(n-line fit with line i removed, others refitted) - chi2(n-line fit), for each line.
        Returns (costs, fits)."""
        rn = self.best[n]
        lines = lines_of(rn, n)
        costs, fits = [], []
        for i in range(n):
            r = self._refit(lines[:i] + lines[i + 1:], rn)
            costs.append(r.chi2 - rn.chi2)
            fits.append(r)
        return costs, fits

    def _refine(self, verbose=False):
        changed = True
        while changed:
            changed = False
            for n in range(max(self.best), 1, -1):
                _, fits = self.drop_costs(n)
                for r in fits:
                    if r.chi2 < self.best[n - 1].chi2 - 1e-3:
                        self.best[n - 1] = r
                        changed = True
                        if verbose:
                            print(f"  improved n={n - 1}: chi2 -> {r.chi2:.1f}")

    # ---------------------------------------------------------------- selection
    def _tracked(self, nu, tracked):
        return any(abs(nu - f) / f < self.track_tol for f in tracked)

    def select(self, tracked: Sequence[float] = ()):
        """Apply the selection rule (module docstring) to the fits of :meth:`search`.
        Returns (n, notes, info)."""
        notes, info, n_acc = [], {}, 0
        for n in range(1, max(self.best) + 1):
            rn, rp = self.best[n], self.best[n_acc]
            L = lines_of(rn, n)
            prev = [x[1] for x in lines_of(rp, n_acc)]
            new = max(L, key=lambda x: min([abs(x[1] - f) / f for f in prev], default=np.inf))
            trk = self._tracked(new[1], tracked)
            thr = chi2_threshold(3 * (n - n_acc), self.p, 1.0 if trk else self.trials)
            d = rp.chi2 - rn.chi2
            costs, _ = self.drop_costs(n)
            cost_ok = all(c >= (self.thr_track if self._tracked(nu, tracked) else self.thr_new)
                          for (a, nu, lam), c in zip(L, costs))
            phys = all(2 * np.pi * nu > lam for a, nu, lam in L)
            info[n] = dict(dchi2=d, thr=thr, tracked=trk, new_line=new, costs=costs, underdamped=phys)
            ok = d > thr and cost_ok and phys
            notes.append(f"n={n}: {'accepted' if ok else 'rejected'} (dchi2 vs n={n_acc} = {d:.1f}, thr {thr:.1f}"
                         f"{', tracked' if trk else ''}; drop costs {np.round(costs, 1).tolist()}; "
                         f"underdamped {phys})")
            if ok:
                n_acc = n
        return n_acc, notes, info

    def run(self, n_max: int = 4, seeds: Optional[Sequence[Line]] = None, tracked: Optional[Sequence[float]] = None,
            verbose: bool = False) -> LineSearchResult:
        """Search and select. ``tracked`` defaults to the frequencies of ``seeds``."""
        self.search(n_max, seeds, verbose)
        if tracked is None:
            tracked = [L[1] for L in (seeds or [])]
        n, notes, info = self.select(tracked)
        if verbose:
            print("\n".join("  " + s for s in notes))
        fit = self.best[n]
        return LineSearchResult(n, sorted(lines_of(fit, n), key=lambda x: x[1]), fit, dict(self.best),
                                {k: v.chi2 for k, v in self.best.items()}, notes, info)
