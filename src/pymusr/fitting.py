"""
Weighted least-squares fits of muSR asymmetry spectra: single runs, global (multi-run)
fits with shared parameters, and profile-chi2 scans.

The fit is to the *raw* asymmetry r = (f - b)/(f + b). alpha and beta (musrfit convention,
see :mod:`pymusr.asymmetry`) are extra fit parameters named ``alpha`` and ``beta_asym``,
applied through r = T_{alpha,beta}(A_model), so the data errors are pure counting statistics.

* Fixed parameters are removed from the optimisation vector.
* Errors are the unscaled covariance inv(J^T W J); scaled errors (x sqrt(chi2_red)) are
  also reported, with chi2, dof, p-value, AIC and BIC.
* Models can be averaged over each time bin (``n_sub`` sub-samples per bin), which matters
  for fast relaxation in coarse bins and fast precession in fine bins (a 10 MHz cosine in
  10 ns bins loses ~2% of its amplitude). Models with a ``binned(t, width, n_sub, **p)``
  method (e.g. :func:`pymusr.models.oscillations`) supply their own, exact, bin average.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize, stats

from .asymmetry import Asymmetry, alpha_correct, alpha_transform

EXTRA_PARAMS = ("alpha", "beta_asym")


@dataclass
class Param:
    """Starting value, fixed flag and bounds of one parameter."""
    value: float
    fixed: bool = False
    bounds: Tuple[float, float] = (-np.inf, np.inf)


def default_extras() -> Dict[str, Param]:
    return {"alpha": Param(1.0, False, (0.2, 5.0)), "beta_asym": Param(1.0, True, (0.2, 5.0))}


def _eval(model, t, width, p, n_sub):
    mp = {n: p[n] for n in model.params}
    if not n_sub or n_sub <= 1 or width is None:
        return model(t, **mp)
    if getattr(model, "binned", None) is not None:      # exact / model-specific bin average
        return model.binned(t, width, n_sub, **mp)
    off = (np.arange(n_sub) + 0.5) / n_sub - 0.5
    ts = np.maximum(t[:, None] + off[None, :] * width[:, None], 0.0)
    return model(ts.ravel(), **mp).reshape(ts.shape).mean(1)


def raw_model(model, t, p, width=None, n_sub=0):
    """Raw asymmetry predicted by ``model`` with parameters p (including alpha, beta_asym)."""
    return alpha_transform(_eval(model, t, width, p, n_sub), p["alpha"], p["beta_asym"])


@dataclass
class FitResult:
    model: Callable
    names: Tuple[str, ...]
    values: Dict[str, float]
    errors: Dict[str, float]           # statistical (unscaled) 1-sigma errors
    errors_scaled: Dict[str, float]    # errors * sqrt(chi2_red)
    fixed: Dict[str, bool]
    cov: np.ndarray
    corr: np.ndarray
    free_names: Tuple[str, ...]
    chi2: float
    dof: float
    npts: int
    success: bool
    message: str
    asym: Optional[Asymmetry] = None
    shared: Tuple[str, ...] = ()
    n_sub: int = 0

    @property
    def chi2_red(self):
        return self.chi2 / self.dof if self.dof > 0 else np.nan

    @property
    def p_value(self):
        return float(stats.chi2.sf(self.chi2, self.dof))

    @property
    def aic(self):
        return self.chi2 + 2 * len(self.free_names)

    @property
    def bic(self):
        return self.chi2 + len(self.free_names) * np.log(self.npts)

    def at_bound(self, bounds: Dict[str, Tuple[float, float]] = None, rtol=1e-6) -> List[str]:
        """Names of free parameters sitting at a bound (bounds as given to the fit)."""
        out = []
        for n, (lo, hi) in (bounds or {}).items():
            v = self.values.get(n)
            if v is not None and n in self.free_names and (abs(v - lo) <= rtol * max(1, abs(lo))
                                                           or abs(v - hi) <= rtol * max(1, abs(hi))):
                out.append(n)
        return out

    def model_raw(self, t, width=None):
        """Model as raw asymmetry (including alpha, beta)."""
        return raw_model(self.model, np.asarray(t, float), self.values, width, self.n_sub if width is not None else 0)

    def model_true(self, t):
        """Physical (alpha-corrected) model asymmetry."""
        return self.model(np.asarray(t, float), **{n: self.values[n] for n in self.model.params})

    def corrected_data(self):
        """(t, A, dA): the data corrected with the fitted alpha and beta, comparable with model_true."""
        a = self.asym
        A, dA = alpha_correct(a.a, self.values["alpha"], a.da, self.values["beta_asym"])
        return a.t, A, dA

    def report(self, scaled_errors: bool = False) -> str:
        err = self.errors_scaled if scaled_errors else self.errors
        lines = [f"Model: {getattr(self.model, '__name__', 'model')}   "
                 f"({'converged' if self.success else 'NOT converged: ' + str(self.message)})"]
        if self.asym is not None and self.asym.meta:
            m = self.asym.meta
            lines.append(f"Run {m.get('run_number')}: {m.get('title')}   T = {m.get('temperature', np.nan):.4g} K   "
                         f"B = {m.get('field', np.nan):.4g} G")
            lines.append(f"  bins {self.asym.bin_ns:.4g} ns, t = {self.asym.t[0]:.4f}..{self.asym.t[-1]:.3f} us")
        lines.append(f"  chi2 = {self.chi2:.1f}  dof = {self.dof:.1f}  chi2_red = {self.chi2_red:.4f}  "
                     f"p = {self.p_value:.3g}  AIC = {self.aic:.1f}  BIC = {self.bic:.1f}")
        for n in self.names:
            tag = "   (shared)" if n in self.shared else ""
            if self.fixed[n]:
                lines.append(f"  {n:>10s} = {self.values[n]:.6g}   (fixed)")
            else:
                lines.append(f"  {n:>10s} = {self.values[n]:.6g} +/- {err[n]:.2g}{tag}")
        return "\n".join(lines)


@dataclass
class GlobalFitResult:
    runs: List[FitResult]
    shared_values: Dict[str, float]
    shared_errors: Dict[str, float]
    chi2: float
    dof: int
    npts: int
    n_free: int
    cov: np.ndarray
    free_labels: List[str]

    @property
    def chi2_red(self):
        return self.chi2 / self.dof

    @property
    def p_value(self):
        return float(stats.chi2.sf(self.chi2, self.dof))

    def report(self) -> str:
        lines = [f"GLOBAL FIT: {len(self.runs)} runs, chi2 = {self.chi2:.1f}, dof = {self.dof}, "
                 f"chi2_red = {self.chi2_red:.4f}, p = {self.p_value:.3g}"]
        for k in self.shared_values:
            lines.append(f"  shared {k:>10s} = {self.shared_values[k]:.6g} +/- {self.shared_errors[k]:.2g}")
        for r in self.runs:
            lines += ["", r.report()]
        return "\n".join(lines)


def _prepare(asym, model, params, t_min, t_max, extras, n_sub):
    a = asym.cut(t_min, t_max)
    good = np.isfinite(a.a) & np.isfinite(a.da) & (a.da > 0)
    missing = [n for n in model.params if n not in params and n not in model.defaults]
    if missing:
        raise ValueError(f"No starting value for parameter(s) {missing}")
    allp = {n: params[n] if n in params else Param(model.defaults[n]) for n in model.params}
    ex = default_extras()
    for k, v in (extras or {}).items():
        if v is not None:
            ex[k] = v
    for k in EXTRA_PARAMS:
        allp[k] = params.get(k, ex[k])
    return dict(a=a, t=a.t[good], w=a.width[good], y=a.a[good], dy=a.da[good], model=model, allp=allp,
                names=tuple(model.params) + EXTRA_PARAMS, n_sub=n_sub)


def _parse_shared(shared, n_datasets):
    """Each value is a Param (shared by all runs) or (Param, [run indices]). Keys may carry a
    '#group' suffix, so one parameter can be shared within separate groups ('alpha#ZF')."""
    out = {}
    for key, v in (shared or {}).items():
        p, members = (v if isinstance(v, tuple) else (v, range(n_datasets)))
        out[key] = (key.split("#")[0], p, set(members))
    return out


def _engine(datasets, shared, method="trf", max_nfev=20000):
    sh = _parse_shared(shared, len(datasets))
    slots, gidx = [], {}
    for key, (pname, p, members) in sh.items():
        if not p.fixed:
            gidx[key] = len(slots)
            slots.append((key, p))
    loc, shared_of = [], []
    for i, d in enumerate(datasets):
        m, so = {}, {}
        for key, (pname, p, members) in sh.items():
            if i in members:
                if pname not in d["names"]:
                    raise ValueError(f"Shared parameter '{key}' is not a parameter of dataset {i}")
                if pname in so:
                    raise ValueError(f"Parameter '{pname}' of dataset {i} is in two shared groups")
                so[pname] = key
                if key in gidx:
                    m[pname] = gidx[key]
        for n in d["names"]:
            if n in so:
                continue
            if not d["allp"][n].fixed:
                m[n] = len(slots)
                slots.append((f"[{i}] {n}", d["allp"][n]))
        loc.append(m)
        shared_of.append(so)
    x0 = np.array([p.value for _, p in slots], float)
    lo = np.array([p.bounds[0] for _, p in slots], float)
    hi = np.array([p.bounds[1] for _, p in slots], float)
    with np.errstate(invalid="ignore"):
        lo_in = np.where(np.isfinite(lo), lo + 1e-9 * (np.abs(lo) + 1e-9), -np.inf)
        hi_in = np.where(np.isfinite(hi), hi - 1e-9 * (np.abs(hi) + 1e-9), np.inf)
    x0 = np.minimum(np.maximum(x0, lo_in), hi_in)

    def values(x, i):
        d = datasets[i]
        p = {}
        for n in d["names"]:
            if n in loc[i]:
                p[n] = x[loc[i][n]]
            elif n in shared_of[i]:
                p[n] = sh[shared_of[i][n]][1].value
            else:
                p[n] = d["allp"][n].value
        return p

    def resid(x):
        return np.concatenate([(raw_model(d["model"], d["t"], values(x, i), d["w"], d["n_sub"]) - d["y"]) / d["dy"]
                               for i, d in enumerate(datasets)])

    if len(slots):
        sol = optimize.least_squares(resid, x0, bounds=(lo, hi), method=method, x_scale="jac",
                                     xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=max_nfev)
        xs, fun, J, ok, msg = sol.x, sol.fun, sol.jac, bool(sol.success), sol.message
        try:
            cov = np.linalg.inv(J.T @ J)
        except np.linalg.LinAlgError:
            cov = np.linalg.pinv(J.T @ J)
    else:
        xs, fun, ok, msg = x0, resid(x0), True, "no free parameters"
        cov = np.zeros((0, 0))
    perr = np.sqrt(np.clip(np.diag(cov), 0, None))
    chi2_tot = float(np.sum(fun ** 2))
    npts_tot = sum(len(d["y"]) for d in datasets)
    dof_tot = npts_tot - len(slots)
    scale = np.sqrt(chi2_tot / dof_tot) if dof_tot > 0 else 1.0

    results, start = [], 0
    for i, d in enumerate(datasets):
        n_i = len(d["y"])
        chi2_i = float(np.sum(fun[start:start + n_i] ** 2))
        start += n_i
        free_i = tuple(n for n in d["names"] if n in loc[i])
        idx = [loc[i][n] for n in free_i]
        own = [n for n in free_i if n not in shared_of[i]]
        frac = sum(1.0 / len(sh[shared_of[i][n]][2]) for n in free_i if n in shared_of[i])
        sub = cov[np.ix_(idx, idx)]
        se = np.sqrt(np.clip(np.diag(sub), 0, None))
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = sub / np.outer(se, se) if len(se) else sub
        errs = {n: 0.0 for n in d["names"]}
        errs.update({n: perr[loc[i][n]] for n in free_i})
        fixed = {n: (n not in loc[i]) for n in d["names"]}
        results.append(FitResult(d["model"], d["names"], values(xs, i), errs,
                                 {n: e * scale for n, e in errs.items()}, fixed, sub, corr, free_i, chi2_i,
                                 n_i - len(own) - frac, n_i, ok, msg, d["a"],
                                 tuple(n for n in free_i if n in shared_of[i]), d["n_sub"]))
    shared_vals = {k: (xs[gidx[k]] if k in gidx else v[1].value) for k, v in sh.items()}
    shared_errs = {k: (perr[gidx[k]] if k in gidx else 0.0) for k in sh}
    return results, shared_vals, shared_errs, chi2_tot, dof_tot, npts_tot, len(slots), cov, [l for l, _ in slots]


def fit_asymmetry(asym: Asymmetry, model: Callable, params: Dict[str, Param] = None,
                  alpha: Param = None, beta: Param = None, t_min: float = None, t_max: float = None,
                  n_sub: int = 0, method: str = "trf") -> FitResult:
    """Fit one raw asymmetry spectrum.

    params : {name: Param} for the model's parameters (missing ones start at model.defaults, free)
    alpha  : Param for alpha (default free, starting at 1). Fix it in ZF/LF fits: it is
             degenerate with any non-relaxing amplitude. Calibrate it with a weak TF run.
    beta   : Param for musrfit's beta, reported as 'beta_asym' (default fixed at 1)
    n_sub  : sub-samples per bin for averaging the model over each bin (0 = evaluate at centres)
    """
    d = _prepare(asym, model, params or {}, t_min, t_max, dict(alpha=alpha, beta_asym=beta), n_sub)
    r = _engine([d], {}, method)[0][0]
    r.dof = len(d["y"]) - len(r.free_names)
    r.errors_scaled = {n: e * np.sqrt(r.chi2_red) for n, e in r.errors.items()}
    return r


def fit_multistart(asym: Asymmetry, model: Callable, starts: Sequence[Dict[str, Param]], **kw) -> FitResult:
    """Run fit_asymmetry from several starting parameter sets and keep the lowest chi2.
    Use it for oscillation fits, which have many local minima."""
    best = None
    for p in starts:
        try:
            r = fit_asymmetry(asym, model, p, **kw)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if best is None or r.chi2 < best.chi2:
            best = r
    if best is None:
        raise RuntimeError("all starts failed")
    return best


def fit_global(specs: Sequence[dict], shared: Dict[str, object], method: str = "trf") -> GlobalFitResult:
    """Fit several runs together.

    specs  : list of dicts with keys asym, model, params and optionally alpha, beta, t_min,
             t_max, n_sub (as in fit_asymmetry)
    shared : {name: Param} for a parameter common to all runs, or {name: (Param, [run indices])}
             for a subset. Use 'name#group' keys to share a parameter within separate groups,
             e.g. {"alpha#ZF": (Param(0.9, True), [0, 1]), "alpha#LF": (Param(0.92), [2, 3])}.
    """
    ds = []
    sh = _parse_shared(shared, len(specs))
    for i, s in enumerate(specs):
        params = dict(s.get("params", {}))
        for key, (pname, p, members) in sh.items():
            if i in members and pname in s["model"].params and pname not in params:
                params[pname] = p
        ds.append(_prepare(s["asym"], s["model"], params, s.get("t_min"), s.get("t_max"),
                           dict(alpha=s.get("alpha"), beta_asym=s.get("beta")), s.get("n_sub", 0)))
    runs, sv, se, chi2, dof, npts, nfree, cov, labels = _engine(ds, shared, method)
    return GlobalFitResult(runs, sv, se, chi2, dof, npts, nfree, cov, labels)


# ------------------------------------------------------------------ profiles

def profile(asym: Asymmetry, model: Callable, best: FitResult, name: str, grid: Sequence[float],
            bounds: Dict[str, Tuple[float, float]] = None, **fit_kw):
    """Profile chi2: fix parameter ``name`` on each grid value, refit the others (starting from
    the neighbouring grid point, walking outwards from the best value). Returns (grid, chi2).

    bounds : optional {param: (lo, hi)} for the refits (default: unbounded, alpha/beta as in best)
    fit_kw : passed to fit_asymmetry (t_min, t_max, n_sub)
    """
    grid = np.asarray(grid, float)
    chi = np.full(len(grid), np.nan)
    bounds = bounds or {}
    x_best = best.values[name]
    order = np.argsort(np.abs(grid - x_best))
    starts = {}
    for j in order:
        nb = j - 1 if grid[j] > x_best else j + 1
        src = starts.get(nb, best.values)
        p = {n: Param(src[n], best.fixed[n], bounds.get(n, (-np.inf, np.inf)))
             for n in model.params if n != name}
        p[name] = Param(grid[j], True)
        r = fit_asymmetry(asym, model, p, alpha=Param(src["alpha"], best.fixed["alpha"], bounds.get("alpha", (0.2, 5))),
                          beta=Param(src["beta_asym"], best.fixed["beta_asym"]), **fit_kw)
        chi[j] = r.chi2
        starts[j] = r.values
    return grid, chi


def profile_interval(grid, chi2, chi2_min=None, delta=1.0):
    """Interval where chi2 <= chi2_min + delta (delta = 1: 1 sigma for one parameter; 4: 2 sigma).
    Returns (lo, hi, closed); closed is False if the interval reaches the edge of the grid."""
    grid = np.asarray(grid, float)
    chi2 = np.asarray(chi2, float)
    cmin = np.nanmin(chi2) if chi2_min is None else min(chi2_min, np.nanmin(chi2))
    y = chi2 - cmin - delta
    i0 = int(np.nanargmin(chi2))
    lo_i, hi_i = i0, i0
    while lo_i > 0 and y[lo_i - 1] < 0:
        lo_i -= 1
    while hi_i < len(grid) - 1 and y[hi_i + 1] < 0:
        hi_i += 1
    closed = lo_i > 0 and hi_i < len(grid) - 1

    def cross(a, b):
        return grid[a] + (grid[b] - grid[a]) * (-y[a]) / (y[b] - y[a])
    lo = cross(lo_i, lo_i - 1) if lo_i > 0 else grid[lo_i]
    hi = cross(hi_i, hi_i + 1) if hi_i < len(grid) - 1 else grid[hi_i]
    return float(lo), float(hi), bool(closed)


# ------------------------------------------------------------------ starting values

def fft_spectrum(asym: Asymmetry, t_max: float = 8.0, apod_tau: float = 2.0):
    """(f, |FFT|) of the mean-subtracted, Gaussian-apodised, zero-padded asymmetry (f in MHz)."""
    m = asym.t <= t_max
    t, y = asym.t[m], asym.a[m] - np.mean(asym.a[m])
    w = np.exp(-(t / apod_tau) ** 2)
    dt = np.median(np.diff(t))
    n = int(2 ** np.ceil(np.log2(len(t) * 16)))
    return np.fft.rfftfreq(n, dt), np.abs(np.fft.rfft(y * w, n))


def fft_peaks(asym: Asymmetry, k: int = 3, f_min: float = 0.05, f_max: float = np.inf, **kw) -> List[float]:
    """The k strongest local maxima of the FFT spectrum in (f_min, f_max), in MHz."""
    f, s = fft_spectrum(asym, **kw)
    sel = (f > f_min) & (f < f_max)
    f, s = f[sel], s[sel]
    pk = np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
    pk = pk[np.argsort(-s[pk])][:k]
    return [float(f[i]) for i in pk]


def phase_scan_fit(asym: Asymmetry, model, params: Dict[str, Param],
                   phases: Sequence[float] = (-150, -90, -30, 30, 90, 150), phase_name="phi", **kw) -> FitResult:
    """Fit from several starting phases and keep the lowest chi2 (avoids sign-flipped minima)."""
    starts = []
    for ph in phases:
        p = dict(params)
        p[phase_name] = Param(ph, False, (-360, 360))
        starts.append(p)
    best = fit_multistart(asym, model, starts, **kw)
    best.values[phase_name] = (best.values[phase_name] + 180.0) % 360.0 - 180.0
    return best
