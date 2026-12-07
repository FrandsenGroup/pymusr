"""
Zero-field (and field-independent) models: relaxation functions, static Kubo-Toyabe
functions, and coherent precession in internal fields.

Dimensionless relaxation functions (value 1 at t = 0) have names ending in ``_relax`` and
are meant to be multiplied with an amplitude model via :func:`pymusr.models.core.multiply`.
"""
from __future__ import annotations

import numpy as np
from scipy.special import j0

from ..constants import GAMMA_MU_RAD
from .core import model

# ------------------------------------------------------------------ relaxation functions
@model(("lam",), dict(lam=0.1))
def exp_relax(t, lam):
    """exp(-lam t)."""
    return np.exp(-lam * t)


@model(("sigma",), dict(sigma=0.1))
def gauss_relax(t, sigma):
    """exp(-sigma^2 t^2 / 2)."""
    return np.exp(-0.5 * (sigma * t) ** 2)


@model(("lam", "beta"), dict(lam=0.1, beta=1.0))
def stretched_relax(t, lam, beta):
    """exp(-(lam t)^beta)."""
    return np.exp(-np.abs(lam * t) ** beta)


# ------------------------------------------------------------------ amplitude models
@model(("A0", "lam"), dict(A0=0.2, lam=0.1))
def exponential(t, A0, lam):
    """A0 exp(-lam t)."""
    return A0 * np.exp(-lam * t)


@model(("A0", "sigma"), dict(A0=0.2, sigma=0.1))
def gaussian(t, A0, sigma):
    """A0 exp(-sigma^2 t^2 / 2)."""
    return A0 * np.exp(-0.5 * (sigma * t) ** 2)


@model(("A0", "lam", "beta"), dict(A0=0.2, lam=0.1, beta=1.0))
def stretched_exp(t, A0, lam, beta):
    """A0 exp(-(lam t)^beta)."""
    return A0 * np.exp(-np.abs(lam * t) ** beta)


@model(("A",), dict(A=0.0))
def constant(t, A):
    """Time-independent component (e.g. a non-relaxing background)."""
    return A * np.ones_like(np.asarray(t, float))


@model(("A0", "Delta"), dict(A0=0.2, Delta=0.1))
def kubo_toyabe_gauss(t, A0, Delta):
    """Static Gaussian Kubo-Toyabe in zero field: A0 [1/3 + 2/3 (1 - Delta^2 t^2) exp(-Delta^2 t^2 / 2)].
    Delta = gamma_mu * (rms field component), in 1/us."""
    x = (Delta * t) ** 2
    return A0 * (1.0 / 3.0 + 2.0 / 3.0 * (1.0 - x) * np.exp(-0.5 * x))


@model(("A0", "a"), dict(A0=0.2, a=0.1))
def kubo_toyabe_lorentz(t, A0, a):
    """Static Lorentzian Kubo-Toyabe in zero field: A0 [1/3 + 2/3 (1 - a t) exp(-a t)]."""
    return A0 * (1.0 / 3.0 + 2.0 / 3.0 * (1.0 - a * t) * np.exp(-a * t))


@model(("A0", "B", "phi", "lamT", "lamL"), dict(A0=0.2, B=1000.0, phi=0.0, lamT=1.0, lamL=0.05))
def powder_order(t, A0, B, phi, lamT, lamL):
    """Ordered magnet, one site, powder average:
    A0 [2/3 cos(gamma_mu B t + phi) exp(-lamT t) + 1/3 exp(-lamL t)]."""
    return A0 * (2.0 / 3.0 * np.cos(GAMMA_MU_RAD * B * t + np.deg2rad(phi)) * np.exp(-lamT * t)
                 + 1.0 / 3.0 * np.exp(-lamL * t))


@model(("A0", "B", "lamT", "lamL"), dict(A0=0.2, B=1000.0, lamT=1.0, lamL=0.05))
def powder_order_bessel(t, A0, B, lamT, lamL):
    """Incommensurate (sinusoidally modulated) order, powder average, B = maximum field:
    A0 [2/3 J0(gamma_mu B t) exp(-lamT t) + 1/3 exp(-lamL t)]."""
    return A0 * (2.0 / 3.0 * j0(GAMMA_MU_RAD * B * t) * np.exp(-lamT * t) + 1.0 / 3.0 * np.exp(-lamL * t))


# ------------------------------------------------------------------ multi-line precession
_SHAPES = ("cos", "cos0", "bessel")


def _subsample(f, t, width, n_sub, **p):
    """Average f over each bin with n_sub sub-samples (times clipped at 0, as in the fitter)."""
    n_sub = max(int(n_sub or 1), 1)
    off = (np.arange(n_sub) + 0.5) / n_sub - 0.5
    ts = np.maximum(t[:, None] + off[None, :] * width[:, None], 0.0)
    return f(ts.ravel(), **p).reshape(ts.shape).mean(1)


def _sinhc(x):
    """sinh(x)/x for complex x, accurate near 0."""
    x = np.asarray(x, complex)
    small = np.abs(x) < 1e-4
    xs = np.where(small, 1.0, x)
    return np.where(small, 1.0 + x * x / 6.0, np.sinh(xs) / xs)


def oscillations(n: int, shape: str = "cos0", damping: str = "exp", common_phase: bool = True, baseline=None,
                 time_shift: bool = False):
    """Sum of n precession lines, optionally plus a non-oscillating baseline model.

    line i:  a{i} G(2 pi nu{i} (t - dt)) R(t)
      shape "cos0":   G = cos(x)                (phase fixed at 0: well-defined commensurate field)
            "cos":    G = cos(x + phi)          (common phase 'phi', or 'phi{i}' if common_phase=False)
            "bessel": G = J0(x)                 (sinusoidal / incommensurate field distribution;
                                                 nu{i} is then the maximum of the distribution)
      damping "exp": R = exp(-lam{i} t);  "gauss": R = exp(-lam{i}^2 t^2 / 2)
    Frequencies in MHz. ``baseline`` is any model whose parameters are appended unchanged.

    time_shift : if True, add one parameter ``dt`` (us) common to all lines, so the precession
                 is evaluated at t - dt (the damping still uses t). A single time offset absorbs
                 a t0 error (or a timing delay) consistently for every line, whereas per-line free
                 phases would each absorb it differently (phase = -360 nu dt) and hide it. With
                 dt = 0 (or time_shift=False) nothing changes.

    In ZF a free phase has no physical meaning for a discrete field; a phase that moves far
    from 0 signals a broad, skewed field distribution, for which "bessel" is the standard
    line shape.

    The returned model has a ``binned(t, width, n_sub, **p)`` method used by the fitter when
    models are averaged over bins: cosine lines with exponential damping are averaged
    exactly (analytic integral over each bin, no sub-sampling error even for frequencies close
    to the inverse bin width); Bessel or Gaussian-damped lines and the baseline are averaged with
    n_sub sub-samples. The analytic average does not clip at t = 0, so bins that straddle t0
    (which should not be fitted anyway) differ slightly from the sub-sampled average.
    """
    if shape not in _SHAPES:
        raise ValueError(f"shape must be one of {_SHAPES}")
    names = []
    for i in range(n):
        names += [f"a{i}", f"nu{i}", f"lam{i}"]
        if shape == "cos" and not common_phase:
            names.append(f"phi{i}")
    if shape == "cos" and common_phase and n:
        names.append("phi")
    if time_shift:
        names.append("dt")
    bnames = list(baseline.params) if baseline is not None else []
    clash = set(names) & set(bnames)
    if clash:
        raise ValueError(f"baseline parameters clash with line parameters: {clash}")
    defaults = {}
    for i in range(n):
        defaults.update({f"a{i}": 0.02, f"nu{i}": 5.0 + i, f"lam{i}": 1.0})
        if shape == "cos" and not common_phase:
            defaults[f"phi{i}"] = 0.0
    if shape == "cos" and common_phase:
        defaults["phi"] = 0.0
    if time_shift:
        defaults["dt"] = 0.0
    if baseline is not None:
        defaults.update(baseline.defaults)

    def phase(p, i):
        if shape != "cos":
            return 0.0
        return np.deg2rad(p["phi"] if common_phase else p[f"phi{i}"])

    def lines(t, **p):
        t = np.asarray(t, float)
        out = np.zeros_like(t)
        dt = p["dt"] if time_shift else 0.0
        for i in range(n):
            x = 2 * np.pi * p[f"nu{i}"] * (t - dt)
            g = j0(np.abs(x)) if shape == "bessel" else np.cos(x + phase(p, i))
            lam = p[f"lam{i}"]
            r = np.exp(-lam * t) if damping == "exp" else np.exp(-0.5 * (lam * t) ** 2)
            out = out + p[f"a{i}"] * g * r
        return out

    def f(t, **p):
        out = lines(t, **p)
        if baseline is not None:
            out = out + baseline(np.asarray(t, float), **{k: p[k] for k in bnames})
        return out

    def binned(t, width, n_sub=4, **p):
        t = np.asarray(t, float)
        width = np.asarray(width, float)
        if shape == "bessel" or damping != "exp":
            out = _subsample(lines, t, width, n_sub, **p)
        else:
            out = np.zeros_like(t)
            dt = p["dt"] if time_shift else 0.0
            for i in range(n):
                om = 2 * np.pi * p[f"nu{i}"]
                z = 1j * om - p[f"lam{i}"]
                # a e^{-lam t} cos(om (t - dt) + phi) = Re[a e^{i(phi - om dt)} e^{z t}]
                c = p[f"a{i}"] * np.exp(1j * (phase(p, i) - om * dt))
                out = out + np.real(c * np.exp(z * t) * _sinhc(z * width / 2))
        if baseline is not None:
            bb = getattr(baseline, "binned", None)
            bp = {k: p[k] for k in bnames}
            out = out + (bb(t, width, n_sub, **bp) if bb is not None else _subsample(baseline, t, width, n_sub, **bp))
        return out

    f.params = tuple(names + bnames)
    f.defaults = defaults
    f.binned = binned
    f.__name__ = f"oscillations_{n}_{shape}"
    return f
