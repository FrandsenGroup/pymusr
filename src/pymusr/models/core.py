"""
Model building blocks.

A model is a plain function ``f(t, **params) -> asymmetry`` (t in us) that carries
``.params`` (ordered parameter names) and ``.defaults`` (starting values). Use the
:func:`model` decorator to make one, :func:`combine` to add models, and :func:`multiply`
to multiply a model by relaxation functions.
"""
from __future__ import annotations

from typing import Callable, Dict, Sequence

import numpy as np


def model(params: Sequence[str], defaults: Dict[str, float] = None):
    """Decorator that attaches ``.params`` and ``.defaults`` to a model function."""
    def deco(f):
        f.params = tuple(params)
        f.defaults = dict(defaults or {})
        return f
    return deco


def combine(*models: Callable, prefixes: Sequence[str] = None, shared: Sequence[str] = ()):
    """Sum of models.

    Parameter names get prefixes (default 'c1_', 'c2_', ...), except names listed in
    ``shared``, which are common to every component that has them (e.g. a common phase).
    """
    prefixes = prefixes or [f"c{i + 1}_" for i in range(len(models))]
    names, defaults, parts = [], {}, []
    for m, p in zip(models, prefixes):
        mapping = {}
        for n in m.params:
            full = n if n in shared else p + n
            mapping[n] = full
            if full not in names:
                names.append(full)
            if n in m.defaults:
                defaults.setdefault(full, m.defaults[n])
        parts.append((m, mapping))

    def f(t, **kw):
        out = 0.0
        for m, mp in parts:
            out = out + m(t, **{n: kw[full] for n, full in mp.items()})
        return out
    f.params = tuple(names)
    f.defaults = defaults
    f.__name__ = "+".join(getattr(m, "__name__", "model") for m in models)
    return f


def multiply(base: Callable, *factors: Callable, prefixes: Sequence[str] = None):
    """Product of a model and dimensionless relaxation functions, e.g. ``multiply(tf_cos, gaussian_relax)``.
    Factor parameters get prefixes (default 'f1_', 'f2_', ...)."""
    prefixes = prefixes or [f"f{i + 1}_" for i in range(len(factors))]
    names = list(base.params)
    defaults = dict(base.defaults)
    for fac, p in zip(factors, prefixes):
        names += [p + n for n in fac.params]
        defaults.update({p + k: v for k, v in fac.defaults.items()})

    def f(t, **kw):
        out = base(t, **{n: kw[n] for n in base.params})
        for fac, p in zip(factors, prefixes):
            out = out * fac(t, **{n: kw[p + n] for n in fac.params})
        return out
    f.params = tuple(names)
    f.defaults = defaults
    f.__name__ = "*".join(getattr(m, "__name__", "model") for m in (base,) + factors)
    return f


def rename(m: Callable, mapping: Dict[str, str]):
    """Copy of model ``m`` with parameters renamed via ``mapping`` {old: new}."""
    inv = {mapping.get(n, n): n for n in m.params}

    def f(t, **kw):
        return m(t, **{inv[k]: v for k, v in kw.items() if k in inv})
    f.params = tuple(mapping.get(n, n) for n in m.params)
    f.defaults = {mapping.get(k, k): v for k, v in m.defaults.items()}
    f.__name__ = getattr(m, "__name__", "model")
    return f


def bin_average_grid(t_grid: np.ndarray, P: np.ndarray, t: np.ndarray, width: np.ndarray) -> np.ndarray:
    """Average a function sampled on a uniform point grid t_grid over bins [t - width/2, t + width/2],
    using its cumulative (trapezoid) integral."""
    h = t_grid[1] - t_grid[0]
    C = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * h)])
    lo, hi = t - width / 2, t + width / 2
    return (np.interp(hi, t_grid, C) - np.interp(lo, t_grid, C)) / width
