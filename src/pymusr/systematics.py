"""
Systematic errors by refitting with changed analysis choices.

Each *family* of variants (e.g. "bin": 5 and 20 ns bins; "t_min": a later start; "alpha":
alpha +/- 1 sigma; "t0": shifted time zero) is refitted; the systematic error of a parameter
is the largest |change| within each family, added in quadrature over families.

Note: chi2 cannot be used to choose t0 or the bin width, because they change the binned
data themselves; evaluate their effect by refitting.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from .asymmetry import build_asymmetry
from .run import Run


def _delta(a, b, name):
    d = a - b
    if name.startswith("phi"):
        d = (d + 180.0) % 360.0 - 180.0
    return d


def collect(nominal, variants: Dict[str, Iterable], params: Sequence[str] = None):
    """nominal: FitResult; variants: {family: [FitResult or None, ...]}.
    Returns (syst {param: error}, by_family {family: {param: max |change|}})."""
    params = params or list(nominal.free_names)
    by_fam = {}
    for fam, fits in variants.items():
        fits = [f for f in fits if f is not None]
        by_fam[fam] = {p: max([abs(_delta(f.values[p], nominal.values[p], p)) for f in fits], default=0.0)
                       for p in params}
    syst = {p: float(np.sqrt(sum(v[p] ** 2 for v in by_fam.values()))) for p in params}
    return syst, by_fam


def refit_variants(run: Run, fit_fn: Callable, variants: Dict[str, List[dict]], build_kw: dict = None,
                   params: Sequence[str] = None):
    """Refit a run with changed analysis choices.

    fit_fn   : callable(asym, **opts) -> FitResult; ``opts`` are the non-build keys of a variant
               (e.g. alpha=...), so fit_fn can change the fit as well as the data
    variants : {family: [variant dict, ...]}; keys that build_asymmetry accepts (bin_ns, t_min,
               t_max, t0, bkg_range, ...) change the spectrum, all others go to fit_fn
    build_kw : nominal build_asymmetry arguments

    Example::

        variants = {"bin": [dict(bin_ns=5), dict(bin_ns=20)],
                    "t_min": [dict(t_min=0.03)],
                    "alpha": [dict(alpha=a - da), dict(alpha=a + da)]}

    Returns dict(nominal, fits {family: [FitResult]}, syst, by_family).
    """
    build_kw = dict(build_kw or {})
    build_keys = set(build_asymmetry.__code__.co_varnames[:build_asymmetry.__code__.co_argcount]) - {"run"}
    nominal = fit_fn(build_asymmetry(run, **build_kw))
    fits = {}
    for fam, lst in variants.items():
        fits[fam] = []
        for v in lst:
            bkw = dict(build_kw, **{k: x for k, x in v.items() if k in build_keys})
            opts = {k: x for k, x in v.items() if k not in build_keys}
            try:
                fits[fam].append(fit_fn(build_asymmetry(run, **bkw), **opts))
            except Exception as e:          # a failed variant is reported, not fatal
                print(f"variant {fam} {v} failed: {e}")
                fits[fam].append(None)
    syst, by_fam = collect(nominal, fits, params)
    return dict(nominal=nominal, fits=fits, syst=syst, by_family=by_fam)


def t0_variants(run: Run, forward: str = None, backward: str = None,
                shifts: Dict[str, Tuple[float, float]] = None) -> Dict[str, List[dict]]:
    """Variant dicts for refit_variants that shift t0 (in raw bins): "t0 common" moves both
    histograms (time origin), "t0 relative" moves the backward one (misalignment)."""
    from .asymmetry import histogram_pair
    f, b = histogram_pair(run, forward, backward)
    t0f, t0b = run.hist(f).t0, run.hist(b).t0
    shifts = shifts or {"t0 common": [(-1, -1), (1, 1)], "t0 relative": [(0, -1), (0, 1)]}
    return {fam: [dict(t0=(t0f + df, t0b + db)) for df, db in lst] for fam, lst in shifts.items()}


def format_table(result: dict) -> str:
    nom = result["nominal"]
    ps = list(result["syst"])
    lines = [f"{'':14s}" + "".join(f"{p:>12s}" for p in ps),
             f"{'value':14s}" + "".join(f"{nom.values[p]:>12.5g}" for p in ps),
             f"{'stat':14s}" + "".join(f"{nom.errors[p]:>12.2g}" for p in ps)]
    for fam, v in result["by_family"].items():
        lines.append(f"{'syst ' + fam:14s}" + "".join(f"{v[p]:>12.2g}" for p in ps))
    lines.append(f"{'syst total':14s}" + "".join(f"{result['syst'][p]:>12.2g}" for p in ps))
    return "\n".join(lines)
