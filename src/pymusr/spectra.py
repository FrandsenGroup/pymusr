"""Model-free summaries of asymmetry spectra: Fourier amplitude spectrum and integrated asymmetry.

* :func:`fourier_spectrum`  - amplitude spectrum of an asymmetry in a time window, normalised so that a line
  a cos(2 pi nu t) gives a peak of height ~a (gaps in the time grid allowed)
* :func:`integrate_asymmetry` - integral and mean of the asymmetry over a time window, with errors
* :func:`integrated_asymmetry_scan` - the same for a list of runs, with temperature and field, e.g. to follow
  a transition (loss of asymmetry in a weak TF or ZF) or a decoupling curve versus LF without fitting
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

from .asymmetry import build_asymmetry

APODIZATIONS = ("none", "gaussian", "exponential")


def fourier_spectrum(t, a, t_min: Optional[float] = None, t_max: Optional[float] = None,
                     apodization: str = "gaussian", tau: float = 2.0, pad: int = 8,
                     subtract_mean: bool = True):
    """Amplitude spectrum of an asymmetry sampled on a uniform grid (gaps allowed).

    Returns (f in MHz, amplitude). The spectrum is normalised so that a line a cos(2 pi nu t) gives a
    peak of height ~a at nu, independent of the bin width and the window length:
    amplitude = 2 |sum_k y_k w_k exp(-2 pi i f t_k)| / sum_k w_k.

    apodization: "none", "gaussian" w = exp(-(t/tau)^2) or "exponential" w = exp(-t/tau), with t measured
    from muon time zero; it suppresses the noisy late-time bins and the truncation ripples.
    pad: zero-padding factor (interpolates the spectrum; it adds no resolution).
    (:func:`pymusr.fft_spectrum` is the unnormalised variant used to seed fits.)
    """
    t = np.asarray(t, float)
    a = np.asarray(a, float)
    m = np.isfinite(a)
    if t_min is not None:
        m &= t >= t_min
    if t_max is not None:
        m &= t <= t_max
    t, a = t[m], a[m]
    if len(t) < 4:
        return np.zeros(0), np.zeros(0)
    dt = float(np.median(np.diff(t)))
    idx = np.round((t - t[0]) / dt).astype(int)
    n = int(idx[-1]) + 1
    if apodization == "gaussian":
        w = np.exp(-(t / tau) ** 2)
    elif apodization == "exponential":
        w = np.exp(-np.clip(t, 0, None) / tau)
    elif apodization == "none":
        w = np.ones_like(t)
    else:
        raise ValueError(f"apodization must be one of {APODIZATIONS}")
    y = a - (np.sum(a * w) / np.sum(w) if subtract_mean else 0.0)
    g = np.zeros(n)
    g[idx] = y * w                       # missing bins stay 0
    nfft = int(2 ** np.ceil(np.log2(max(n * max(int(pad), 1), 16))))
    spec = np.fft.rfft(g, nfft)
    f = np.fft.rfftfreq(nfft, dt)
    return f, 2.0 * np.abs(spec) / np.sum(w)


@dataclass
class IntegratedAsymmetry:
    """Asymmetry integrated over a time window (all times in us)."""
    integral: float        # sum_k A_k w_k  (us): the area under A(t)
    error: float           # sqrt(sum_k (dA_k w_k)^2)
    mean: float            # integral / span: the time-averaged asymmetry
    mean_error: float
    span: float            # time covered by the bins used, sum_k w_k
    n_bins: int
    t_first: float         # centres of the first and last bins used
    t_last: float

    def as_dict(self) -> dict:
        return asdict(self)


def integrate_asymmetry(t, a, da, width, t_min: Optional[float] = None,
                        t_max: Optional[float] = None) -> IntegratedAsymmetry:
    """Integral of a binned asymmetry over the bins with centres in [t_min, t_max].

    width: bin width(s) in us (scalar or per bin). Every bin counts with its width (a plain time integral,
    not an inverse-variance average), so the result is an area under A(t) with errors propagated from dA.
    Bins with non-finite values are skipped; ``n_bins`` and ``span`` say how much was used.
    """
    t = np.asarray(t, float)
    a = np.asarray(a, float)
    da = np.asarray(da, float)
    w = np.broadcast_to(np.asarray(width, float), t.shape)
    m = np.isfinite(a) & np.isfinite(da)
    if t_min is not None:
        m &= t >= t_min
    if t_max is not None:
        m &= t <= t_max
    if not np.any(m):
        raise ValueError("no bins in the integration window")
    t, a, da, w = t[m], a[m], da[m], w[m]
    integral = float(np.sum(a * w))
    error = float(np.sqrt(np.sum((da * w) ** 2)))
    span = float(np.sum(w))
    return IntegratedAsymmetry(integral, error, integral / span, error / span, span, int(m.sum()),
                               float(t[0]), float(t[-1]))


def integrated_asymmetry_scan(runs: Sequence, bin_ns: float = 10.0, t_min: Optional[float] = None,
                              t_max: Optional[float] = None,
                              alpha: Union[float, Sequence[float], Mapping[int, float]] = 1.0, beta: float = 1.0,
                              forward: Optional[str] = None, backward: Optional[str] = None) -> List[Dict]:
    """Integrated asymmetry of each run (see :func:`build_asymmetry` for the binning and window).

    alpha: one value, one per run, or {run_number: alpha}; the asymmetry is alpha-corrected before
    integrating (alpha = 1: raw asymmetry). Returns one dict per run with run_number, temperature,
    temperature_err, field, alpha, bin_ns (actual), the :class:`IntegratedAsymmetry` fields, and "error_msg"
    instead of them when the run could not be integrated (e.g. no bins in the window).
    """
    out = []
    for i, run in enumerate(runs):
        if isinstance(alpha, Mapping):
            al = float(alpha.get(run.run_number, 1.0))
        elif np.ndim(alpha):
            al = float(alpha[i])
        else:
            al = float(alpha)
        row = dict(run_number=run.run_number, temperature=run.temperature, temperature_err=run.temperature_err,
                   field=run.field, alpha=al)
        try:
            asym = build_asymmetry(run, forward, backward, bin_ns=bin_ns, t_min=t_min, t_max=t_max)
            a, da = (asym.a, asym.da) if (al == 1.0 and beta == 1.0) else asym.corrected(al, beta)
            res = integrate_asymmetry(asym.t, a, da, asym.width, t_min, t_max)
            row.update(bin_ns=asym.bin_ns, **res.as_dict())
        except (ValueError, KeyError) as ex:
            row["error_msg"] = str(ex)
        out.append(row)
    return out
