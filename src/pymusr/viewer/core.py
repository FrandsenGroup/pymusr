"""Computations behind the interactive viewer (no GUI imports, so they can be tested and scripted).

* :func:`binned_asymmetry`  - asymmetry of one run for a time window and bin width, optionally alpha-corrected
* :func:`fourier_spectrum`  - amplitude spectrum of a (binned) asymmetry in a time window
* :func:`parse_run_numbers`, :func:`find_run_files` - "25303, 25310-25315" -> files in a folder
* :func:`apply_overrides`, :func:`histogram_info` - user changes of t0, good range and background per histogram
"""
from __future__ import annotations

import dataclasses
import os
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from ..asymmetry import alpha_correct, background_level, build_asymmetry
from ..constants import GAMMA_MU, RF_PERIOD_NS

APODIZATIONS = ("none", "gaussian", "exponential")


@dataclass
class Spectrum:
    """A binned asymmetry ready to plot."""
    t: np.ndarray          # bin centres (us)
    a: np.ndarray          # asymmetry (alpha-corrected if alpha != 1)
    da: np.ndarray         # errors
    bin_ns: float          # actual bin width (a whole number of raw bins)


def binned_asymmetry(run, bin_ns: float = 10.0, t_min: Optional[float] = None, t_max: Optional[float] = None,
                     alpha: float = 1.0, beta: float = 1.0, forward: Optional[str] = None,
                     backward: Optional[str] = None) -> Spectrum:
    """Asymmetry of ``run`` with bins of ``bin_ns`` (summed counts) in [t_min, t_max] (us).

    alpha = beta = 1 gives the raw asymmetry (f - b)/(f + b); otherwise A = (alpha f - b)/(alpha beta f + b)
    with propagated errors. Histogram pair, t0, good range and background follow
    :func:`pymusr.build_asymmetry` (the file's values by default).
    """
    raw = build_asymmetry(run, forward, backward, bin_ns=bin_ns, t_min=t_min, t_max=t_max)
    if alpha == 1.0 and beta == 1.0:
        a, da = raw.a, raw.da
    else:
        a, da = alpha_correct(raw.a, alpha, raw.da, beta)
    return Spectrum(raw.t, np.asarray(a), np.asarray(da), raw.bin_ns)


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


def freq_to_gauss(f):
    return np.asarray(f) / GAMMA_MU


def parse_run_numbers(text: str) -> List[int]:
    """'25303, 25310-25312 25320' -> [25303, 25310, 25311, 25312, 25320]."""
    out: List[int] = []
    for tok in re.split(r"[,\s;]+", text.strip()):
        if not tok:
            continue
        m = re.fullmatch(r"(\d+)\s*[-:]\s*(\d+)", tok)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            out.extend(range(min(a, b), max(a, b) + 1))
        elif tok.isdigit():
            out.append(int(tok))
        else:
            raise ValueError(f"Cannot read run number '{tok}'")
    return out


def find_run_files(folder: str, numbers: Iterable[int], extensions: Sequence[str] = (".msr",)) -> Dict[int, str]:
    """Map run numbers to files in ``folder`` whose name is the (zero-padded) run number, e.g. 025303.msr."""
    want = set(int(n) for n in numbers)
    found: Dict[int, str] = {}
    for name in sorted(os.listdir(folder)):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in extensions:
            continue
        m = re.search(r"(\d+)$", stem)
        if m and int(m.group(1)) in want:
            found.setdefault(int(m.group(1)), os.path.join(folder, name))
    return found


OVERRIDE_KEYS = ("t0", "good", "bkg")


def apply_overrides(run, overrides: Optional[Dict[str, dict]]):
    """Copy of ``run`` with histogram settings replaced: ``{title: {"t0": float, "good": (first, last),
    "bkg": (first, last)}}`` (0-based bins, inclusive ranges; any subset of keys). The file data are unchanged."""
    if not overrides:
        return run
    hs = []
    for h in run.histograms:
        o = overrides.get(h.title) or {}
        kw = {}
        for k, v in o.items():
            if k not in OVERRIDE_KEYS:
                raise KeyError(f"unknown histogram setting '{k}' (use {OVERRIDE_KEYS})")
            kw[k] = float(v) if k == "t0" else (None if v is None else (int(v[0]), int(v[1])))
        hs.append(dataclasses.replace(h, **kw) if kw else h)
    return dataclasses.replace(run, histograms=hs)


def histogram_info(run, title: str, rf_period_ns="auto") -> dict:
    """Numbers shown next to a histogram: t0 (bins and us), good range in us from t0, the background
    estimate exactly as :func:`pymusr.build_asymmetry` makes it (including RF-period shortening)."""
    h = run.hist(title)
    ns = h.ns_per_bin
    if rf_period_ns == "auto":
        rf_period_ns = RF_PERIOD_NS.get((run.lab or "").upper())
    mean, var, used = background_level(h.counts, h.bkg, ns, rf_period_ns)
    us = lambda b: (b - h.t0) * ns * 1e-3
    peak = int(np.argmax(h.counts))
    return dict(t0=h.t0, t0_us=h.t0 * ns * 1e-3, ns_per_bin=ns, good=h.good, good_us=(us(h.good[0]), us(h.good[1])),
                bkg=h.bkg, bkg_used=used, bkg_mean=mean, bkg_err=float(np.sqrt(var)), peak_bin=peak,
                n_events=int(h.counts.sum()), rf_period_ns=rf_period_ns)


def demo_run(seed: int = 1, a0: float = 0.2, nu: float = 5.0, lam: float = 0.3, n0: float = 2.0e4,
             ns_per_bin: float = 0.78125, n_bins: int = 12000, alpha: float = 1.0, background: float = 5.0):
    """A synthetic two-histogram run (Back/Forw, t0 = bin 100) with A(t) = a0 cos(2 pi nu t) exp(-lam t),
    a flat background and Poisson noise; for tests, demos and ``pymusr-view --check``."""
    from ..run import Run
    from ..constants import TAU_MU
    rng = np.random.default_rng(seed)
    t0 = 100.0
    t = (np.arange(n_bins) - t0) * ns_per_bin * 1e-3
    A = a0 * np.cos(2 * np.pi * nu * t) * np.exp(-lam * np.clip(t, 0, None))
    decay = np.where(t >= 0, np.exp(-np.clip(t, 0, None) / TAU_MU), 0.0)
    f = rng.poisson(n0 * (1 + A) * decay / alpha) + rng.poisson(background, n_bins)
    b = rng.poisson(n0 * (1 - A) * decay) + rng.poisson(background, n_bins)
    return Run.from_arrays({"Back": f, "Forw": b}, ns_per_bin, {"Back": t0, "Forw": t0},
                           good={"Back": (101, n_bins - 1), "Forw": (101, n_bins - 1)},
                           bkg={"Back": (5, 90), "Forw": (5, 90)}, run_number=1, temperature=5.0)
