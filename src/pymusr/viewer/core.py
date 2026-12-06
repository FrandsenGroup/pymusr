"""Computations behind the interactive viewer (no GUI imports, so they can be tested and scripted).

* :func:`binned_asymmetry`  - asymmetry of one run for a time window and bin width, optionally alpha-corrected
* :func:`fourier_spectrum`  - amplitude spectrum of a (binned) asymmetry in a time window
* :func:`parse_run_numbers`, :func:`find_run_files` - "25303, 25310-25315" -> files in a folder
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from ..asymmetry import alpha_correct, build_asymmetry
from ..constants import GAMMA_MU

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
