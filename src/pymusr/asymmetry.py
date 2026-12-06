"""
Asymmetry spectra from a pair of positron histograms.

Convention (musrfit): histogram 1 is "forward" (f), histogram 2 is "backward" (b),

    A(t) = (alpha f - b) / (alpha beta f + b)

after background subtraction. alpha is the efficiency / solid-angle ratio and beta the
ratio of intrinsic asymmetries (usually 1). The *raw* asymmetry r = (f - b)/(f + b)
(alpha = beta = 1) is what is stored and fitted; alpha and beta enter the model through
musrfit's transform, so the data errors are pure counting statistics:

    r = (A (alpha beta + 1) - (alpha - 1)) / ((alpha + 1) - A (alpha beta - 1))

Implementation choices:
  * Rebinning sums counts and then forms the asymmetry (averaging asymmetries is biased
    at low counts).
  * Errors come from the background-subtracted counts and include the uncertainty of the
    background estimate.
  * Each time is the centre of its bin; t0 may be fractional.
  * Background windows can be shortened to a whole number of accelerator RF periods.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np

from .constants import RF_PERIOD_NS, TAU_MU
from .run import Run

# default (forward, backward) histogram pairs, tried in order when none is given
DEFAULT_PAIRS = (("Back", "Forw"),        # TRIUMF (musrfit's TRIUMF convention: f = Back, b = Forw)
                 ("Forward", "Backward"), ("F", "B"))


def alpha_transform(a, alpha, beta=1.0):
    """True asymmetry -> raw (alpha = beta = 1) asymmetry (musrfit's theory transform)."""
    ab = alpha * beta
    return (a * (ab + 1.0) - (alpha - 1.0)) / ((alpha + 1.0) - a * (ab - 1.0))


def alpha_correct(a_raw, alpha, da_raw=None, beta=1.0):
    """Raw asymmetry -> corrected A = (alpha f - b)/(alpha beta f + b); propagates errors if given."""
    ab = alpha * beta
    num = a_raw * (alpha + 1.0) + (alpha - 1.0)
    den = (ab + 1.0) + a_raw * (ab - 1.0)
    a = num / den
    if da_raw is None:
        return a
    deriv = ((alpha + 1.0) * den - num * (ab - 1.0)) / den ** 2
    return a, np.abs(deriv) * da_raw


@dataclass
class Asymmetry:
    t: np.ndarray            # bin-centre times (us) relative to t0
    a: np.ndarray            # raw asymmetry (f - b)/(f + b)
    da: np.ndarray           # 1-sigma errors of a
    width: np.ndarray        # bin widths (us), used to average models over bins
    n1: np.ndarray           # background-subtracted counts, forward histogram (binned)
    n2: np.ndarray           # background-subtracted counts, backward histogram (binned)
    run: Optional[Run] = None
    hist_names: Tuple[str, str] = ("", "")
    meta: dict = field(default_factory=dict)

    @property
    def bin_ns(self) -> float:
        """Bin width in ns (the median, if the bins are not uniform)."""
        return float(np.median(self.width)) * 1e3

    def corrected(self, alpha: float, beta: float = 1.0):
        """(A, dA) corrected for alpha and beta."""
        return alpha_correct(self.a, alpha, self.da, beta)

    def _sel(self, m) -> "Asymmetry":
        return Asymmetry(self.t[m], self.a[m], self.da[m], self.width[m], self.n1[m], self.n2[m],
                         self.run, self.hist_names, dict(self.meta))

    def cut(self, t_min=None, t_max=None) -> "Asymmetry":
        m = np.ones_like(self.t, dtype=bool)
        if t_min is not None:
            m &= self.t >= t_min
        if t_max is not None:
            m &= self.t <= t_max
        return self._sel(m)

    def __len__(self):
        return len(self.t)


def concat(*asyms: Asymmetry) -> Asymmetry:
    """Join spectra of the same run with different binning, e.g. fine bins at early times and
    coarse bins later: ``concat(build_asymmetry(r, bin_ns=10, t_max=1.5), build_asymmetry(r, bin_ns=100, t_min=1.5))``.
    Overlapping times are not removed; choose non-overlapping windows."""
    a0 = asyms[0]
    cat = lambda k: np.concatenate([getattr(a, k) for a in asyms])
    order = np.argsort(cat("t"), kind="stable")
    meta = dict(a0.meta, pieces=[a.meta for a in asyms])
    return Asymmetry(cat("t")[order], cat("a")[order], cat("da")[order], cat("width")[order],
                     cat("n1")[order], cat("n2")[order], a0.run, a0.hist_names, meta)


def background_level(counts, bkg_range, ns_per_bin: float, rf_period_ns: Optional[float] = None):
    """Background estimate from a range of raw bins, as used by :func:`build_asymmetry`.

    Returns (mean counts per raw bin, variance of that mean, (first, last) bins actually used), or
    (0, 0, None) without a valid range. With ``rf_period_ns`` the range is shortened to a whole number
    of RF periods (from its first bin), so beam-correlated structure averages out.
    """
    if bkg_range is None or bkg_range[1] <= bkg_range[0]:
        return 0.0, 0.0, None
    b1, b2 = int(bkg_range[0]), int(bkg_range[1])
    if rf_period_ns:
        n_cyc = int((b2 - b1 + 1) * ns_per_bin / rf_period_ns)
        if n_cyc >= 1:
            b2 = b1 - 1 + int(round(n_cyc * rf_period_ns / ns_per_bin))
    seg = np.asarray(counts, float)[b1:b2 + 1]
    if len(seg) == 0:
        return 0.0, 0.0, None
    return float(seg.mean()), float(seg.mean() / len(seg)), (b1, b1 + len(seg) - 1)


def histogram_pair(run: Run, forward: Optional[str] = None, backward: Optional[str] = None) -> Tuple[str, str]:
    """(forward, backward) histogram titles used for the asymmetry: the given ones, or the first of
    DEFAULT_PAIRS present in the run (TRIUMF: f = Back, b = Forw). If only one is given, the other is the
    remaining member of that default pair (forward="Forw" gives ("Forw", "Back"))."""
    return _pair(run, forward, backward)


def default_pair(titles: Sequence[str]) -> Optional[Tuple[str, str]]:
    """The first of DEFAULT_PAIRS whose two histograms are both in ``titles`` (case-insensitive), or None."""
    low = {t.lower() for t in titles}
    return next(((f, b) for f, b in DEFAULT_PAIRS if f.lower() in low and b.lower() in low), None)


def _pair(run: Run, forward, backward):
    if forward and backward:
        return forward, backward
    pair = default_pair(run.hist_titles)
    if pair is None:
        raise ValueError(f"Give forward= and backward= histogram titles; run has {run.hist_titles}")
    # one of the two given: complete it with the other member of the default pair
    if forward:
        return forward, pair[1] if pair[1].lower() != forward.lower() else pair[0]
    if backward:
        return pair[0] if pair[0].lower() != backward.lower() else pair[1], backward
    return pair


def build_asymmetry(run, forward: Optional[str] = None, backward: Optional[str] = None,
                    bin_ns: float = 10.0, t_min: Optional[float] = None, t_max: Optional[float] = None,
                    t0: Optional[Sequence[float]] = None,
                    bkg_range: Optional[Sequence[Sequence[int]]] = None,
                    bkg_values: Optional[Sequence[float]] = None,
                    rf_period_ns="auto") -> Asymmetry:
    """Raw (alpha = 1) asymmetry from two histograms.

    run        : :class:`~pymusr.run.Run` or a path readable by :func:`pymusr.io.read_run`
    forward, backward : histogram titles (musrfit "forward" f and "backward" b);
                 default: the first of DEFAULT_PAIRS present in the run (TRIUMF: f = Back, b = Forw)
    bin_ns     : bin width in ns, rounded to a whole number of raw bins
    t_min, t_max : time window (us); default: the histograms' good ranges
    t0         : optional [t0_f, t0_b], 0-based fractional bin indices (overrides the file)
    bkg_range  : optional [[first, last], [first, last]] 0-based inclusive background ranges
    bkg_values : optional fixed background per raw bin [bkg_f, bkg_b]
    rf_period_ns : shorten each background window to a whole number of RF periods, so beam-
                 correlated structure averages out. "auto" uses run.lab (TRIUMF 43.37 ns,
                 PSI 19.75 ns); None turns it off.
    """
    if not isinstance(run, Run):
        from .io import read_run
        run = read_run(run)
    hf, hb = _pair(run, forward, backward)
    h1, h2 = run.hist(hf), run.hist(hb)
    if abs(h1.ns_per_bin - h2.ns_per_bin) > 1e-9:
        raise ValueError("Histograms have different bin widths")
    dt = h1.ns_per_bin
    c1 = h1.counts.astype(float)
    c2 = h2.counts.astype(float)

    # time zero: align histogram 2 to histogram 1 by a whole number of bins
    t0_1, t0_2 = (t0 if t0 is not None else (h1.t0, h2.t0))
    shift = int(round(t0_2 - t0_1))
    frac = (t0_2 - t0_1) - shift
    if abs(frac) > 0.25:
        warnings.warn(f"t0 of {hf} and {hb} differ by a non-integer {t0_2 - t0_1:.2f} bins; "
                      "the residual sub-bin offset is averaged.")
    t0_ref = t0_1 + 0.5 * frac

    # background per raw bin
    if rf_period_ns == "auto":
        rf_period_ns = RF_PERIOD_NS.get((run.lab or "").upper())

    def bkg(h, c, rng):
        mean, var, _ = background_level(c, rng if rng is not None else h.bkg, dt, rf_period_ns)
        return mean, var

    if bkg_values is not None:
        (bg1, vbg1), (bg2, vbg2) = (bkg_values[0], 0.0), (bkg_values[1], 0.0)
    else:
        bg1, vbg1 = bkg(h1, c1, bkg_range[0] if bkg_range else None)
        bg2, vbg2 = bkg(h2, c2, bkg_range[1] if bkg_range else None)

    # usable range in histogram 1's index frame
    lo = max(h1.good[0], h2.good[0] - shift)
    hi = min(h1.good[1], h2.good[1] - shift, len(c1) - 1, len(c2) - 1 - shift)
    j = np.arange(lo, hi + 1)
    t_raw = (j - t0_ref) * dt * 1e-3
    sel = np.ones_like(t_raw, dtype=bool)
    if t_min is not None:
        sel &= t_raw >= t_min - 0.5 * dt * 1e-3
    if t_max is not None:
        sel &= t_raw <= t_max
    j, t_raw = j[sel], t_raw[sel]
    n1_raw, n2_raw = c1[j], c2[j + shift]

    # rebin by summing counts
    k = max(1, int(round(bin_ns / dt)))
    nb = len(j) // k
    if nb < 1:
        raise ValueError("No bins left after cuts and rebinning")
    sl = slice(0, nb * k)
    S1 = n1_raw[sl].reshape(nb, k).sum(1)
    S2 = n2_raw[sl].reshape(nb, k).sum(1)
    t = t_raw[sl].reshape(nb, k).mean(1)

    N1, N2 = S1 - k * bg1, S2 - k * bg2
    var1 = S1 + k ** 2 * vbg1          # Poisson variance of the sum + variance of the background estimate
    var2 = S2 + k ** 2 * vbg2
    tot = N1 + N2
    ok = (tot > 0) & (S1 > 0) & (S2 > 0)
    A = np.full(nb, np.nan)
    dA = np.full(nb, np.nan)
    A[ok] = (N1[ok] - N2[ok]) / tot[ok]
    dA[ok] = 2.0 * np.sqrt(N2[ok] ** 2 * var1[ok] + N1[ok] ** 2 * var2[ok]) / tot[ok] ** 2

    meta = dict(run_number=run.run_number, title=run.title, temperature=run.temperature, field=run.field,
                t0=(t0_1, t0_2), shift=shift, bkg=(bg1, bg2), bkg_err=(np.sqrt(vbg1), np.sqrt(vbg2)),
                raw_bin_ns=dt, pack=k)
    w = np.full(int(ok.sum()), k * dt * 1e-3)
    return Asymmetry(t[ok], A[ok], dA[ok], w, N1[ok], N2[ok], run, (hf, hb), meta)


def estimate_alpha_from_counts(asym: Asymmetry) -> float:
    """Rough alpha (musrfit convention, alpha ~ N_b / N_f) from lifetime-weighted total counts.
    Valid only when the signal averages to zero over the window (e.g. many TF periods)."""
    w = np.exp(asym.t / TAU_MU)
    return float(np.sum(asym.n2 * w) / np.sum(asym.n1 * w))
