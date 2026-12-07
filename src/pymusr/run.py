"""
Facility-independent containers for a muSR run: a set of positron histograms plus metadata.

Readers for specific file formats (``pymusr.io``) return a :class:`Run`. A run can also be
built directly from arrays with :meth:`Run.from_arrays`, so that data from any facility can be
analysed once its histograms have been read.

Time-zero convention
--------------------
``Histogram.t0`` is the 0-based, fractional bin index of the muon arrival. The time of the
centre of 0-based bin ``j`` is ``(j - t0) * ns_per_bin``. Ranges (``good``, ``bkg``) are
0-based and inclusive.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field as _field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


@dataclass
class Histogram:
    title: str
    counts: np.ndarray                     # integer counts per raw bin
    ns_per_bin: float                      # raw bin width (ns)
    t0: float                              # 0-based fractional bin index of t = 0
    good: Tuple[int, int]                  # first and last usable bin (0-based, inclusive)
    bkg: Optional[Tuple[int, int]] = None  # background range (0-based, inclusive), or None
    n_events: Optional[int] = None
    meta: dict = _field(default_factory=dict)

    @property
    def n_bins(self) -> int:
        return len(self.counts)

    def time(self) -> np.ndarray:
        """Bin-centre times (us) of every raw bin."""
        return (np.arange(self.n_bins) - self.t0) * self.ns_per_bin * 1e-3


@dataclass
class Run:
    histograms: List[Histogram]
    run_number: int = 0
    title: str = ""
    sample: str = ""
    temperature: float = np.nan            # K
    temperature_err: float = np.nan
    field: float = np.nan                  # G (applied field from the run header)
    field_err: float = np.nan
    lab: str = ""                          # e.g. "TRIUMF", "PSI", "ISIS"; selects the RF period
    area: str = ""                         # beamline / spectrometer
    path: str = ""
    time_begin: Optional[_dt.datetime] = None
    time_end: Optional[_dt.datetime] = None
    meta: dict = _field(default_factory=dict)  # everything else the reader found

    def hist(self, title: str) -> Histogram:
        """Histogram by title (case-insensitive)."""
        for h in self.histograms:
            if h.title.lower() == title.lower():
                return h
        raise KeyError(f"No histogram '{title}' in run {self.run_number}; available: {self.hist_titles}")

    @property
    def hist_titles(self) -> List[str]:
        return [h.title for h in self.histograms]

    def summary(self) -> str:
        lines = [f"Run {self.run_number}  {self.path}",
                 f"  title  : {self.title}",
                 f"  sample : {self.sample}",
                 f"  lab    : {self.lab} {self.area}",
                 f"  T      : {self.temperature:.4g} K    B : {self.field:.4g} G",
                 "  histograms:"]
        for h in self.histograms:
            lines.append(f"    {h.title:10s} nbins={h.n_bins} ns/bin={h.ns_per_bin:.6g} t0={h.t0:.2f} "
                         f"good={h.good} bkg={h.bkg} events={h.n_events}")
        return "\n".join(lines)

    @classmethod
    def from_arrays(cls, counts: Mapping[str, Sequence[float]], ns_per_bin: float,
                    t0: Mapping[str, float], good: Optional[Mapping[str, Tuple[int, int]]] = None,
                    bkg: Optional[Mapping[str, Tuple[int, int]]] = None, **meta) -> "Run":
        """Build a run from raw histograms.

        counts : {title: counts}; t0 : {title: 0-based fractional t0 bin};
        good, bkg : optional {title: (first, last)} 0-based inclusive ranges
                    (default good range: t0 to the end; default: no background range).
        Remaining keyword arguments set Run fields (temperature, field, lab, run_number, ...).
        """
        hs = []
        for k, c in counts.items():
            c = np.asarray(c, dtype=np.int64)
            g = (good or {}).get(k, (int(np.ceil(t0[k])), len(c) - 1))
            hs.append(Histogram(k, c, float(ns_per_bin), float(t0[k]), tuple(g), (bkg or {}).get(k)))
        known = {f for f in cls.__dataclass_fields__ if f != "histograms"}
        extra = {k: v for k, v in meta.items() if k not in known}
        kw = {k: v for k, v in meta.items() if k in known}
        r = cls(hs, **kw)
        r.meta.update(extra)
        return r


def sum_runs(runs: Sequence[Run], check: bool = True) -> Run:
    """Add the histograms of several runs (same spectrometer and settings) into one run.

    Histograms are matched by title and must have the same number of bins and bin width. With
    ``check=True`` (default) their t0 and good ranges must agree within half a raw bin, otherwise a
    ValueError is raised. The result keeps the t0, ranges and metadata of the first run; its
    temperature (and error, as the spread) is the event-weighted mean, ``n_events`` are summed and
    ``meta["summed_runs"]`` lists the run numbers.
    """
    runs = list(runs)
    if not runs:
        raise ValueError("sum_runs needs at least one run")
    first = runs[0]
    hs = []
    for h in first.histograms:
        c = np.array(h.counts, dtype=np.int64)
        n_ev = h.n_events
        for r in runs[1:]:
            o = r.hist(h.title)
            if o.n_bins != h.n_bins or not np.isclose(o.ns_per_bin, h.ns_per_bin):
                raise ValueError(f"histogram '{h.title}' of run {r.run_number}: binning differs from run {first.run_number}")
            if check:
                if abs(o.t0 - h.t0) > 0.5:
                    raise ValueError(f"histogram '{h.title}': t0 {o.t0} (run {r.run_number}) vs {h.t0} (run {first.run_number})")
                if any(abs(a - b) > 0.5 for a, b in zip(o.good, h.good)):
                    raise ValueError(f"histogram '{h.title}': good range {o.good} (run {r.run_number}) vs {h.good}")
            c = c + np.asarray(o.counts, dtype=np.int64)
            n_ev = None if (n_ev is None or o.n_events is None) else n_ev + o.n_events
        hs.append(Histogram(h.title, c, h.ns_per_bin, h.t0, h.good, h.bkg, n_ev, dict(h.meta)))
    w = np.array([float(sum(np.sum(x.counts) for x in r.histograms)) for r in runs])
    Ts = np.array([r.temperature for r in runs], float)
    ok = np.isfinite(Ts)
    T = float(np.sum(w[ok] * Ts[ok]) / np.sum(w[ok])) if ok.any() else np.nan
    dT = float(np.sqrt(np.sum(w[ok] * (Ts[ok] - T) ** 2) / np.sum(w[ok]))) if ok.sum() > 1 else first.temperature_err
    nums = [r.run_number for r in runs]
    out = Run(hs, run_number=first.run_number, title=f"{first.title} (sum of runs {', '.join(map(str, nums))})",
              sample=first.sample, temperature=T, temperature_err=dT, field=first.field, field_err=first.field_err,
              lab=first.lab, area=first.area, path=first.path, time_begin=first.time_begin,
              time_end=runs[-1].time_end, meta=dict(first.meta))
    out.meta["summed_runs"] = nums
    return out


HISTOGRAM_SETTINGS = ("t0", "good", "bkg")


def check_histogram_settings(h: Histogram, t0=None, good=None, bkg=None) -> None:
    """Raise ValueError unless t0, good and bkg (any of them; ``bkg=None`` is allowed and means "no
    background subtraction") are valid for histogram ``h``: inside the histogram and ranges first < last."""
    last = h.n_bins - 1
    if t0 is not None and not 0 <= float(t0) <= last:
        raise ValueError(f"t0 = {t0} is outside histogram '{h.title}' (bins 0-{last})")
    for name, rng in (("good range", good), ("background", bkg)):
        if rng is None:
            continue
        a, b = int(rng[0]), int(rng[1])
        if not 0 <= a < b <= last:
            raise ValueError(f"{name} {a}-{b} of histogram '{h.title}': need 0 <= first < last <= {last}")


def with_histogram_settings(run: Run, settings: Optional[Mapping[str, Mapping]]) -> Run:
    """Copy of ``run`` with t0, good range or background range replaced for some histograms.

    settings: ``{title: {"t0": float, "good": (first, last), "bkg": (first, last) or None}}`` with 0-based
    bins and inclusive ranges; any subset of keys and histograms. The counts are shared, not copied, and the
    original run is unchanged. Use it to apply settings chosen interactively (e.g. in ``pymusr-view``) in a
    script, before :func:`pymusr.build_asymmetry` or a fit.
    """
    from dataclasses import replace
    if not settings:
        return run
    titles = {h.title.lower() for h in run.histograms}
    for t in settings:
        if t.lower() not in titles:
            raise KeyError(f"No histogram '{t}' in run {run.run_number}; available: {run.hist_titles}")
    lower = {t.lower(): o for t, o in settings.items()}
    hs = []
    for h in run.histograms:
        o = lower.get(h.title.lower()) or {}
        kw = {}
        for k, v in o.items():
            if k not in HISTOGRAM_SETTINGS:
                raise KeyError(f"unknown histogram setting '{k}' (use {HISTOGRAM_SETTINGS})")
            kw[k] = float(v) if k == "t0" else (None if v is None else (int(v[0]), int(v[1])))
        if kw:
            check_histogram_settings(h, **kw)
            h = replace(h, **kw)
        hs.append(h)
    return replace(run, histograms=hs)
