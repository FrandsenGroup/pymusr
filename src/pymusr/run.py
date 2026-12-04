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
