"""The viewer's session model and computations, without any GUI code (tested and scriptable without Qt).

The muSR analysis itself lives in the library (:mod:`pymusr.asymmetry`, :mod:`pymusr.spectra`,
:mod:`pymusr.run`); this module holds what the viewer adds on top of it:

* :class:`RunEntry` - a loaded run with the user's choices: alpha, histogram overrides (t0, good range,
  background; validated, the file is never changed), visibility and colour
* :func:`binned_asymmetry` - the asymmetry of a run for a panel's window and bin width, alpha-corrected
* :func:`histogram_info`, :func:`pair_info`, :func:`rebin_counts` - what the histogram window shows
* :func:`integrate_entries`, :func:`integration_xy`, :func:`format_integration_table` - integrated asymmetry
  versus temperature, field or run number, and its export
* :func:`format_spectra` - export of the displayed spectra
* :func:`parse_run_numbers`, :func:`find_run_files`, :func:`expand_paths` - finding run files
* :func:`demo_run` - a synthetic run for tests, demos and ``pymusr-view --check``

The Qt modules (``widgets``, ``panels``, ``histograms``, ``integration``, ``app``) only lay out controls,
draw, and translate user actions into calls of these functions.
"""
from __future__ import annotations

import datetime as _dt
import glob
import os
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from ..asymmetry import alpha_correct, background_level, build_asymmetry, default_pair, histogram_pair
from ..constants import RF_PERIOD_NS, freq_to_field
from ..run import with_histogram_settings
from ..spectra import APODIZATIONS, fourier_spectrum, integrated_asymmetry_scan  # noqa: F401 (re-exported)

T0_TOLERANCE = 0.006       # t0 values closer than this (the 2-decimal display precision) count as equal


# ------------------------------------------------------------------------------------------- spectra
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


def freq_axis(f, unit: str):
    """Frequencies (MHz) on the axis unit of a Fourier plot: "MHz" or "G"."""
    return freq_to_field(f) if unit == "G" else np.asarray(f)


# ------------------------------------------------------------------------------------------- run files
def parse_run_numbers(text: str) -> List[int]:
    """'12303, 12310-12312 12320' -> [12303, 12310, 12311, 12312, 12320]."""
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
    """Map run numbers to files in ``folder`` whose name is the (zero-padded) run number, e.g. 012303.msr."""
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


def expand_paths(files: Iterable[str]) -> List[str]:
    """File names with wildcards (``data/0253*.msr``) expanded, in order."""
    out: List[str] = []
    for f in files:
        out.extend(sorted(glob.glob(f)) if any(ch in f for ch in "*?[") else [f])
    return out


# ------------------------------------------------------------------------------------------- session model
class RunEntry:
    """A loaded run and the user's choices for it.

    ``run_file`` is the run as read; ``overrides`` holds the histogram settings the user changed
    (``{title: {"t0": .., "good": (..), "bkg": (..) or None}}``); ``run`` is the run with them applied and is
    what every plot and computation uses. ``alpha`` (default 1, the raw asymmetry), ``visible`` and
    ``color`` are display choices.
    """

    def __init__(self, path: str, color=(0.0, 0.0, 0.0), run=None):
        from ..io import read_run
        self.path = path
        self.run_file = run if run is not None else read_run(path)
        self.run = self.run_file
        self.overrides: Dict[str, dict] = {}
        self.alpha = 1.0
        self.visible = True
        self.color = color

    @classmethod
    def from_run(cls, run, color=(0.0, 0.0, 0.0), path=""):
        return cls(path or f"run{run.run_number}", color, run=run)

    def set_hist(self, title, **settings):
        """Override t0 / good / bkg of one histogram (validated: ValueError if outside the histogram or a
        range is reversed, KeyError if the run has no such histogram). Values equal to the file's remove the
        override, so the run is marked modified only when it really differs from the file."""
        h0 = self.run_file.hist(title)
        o = dict(self.overrides.get(h0.title, {}))
        for k, v in settings.items():
            file_v = getattr(h0, k)
            if k == "t0":
                same = abs(float(v) - float(file_v)) < T0_TOLERANCE
            elif v is None or file_v is None:
                same = v is None and file_v is None
            else:
                same = tuple(map(int, v)) == tuple(map(int, file_v))
            if same:
                o.pop(k, None)
            else:
                o[k] = float(v) if k == "t0" else (None if v is None else (int(v[0]), int(v[1])))
        new = dict(self.overrides)
        if o:
            new[h0.title] = o
        else:
            new.pop(h0.title, None)
        self.run = with_histogram_settings(self.run_file, new)       # validates before anything changes
        self.overrides = new

    def reset(self, title=None):
        if title is None:
            self.overrides.clear()
        else:
            self.overrides.pop(self.run_file.hist(title).title, None)
        self.run = with_histogram_settings(self.run_file, self.overrides)

    def set_alpha(self, value):
        """alpha for this run (ValueError unless 0 < alpha < 100; 1 = raw asymmetry)."""
        v = float(value)
        if not 0.0 < v < 100.0:
            raise ValueError("α must be a positive number below 100")
        self.alpha = v

    @property
    def modified(self) -> bool:
        return bool(self.overrides)

    def override_text(self) -> str:
        parts = []
        for t, o in self.overrides.items():
            parts.append(t + ": " + ", ".join(f"{k}={v}" for k, v in o.items()))
        return "; ".join(parts)

    @property
    def number(self):
        return self.run.run_number

    @property
    def t_end(self) -> float:
        """Latest usable time (us) of any histogram."""
        return max((h.good[1] - h.t0) * h.ns_per_bin * 1e-3 for h in self.run.histograms)

    @property
    def raw_bin_ns(self) -> float:
        return self.run.histograms[0].ns_per_bin

    def label(self) -> str:
        s = f"{self.number}"
        if np.isfinite(self.run.temperature):
            s += f"  {self.run.temperature:.3g} K"
        if np.isfinite(self.run.field):
            s += f"  {self.run.field:.4g} G"
        if self.alpha != 1.0:
            s += f"  (α={self.alpha:.4g})"
        return s


def auto_pair(entries: Sequence[RunEntry]):
    """The default (forward, backward) pair present in the loaded runs, or None."""
    return default_pair([t for e in entries for t in e.run.hist_titles])


# ------------------------------------------------------------------------------------------- histograms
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


def pair_info(run, title: str, forward: Optional[str] = None, backward: Optional[str] = None) -> dict:
    """How histogram ``title`` enters the asymmetry pair: {"pair": (f, b) or None, "in_pair": bool, and if in
    the pair "other", "t0_diff" (bins, other - this), "whole_bins" (bool), "t_range" (us) or "range_error"}."""
    try:
        f, b = histogram_pair(run, forward, backward)
    except ValueError:
        return dict(pair=None, in_pair=False)
    out = dict(pair=(f, b), in_pair=title.lower() in (f.lower(), b.lower()))
    if not out["in_pair"]:
        return out
    other = b if title.lower() == f.lower() else f
    d = run.hist(other).t0 - run.hist(title).t0
    out.update(other=other, t0_diff=0.0 if abs(d) < T0_TOLERANCE else d, whole_bins=abs(d - round(d)) <= 0.25)
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = build_asymmetry(run, f, b, bin_ns=run.hist(title).ns_per_bin)
        out["t_range"] = (float(a.t[0]), float(a.t[-1]))
    except (ValueError, KeyError) as ex:
        out["range_error"] = str(ex)
    return out


def rebin_counts(counts, k: int):
    """Sum ``k`` raw bins for display: (centre positions in raw-bin units, summed counts)."""
    c = np.asarray(counts, float)
    k = max(int(k), 1)
    nb = len(c) // k
    if nb == 0:
        return np.array([0.5 * (len(c) - 1)]), np.array([c.sum()])
    return np.arange(nb) * k + 0.5 * (k - 1), c[:nb * k].reshape(nb, k).sum(1)


# ------------------------------------------------------------------------------------------- integration
X_AXES = {"temperature": "temperature (K)", "field": "field (G)", "run number": "run number"}
QUANTITIES = {"integral": "integrated asymmetry ∫A dt (µs)", "mean": "mean asymmetry over the window"}


def integrate_entries(entries: Sequence[RunEntry], bin_ns: float, t_min: float, t_max: float,
                      forward: Optional[str] = None, backward: Optional[str] = None) -> List[dict]:
    """Integrated asymmetry of each entry with its alpha and overrides, over the window and bin width of a
    panel (:func:`pymusr.spectra.integrated_asymmetry_scan`); each row also carries the entry and its
    override text."""
    rows = integrated_asymmetry_scan([e.run for e in entries], bin_ns, t_min, t_max,
                                     alpha=[e.alpha for e in entries], forward=forward, backward=backward)
    for e, r in zip(entries, rows):
        r.update(entry=e, path=e.path, overrides=e.override_text())
    return rows


def integration_xy(rows: Sequence[dict], x: str = "temperature", quantity: str = "integral"):
    """(x, y, dy, rows used) for plotting, sorted by x; rows that failed or lack x are left out."""
    key = "run_number" if x == "run number" else x
    ykey, ekey = ("integral", "error") if quantity == "integral" else ("mean", "mean_error")
    use = [r for r in rows if "error_msg" not in r and np.isfinite(float(r[key]))]
    use.sort(key=lambda r: float(r[key]))
    xs = np.array([float(r[key]) for r in use])
    return xs, np.array([r[ykey] for r in use]), np.array([r[ekey] for r in use]), use


def format_integration_table(rows: Sequence[dict], settings: dict) -> str:
    """Text table of integrated asymmetries (readable with ``numpy.loadtxt``), with the settings that
    produced it in the header and per-run notes (histogram overrides, skipped runs) as comments."""
    from .. import __version__
    lines = [f"# pymusr {__version__} viewer: integrated asymmetry, {_dt.datetime.now():%Y-%m-%d %H:%M}"]
    lines += [f"# {k} = {v}" for k, v in settings.items()]
    lines += ["# integral = sum_k A_k w_k over the bins with centres in the window (us); "
              "mean = integral / span; A is alpha-corrected when alpha != 1",
              "# run T(K) dT(K) B(G) alpha bin(ns) integral(us) d_integral(us) mean d_mean span(us) n_bins modified"]
    notes = []
    for r in rows:
        if "error_msg" in r:
            notes.append(f"# run {r['run_number']} skipped: {r['error_msg']}")
            continue
        lines.append(f"{r['run_number']} {r['temperature']:.5g} {r['temperature_err']:.3g} {r['field']:.5g} "
                     f"{r['alpha']:.6g} {r['bin_ns']:.6g} {r['integral']:.6e} {r['error']:.3e} {r['mean']:.6e} "
                     f"{r['mean_error']:.3e} {r['span']:.6g} {r['n_bins']} {int(bool(r.get('overrides')))}")
        if r.get("overrides"):
            notes.append(f"# run {r['run_number']} histogram settings changed in the viewer: {r['overrides']}")
    return "\n".join(lines + notes) + "\n"


def format_spectra(records: Sequence[dict], settings: dict) -> str:
    """Text export of the spectra drawn in a panel: per run the binned asymmetry and, if computed, the
    Fourier amplitude (``records`` as kept by the panel: entry, t, a, da, bin_ns, optional f, amp)."""
    from .. import __version__
    out = [f"# pymusr {__version__} viewer export ({_dt.datetime.now():%Y-%m-%d %H:%M}); offsets not applied"]
    out += [f"# {k} = {v}" for k, v in settings.items()]
    for r in records:
        e = r["entry"]
        out.append(f"\n# run {e.number} {e.path} alpha = {e.alpha} bin = {r['bin_ns']:g} ns"
                   + (f"; histogram settings changed: {e.override_text()}" if e.modified else ""))
        out.append("# t(us) A dA")
        out += ["%.6f %.6e %.6e" % row for row in zip(r["t"], r["a"], r["da"])]
        if "f" in r:
            out.append(f"\n# run {e.number} Fourier amplitude\n# f(MHz) amplitude")
            out += ["%.5f %.6e" % row for row in zip(r["f"], r["amp"])]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------- demo data
def demo_run(seed: int = 1, a0: float = 0.2, nu: float = 5.0, lam: float = 0.3, n0: float = 2.0e4,
             ns_per_bin: float = 0.78125, n_bins: int = 12000, alpha: float = 1.0, background: float = 5.0,
             run_number: int = 1, temperature: float = 5.0, field: float = 0.0):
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
                           bkg={"Back": (5, 90), "Forw": (5, 90)}, run_number=run_number,
                           temperature=temperature, field=field)
