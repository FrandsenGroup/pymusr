"""Interactive asymmetry / Fourier viewer (Qt + matplotlib), in the spirit of the BEAMS plotting panel.

Two independent panels side by side. Each shows the asymmetry of all checked runs (top) and their Fourier
amplitude spectra (bottom), with its own time window, bin width, vertical offsets and FFT settings.
alpha is 1 (raw asymmetry) unless set per run in the run table.

Start with ``pymusr-view [files...]`` or ``python -m pymusr.viewer [files...]``.
Requires a Qt binding for Python (PySide6 or PyQt6) and matplotlib.
"""
from __future__ import annotations

import glob
import os
import sys
import traceback
import warnings
from typing import List, Optional

import numpy as np
import matplotlib

matplotlib.use("QtAgg")
from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets  # noqa: E402
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from ..asymmetry import DEFAULT_PAIRS  # noqa: E402
from ..io import read_run  # noqa: E402
from .core import (APODIZATIONS, apply_overrides, binned_asymmetry, find_run_files,  # noqa: E402
                   fourier_spectrum, freq_to_gauss, histogram_info, parse_run_numbers)
from ..asymmetry import histogram_pair  # noqa: E402

Signal = getattr(QtCore, "Signal", None) or getattr(QtCore, "pyqtSignal")
Qt = QtCore.Qt
COLORS = matplotlib.colormaps["tab10"].colors + matplotlib.colormaps["Dark2"].colors


# ----------------------------------------------------------------------------------------------- run data
class RunEntry:
    """A loaded run: the file's data (``run_file``), the user's histogram overrides, and the run with the
    overrides applied (``run``, used for every plot)."""

    def __init__(self, path: str, color, run=None):
        self.path = path
        self.run_file = run if run is not None else read_run(path)
        self.run = self.run_file
        self.overrides = {}                # {histogram title: {"t0": .., "good": (..), "bkg": (..)}}
        self.alpha = 1.0
        self.visible = True
        self.color = color

    @classmethod
    def from_run(cls, run, color, path=""):
        return cls(path or f"run{run.run_number}", color, run=run)

    def set_hist(self, title, **settings):
        """Override t0 / good / bkg of one histogram; values equal to the file's remove the override."""
        h0 = self.run_file.hist(title)
        o = dict(self.overrides.get(h0.title, {}))
        for k, v in settings.items():
            file_v = getattr(h0, k)
            if k == "t0":
                same = abs(float(v) - float(file_v)) < 0.006       # within the 2-decimal display precision
            elif v is None or file_v is None:
                same = v is None and file_v is None
            else:
                same = tuple(map(int, v)) == tuple(map(int, file_v))
            if same:
                o.pop(k, None)
            else:
                o[k] = float(v) if k == "t0" else (None if v is None else (int(v[0]), int(v[1])))
        if o:
            self.overrides[h0.title] = o
        else:
            self.overrides.pop(h0.title, None)
        self.run = apply_overrides(self.run_file, self.overrides)

    def reset(self, title=None):
        if title is None:
            self.overrides.clear()
        else:
            self.overrides.pop(self.run_file.hist(title).title, None)
        self.run = apply_overrides(self.run_file, self.overrides)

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


# ------------------------------------------------------------------------------------- slider + text entry
class FloatControl(QtWidgets.QWidget):
    """A label, a slider and a spin box (type a value and press Enter) bound to one float."""
    valueChanged = Signal(float)
    N = 1000

    def __init__(self, label, vmin, vmax, value, decimals=3, log=False, step=0.01, suffix="", parent=None):
        super().__init__(parent)
        self.log, self._busy = log, False
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lab = QtWidgets.QLabel(label)
        lab.setMinimumWidth(36)
        self.slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, self.N)
        self.spin = QtWidgets.QDoubleSpinBox()
        self.spin.setDecimals(decimals)
        self.spin.setSingleStep(step)
        self.spin.setKeyboardTracking(False)          # emit on Enter / focus change, not on every keystroke
        self.spin.setSuffix(suffix)
        self.spin.setMinimumWidth(80)
        lay.addWidget(lab)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        self.set_range(vmin, vmax)
        self.setValue(value, emit=False)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)

    def set_range(self, vmin, vmax):
        self.vmin, self.vmax = float(vmin), float(vmax)
        self._busy = True
        self.spin.setRange(self.vmin, self.vmax)
        self._busy = False
        self._sync_slider(self.spin.value())

    def _to_pos(self, v):
        v = min(max(v, self.vmin), self.vmax)
        if self.log:
            x = (np.log(v) - np.log(self.vmin)) / (np.log(self.vmax) - np.log(self.vmin))
        else:
            x = (v - self.vmin) / (self.vmax - self.vmin)
        return int(round(x * self.N))

    def _from_pos(self, p):
        x = p / self.N
        if self.log:
            return float(np.exp(np.log(self.vmin) + x * (np.log(self.vmax) - np.log(self.vmin))))
        return self.vmin + x * (self.vmax - self.vmin)

    def _sync_slider(self, v):
        self._busy = True
        self.slider.setValue(self._to_pos(v))
        self._busy = False

    def _from_slider(self, p):
        if self._busy:
            return
        self._busy = True
        self.spin.setValue(self._from_pos(p))
        self._busy = False
        self.valueChanged.emit(self.spin.value())

    def _from_spin(self, v):
        if self._busy:
            return
        self._sync_slider(v)
        self.valueChanged.emit(v)

    def value(self) -> float:
        return float(self.spin.value())

    def setValue(self, v, emit=True):
        self._busy = True
        self.spin.setValue(v)
        self._busy = False
        self._sync_slider(self.spin.value())
        if emit:
            self.valueChanged.emit(self.value())


def _spin(vmin, vmax, value, decimals=3, step=0.01, suffix="", special=None):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(vmin, vmax)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    s.setKeyboardTracking(False)
    s.setSuffix(suffix)
    if special:
        s.setSpecialValueText(special)
    return s


# ------------------------------------------------------------------------------------------------ panels
class PlotPanel(QtWidgets.QWidget):
    """One column: time spectrum, Fourier spectrum below it, and the controls for both."""

    def __init__(self, window, title, t_min, t_max, bin_ns, f_max, tau, parent=None):
        super().__init__(parent)
        self.window = window
        self.fig = Figure(figsize=(6, 6), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumSize(250, 220)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.last = []                                     # data last drawn (for export)
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(60)                        # debounce slider drags
        self._timer.timeout.connect(self.redraw)

        # time controls
        self.tmin = FloatControl("t min", -0.1, 10.0, t_min, 3, step=0.01, suffix=" µs")
        self.tmax = FloatControl("t max", 0.0, 10.0, t_max, 3, step=0.1, suffix=" µs")
        self.bin = FloatControl("bin", 0.1, 2000.0, bin_ns, 3, log=True, step=1.0, suffix=" ns")
        self.bin_actual = QtWidgets.QLabel("")
        self.yauto = QtWidgets.QCheckBox("auto y")
        self.yauto.setChecked(True)
        self.ymin = _spin(-10, 10, -0.1, 3, 0.01)
        self.ymax = _spin(-10, 10, 0.3, 3, 0.01)
        self.offset = _spin(-10, 10, 0.0, 3, 0.01)
        self.errors = QtWidgets.QCheckBox("error bars")
        self.errors.setChecked(True)
        self.lines = QtWidgets.QCheckBox("lines")
        self.legend = QtWidgets.QCheckBox("legend")
        self.legend.setChecked(True)

        # Fourier controls
        self.fft_on = QtWidgets.QCheckBox("show")
        self.fft_on.setChecked(True)
        self.fmin = _spin(0, 1e5, 0.0, 2, 1.0)
        self.fmax = _spin(0.01, 1e5, f_max, 2, 1.0)
        self.funit = QtWidgets.QComboBox()
        self.funit.addItems(["MHz", "G"])
        self.apod = QtWidgets.QComboBox()
        self.apod.addItems(list(APODIZATIONS))
        self.apod.setCurrentText("gaussian")
        self.tau = _spin(0.01, 1000, tau, 3, 0.1, " µs")
        self.foffset = _spin(-10, 10, 0.0, 4, 0.001)
        self.fnorm = QtWidgets.QCheckBox("normalize")
        self.export_btn = QtWidgets.QPushButton("Export data…")

        def hrow(*widgets):
            r = QtWidgets.QHBoxLayout()
            r.setSpacing(4)
            for w_ in widgets:
                r.addWidget(QtWidgets.QLabel(w_) if isinstance(w_, str) else w_)
            r.addStretch(1)
            return r

        tbox = QtWidgets.QWidget()
        tl = QtWidgets.QVBoxLayout(tbox)
        tl.setContentsMargins(4, 2, 4, 2)
        tl.setSpacing(2)
        tl.addWidget(self.tmin)
        tl.addWidget(self.tmax)
        tl.addWidget(self.bin)
        tl.addLayout(hrow(self.bin_actual))
        tl.addLayout(hrow(self.yauto, "y", self.ymin, "to", self.ymax))
        tl.addLayout(hrow("offset", self.offset, self.errors, self.lines, self.legend))
        fbox = QtWidgets.QWidget()
        fl = QtWidgets.QVBoxLayout(fbox)
        fl.setContentsMargins(4, 2, 4, 2)
        fl.setSpacing(2)
        fl.addLayout(hrow(self.fft_on, "from", self.fmin, "to", self.fmax, self.funit))
        fl.addLayout(hrow("apodization", self.apod, "τ", self.tau))
        fl.addLayout(hrow("offset", self.foffset, self.fnorm))
        fl.addLayout(hrow(self.export_btn))
        controls = QtWidgets.QTabWidget()          # tabs keep each panel narrow enough for small screens
        controls.addTab(tbox, f"{title}: time spectrum")
        controls.addTab(fbox, "Fourier spectrum")
        controls.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Maximum)
        box = controls

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(box)

        for w in (self.tmin, self.tmax, self.bin):
            w.valueChanged.connect(self.schedule)
        for w in (self.ymin, self.ymax, self.offset, self.fmin, self.fmax, self.tau, self.foffset):
            w.valueChanged.connect(self.schedule)
        for w in (self.yauto, self.errors, self.lines, self.legend, self.fft_on, self.fnorm):
            w.toggled.connect(self.schedule)
        for w in (self.funit, self.apod):
            w.currentIndexChanged.connect(self.schedule)
        self.yauto.toggled.connect(self._enable)
        self.funit.currentTextChanged.connect(self._unit_changed)
        self.export_btn.clicked.connect(self.export)
        self._enable()

    def _enable(self, *_):
        self.ymin.setEnabled(not self.yauto.isChecked())
        self.ymax.setEnabled(not self.yauto.isChecked())

    def _unit_changed(self, unit):
        # keep the displayed range when switching MHz <-> G
        k = freq_to_gauss(1.0) if unit == "G" else 1.0 / freq_to_gauss(1.0)
        for s in (self.fmin, self.fmax):
            s.blockSignals(True)
            s.setValue(s.value() * k)
            s.blockSignals(False)

    def schedule(self, *_):
        self._timer.start()

    def set_time_limit(self, t_end, raw_bin_ns):
        self.tmin.set_range(-0.1, t_end)
        self.tmax.set_range(0.0, t_end)
        self.bin.set_range(max(raw_bin_ns, 0.01), 2000.0)

    # ------------------------------------------------------------------------------------- drawing
    def redraw(self):
        entries = [e for e in self.window.entries if e.visible]
        t0, t1, bn = self.tmin.value(), self.tmax.value(), self.bin.value()
        fft = self.fft_on.isChecked()
        self.fig.clear()
        if fft:
            ax_t, ax_f = self.fig.subplots(2, 1, height_ratios=[3, 2])
        else:
            ax_t, ax_f = self.fig.subplots(1, 1), None
        self.last = []
        errors = []
        if t1 <= t0:
            self.window.status(f"t max must be larger than t min")
            self.canvas.draw_idle()
            return
        unit = self.funit.currentText()
        fconv = freq_to_gauss if unit == "G" else (lambda f: f)
        actual = set()
        for i, e in enumerate(entries):
            try:
                with warnings.catch_warnings(record=True) as wlist:
                    warnings.simplefilter("always")
                    s = binned_asymmetry(e.run, bn, t0, t1, alpha=e.alpha, forward=self.window.forward(),
                                         backward=self.window.backward())
                errors.extend(f"{e.number}: {w_.message}" for w_ in wlist)
            except Exception as ex:  # report and go on with the other runs
                errors.append(f"{e.number}: {ex}")
                continue
            actual.add(round(s.bin_ns, 4))
            y = s.a + i * self.offset.value()
            lab = e.label()
            if self.errors.isChecked() and not self.lines.isChecked():
                ax_t.errorbar(s.t, y, s.da, fmt="o", ms=2.5, mfc="none", mew=0.8, elinewidth=0.6, color=e.color,
                              label=lab)
            elif self.errors.isChecked():
                ax_t.fill_between(s.t, y - s.da, y + s.da, color=e.color, alpha=0.25, lw=0)
                ax_t.plot(s.t, y, "-", lw=0.9, color=e.color, label=lab)
            else:
                ax_t.plot(s.t, y, "-" if self.lines.isChecked() else "o", ms=2.5, lw=0.9, color=e.color, label=lab)
            rec = dict(entry=e, t=s.t, a=s.a, da=s.da, bin_ns=s.bin_ns)
            if fft:
                f, amp = fourier_spectrum(s.t, s.a, apodization=self.apod.currentText(), tau=self.tau.value())
                x = fconv(f)
                m = (x >= self.fmin.value()) & (x <= self.fmax.value())
                if self.fnorm.isChecked() and np.any(m) and amp[m].max() > 0:
                    amp = amp / amp[m].max()
                ax_f.plot(x[m], amp[m] + i * self.foffset.value(), "-", lw=0.9, color=e.color)
                rec.update(f=f[m], amp=amp[m])
            self.last.append(rec)
        ax_t.set_xlim(t0, t1)
        ax_t.set_xlabel("time (µs)")
        corrected = any(e.alpha != 1.0 for e in entries)
        ax_t.set_ylabel("asymmetry" + (" (α-corrected)" if corrected else ""))
        if not self.yauto.isChecked():
            ax_t.set_ylim(self.ymin.value(), self.ymax.value())
        if self.legend.isChecked() and self.last:
            ax_t.legend(fontsize=7, loc="best")
        if fft:
            ax_f.set_xlim(self.fmin.value(), self.fmax.value())
            ax_f.set_xlabel("frequency (MHz)" if unit == "MHz" else "field (G)")
            ax_f.set_ylabel("Fourier amplitude" + (" (norm.)" if self.fnorm.isChecked() else ""))
        self.bin_actual.setText(("actual " + ", ".join(f"{b:g}" for b in sorted(actual)) + " ns") if actual else "")
        self.canvas.draw_idle()
        if errors:
            self.window.status("; ".join(errors))

    def export(self):
        if not self.last:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export displayed spectra", "spectra.txt",
                                                        "Text (*.txt *.dat)")
        if not path:
            return
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(f"# pymusr viewer export: t = {self.tmin.value()}..{self.tmax.value()} us, "
                     f"apodization {self.apod.currentText()} tau = {self.tau.value()} us (offsets not applied)\n")
            for r in self.last:
                e = r["entry"]
                fh.write(f"\n# run {e.number} {e.path} alpha = {e.alpha} bin = {r['bin_ns']:g} ns\n# t(us) A dA\n")
                for row in zip(r["t"], r["a"], r["da"]):
                    fh.write("%.6f %.6e %.6e\n" % row)
                if "f" in r:
                    fh.write(f"\n# run {e.number} Fourier amplitude\n# f(MHz) amplitude\n")
                    for row in zip(r["f"], r["amp"]):
                        fh.write("%.5f %.6e\n" % row)
        self.window.status(f"exported {len(self.last)} runs to {path}")


def toolbar_busy(toolbar) -> bool:
    """True while the toolbar's zoom or pan tool is active. matplotlib has represented the mode as a string
    ("" when idle) and as an enum with NONE = ""; accept both, and future enums with a NONE member."""
    mode = getattr(toolbar, "mode", "")
    name = getattr(mode, "name", None)
    if name is not None:
        return name != "NONE"
    return bool(str(mode))


def fit_to_screen(win, fx, fy):
    """Size a window to a fraction of the available screen area (logical pixels) and centre it."""
    scr = win.screen() if hasattr(win, "screen") and win.screen() else QtWidgets.QApplication.primaryScreen()
    g = scr.availableGeometry()
    w, h = int(g.width() * fx), int(g.height() * fy)
    win.resize(w, h)
    win.move(g.x() + (g.width() - w) // 2, g.y() + (g.height() - h) // 2)
    return g


# ------------------------------------------------------------------------------------------ histogram window
class HistogramWindow(QtWidgets.QWidget):
    """Raw counts of one histogram of one run, with t0, the good (usable) range and the background range.

    Drag the markers or type values; changes are stored as overrides of the run (the file is not changed)
    and the asymmetry viewer is redrawn at once."""
    STYLE = {"t0": dict(color="C3", ls="-", lw=1.4), "good0": dict(color="C2", ls="--", lw=1.2),
             "good1": dict(color="C2", ls="--", lw=1.2), "bkg0": dict(color="C1", ls="--", lw=1.2),
             "bkg1": dict(color="C1", ls="--", lw=1.2)}

    def __init__(self, viewer):
        super().__init__(None, Qt.WindowType.Window)
        self.viewer = viewer
        self.setWindowTitle("pymusr viewer – histograms")
        fit_to_screen(self, 0.75, 0.80)
        self.entry: Optional[RunEntry] = None
        self.title: Optional[str] = None
        self.lines, self.spans, self.drag, self.ax, self.bkg_line = {}, {}, None, None, None

        self.run_combo = QtWidgets.QComboBox()
        self.run_combo.setMinimumWidth(200)
        self.hist_combo = QtWidgets.QComboBox()
        self.hist_combo.setMinimumWidth(90)
        self.yscale = QtWidgets.QComboBox()
        self.yscale.addItems(["log", "linear"])
        self.yscale.setToolTip("scale of the counts axis")
        self.xlo, self.xhi = QtWidgets.QSpinBox(), QtWidgets.QSpinBox()
        for sp in (self.xlo, self.xhi):
            sp.setKeyboardTracking(False)
            sp.setRange(0, 10 ** 7)
            sp.setToolTip("displayed bin range: type a value and press Enter (follows the toolbar zoom too)")
        self._xlim_busy = False
        self.dbin = QtWidgets.QSpinBox()
        self.dbin.setRange(1, 1000)
        self.dbin.setValue(1)
        self.dbin.setToolTip("raw bins summed for display only (does not change the asymmetry)")
        zoom_btns = []
        for name in ("Full", "t0", "Good range", "Background"):
            b = QtWidgets.QPushButton(name)
            b.clicked.connect(lambda _=False, n=name: self.zoom(n))
            zoom_btns.append(b)

        self.fig = Figure(figsize=(9, 5), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)

        def ispin():
            sp = QtWidgets.QSpinBox()
            sp.setKeyboardTracking(False)
            sp.setRange(0, 10 ** 7)
            return sp
        self.t0 = QtWidgets.QDoubleSpinBox()
        self.t0.setDecimals(2)
        self.t0.setRange(0, 10 ** 7)
        self.t0.setKeyboardTracking(False)
        self.good0, self.good1, self.bkg0, self.bkg1 = ispin(), ispin(), ispin(), ispin()
        self.use_bkg = QtWidgets.QCheckBox("subtract background")
        self.file_lab = QtWidgets.QLabel("")
        self.file_lab.setStyleSheet("color: gray")
        self.info = QtWidgets.QLabel("")
        self.info.setTextFormat(Qt.TextFormat.RichText)
        self.info.setWordWrap(True)
        reset_h = QtWidgets.QPushButton("Reset histogram to file")
        reset_r = QtWidgets.QPushButton("Reset run to file")
        copy_sel = QtWidgets.QPushButton("Copy to same histogram in selected runs")
        copy_all = QtWidgets.QPushButton("Copy to same histogram in all runs")
        reset_h.clicked.connect(lambda: self._reset(False))
        reset_r.clicked.connect(lambda: self._reset(True))
        copy_sel.clicked.connect(lambda: self._copy(False))
        copy_all.clicked.connect(lambda: self._copy(True))

        top = QtWidgets.QHBoxLayout()
        for w in (QtWidgets.QLabel("run"), self.run_combo, QtWidgets.QLabel("histogram"), self.hist_combo,
                  QtWidgets.QLabel("   y scale"), self.yscale, QtWidgets.QLabel("   display bins"), self.dbin):
            top.addWidget(w)
        top.addStretch(1)
        top2 = QtWidgets.QHBoxLayout()
        for w in (QtWidgets.QLabel("show bins"), self.xlo, QtWidgets.QLabel("to"), self.xhi,
                  QtWidgets.QLabel("   zoom to:")):
            top2.addWidget(w)
        for b in zoom_btns:
            top2.addWidget(b)
        top2.addStretch(1)

        form = QtWidgets.QGridLayout()
        form.addWidget(QtWidgets.QLabel("<b style='color:#d62728'>t0</b> (bin)"), 0, 0)
        form.addWidget(self.t0, 0, 1)
        form.addWidget(QtWidgets.QLabel("   <b style='color:#2ca02c'>good range</b> (bins)"), 0, 2)
        form.addWidget(self.good0, 0, 3)
        form.addWidget(QtWidgets.QLabel("to"), 0, 4)
        form.addWidget(self.good1, 0, 5)
        form.addWidget(QtWidgets.QLabel("   <b style='color:#ff7f0e'>background</b> (bins)"), 0, 6)
        form.addWidget(self.bkg0, 0, 7)
        form.addWidget(QtWidgets.QLabel("to"), 0, 8)
        form.addWidget(self.bkg1, 0, 9)
        form.addWidget(self.use_bkg, 0, 10)
        form.addWidget(self.file_lab, 1, 0, 1, 11)
        form.setColumnStretch(11, 1)
        btns = QtWidgets.QHBoxLayout()
        for b in (reset_h, reset_r, copy_sel, copy_all):
            btns.addWidget(b)
        btns.addStretch(1)
        hint = QtWidgets.QLabel("Zoom with the bin-range fields, the zoom buttons or the toolbar magnifier. "
                                "Drag the markers in the plot (they snap to whole bins) or type values and press "
                                "Enter. Changes go to the asymmetry viewer at once; the data files are not changed. "
                                "Bins are 0-based raw bins and ranges include both ends.")
        hint.setStyleSheet("color: gray; font-size: 9pt")
        hint.setWordWrap(True)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(top)
        lay.addLayout(top2)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas, 1)
        lay.addLayout(form)
        lay.addWidget(self.info)
        lay.addLayout(btns)
        lay.addWidget(hint)

        self.run_combo.currentIndexChanged.connect(self._run_changed)
        self.hist_combo.currentIndexChanged.connect(self._hist_changed)
        self.yscale.currentIndexChanged.connect(lambda _: self._rescale_y())
        self.xlo.valueChanged.connect(self._xrange_typed)
        self.xhi.valueChanged.connect(self._xrange_typed)
        self.dbin.valueChanged.connect(lambda _: self.draw())
        for sp in (self.t0, self.good0, self.good1, self.bkg0, self.bkg1):
            sp.valueChanged.connect(self._spin_changed)
        self.use_bkg.toggled.connect(self._spin_changed)
        self.canvas.mpl_connect("button_press_event", self._press)
        self.canvas.mpl_connect("motion_notify_event", self._motion)
        self.canvas.mpl_connect("button_release_event", self._release)

    # ---------------------------------------------------------------------------- selection of run/histogram
    @staticmethod
    def _label(e):
        T = e.run.temperature
        return f"{e.number}{'*' if e.modified else ''}" + (f"   {T:.3g} K" if np.isfinite(T) else "")

    def refresh_runs(self, entry=None):
        """Update the run list (after loading, removing, sorting or editing); keep or select ``entry``."""
        want = entry or self.entry
        entries = self.viewer.entries
        self.run_combo.blockSignals(True)
        self.run_combo.clear()
        for e in entries:
            self.run_combo.addItem(self._label(e))
        if want in entries:
            self.run_combo.setCurrentIndex(entries.index(want))
        self.run_combo.blockSignals(False)
        if not entries:
            self.entry, self.ax = None, None
            self.fig.clear()
            self.canvas.draw_idle()
            return
        if want not in entries or want is not self.entry:
            self._run_changed(self.run_combo.currentIndex())

    def show_entry(self, entry, title=None):
        self.refresh_runs(entry)
        if title:
            self.hist_combo.setCurrentText(title)
        self.show()
        self.raise_()
        self.activateWindow()

    def _run_changed(self, i):
        if not (0 <= i < len(self.viewer.entries)):
            return
        self.entry = self.viewer.entries[i]
        titles = self.entry.run_file.hist_titles
        cur = self.title
        self.hist_combo.blockSignals(True)
        self.hist_combo.clear()
        self.hist_combo.addItems(titles)
        if cur in titles:
            self.hist_combo.setCurrentText(cur)
        self.hist_combo.blockSignals(False)
        self._hist_changed()

    def _hist_changed(self, *_):
        if self.entry is None or not self.hist_combo.currentText():
            return
        self.title = self.hist_combo.currentText()
        self._load_values()
        self.draw(reset_view=True)

    def _load_values(self):
        h = self.entry.run.hist(self.title)
        h0 = self.entry.run_file.hist(self.title)
        n = h.n_bins - 1
        widgets = (self.t0, self.good0, self.good1, self.bkg0, self.bkg1, self.use_bkg)
        for w in widgets:
            w.blockSignals(True)
        for sp in (self.t0, self.good0, self.good1, self.bkg0, self.bkg1):
            sp.setMaximum(n)
        self.t0.setValue(h.t0)
        self.good0.setValue(h.good[0])
        self.good1.setValue(h.good[1])
        b = h.bkg or h0.bkg or (max(int(h.t0) - 60, 0), max(int(h.t0) - 10, 1))
        self.bkg0.setValue(int(b[0]))
        self.bkg1.setValue(int(b[1]))
        self.use_bkg.setChecked(h.bkg is not None)
        for w in widgets:
            w.blockSignals(False)
        self._enable_bkg()
        self.file_lab.setText(f"file values: t0 = {h0.t0:g}, good = {h0.good[0]}–{h0.good[1]}, background = "
                              + (f"{h0.bkg[0]}–{h0.bkg[1]}" if h0.bkg else "none")
                              + f";   {h0.n_bins} bins of {h0.ns_per_bin:g} ns")

    def _enable_bkg(self):
        for sp in (self.bkg0, self.bkg1):
            sp.setEnabled(self.use_bkg.isChecked())

    # ------------------------------------------------------------------------------------------- editing
    def _values(self):
        # the t0 field shows 2 decimals: a value within display precision of the current t0 keeps the
        # current (e.g. file) value exactly, so editing other settings never nudges t0
        t0 = self.t0.value()
        cur = self.entry.run.hist(self.title).t0 if (self.entry and self.title) else t0
        if abs(t0 - cur) < 0.006:
            t0 = cur
        return dict(t0=t0, good=(self.good0.value(), self.good1.value()),
                    bkg=(self.bkg0.value(), self.bkg1.value()) if self.use_bkg.isChecked() else None)

    def _spin_changed(self, *_):
        if self.entry is None:
            return
        self._enable_bkg()
        v = self._values()
        if v["good"][1] <= v["good"][0]:
            self._message("good range: the last bin must be after the first")
            return
        if v["bkg"] is not None and v["bkg"][1] <= v["bkg"][0]:
            self._message("background: the last bin must be after the first")
            return
        t0_moved = abs(self.entry.run.hist(self.title).t0 - v["t0"]) > 1e-9
        self.entry.set_hist(self.title, **v)
        if t0_moved:
            self.draw()                     # the time axis on top depends on t0
        else:
            self._update_artists()
            self._update_info()
        self.viewer.histograms_changed(self.entry)

    def _reset(self, whole_run):
        if self.entry is None:
            return
        self.entry.reset(None if whole_run else self.title)
        self._load_values()
        self.draw()
        self.viewer.histograms_changed(self.entry)

    def _copy(self, all_runs):
        if self.entry is None:
            return
        v = self._values()
        rows = self.viewer._selected_rows()
        targets = self.viewer.entries if all_runs else [self.viewer.entries[r] for r in rows]
        done, skipped = 0, []
        for e in targets:
            if e is self.entry:
                continue
            try:
                h = e.run_file.hist(self.title)
                if max(v["good"][1], (v["bkg"] or (0, 0))[1], v["t0"]) > h.n_bins - 1:
                    raise ValueError("range beyond the histogram")
                e.set_hist(self.title, **v)
                done += 1
            except (KeyError, ValueError) as ex:
                skipped.append(f"{e.number} ({ex})")
        self.viewer.histograms_changed(None)
        self._message(f"copied the {self.title} settings to {done} run(s)"
                      + (f"; skipped {', '.join(skipped)}" if skipped else ""), error=False)

    def _message(self, msg, error=True):
        self.viewer.status(msg)
        col = "#d62728" if error else "#1f77b4"
        self.info.setText(f"<span style='color:{col}'>{msg}</span><br>" + self._info_html())

    # ------------------------------------------------------------------------------------------- drawing
    def draw(self, reset_view=False):
        if self.entry is None or self.title is None:
            return
        old = None if (reset_view or self.ax is None) else (self.ax.get_xlim(), self.ax.get_ylim(),
                                                            self.ax.get_yscale() == "log")
        h = self.entry.run.hist(self.title)
        k = self.dbin.value()
        c = h.counts.astype(float)
        nb = len(c) // k
        y = c[:nb * k].reshape(nb, k).sum(1)
        x = np.arange(nb) * k + 0.5 * (k - 1)
        self.fig.clear()
        ax = self.ax = self.fig.add_subplot(111)
        ax.step(x, np.where(y > 0, y, np.nan) if self._log() else y, where="mid", color="0.25", lw=0.7)
        if self._log():
            ax.set_yscale("log")
        self.spans = {"good": ax.axvspan(0, 1, color="C2", alpha=0.10, lw=0),
                      "bkg": ax.axvspan(0, 1, color="C1", alpha=0.22, lw=0)}
        self.lines = {n: ax.axvline(0, **st) for n, st in self.STYLE.items()}
        self.bkg_line = ax.axhline(1.0, color="C1", ls=":", lw=1.0)
        ax.set_xlabel("raw bin (0-based)")
        ax.set_ylabel(f"counts per {k} bin{'s' if k > 1 else ''}")
        ns, t0 = h.ns_per_bin, h.t0
        sec = ax.secondary_xaxis("top", functions=(lambda b: (b - t0) * ns * 1e-3, lambda t: t / (ns * 1e-3) + t0))
        sec.set_xlabel("time from t0 (µs)")
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        ax.legend(handles=[Line2D([], [], **self.STYLE["t0"], label="t0"),
                           Patch(color="C2", alpha=0.3, label="good range"),
                           Patch(color="C1", alpha=0.4, label="background"),
                           Line2D([], [], color="C1", ls=":", label="background level")], fontsize=8, loc="upper right")
        ax.set_title(f"run {self.entry.number}{' (modified)' if self.entry.modified else ''}, histogram {self.title}",
                     fontsize=10)
        self._update_artists(draw=False)
        for sp in (self.xlo, self.xhi):
            sp.setMaximum(len(c) - 1)
        ax.callbacks.connect("xlim_changed", self._xlim_changed)
        if old and (old[2] == self._log()):
            ax.set_xlim(old[0])
            ax.set_ylim(old[1])
        elif old:
            ax.set_xlim(old[0])
            self._rescale_y()
        else:
            ax.set_xlim(0, len(c) - 1)
        self._update_info()
        self.canvas.draw_idle()

    def _log(self):
        return self.yscale.currentText() == "log"

    def _xlim_changed(self, ax):
        """Keep the bin-range fields in step with the axes (toolbar zoom/pan, zoom buttons)."""
        if self._xlim_busy:
            return
        lo, hi = ax.get_xlim()
        for sp, v in ((self.xlo, lo), (self.xhi, hi)):
            sp.blockSignals(True)
            sp.setValue(int(round(min(max(v, 0), sp.maximum()))))
            sp.blockSignals(False)

    def _xrange_typed(self, *_):
        lo, hi = self.xlo.value(), self.xhi.value()
        if hi <= lo:
            self._message("bin range: the last bin must be after the first")
            return
        self.set_xrange(lo, hi)

    def set_xrange(self, lo, hi):
        """Show bins lo..hi and fit the counts axis to the counts in view."""
        if self.ax is None:
            return
        self.ax.set_xlim(lo - 0.5, hi + 0.5)
        self._rescale_y()

    def _rescale_y(self):
        if self.ax is None or self.entry is None:
            return
        self.ax.set_yscale("log" if self._log() else "linear")
        h = self.entry.run.hist(self.title)
        lo, hi = self.ax.get_xlim()
        k = self.dbin.value()
        c = h.counts[max(int(lo), 0):max(int(hi) + 1, 1)].astype(float)
        nb = len(c) // k
        c = c[:nb * k].reshape(nb, k).sum(1) if nb else c * k
        if len(c):
            if self._log():
                pos = c[c > 0]
                if len(pos):
                    self.ax.set_ylim(pos.min() / 1.5, pos.max() * 1.5)
            else:
                self.ax.set_ylim(0, max(c.max(), 1) * 1.08)
        self.canvas.draw_idle()

    @staticmethod
    def _set_span(span, x0, x1):
        if hasattr(span, "set_width"):      # Rectangle (matplotlib >= 3.9)
            span.set_x(x0)
            span.set_width(x1 - x0)
        else:                               # Polygon (older matplotlib)
            span.set_xy([[x0, 0], [x0, 1], [x1, 1], [x1, 0], [x0, 0]])

    def _update_artists(self, draw=True, values=None):
        if self.ax is None:
            return
        v = values or self._values()
        pos = dict(t0=v["t0"], good0=v["good"][0] - 0.5, good1=v["good"][1] + 0.5)
        bk = v["bkg"]
        if bk is not None:
            pos.update(bkg0=bk[0] - 0.5, bkg1=bk[1] + 0.5)
        for n, ln in self.lines.items():
            ln.set_visible(n in pos)
            if n in pos:
                ln.set_xdata([pos[n], pos[n]])
        self._set_span(self.spans["good"], pos["good0"], pos["good1"])
        self.spans["bkg"].set_visible(bk is not None)
        if bk is not None:
            self._set_span(self.spans["bkg"], pos["bkg0"], pos["bkg1"])
        if values is None:                  # not during a drag: background level of the stored settings
            info = histogram_info(self.entry.run, self.title)
            lvl = info["bkg_mean"] * self.dbin.value()
            self.bkg_line.set_visible(bk is not None and lvl > 0)
            if lvl > 0:
                self.bkg_line.set_ydata([lvl, lvl])
        if draw:
            self.canvas.draw_idle()

    def _info_html(self):
        if self.entry is None or self.title is None:
            return ""
        info = histogram_info(self.entry.run, self.title)
        h = self.entry.run.hist(self.title)
        s = (f"t0 = {info['t0']:.2f} (largest counts at bin {info['peak_bin']}); good range = bins "
             f"{h.good[0]}–{h.good[1]}, t = {info['good_us'][0]:.4f} to {info['good_us'][1]:.3f} µs; ")
        if info["bkg_used"]:
            b = info["bkg_used"]
            s += f"background = {info['bkg_mean']:.3f} ± {info['bkg_err']:.3f} counts/bin from bins {b[0]}–{b[1]}"
            if h.bkg and b[1] != h.bkg[1]:
                s += f" (shortened from {h.bkg[1]} to whole RF periods of {info['rf_period_ns']:g} ns)"
        else:
            s += "no background subtraction"
        s += f"; {info['n_events']:,} counts."
        try:
            f, b = histogram_pair(self.entry.run, self.viewer.forward(), self.viewer.backward())
        except ValueError:
            return s
        if self.title in (f, b):
            other = b if self.title == f else f
            d = self.entry.run.hist(other).t0 - h.t0
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    a = binned_asymmetry(self.entry.run, h.ns_per_bin, forward=f, backward=b)
                rng = f"t = {a.t[0]:.4f} to {a.t[-1]:.3f} µs"
            except Exception as ex:
                rng = f"<span style='color:#d62728'>no usable bins ({ex})</span>"
            s += (f"<br>Asymmetry pair f = {f}, b = {b} uses {rng} (the overlap of both good ranges). "
                  f"t0({other}) − t0({self.title}) = {(0.0 if abs(d) < 0.005 else d):+.2f} bins")
            if abs(d - round(d)) > 0.25:
                s += " <span style='color:#d62728'>(not a whole number of bins: the sub-bin offset is averaged)</span>"
            s += "."
        else:
            s += f"<br>This histogram is not in the asymmetry pair (f, b) = ({f}, {b})."
        return s

    def _update_info(self):
        self.info.setText(self._info_html())

    def zoom(self, what):
        if self.ax is None:
            return
        h = self.entry.run.hist(self.title)
        v = self._values()
        if what == "Full":
            lo, hi = 0, h.n_bins - 1
        elif what == "t0":
            w = max(int(round(50 / h.ns_per_bin)), 30)      # about +/- 50 ns
            lo, hi = v["t0"] - w, v["t0"] + w
        elif what == "Good range":
            lo, hi = v["good"][0] - 50, v["good"][1] + 50
        else:
            b = v["bkg"] or (0, int(v["t0"]))
            pad = max(20, (b[1] - b[0]) // 3)
            lo, hi = b[0] - pad, b[1] + pad
        self.set_xrange(max(lo, 0), min(hi, h.n_bins - 1))

    # ------------------------------------------------------------------------------------------ dragging
    def _near(self, ev):
        best = None
        for n, ln in self.lines.items():
            if not ln.get_visible():
                continue
            px = self.ax.transData.transform((ln.get_xdata()[0], 1))[0]
            d = abs(px - ev.x)
            if d < 8 and (best is None or d < best[0]):
                best = (d, n)
        return best[1] if best else None

    def _press(self, ev):
        if self.ax is None or toolbar_busy(self.toolbar) or ev.inaxes is not self.ax or int(ev.button or 0) != 1:
            return
        self.drag = self._near(ev)

    def _drag_values(self, name, x):
        v = self._values()
        n = self.entry.run.hist(self.title).n_bins - 1
        x = min(max(x, 0), n)
        if name == "t0":
            v["t0"] = x
        elif name == "good0":
            v["good"] = (min(x + 0.5, v["good"][1] - 1), v["good"][1])
        elif name == "good1":
            v["good"] = (v["good"][0], max(x - 0.5, v["good"][0] + 1))
        elif name == "bkg0" and v["bkg"]:
            v["bkg"] = (min(x + 0.5, v["bkg"][1] - 1), v["bkg"][1])
        elif name == "bkg1" and v["bkg"]:
            v["bkg"] = (v["bkg"][0], max(x - 0.5, v["bkg"][0] + 1))
        return v

    def _motion(self, ev):
        if self.ax is None or ev.inaxes is not self.ax:
            return
        if self.drag is None:
            if not toolbar_busy(self.toolbar):
                if self._near(ev):
                    self.canvas.setCursor(QtGui.QCursor(Qt.CursorShape.SplitHCursor))
                else:
                    self.canvas.unsetCursor()
            return
        if ev.xdata is not None:
            self._update_artists(values=self._drag_values(self.drag, ev.xdata))

    def _release(self, ev):
        if self.drag is None:
            return
        name, self.drag = self.drag, None
        if ev.xdata is None or ev.inaxes is not self.ax:
            self._update_artists()          # dropped outside the plot: restore
            return
        self.set_marker(name, ev.xdata)

    def set_marker(self, name, x):
        """Move one marker ("t0", "good0", "good1", "bkg0", "bkg1") to bin position x, snapped to whole bins."""
        v = self._drag_values(name, x)
        rnd = lambda p: (int(round(p[0])), int(round(p[1])))
        v = dict(t0=float(round(v["t0"])), good=rnd(v["good"]), bkg=rnd(v["bkg"]) if v["bkg"] else None)
        spins = (self.t0, self.good0, self.good1, self.bkg0, self.bkg1)
        for w in spins:
            w.blockSignals(True)
        self.t0.setValue(v["t0"])
        self.good0.setValue(v["good"][0])
        self.good1.setValue(v["good"][1])
        if v["bkg"]:
            self.bkg0.setValue(v["bkg"][0])
            self.bkg1.setValue(v["bkg"][1])
        for w in spins:
            w.blockSignals(False)
        self._spin_changed()


# ----------------------------------------------------------------------------------------------- main window
class ViewerWindow(QtWidgets.QMainWindow):
    COLS = ["show", "", "run", "T (K)", "B (G)", "α", "title"]

    def __init__(self, files=(), remember=False):
        """remember=True restores and saves the window size, pane sizes and visibility between sessions
        (QSettings "pymusr/viewer"); ``pymusr-view`` uses it."""
        super().__init__()
        self.setWindowTitle("pymusr viewer")
        self.remember = remember
        self.entries: List[RunEntry] = []
        self._n_loaded = 0
        self.folder = os.getcwd()
        self.setAcceptDrops(True)

        # run table and loading controls (left)
        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        hh = self.table.horizontalHeader()
        hh.setStretchLastSection(True)
        for c, w in enumerate((40, 22, 60, 60, 60, 60)):
            self.table.setColumnWidth(c, w)
        self.table.itemChanged.connect(self._item_changed)
        self.table.cellDoubleClicked.connect(self._cell_double_clicked)

        open_btn = QtWidgets.QPushButton("Open files…")
        open_btn.clicked.connect(self.open_files)
        self.folder_edit = QtWidgets.QLineEdit(self.folder)
        browse = QtWidgets.QPushButton("…")
        browse.setMaximumWidth(28)
        browse.clicked.connect(self._browse_folder)
        self.numbers_edit = QtWidgets.QLineEdit()
        self.numbers_edit.setPlaceholderText("e.g. 25303, 25310-25315")
        self.numbers_edit.returnPressed.connect(self.add_numbers)
        add_btn = QtWidgets.QPushButton("Add")
        add_btn.clicked.connect(self.add_numbers)
        hist_btn = QtWidgets.QPushButton("Histograms… (t0, background, range)")
        hist_btn.setMinimumWidth(10)
        hist_btn.clicked.connect(lambda: self.open_histograms())
        self.hist_win: Optional[HistogramWindow] = None
        alpha_btn = QtWidgets.QPushButton("Set α for selected…")
        alpha_btn.clicked.connect(self.set_alpha_selected)
        rm_btn = QtWidgets.QPushButton("Remove selected")
        rm_btn.clicked.connect(self.remove_selected)
        sort_t = QtWidgets.QPushButton("Sort by T")
        sort_t.clicked.connect(lambda: self.sort_entries(lambda e: (np.nan_to_num(e.run.temperature, nan=1e9), e.number)))
        sort_n = QtWidgets.QPushButton("Sort by run")
        sort_n.clicked.connect(lambda: self.sort_entries(lambda e: e.number))
        all_btn = QtWidgets.QPushButton("Show all")
        all_btn.clicked.connect(lambda: self._show_all(True))
        none_btn = QtWidgets.QPushButton("Hide all")
        none_btn.clicked.connect(lambda: self._show_all(False))
        self.fwd = QtWidgets.QComboBox()
        self.bwd = QtWidgets.QComboBox()
        for c in (self.fwd, self.bwd):
            c.addItem("auto")
            c.currentIndexChanged.connect(self._pair_changed)
        swap = QtWidgets.QPushButton("swap")
        swap.setToolTip("exchange forward and backward (inverts the sign of the asymmetry)")
        swap.clicked.connect(self._swap_pair)
        self.pair_lab = QtWidgets.QLabel("")
        self.pair_lab.setStyleSheet("color: gray; font-size: 9pt")

        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.addWidget(open_btn)
        pair_box = QtWidgets.QGroupBox("Asymmetry from histograms  A = (α f − b)/(α f + b)")
        pl = QtWidgets.QGridLayout(pair_box)
        pl.setContentsMargins(4, 2, 4, 2)
        pl.addWidget(QtWidgets.QLabel("forward f"), 0, 0)
        pl.addWidget(self.fwd, 0, 1)
        pl.addWidget(QtWidgets.QLabel("backward b"), 0, 2)
        pl.addWidget(self.bwd, 0, 3)
        pl.addWidget(swap, 0, 4)
        pl.addWidget(self.pair_lab, 1, 0, 1, 5)
        pl.setColumnStretch(1, 1)
        pl.setColumnStretch(3, 1)
        fr = QtWidgets.QHBoxLayout()
        fr.addWidget(QtWidgets.QLabel("folder"))
        fr.addWidget(self.folder_edit, 1)
        fr.addWidget(browse)
        ll.addLayout(fr)
        nr = QtWidgets.QHBoxLayout()
        nr.addWidget(QtWidgets.QLabel("runs"))
        nr.addWidget(self.numbers_edit, 1)
        nr.addWidget(add_btn)
        ll.addLayout(nr)
        ll.addWidget(self.table, 1)
        bg = QtWidgets.QGridLayout()
        for i, b in enumerate((all_btn, none_btn, sort_t, sort_n, alpha_btn, rm_btn)):
            bg.addWidget(b, i // 2, i % 2)
        bg.addWidget(hist_btn, 3, 0, 1, 2)
        ll.addLayout(bg)
        ll.insertWidget(1, pair_box)
        hint = QtWidgets.QLabel("α = 1 shows the raw asymmetry.\n"
                                "Double-click α to edit, the colour swatch to recolour,\n"
                                "a run to inspect its histograms (* = modified t0/range/background).\n"
                                "Drag .msr files onto the window to add them. "
                                "View menu: hide the run list or a panel (Ctrl+L, Ctrl+1, Ctrl+2); "
                                "Ctrl+0 fits the window to the screen.")
        hint.setStyleSheet("color: gray; font-size: 9pt")
        hint.setWordWrap(True)
        ll.addWidget(hint)

        # two plot panels
        self.panels = [PlotPanel(self, "Left panel", 0.0, 1.0, 2.0, 150.0, 2.0),
                       PlotPanel(self, "Right panel", 0.0, 8.0, 50.0, 5.0, 3.0)]
        self.run_pane = left
        self.split = split = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        for p in self.panels:
            split.addWidget(p)
        split.setChildrenCollapsible(False)
        self.setCentralWidget(split)
        self._build_menu()
        if not (self.remember and self._restore_layout()):
            self.fit_layout()
        self.load_files(files)

    # ------------------------------------------------------------------------------------- layout
    def _build_menu(self):
        view = self.menuBar().addMenu("&View")
        self.act_runs = view.addAction("Run list")
        self.act_left = view.addAction("Left panel")
        self.act_right = view.addAction("Right panel")
        for a, key, w in ((self.act_runs, "Ctrl+L", self.run_pane), (self.act_left, "Ctrl+1", self.panels[0]),
                          (self.act_right, "Ctrl+2", self.panels[1])):
            a.setCheckable(True)
            a.setChecked(True)
            a.setShortcut(QtGui.QKeySequence(key))
            a.toggled.connect(lambda on, w_=w: self._set_visible(w_, on))
        view.addSeparator()
        fit = view.addAction("Fit window to screen")
        fit.setShortcut(QtGui.QKeySequence("Ctrl+0"))
        fit.triggered.connect(self.fit_layout)

    def _set_visible(self, widget, on):
        # keep at least one plot panel
        if not on and widget in self.panels and not any(p.isVisibleTo(self) for p in self.panels if p is not widget):
            {self.panels[0]: self.act_left, self.panels[1]: self.act_right}[widget].setChecked(True)
            self.status("at least one panel stays visible")
            return
        widget.setVisible(on)
        if on and widget in self.panels:
            widget.schedule()

    def fit_layout(self):
        """Show everything, size the window to the screen it is on and share the width between the panes.
        On screens too small for the full layout the window is maximised and, if still needed, the run list
        is hidden (View > Run list or Ctrl+L brings it back)."""
        for a in (self.act_runs, self.act_left, self.act_right):
            a.setChecked(True)
        self.setWindowState(Qt.WindowState.WindowNoState)
        self.split.updateGeometry()
        self.layout().activate()                # apply the visibility changes before measuring
        need = self.minimumSizeHint()
        g = fit_to_screen(self, 0.94, 0.90)
        if need.width() > int(0.94 * g.width()) or need.height() > int(0.90 * g.height()):
            self.setWindowState(Qt.WindowState.WindowMaximized)
            if need.width() > g.width():
                self.act_runs.setChecked(False)
                self.status("run list hidden to fit the screen: View > Run list (Ctrl+L) shows it")
        w = max(self.width(), g.width() if self.isMaximized() else 0)
        self.split.setSizes([int(0.22 * w), int(0.39 * w), int(0.39 * w)])

    SETTINGS_FILE = None    # tests (or users) may point this at an .ini file instead of the system store

    @classmethod
    def _settings(cls):
        if cls.SETTINGS_FILE:
            return QtCore.QSettings(str(cls.SETTINGS_FILE), QtCore.QSettings.Format.IniFormat)
        return QtCore.QSettings("pymusr", "viewer")

    @classmethod
    def clear_settings(cls):
        """Forget the remembered window layout (``pymusr-view --reset-layout``)."""
        st = cls._settings()
        st.clear()
        st.sync()

    def _restore_layout(self) -> bool:
        """Restore size, position, pane sizes and visibility from the last session, clamped to the screen."""
        st = self._settings()
        size = st.value("size")
        if size is None:
            return False
        # visibility first: the minimum window size depends on which panes are shown
        for a, key in ((self.act_runs, "show_runs"), (self.act_left, "show_left"), (self.act_right, "show_right")):
            a.setChecked(str(st.value(key, "true")).lower() == "true")
        self.layout().activate()
        pos = st.value("pos")
        scr = (QtWidgets.QApplication.screenAt(pos) if pos is not None else None) or             QtWidgets.QApplication.primaryScreen()
        g = scr.availableGeometry()
        need = self.minimumSizeHint()
        if need.width() > g.width() or need.height() > g.height():
            return False                        # this layout does not fit the screen now: use the default
        w, h = min(max(size.width(), need.width()), g.width()), min(max(size.height(), need.height()), g.height())
        self.resize(w, h)
        x = min(max(pos.x(), g.x()), g.x() + g.width() - w) if pos is not None else g.x() + (g.width() - w) // 2
        y = min(max(pos.y(), g.y()), g.y() + g.height() - h) if pos is not None else g.y() + (g.height() - h) // 2
        self.move(x, y)
        sp = st.value("splitter")
        if sp is not None:
            self.split.restoreState(sp)
        if str(st.value("maximized", "false")).lower() == "true":
            self.setWindowState(Qt.WindowState.WindowMaximized)
        return True

    def closeEvent(self, ev):
        if self.remember:
            st = self._settings()
            geo = self.normalGeometry() if self.isMaximized() else self.geometry()
            st.setValue("size", geo.size())
            st.setValue("pos", geo.topLeft())
            st.setValue("maximized", self.isMaximized())
            st.setValue("splitter", self.split.saveState())
            st.setValue("show_runs", self.act_runs.isChecked())
            st.setValue("show_left", self.act_left.isChecked())
            st.setValue("show_right", self.act_right.isChecked())
        if self.hist_win is not None:
            self.hist_win.close()
        super().closeEvent(ev)

    # ------------------------------------------------------------------------------------- helpers
    def status(self, msg):
        self.statusBar().showMessage(msg, 15000)

    def forward(self) -> Optional[str]:
        if not hasattr(self, "fwd"):
            return None
        t = self.fwd.currentText()
        return None if t == "auto" else t

    def backward(self) -> Optional[str]:
        t = self.bwd.currentText()
        return None if t == "auto" else t

    def _pair_changed(self, *_):
        self._update_pair_label()
        self.redraw_all()
        if self.hist_win is not None:
            self.hist_win._update_info()

    def _swap_pair(self):
        f, b = self.forward(), self.backward()
        if f is None and b is None:
            pair = self._auto_pair()
            if pair is None:
                self.status("choose the histograms first")
                return
            f, b = pair
        f = f or self._auto_pair()[0]
        b = b or self._auto_pair()[1]
        for c, v in ((self.fwd, b), (self.bwd, f)):
            c.blockSignals(True)
            c.setCurrentText(v)
            c.blockSignals(False)
        self._pair_changed()

    def _auto_pair(self):
        titles = [t for e in self.entries for t in e.run.hist_titles]
        return next(((f, b) for f, b in DEFAULT_PAIRS if f in titles and b in titles), None)

    def _update_pair_label(self):
        auto = self._auto_pair()
        f = self.forward() or (auto[0] if auto else "?")
        b = self.backward() or (auto[1] if auto else "?")
        self.pair_lab.setText(f"in use: f = {f}, b = {b}" + ("   (auto: TRIUMF default pair)" if
                                                               self.forward() is None and self.backward() is None and auto else ""))

    def redraw_all(self, *_):
        for p in self.panels:
            p.schedule()

    # ------------------------------------------------------------------------------------- loading
    def load_files(self, files):
        paths = []
        for f in files:
            paths.extend(sorted(glob.glob(f)) if any(ch in f for ch in "*?[") else [f])
        bad = []
        for p in paths:
            if any(os.path.abspath(e.path) == os.path.abspath(p) for e in self.entries):
                continue
            try:
                e = RunEntry(p, COLORS[self._n_loaded % len(COLORS)])
            except Exception as ex:
                bad.append(f"{os.path.basename(p)}: {ex}")
                continue
            self._n_loaded += 1
            self.entries.append(e)
            self.folder = os.path.dirname(os.path.abspath(p))
        if paths:
            self.folder_edit.setText(self.folder)
        self._refresh_hist_choices()
        self._refresh_limits()
        self.rebuild_table()
        self.redraw_all()
        if bad:
            self.status("could not read: " + "; ".join(bad))
        elif paths:
            self.status(f"{len(self.entries)} runs loaded")

    def open_files(self):
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Open runs", self.folder_edit.text(),
                                                          "MUD files (*.msr);;All files (*)")
        self.load_files(files)

    def _browse_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Data folder", self.folder_edit.text())
        if d:
            self.folder_edit.setText(d)

    def add_numbers(self):
        folder = self.folder_edit.text().strip()
        try:
            nums = parse_run_numbers(self.numbers_edit.text())
            found = find_run_files(folder, nums)
        except Exception as ex:
            self.status(str(ex))
            return
        missing = [n for n in nums if n not in found]
        self.load_files([found[n] for n in nums if n in found])
        if missing:
            self.status(f"not found in {folder}: " + ", ".join(map(str, missing)))

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        self.load_files([u.toLocalFile() for u in ev.mimeData().urls() if u.isLocalFile()])

    def _refresh_hist_choices(self):
        titles = []
        for e in self.entries:
            for t in e.run.hist_titles:
                if t not in titles:
                    titles.append(t)
        for c in (self.fwd, self.bwd):
            cur = c.currentText()
            c.blockSignals(True)
            c.clear()
            c.addItem("auto")
            c.addItems(titles)
            c.setCurrentText(cur if cur in titles else "auto")
            c.blockSignals(False)
        auto = next(((f, b) for f, b in DEFAULT_PAIRS if f in titles and b in titles), None)
        self.fwd.setToolTip(f"auto = {auto[0]}" if auto else "auto: first default pair present")
        self.bwd.setToolTip(f"auto = {auto[1]}" if auto else "auto: first default pair present")
        self._update_pair_label()

    def _refresh_limits(self):
        if not self.entries:
            return
        t_end = max(e.t_end for e in self.entries)
        raw = min(e.raw_bin_ns for e in self.entries)
        for p in self.panels:
            p.set_time_limit(t_end, raw)

    # ------------------------------------------------------------------------------------- run table
    def rebuild_table(self):
        selected = self._selected_rows()
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.entries))
        for r, e in enumerate(self.entries):
            chk = QtWidgets.QTableWidgetItem()
            chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            chk.setCheckState(Qt.CheckState.Checked if e.visible else Qt.CheckState.Unchecked)
            self.table.setItem(r, 0, chk)
            sw = QtWidgets.QTableWidgetItem("")
            sw.setBackground(QtGui.QColor.fromRgbF(*e.color[:3]))
            sw.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            self.table.setItem(r, 1, sw)
            T, B = e.run.temperature, e.run.field
            for c, txt in ((2, f"{e.number}*" if e.modified else str(e.number)), (3, f"{T:.3f}" if np.isfinite(T) else ""),
                           (4, f"{(0.0 if abs(B) < 0.05 else B):.1f}" if np.isfinite(B) else ""), (6, e.run.title)):
                it = QtWidgets.QTableWidgetItem(txt)
                it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                it.setToolTip(e.path + (f"\nmodified: {e.override_text()}" if e.modified else ""))
                self.table.setItem(r, c, it)
            a = QtWidgets.QTableWidgetItem(f"{e.alpha:g}")
            a.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(r, 5, a)
        sel = self.table.selectionModel()
        flags = QtCore.QItemSelectionModel.SelectionFlag.Select | QtCore.QItemSelectionModel.SelectionFlag.Rows
        for r in selected:
            if r < len(self.entries):
                sel.select(self.table.model().index(r, 0), flags)
        self.table.blockSignals(False)
        if self.hist_win is not None:
            self.hist_win.refresh_runs()

    def _item_changed(self, item):
        r, c = item.row(), item.column()
        if r >= len(self.entries):
            return
        e = self.entries[r]
        if c == 0:
            e.visible = item.checkState() == Qt.CheckState.Checked
        elif c == 5:
            try:
                v = float(item.text())
                if not (0 < v < 100):
                    raise ValueError
                e.alpha = v
            except ValueError:
                self.status("α must be a positive number")
            self.table.blockSignals(True)
            item.setText(f"{e.alpha:g}")
            self.table.blockSignals(False)
        else:
            return
        self.redraw_all()

    def _cell_double_clicked(self, r, c):
        if c in (2, 3, 4, 6) and r < len(self.entries):
            self.open_histograms(r)
            return
        if c == 1 and r < len(self.entries):
            e = self.entries[r]
            col = QtWidgets.QColorDialog.getColor(QtGui.QColor.fromRgbF(*e.color[:3]), self, "Run colour")
            if col.isValid():
                e.color = (col.redF(), col.greenF(), col.blueF())
                self.rebuild_table()
                self.redraw_all()

    def open_histograms(self, row=None):
        if not self.entries:
            self.status("load runs first")
            return
        if row is None:
            rows = self._selected_rows()
            row = rows[0] if rows else 0
        if self.hist_win is None:
            self.hist_win = HistogramWindow(self)
        self.hist_win.show_entry(self.entries[row])

    def histograms_changed(self, entry):
        """Called by the histogram window after t0 / range / background changes."""
        self.rebuild_table()
        self.redraw_all()

    def _selected_rows(self):
        return sorted({i.row() for i in self.table.selectedIndexes()})

    def set_alpha_selected(self):
        rows = self._selected_rows()
        if not rows:
            self.status("select runs in the table first")
            return
        v, ok = QtWidgets.QInputDialog.getDouble(self, "Set α", f"α for {len(rows)} run(s):",
                                                 self.entries[rows[0]].alpha, 0.01, 100.0, 4)
        if ok:
            for r in rows:
                self.entries[r].alpha = v
            self.rebuild_table()
            self.redraw_all()

    def remove_selected(self):
        rows = set(self._selected_rows())
        self.entries = [e for i, e in enumerate(self.entries) if i not in rows]
        self.table.clearSelection()
        self.rebuild_table()
        self.redraw_all()

    def sort_entries(self, key):
        self.entries.sort(key=key)
        self.rebuild_table()
        self.redraw_all()

    def _show_all(self, on):
        for e in self.entries:
            e.visible = on
        self.rebuild_table()
        self.redraw_all()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rules = os.environ.get("QT_LOGGING_RULES", "")
    if "qt.gui.icc" not in rules:   # Qt warns about some monitor colour profiles; harmless
        os.environ["QT_LOGGING_RULES"] = ";".join(r for r in (rules, "qt.gui.icc=false") if r)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    w = ViewerWindow(argv, remember=True)
    w.show()

    def excepthook(t, v, tb):  # keep the window alive on unexpected errors
        traceback.print_exception(t, v, tb)
        w.status(f"error: {v}")
    sys.excepthook = excepthook
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
