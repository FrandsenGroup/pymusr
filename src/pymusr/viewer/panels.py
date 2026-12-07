"""A plot panel: asymmetry of the shown runs over a time window, their Fourier spectra, and the controls."""
from __future__ import annotations

import warnings

import numpy as np

from .core import APODIZATIONS, binned_asymmetry, format_spectra, fourier_spectrum, freq_axis
from .widgets import (Figure, FigureCanvasQTAgg, FloatControl, NavigationToolbar2QT, QtCore, QtWidgets,
                      spin_box)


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
        self.ymin = spin_box(-10, 10, -0.1, 3, 0.01)
        self.ymax = spin_box(-10, 10, 0.3, 3, 0.01)
        self.offset = spin_box(-10, 10, 0.0, 3, 0.01)
        self.errors = QtWidgets.QCheckBox("error bars")
        self.errors.setChecked(True)
        self.lines = QtWidgets.QCheckBox("lines")
        self.legend = QtWidgets.QCheckBox("legend")
        self.legend.setChecked(True)

        # Fourier controls
        self.fft_on = QtWidgets.QCheckBox("show")
        self.fft_on.setChecked(True)
        self.fmin = spin_box(0, 1e5, 0.0, 2, 1.0)
        self.fmax = spin_box(0.01, 1e5, f_max, 2, 1.0)
        self.funit = QtWidgets.QComboBox()
        self.funit.addItems(["MHz", "G"])
        self.apod = QtWidgets.QComboBox()
        self.apod.addItems(list(APODIZATIONS))
        self.apod.setCurrentText("gaussian")
        self.tau = spin_box(0.01, 1000, tau, 3, 0.1, " µs")
        self.foffset = spin_box(-10, 10, 0.0, 4, 0.001)
        self.fnorm = QtWidgets.QCheckBox("normalize")
        self.export_btn = QtWidgets.QPushButton("Export data…")
        self.integrate_btn = QtWidgets.QPushButton("Integrate…")
        self.integrate_btn.setToolTip("integrate the asymmetry of the selected runs over this window and bin "
                                      "width, and plot it versus temperature, field or run number")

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
        tl.addLayout(hrow(self.integrate_btn))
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
        self.integrate_btn.clicked.connect(lambda: self.window.open_integration(self))
        self._enable()

    def _enable(self, *_):
        self.ymin.setEnabled(not self.yauto.isChecked())
        self.ymax.setEnabled(not self.yauto.isChecked())

    def _unit_changed(self, unit):
        # keep the displayed range when switching MHz <-> G
        k = float(freq_axis(1.0, "G")) if unit == "G" else 1.0 / float(freq_axis(1.0, "G"))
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
            self.window.status("t max must be larger than t min")
            self.canvas.draw_idle()
            self.window.panel_redrawn(self)
            return
        unit = self.funit.currentText()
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
                x = freq_axis(f, unit)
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
        self.window.panel_redrawn(self)
        if errors:
            self.window.status("; ".join(errors))

    def settings(self) -> dict:
        """The time window and bin width of this panel (the bin as requested; the actual one is a whole
        number of raw bins and is reported per run)."""
        return dict(t_min=self.tmin.value(), t_max=self.tmax.value(), bin_ns=self.bin.value())

    def export(self):
        if not self.last:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export displayed spectra", "spectra.txt",
                                                        "Text (*.txt *.dat)")
        if not path:
            return
        st = dict(window_us=f"{self.tmin.value()} to {self.tmax.value()}", apodization=self.apod.currentText(),
                  tau_us=self.tau.value(), pair=self.window.pair_text())
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(format_spectra(self.last, st))
        self.window.status(f"exported {len(self.last)} runs to {path}")
