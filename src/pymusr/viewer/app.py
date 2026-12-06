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
from typing import List, Optional

import numpy as np
import matplotlib

matplotlib.use("QtAgg")
from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets  # noqa: E402
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from ..asymmetry import DEFAULT_PAIRS  # noqa: E402
from ..io import read_run  # noqa: E402
from .core import (APODIZATIONS, binned_asymmetry, find_run_files, fourier_spectrum,  # noqa: E402
                   freq_to_gauss, parse_run_numbers)

Signal = getattr(QtCore, "Signal", None) or getattr(QtCore, "pyqtSignal")
Qt = QtCore.Qt
COLORS = matplotlib.colormaps["tab10"].colors + matplotlib.colormaps["Dark2"].colors


# ----------------------------------------------------------------------------------------------- run data
class RunEntry:
    def __init__(self, path: str, color):
        self.path = path
        self.run = read_run(path)
        self.alpha = 1.0
        self.visible = True
        self.color = color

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
        lab.setMinimumWidth(52)
        self.slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, self.N)
        self.spin = QtWidgets.QDoubleSpinBox()
        self.spin.setDecimals(decimals)
        self.spin.setSingleStep(step)
        self.spin.setKeyboardTracking(False)          # emit on Enter / focus change, not on every keystroke
        self.spin.setSuffix(suffix)
        self.spin.setMinimumWidth(95)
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
        self.canvas.setMinimumHeight(380)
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
        self.fft_on = QtWidgets.QCheckBox("Fourier spectrum")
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

        g = QtWidgets.QGridLayout()
        g.setContentsMargins(4, 2, 4, 2)
        g.addWidget(self.tmin, 0, 0, 1, 6)
        g.addWidget(self.tmax, 1, 0, 1, 6)
        g.addWidget(self.bin, 2, 0, 1, 5)
        g.addWidget(self.bin_actual, 2, 5)
        row = QtWidgets.QHBoxLayout()
        for w in (self.yauto, QtWidgets.QLabel("y"), self.ymin, QtWidgets.QLabel("to"), self.ymax,
                  QtWidgets.QLabel("offset"), self.offset, self.errors, self.lines, self.legend):
            row.addWidget(w)
        row.addStretch(1)
        g.addLayout(row, 3, 0, 1, 6)
        row2 = QtWidgets.QHBoxLayout()
        for w in (self.fft_on, QtWidgets.QLabel("from"), self.fmin, QtWidgets.QLabel("to"), self.fmax, self.funit,
                  QtWidgets.QLabel("apod."), self.apod, QtWidgets.QLabel("τ"), self.tau):
            row2.addWidget(w)
        row2.addStretch(1)
        g.addLayout(row2, 4, 0, 1, 6)
        row3 = QtWidgets.QHBoxLayout()
        for w in (QtWidgets.QLabel("FFT offset"), self.foffset, self.fnorm):
            row3.addWidget(w)
        row3.addStretch(1)
        row3.addWidget(self.export_btn)
        g.addLayout(row3, 5, 0, 1, 6)
        box = QtWidgets.QGroupBox(title)
        box.setLayout(g)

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
                s = binned_asymmetry(e.run, bn, t0, t1, alpha=e.alpha, forward=self.window.forward(),
                                     backward=self.window.backward())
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


# ----------------------------------------------------------------------------------------------- main window
class ViewerWindow(QtWidgets.QMainWindow):
    COLS = ["show", "", "run", "T (K)", "B (G)", "α", "title"]

    def __init__(self, files=()):
        super().__init__()
        self.setWindowTitle("pymusr viewer")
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
            c.currentIndexChanged.connect(self.redraw_all)

        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.addWidget(open_btn)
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
        b1 = QtWidgets.QHBoxLayout()
        b1.addWidget(all_btn)
        b1.addWidget(none_btn)
        b1.addWidget(sort_t)
        b1.addWidget(sort_n)
        ll.addLayout(b1)
        b2 = QtWidgets.QHBoxLayout()
        b2.addWidget(alpha_btn)
        b2.addWidget(rm_btn)
        ll.addLayout(b2)
        hp = QtWidgets.QFormLayout()
        hp.addRow("forward (f)", self.fwd)
        hp.addRow("backward (b)", self.bwd)
        ll.addLayout(hp)
        hint = QtWidgets.QLabel("A = (α f − b)/(α f + b); α = 1 shows the raw asymmetry.\n"
                                "Double-click α to edit, the colour swatch to recolour.\n"
                                "Drag .msr files onto the window to add them.")
        hint.setStyleSheet("color: gray; font-size: 9pt")
        ll.addWidget(hint)

        # two plot panels
        self.panels = [PlotPanel(self, "Left panel", 0.0, 1.0, 2.0, 150.0, 2.0),
                       PlotPanel(self, "Right panel", 0.0, 8.0, 50.0, 5.0, 3.0)]
        split = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        for p in self.panels:
            split.addWidget(p)
        split.setSizes([330, 650, 650])
        self.setCentralWidget(split)
        self.resize(1700, 980)
        self.load_files(files)

    # ------------------------------------------------------------------------------------- helpers
    def status(self, msg):
        self.statusBar().showMessage(msg, 15000)

    def forward(self) -> Optional[str]:
        t = self.fwd.currentText()
        return None if t == "auto" else t

    def backward(self) -> Optional[str]:
        t = self.bwd.currentText()
        return None if t == "auto" else t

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

    def _refresh_limits(self):
        if not self.entries:
            return
        t_end = max(e.t_end for e in self.entries)
        raw = min(e.raw_bin_ns for e in self.entries)
        for p in self.panels:
            p.set_time_limit(t_end, raw)

    # ------------------------------------------------------------------------------------- run table
    def rebuild_table(self):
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
            for c, txt in ((2, str(e.number)), (3, f"{T:.3f}" if np.isfinite(T) else ""),
                           (4, f"{(0.0 if abs(B) < 0.05 else B):.1f}" if np.isfinite(B) else ""), (6, e.run.title)):
                it = QtWidgets.QTableWidgetItem(txt)
                it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                it.setToolTip(e.path)
                self.table.setItem(r, c, it)
            a = QtWidgets.QTableWidgetItem(f"{e.alpha:g}")
            a.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(r, 5, a)
        self.table.blockSignals(False)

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
        if c == 1 and r < len(self.entries):
            e = self.entries[r]
            col = QtWidgets.QColorDialog.getColor(QtGui.QColor.fromRgbF(*e.color[:3]), self, "Run colour")
            if col.isValid():
                e.color = (col.redF(), col.greenF(), col.blueF())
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
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    w = ViewerWindow(argv)
    w.show()

    def excepthook(t, v, tb):  # keep the window alive on unexpected errors
        traceback.print_exception(t, v, tb)
        w.status(f"error: {v}")
    sys.excepthook = excepthook
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
