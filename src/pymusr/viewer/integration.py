"""Integrated-asymmetry window: the asymmetry of the chosen runs integrated over a panel's time window and bin
width, plotted versus temperature, field or run number, with a table and text export.

The numbers come from :func:`pymusr.viewer.core.integrate_entries` (which uses
:func:`pymusr.spectra.integrated_asymmetry_scan`); this module only presents them.
"""
from __future__ import annotations

import numpy as np

from .core import QUANTITIES, X_AXES, format_integration_table, integrate_entries, integration_xy
from .widgets import (Figure, FigureCanvasQTAgg, NavigationToolbar2QT, Qt, QtCore, QtWidgets, fit_to_screen)

RUN_CHOICES = ("selected in the run table", "shown (checked) runs", "all loaded runs")


class IntegrationWindow(QtWidgets.QWidget):
    COLS = ["run", "T (K)", "B (G)", "α", "value", "error", "bins", "note"]

    def __init__(self, viewer):
        super().__init__(None, Qt.WindowType.Window)
        self.viewer = viewer
        self.panel = None
        self.rows = []
        self.setWindowTitle("pymusr viewer – integrated asymmetry")
        fit_to_screen(self, 0.55, 0.75)

        self.source = QtWidgets.QComboBox()
        self.source.addItems(["left panel", "right panel"])
        self.source.setToolTip("the panel whose time window and bin width are used")
        self.runs = QtWidgets.QComboBox()
        self.runs.addItems(list(RUN_CHOICES))
        self.xaxis = QtWidgets.QComboBox()
        self.xaxis.addItems(list(X_AXES))
        self.quantity = QtWidgets.QComboBox()
        for k, v in QUANTITIES.items():
            self.quantity.addItem(v, k)
        self.connect_pts = QtWidgets.QCheckBox("line")
        self.label_pts = QtWidgets.QCheckBox("run labels")
        export = QtWidgets.QPushButton("Export…")
        export.clicked.connect(self.export)
        self.settings_lab = QtWidgets.QLabel("")
        self.settings_lab.setStyleSheet("color: gray")
        self.settings_lab.setWordWrap(True)

        self.fig = Figure(figsize=(7, 4.5), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumSize(300, 220)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)

        r1 = QtWidgets.QHBoxLayout()
        for w in (QtWidgets.QLabel("window and bin of the"), self.source, QtWidgets.QLabel("   runs"), self.runs):
            r1.addWidget(w)
        r1.addStretch(1)
        r2 = QtWidgets.QHBoxLayout()
        for w in (QtWidgets.QLabel("plot"), self.quantity, QtWidgets.QLabel("versus"), self.xaxis,
                  self.connect_pts, self.label_pts):
            r2.addWidget(w)
        r2.addStretch(1)
        r2.addWidget(export)
        split = QtWidgets.QSplitter(Qt.Orientation.Vertical)
        top = QtWidgets.QWidget()
        tl = QtWidgets.QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.addWidget(self.toolbar)
        tl.addWidget(self.canvas, 1)
        split.addWidget(top)
        split.addWidget(self.table)
        split.setSizes([3, 1])
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        hint = QtWidgets.QLabel("The integral is Σ A·Δt over the bins with centres in the panel's time window, at the "
                                "panel's bin width; A is α-corrected when α ≠ 1, with each run's histogram settings. "
                                "It follows changes in the panel, the run table and the histogram window.")
        hint.setStyleSheet("color: gray; font-size: 9pt")
        hint.setWordWrap(True)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(r1)
        lay.addLayout(r2)
        lay.addWidget(self.settings_lab)
        lay.addWidget(split, 1)
        lay.addWidget(hint)

        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(80)
        self._timer.timeout.connect(self.recompute)
        self.source.currentIndexChanged.connect(self._source_changed)
        for c in (self.runs, self.xaxis, self.quantity):
            c.currentIndexChanged.connect(self.schedule)
        for c in (self.connect_pts, self.label_pts):
            c.toggled.connect(self.schedule)

    # ---------------------------------------------------------------------------------------------- state
    def show_for(self, panel):
        self.source.blockSignals(True)
        self.source.setCurrentIndex(self.viewer.panels.index(panel))
        self.source.blockSignals(False)
        self.panel = panel
        if not self.viewer._selected_rows() and self.runs.currentIndex() == 0:
            self.runs.setCurrentIndex(1)          # nothing selected yet: start with the shown runs
        self.show()
        self.raise_()
        self.activateWindow()
        self.recompute()

    def _source_changed(self, i):
        self.panel = self.viewer.panels[i]
        self.schedule()

    def schedule(self, *_):
        self._timer.start()

    def entries(self):
        mode = self.runs.currentIndex()
        if mode == 0:
            return [self.viewer.entries[r] for r in self.viewer._selected_rows()]
        if mode == 1:
            return [e for e in self.viewer.entries if e.visible]
        return list(self.viewer.entries)

    def settings(self) -> dict:
        st = self.panel.settings()
        return dict(window_us=f"{st['t_min']:g} to {st['t_max']:g}", bin_ns_requested=f"{st['bin_ns']:g}",
                    pair=self.viewer.pair_text(), runs=self.runs.currentText(),
                    source=self.source.currentText())

    # ---------------------------------------------------------------------------------------------- compute
    def recompute(self):
        if self.panel is None:
            return
        st = self.panel.settings()
        entries = self.entries()
        self.rows = []
        if st["t_max"] > st["t_min"] and entries:
            self.rows = integrate_entries(entries, st["bin_ns"], st["t_min"], st["t_max"],
                                          self.viewer.forward(), self.viewer.backward())
        actual = sorted({round(r["bin_ns"], 4) for r in self.rows if "bin_ns" in r})
        self.settings_lab.setText(
            f"{self.source.currentText()}: t = {st['t_min']:g} to {st['t_max']:g} µs, bin {st['bin_ns']:g} ns"
            + (f" (actual {', '.join(f'{b:g}' for b in actual)} ns)" if actual else "")
            + f";  histogram pair {self.viewer.pair_text()};  {len(entries)} run(s)")
        self.draw(entries, st)
        self.fill_table()

    def draw(self, entries=None, st=None):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        xkey, qkey = self.xaxis.currentText(), self.quantity.currentData()
        x, y, dy, used = integration_xy(self.rows, xkey, qkey)
        if not entries:
            msg = ("Select runs in the run table, or choose 'shown (checked) runs'." if self.runs.currentIndex() == 0
                   else "No runs.")
            ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, color="0.4")
        elif st is not None and st["t_max"] <= st["t_min"]:
            ax.text(0.5, 0.5, "t max must be larger than t min", ha="center", va="center", transform=ax.transAxes)
        if len(x):
            if self.connect_pts.isChecked():
                ax.plot(x, y, "-", color="0.6", lw=0.9, zorder=1)
            for xi, yi, ei, r in zip(x, y, dy, used):
                ax.errorbar([xi], [yi], [ei], fmt="o", ms=5, color=r["entry"].color, ecolor=r["entry"].color,
                            elinewidth=1, capsize=2, zorder=2)
                if self.label_pts.isChecked():
                    ax.annotate(str(r["run_number"]), (xi, yi), textcoords="offset points", xytext=(4, 4),
                                fontsize=7, color="0.3")
            if xkey == "run number":
                ax.ticklabel_format(axis="x", useOffset=False, style="plain")
        missing = len([r for r in self.rows if "error_msg" not in r]) - len(used)
        if missing > 0:
            ax.set_title(f"{missing} run(s) without {xkey} in the file are not plotted", fontsize=8, color="0.4")
        ax.set_xlabel(X_AXES[xkey])
        ax.set_ylabel(QUANTITIES[qkey])
        self.canvas.draw_idle()

    def fill_table(self):
        qkey = self.quantity.currentData()
        vk, ek = ("integral", "error") if qkey == "integral" else ("mean", "mean_error")
        self.table.setRowCount(len(self.rows))
        for i, r in enumerate(self.rows):
            fin = lambda v, f: (f % v) if np.isfinite(v) else ""
            ok = "error_msg" not in r
            note = r["error_msg"] if not ok else (f"modified: {r['overrides']}" if r["overrides"] else "")
            vals = [str(r["run_number"]), fin(r["temperature"], "%.3f"), fin(r["field"], "%.1f"), f"{r['alpha']:g}",
                    f"{r[vk]:.5g}" if ok else "", f"{r[ek]:.2g}" if ok else "", str(r["n_bins"]) if ok else "", note]
            for c, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(v)
                if not ok:
                    it.setForeground(Qt.GlobalColor.darkRed)
                self.table.setItem(i, c, it)
        self.table.resizeColumnsToContents()

    def export(self):
        if not any("error_msg" not in r for r in self.rows):
            self.viewer.status("nothing to export")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export integrated asymmetry",
                                                        "integrated_asymmetry.txt", "Text (*.txt *.dat)")
        if not path:
            return
        self.write(path)

    def write(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(format_integration_table(self.rows, self.settings()))
        self.viewer.status(f"integrated asymmetry of {len(self.rows)} run(s) written to {path}")
