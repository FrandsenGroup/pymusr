"""Histogram window: raw counts of one histogram with t0, good range and background, editable by dragging."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .core import T0_TOLERANCE, RunEntry, histogram_info, pair_info, rebin_counts
from .widgets import (Figure, FigureCanvasQTAgg, NavigationToolbar2QT, Qt, QtGui, QtWidgets, fit_to_screen,
                      toolbar_busy)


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
        if abs(t0 - cur) < T0_TOLERANCE:
            t0 = cur
        return dict(t0=t0, good=(self.good0.value(), self.good1.value()),
                    bkg=(self.bkg0.value(), self.bkg1.value()) if self.use_bkg.isChecked() else None)

    def _spin_changed(self, *_):
        if self.entry is None:
            return
        self._enable_bkg()
        v = self._values()
        t0_moved = abs(self.entry.run.hist(self.title).t0 - v["t0"]) > 1e-9
        try:
            self.entry.set_hist(self.title, **v)            # validates; nothing changes on error
        except ValueError as ex:
            self._message(str(ex))
            return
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
        c = h.counts
        x, y = rebin_counts(c, k)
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
        c = rebin_counts(h.counts[max(int(lo), 0):max(int(hi) + 1, 1)], self.dbin.value())[1]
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
        pi = pair_info(self.entry.run, self.title, self.viewer.forward(), self.viewer.backward())
        if pi["pair"] is None:
            return s
        f, b = pi["pair"]
        if pi["in_pair"]:
            rng = (f"t = {pi['t_range'][0]:.4f} to {pi['t_range'][1]:.3f} µs" if "t_range" in pi else
                   f"<span style='color:#d62728'>no usable bins ({pi['range_error']})</span>")
            s += (f"<br>Asymmetry pair f = {f}, b = {b} uses {rng} (the overlap of both good ranges). "
                  f"t0({pi['other']}) − t0({self.title}) = {pi['t0_diff']:+.2f} bins")
            if not pi["whole_bins"]:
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

