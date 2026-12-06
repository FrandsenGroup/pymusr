"""Interactive asymmetry / Fourier viewer (Qt + matplotlib), in the spirit of the BEAMS plotting panel.

Main window: the run list and the histogram-pair selector on the left, two independent plot panels
(:mod:`.panels`), the histogram window (:mod:`.histograms`) and the integrated-asymmetry window
(:mod:`.integration`). alpha is 1 (raw asymmetry) unless set per run in the run table. Everything that is
not about widgets (the runs and the user's choices, computations, file formats) is in :mod:`.core`.

Start with ``pymusr-view [files...]`` or ``python -m pymusr.viewer [files...]``.
Requires a Qt binding for Python (PySide6 or PyQt6) and matplotlib.
"""
from __future__ import annotations

import os
import sys
import traceback
from typing import List, Optional

import numpy as np

from .core import RunEntry, auto_pair, expand_paths, find_run_files, parse_run_numbers
from .histograms import HistogramWindow
from .integration import IntegrationWindow
from .panels import PlotPanel
from .widgets import COLORS, Qt, QtCore, QtGui, QtWidgets, fit_to_screen, toolbar_busy  # noqa: F401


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
        self.table.itemSelectionChanged.connect(self._selection_changed)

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
        self.integ_win: Optional[IntegrationWindow] = None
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
        tools = self.menuBar().addMenu("&Analysis")
        act = tools.addAction("Histograms… (t0, background, range)")
        act.setShortcut(QtGui.QKeySequence("Ctrl+H"))
        act.triggered.connect(lambda: self.open_histograms())
        for i, p in enumerate(self.panels):
            act = tools.addAction(f"Integrated asymmetry, {('left', 'right')[i]} panel window…")
            act.setShortcut(QtGui.QKeySequence(f"Ctrl+Shift+{i + 1}"))
            act.triggered.connect(lambda _=False, p_=p: self.open_integration(p_))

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
        for w in (self.hist_win, self.integ_win):
            if w is not None:
                w.close()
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
        auto = auto_pair(self.entries)
        f, b = self.forward() or (auto and auto[0]), self.backward() or (auto and auto[1])
        if not (f and b):
            self.status("choose the histograms first")
            return
        for c, v in ((self.fwd, b), (self.bwd, f)):
            c.blockSignals(True)
            c.setCurrentText(v)
            c.blockSignals(False)
        self._pair_changed()

    def pair_text(self) -> str:
        auto = auto_pair(self.entries)
        f = self.forward() or (auto[0] if auto else "?")
        b = self.backward() or (auto[1] if auto else "?")
        return f"f = {f}, b = {b}"

    def _update_pair_label(self):
        auto = auto_pair(self.entries)
        f = self.forward() or (auto[0] if auto else "?")
        b = self.backward() or (auto[1] if auto else "?")
        self.pair_lab.setText(f"in use: f = {f}, b = {b}" + ("   (auto: TRIUMF default pair)" if
                                                               self.forward() is None and self.backward() is None and auto else ""))

    def redraw_all(self, *_):
        for p in self.panels:
            p.schedule()

    # ------------------------------------------------------------------------------------- loading
    def load_files(self, files):
        paths = expand_paths(files)
        bad = []
        for p in paths:
            if any(os.path.abspath(e.path) == os.path.abspath(p) for e in self.entries):
                continue
            try:
                e = RunEntry(p, COLORS[self._n_loaded % len(COLORS)])
            except Exception as ex:
                bad.append(f"{os.path.basename(p)}: {ex}")
                continue
            self.entries.append(e)
            self._n_loaded += 1
            self.folder = os.path.dirname(os.path.abspath(p))
        if paths:
            self.folder_edit.setText(self.folder)
        self.runs_changed()
        if bad:
            self.status("could not read: " + "; ".join(bad))
        elif paths:
            self.status(f"{len(self.entries)} runs loaded")

    def add_runs(self, runs, alphas=None):
        """Add runs that are already in memory (``pymusr.Run`` objects, e.g. from a script or
        ``core.demo_run``); returns their entries."""
        new = []
        for i, run in enumerate(runs):
            e = RunEntry.from_run(run, COLORS[self._n_loaded % len(COLORS)])
            if alphas is not None:
                e.set_alpha(alphas[i])
            self.entries.append(e)
            self._n_loaded += 1
            new.append(e)
        self.runs_changed()
        return new

    def runs_changed(self):
        """Refresh everything that depends on the list of runs."""
        self._refresh_hist_choices()
        self._refresh_limits()
        self.rebuild_table()
        self.redraw_all()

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
        auto = auto_pair(self.entries)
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
                e.set_alpha(item.text())
            except ValueError:
                self.status("α must be a positive number below 100")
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

    def open_integration(self, panel):
        """Integrated asymmetry over the window and bin width of ``panel``."""
        if self.integ_win is None:
            self.integ_win = IntegrationWindow(self)
        self.integ_win.show_for(panel)

    def panel_redrawn(self, panel):
        """Called after a panel redraws (its settings, the runs, alpha or histogram settings changed)."""
        if self.integ_win is not None and self.integ_win.isVisible() and self.integ_win.panel is panel:
            self.integ_win.schedule()

    def _selection_changed(self):
        if self.integ_win is not None and self.integ_win.isVisible():
            self.integ_win.schedule()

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
                self.entries[r].set_alpha(v)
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
