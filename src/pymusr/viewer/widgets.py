"""Qt set-up and small reusable widgets for the viewer (no muSR logic here).

Qt is reached through matplotlib's ``qt_compat`` layer, so PySide6 and PyQt6 both work (``QT_API`` selects
one). Only public Qt and matplotlib APIs are used.
"""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("QtAgg")
from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets  # noqa: E402,F401
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT  # noqa: E402,F401
from matplotlib.figure import Figure  # noqa: E402,F401

Signal = getattr(QtCore, "Signal", None) or getattr(QtCore, "pyqtSignal")
Qt = QtCore.Qt
COLORS = matplotlib.colormaps["tab10"].colors + matplotlib.colormaps["Dark2"].colors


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


def spin_box(vmin, vmax, value, decimals=3, step=0.01, suffix="", special=None):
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

