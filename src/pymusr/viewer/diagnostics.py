"""Environment report and self-test for the viewer: ``pymusr-view --check``.

The report lists the versions that matter (Python, OS, Qt binding and Qt, matplotlib, numpy, scipy, pymusr).
The self-test runs the viewer without showing a window (Qt "offscreen" platform) on a synthetic run and checks
the computations, both panels, the histogram window and a simulated mouse drag. When something stops
working after an update, its output says where; please include it in bug reports.
"""
from __future__ import annotations

import os
import platform
import sys
import traceback


def _version(module_name):
    try:
        mod = __import__(module_name)
        return getattr(mod, "__version__", "installed")
    except Exception as ex:  # noqa: BLE001 - report anything
        return f"not available ({type(ex).__name__}: {ex})"


def shadowing_warnings():
    """Packages imported from outside the active environment (the per-user site-packages folder, or PYTHONPATH).
    Python searches these *before* the environment's own packages, so an old install there (for example
    PyQt5 or matplotlib left by another program) silently replaces the versions installed for pymusr."""
    import site
    import sysconfig
    env_dirs = {os.path.normcase(os.path.abspath(sysconfig.get_paths()[k])) for k in ("purelib", "platlib")}
    user = os.path.normcase(os.path.abspath(site.getusersitepackages())) if site.ENABLE_USER_SITE else None
    out = []
    for name in ("numpy", "scipy", "matplotlib", "PySide6", "PyQt6", "PySide2", "PyQt5", "PIL"):
        f = getattr(sys.modules.get(name), "__file__", None)
        if not f:
            continue
        where = os.path.normcase(os.path.abspath(f))
        if user and where.startswith(user + os.sep):
            out.append(f"{name} is loaded from the per-user folder {user}, not from this environment")
        elif not any(where.startswith(d + os.sep) for d in env_dirs):
            out.append(f"{name} is loaded from {os.path.dirname(f)}, outside this environment (PYTHONPATH?)")
    if out:
        out.append("Packages there take precedence over the environment's own. Fix: set the environment variable "
                   "PYTHONNOUSERSITE=1 (and clear PYTHONPATH), or remove the old packages with "
                   "'python -m pip uninstall <name>' run from a Python without this environment.")
    return out


def conda_qt_conflict(prefix=None, base_prefix=None, platform_name=None):
    """Message if this is a venv made from a conda Python whose environment has conda's own Qt, else None.

    Such a conda Python also loads DLLs from its environment's Library/bin, so pip's PySide6 or PyQt6 in the
    venv picks up conda's Qt libraries and fails with "DLL load failed ... procedure could not be found"."""
    prefix = sys.prefix if prefix is None else prefix
    base_prefix = sys.base_prefix if base_prefix is None else base_prefix
    platform_name = os.name if platform_name is None else platform_name
    if platform_name != "nt" or os.path.normcase(prefix) == os.path.normcase(base_prefix):
        return None
    qt = os.path.join(base_prefix, "Library", "bin", "Qt6Core.dll")
    if not os.path.exists(qt):
        return None
    return (f"This is a venv made from the conda Python in {base_prefix}, whose environment has conda's own Qt "
            f"({qt}). Windows loads those libraries instead of the ones that come with pip's PySide6/PyQt6, "
            "so Qt fails to load. Fix: use a conda environment instead of a venv:\n"
            "    conda create -n pymusr python=3.12\n    conda activate pymusr\n    pip install \"pymusr[gui]\"\n"
            "or make the venv from a Python without Qt (for example from python.org).")


def qt_import_hint(err, platform_name=None) -> str:
    """Advice for a failed Qt import (empty if there is nothing specific to say)."""
    conflict = conda_qt_conflict()
    if conflict:
        return conflict
    if (os.name if platform_name is None else platform_name) == "nt" and "DLL load failed" in str(err):
        return ("'DLL load failed' means Qt's libraries were found but could not be loaded, usually because "
                "another program's Qt DLLs (on PATH, or of a conda environment) were loaded instead. Install "
                "pymusr in a fresh conda environment or venv, and check PATH for other Qt installations.")
    return ""


def environment_report() -> str:
    import pymusr
    lines = [
        f"pymusr      {pymusr.__version__}  ({os.path.dirname(pymusr.__file__)})",
        f"Python      {platform.python_version()} ({platform.python_implementation()})  {sys.executable}",
        f"OS          {platform.platform()}  [{platform.machine()}]",
        f"numpy       {_version('numpy')}",
        f"scipy       {_version('scipy')}",
        f"matplotlib  {_version('matplotlib')}",
    ]
    for b in ("PySide6", "PyQt6", "PySide2", "PyQt5"):
        v = _version(b)
        if not v.startswith("not available"):
            if b.startswith("PyQt"):
                try:
                    v = __import__(f"{b}.QtCore", fromlist=["PYQT_VERSION_STR"]).PYQT_VERSION_STR
                except Exception:  # noqa: BLE001
                    pass
            lines.append(f"{b:<11} {v}")
    try:
        from matplotlib.backends.qt_compat import QT_API, QtCore
        lines.append(f"Qt in use   {QT_API}, Qt {QtCore.qVersion()}")
    except Exception as ex:  # noqa: BLE001
        lines.append(f"Qt in use   none ({type(ex).__name__}: {ex})")
        hint = qt_import_hint(ex)
        if hint:
            lines.append("WARNING     " + hint.replace("\n", "\n            "))
    for k in ("QT_API", "QT_QPA_PLATFORM", "MPLBACKEND", "PYTHONPATH", "PYTHONNOUSERSITE"):
        if os.environ.get(k):
            lines.append(f"env {k} = {os.environ[k]}")
    lines += [f"WARNING     {w}" for w in shadowing_warnings()]
    return "\n".join(lines)


def self_test(verbose: bool = True):
    """Run the checks; returns a list of (name, ok, detail). Must run before any QApplication exists, or in
    a process where the offscreen platform was selected (``run_check`` takes care of it)."""
    import numpy as np
    results = []

    def step(name, fn):
        try:
            detail = fn() or ""
            results.append((name, True, detail))
        except Exception:  # noqa: BLE001
            results.append((name, False, traceback.format_exc(limit=6)))
        if verbose:
            ok, detail = results[-1][1], results[-1][2]
            print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f": {detail}" if ok and detail else ""))
            if not ok:
                print("      " + detail.strip().replace("\n", "\n      "))
        return results[-1][1]

    from .core import binned_asymmetry, demo_run, fourier_spectrum
    run = demo_run()

    def core():
        s = binned_asymmetry(run, 5.0, 0.0, 4.0)
        f, amp = fourier_spectrum(s.t, s.a, apodization="gaussian", tau=2.0)
        peak = f[np.argmax(amp)]
        assert abs(peak - 5.0) < 0.3, f"Fourier peak at {peak:.2f} MHz, expected 5"
        return f"asymmetry and Fourier spectrum (peak {peak:.2f} MHz)"
    step("computations", core)

    state = {}

    def qt():
        from . import app as A
        state["A"] = A
        state["app"] = A.QtWidgets.QApplication.instance() or A.QtWidgets.QApplication([])
        return f"{A.QtCore.qVersion()} via {__import__('matplotlib.backends.qt_compat', fromlist=['QT_API']).QT_API}"
    if not step("Qt binding and application", qt):
        return results
    A = state["A"]

    def window():
        w = A.ViewerWindow(remember=False)
        e, = w.add_runs([run])
        for p in w.panels:
            p.redraw()
        assert all(len(p.last) == 1 for p in w.panels), "panels did not draw the run"
        f, amp = w.panels[0].last[0]["f"], w.panels[0].last[0]["amp"]
        assert abs(f[np.argmax(amp)] - 5.0) < 0.3
        state["w"], state["e"] = w, e
        return "both panels drawn"
    if not step("viewer window", window):
        return results
    w, e = state["w"], state["e"]

    def histograms():
        from matplotlib.backend_bases import MouseEvent
        w.open_histograms(0)
        H = w.hist_win
        H.resize(1000, 700)
        H.zoom("t0")
        state["app"].processEvents()
        c = H.canvas
        ylo, yhi = H.ax.get_ylim()
        yd = np.sqrt(ylo * yhi) if H.ax.get_yscale() == "log" else 0.5 * (ylo + yhi)

        def ev(name, xd):
            x, y = H.ax.transData.transform((xd, yd))
            c.callbacks.process(name, MouseEvent(name, c, x, y, button=1))
        t0 = H.t0.value()
        ev("button_press_event", t0)
        ev("motion_notify_event", t0 + 3)
        ev("button_release_event", t0 + 3.2)
        assert e.overrides.get("Back", {}).get("t0") == t0 + 3, f"drag did not move t0 ({e.overrides})"
        w.panels[0].redraw()
        H._reset(True)
        assert not e.overrides
        H.close()
        return "markers drawn, mouse drag moved t0, reset"
    step("histogram window", histograms)

    def integration():
        w.open_integration(w.panels[0])
        W = w.integ_win
        W.recompute()
        assert len(W.rows) == 1 and "error_msg" not in W.rows[0], W.rows
        assert len(W.fig.axes[0].containers) == 1, "no point plotted"
        W.close()
        return f"integrated asymmetry plotted ({W.rows[0]['integral']:.4f} us)"
    step("integrated asymmetry window", integration)
    w.close()
    return results


def run_check() -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")      # no window is shown
    print("pymusr viewer check\n" + "-" * 60)
    print(environment_report())
    print("-" * 60 + "\nself-test:")
    results = self_test()
    failed = [r for r in results if not r[1]]
    print("-" * 60)
    if failed:
        print(f"FAILED: {', '.join(r[0] for r in failed)}. Please send this output with a bug report.")
        return 1
    print("all checks passed")
    return 0
