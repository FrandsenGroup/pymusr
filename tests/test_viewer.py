"""Tests for the interactive viewer: the Qt-free computations, and a headless smoke test of the GUI."""
import os

import numpy as np
import pytest

import pymusr as pm
from pymusr import with_histogram_settings as apply_overrides
from pymusr.viewer.core import (binned_asymmetry, demo_run, find_run_files, fourier_spectrum,
                                histogram_info, parse_run_numbers)


def _synthetic_run(a0=0.2, nu=5.0, lam=0.3, n0=2.0e4, ns=0.78125, nb=12000, seed=1, alpha=1.0):
    return demo_run(seed=seed, a0=a0, nu=nu, lam=lam, n0=n0, ns_per_bin=ns, n_bins=nb, alpha=alpha)


def test_binned_asymmetry_matches_build_asymmetry():
    run = _synthetic_run()
    s = binned_asymmetry(run, 10.0, 0.0, 4.0)
    raw = pm.build_asymmetry(run, bin_ns=10.0, t_min=0.0, t_max=4.0)
    assert np.allclose(s.a, raw.a) and np.allclose(s.da, raw.da)
    assert abs(s.bin_ns - 13 * 0.78125) < 1e-9          # rounded to a whole number of raw bins


def test_alpha_correction_recovers_signal():
    run = _synthetic_run(alpha=0.9, n0=2e5)
    raw = binned_asymmetry(run, 20.0, 0.0, 2.0)
    cor = binned_asymmetry(run, 20.0, 0.0, 2.0, alpha=0.9)
    a, da = pm.alpha_correct(raw.a, 0.9, raw.da)
    assert np.allclose(cor.a, a) and np.allclose(cor.da, da)
    assert abs(np.mean(cor.a)) < 0.01 < abs(np.mean(raw.a))    # alpha = 0.9 shifts the raw baseline


@pytest.mark.parametrize("apod", ["none", "gaussian", "exponential"])
def test_fourier_peak_position_and_height(apod):
    t = np.arange(0.0, 8.0, 0.01)
    a = 0.1 * np.cos(2 * np.pi * 3.0 * t)
    f, amp = fourier_spectrum(t, a, apodization=apod, tau=2.0)
    k = np.argmax(amp)
    assert abs(f[k] - 3.0) < 0.05
    assert abs(amp[k] - 0.1) < 0.01                       # normalised to the line amplitude


def test_fourier_window_gaps_and_bin_independence():
    t = np.arange(0.0, 4.0, 0.005)
    a = 0.05 * np.cos(2 * np.pi * 12.0 * t)
    f1, s1 = fourier_spectrum(t, a, apodization="none", t_min=0.5, t_max=3.5)
    keep = np.ones_like(t, bool)
    keep[::17] = False                                    # missing bins (e.g. zero counts)
    f2, s2 = fourier_spectrum(t[keep], a[keep], apodization="none", t_min=0.5, t_max=3.5)
    f3, s3 = fourier_spectrum(t[::4], a[::4], apodization="none", t_min=0.5, t_max=3.5)
    for f, s in ((f1, s1), (f2, s2), (f3, s3)):
        assert abs(f[np.argmax(s)] - 12.0) < 0.1 and abs(s.max() - 0.05) < 0.006


def test_parse_run_numbers_and_find_files(tmp_path):
    assert parse_run_numbers("12303, 12310-12312 12320;12321") == [12303, 12310, 12311, 12312, 12320, 12321]
    assert parse_run_numbers("12:10") == [10, 11, 12]
    with pytest.raises(ValueError):
        parse_run_numbers("12303, abc")
    for n in ("012303.msr", "012310.msr", "012310.txt", "notes.msr"):
        (tmp_path / n).write_text("")
    found = find_run_files(str(tmp_path), [12303, 12310, 12399])
    assert sorted(found) == [12303, 12310]
    assert found[12310].endswith("012310.msr")


def test_apply_overrides_matches_explicit_arguments():
    run = _synthetic_run()
    ov = {"Back": {"t0": 102.0, "bkg": (10, 80)}, "Forw": {"bkg": (10, 80)}}
    mod = apply_overrides(run, ov)
    assert run.hist("Back").t0 == 100.0 and mod.hist("Back").t0 == 102.0      # original untouched
    a = pm.build_asymmetry(mod, bin_ns=10.0)
    b = pm.build_asymmetry(run, bin_ns=10.0, t0=[102.0, 100.0], bkg_range=[[10, 80], [10, 80]])
    assert np.allclose(a.t, b.t) and np.allclose(a.a, b.a) and np.allclose(a.da, b.da)
    # a shorter good range shortens the asymmetry; bkg=None switches background subtraction off
    short = pm.build_asymmetry(apply_overrides(run, {"Back": {"good": (101, 5000)}}), bin_ns=10.0)
    assert short.t[-1] < 5000 * 0.78125e-3 - 100 * 0.78125e-3 + 0.011
    nob = apply_overrides(run, {"Back": {"bkg": None}, "Forw": {"bkg": None}})
    assert pm.build_asymmetry(nob, bin_ns=10.0).meta["bkg"] == (0.0, 0.0)
    with pytest.raises(KeyError):
        apply_overrides(run, {"Back": {"t_zero": 1}})


def test_background_level_and_histogram_info():
    run = _synthetic_run()
    mean, var, used = pm.background_level(run.hist("Back").counts, (5, 90), 0.78125, rf_period_ns=43.37)
    assert used == (5, 5 + int(round(1 * 43.37 / 0.78125)) - 1)               # one whole RF period
    assert abs(mean - 5.0) < 1.0 and var > 0
    assert pm.background_level(run.hist("Back").counts, None, 0.78125) == (0.0, 0.0, None)
    info = histogram_info(run, "Back", rf_period_ns=None)
    assert info["bkg_used"] == (5, 90) and abs(info["bkg_mean"] - 5.0) < 0.6
    assert abs(info["good_us"][0] - 0.00078125) < 1e-9
    assert pm.build_asymmetry(run, bin_ns=10.0, rf_period_ns=None).meta["bkg"][0] == pytest.approx(info["bkg_mean"])


def test_gui_smoke(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("matplotlib")
    try:
        from pymusr.viewer import app as A
    except ImportError as e:   # no Qt binding installed
        pytest.skip(f"Qt not available: {e}")
    qapp = A.QtWidgets.QApplication.instance() or A.QtWidgets.QApplication([])
    w = A.ViewerWindow()
    # inject synthetic runs instead of files
    for i, alpha in enumerate((1.0, 0.95)):
        r = _synthetic_run(seed=i)
        r.run_number = i + 1
        e = A.RunEntry.from_run(r, A.COLORS[i])
        e.alpha = alpha
        w.entries.append(e)
    w._refresh_hist_choices()
    w._refresh_limits()
    w.rebuild_table()
    left, right = w.panels
    left.tmin.setValue(0.0)
    left.tmax.setValue(2.0)
    left.bin.setValue(5.0)
    left.offset.setValue(0.1)
    left.foffset.setValue(0.02)
    for p in w.panels:
        p.redraw()
    assert len(left.last) == 2 and len(right.last) == 2
    f, amp = left.last[0]["f"], left.last[0]["amp"]
    assert abs(f[np.argmax(amp)] - 5.0) < 0.3
    # time axis carries the vertical offset; the exported data do not
    lines = left.fig.axes[1].get_lines()
    assert np.allclose(lines[0].get_ydata(), left.last[0]["amp"])
    assert np.allclose(lines[1].get_ydata(), left.last[1]["amp"] + 0.02)
    # unchecking a run removes it from both panels
    w.table.item(1, 0).setCheckState(A.Qt.CheckState.Unchecked)
    for p in w.panels:
        p.redraw()
    assert len(left.last) == 1 and len(right.last) == 1
    # the slider and the text field stay in sync
    left.bin.slider.setValue(left.bin.slider.maximum())
    assert abs(left.bin.value() - 2000.0) < 1e-6
    left.bin.setValue(5.0)
    w.table.item(1, 0).setCheckState(A.Qt.CheckState.Checked)

    # histogram window: a marker move is stored as an override and changes the asymmetry
    w.table.selectRow(0)
    w.open_histograms()
    H = w.hist_win
    assert H.entry is w.entries[0] and H.title == "Back"
    left.redraw()
    a0 = left.last[0]["a"].copy()
    H.set_marker("t0", 103.4)                                  # snaps to a whole bin
    assert w.entries[0].overrides == {"Back": {"t0": 103.0}}
    assert w.table.item(0, 2).text() == "1*"
    left.redraw()
    assert not np.allclose(left.last[0]["a"][:20], a0[:20])
    # editing another setting does not nudge t0 below display precision
    w.entries[0].reset()
    w.entries[0].run_file.histograms[0].t0 = 100.004
    w.entries[0].reset()
    H._load_values()
    H.bkg1.setValue(80)
    assert w.entries[0].overrides == {"Back": {"bkg": (5, 80)}}
    # good range end moves the end of the asymmetry
    H.good1.setValue(3000)
    left.redraw(); right.redraw()
    assert right.last[0]["t"][-1] < (3000 - 100) * 0.78125e-3 + 0.01
    # copy to all runs, then reset
    H._copy(True)
    assert w.entries[1].overrides["Back"]["good"] == (101, 3000)
    # bin-range zoom fields, y-scale selector, and the fields following other zooms
    H.xlo.setValue(50)
    H.xhi.setValue(400)
    assert tuple(np.round(H.ax.get_xlim(), 1)) == (49.5, 400.5)
    H.yscale.setCurrentText("linear")
    assert H.ax.get_yscale() == "linear" and H.ax.get_ylim()[0] == 0
    H.yscale.setCurrentText("log")
    assert H.ax.get_yscale() == "log"
    H.ax.set_xlim(200, 900)                                    # e.g. the toolbar magnifier
    assert (H.xlo.value(), H.xhi.value()) == (200, 900)
    H._reset(True)
    assert w.entries[0].overrides == {}
    left.redraw()
    assert np.allclose(left.last[0]["a"], a0)  # a 0.004-bin t0 change leaves the binned counts identical
    H.close()
    # histogram pair: swapping f and b inverts the raw asymmetry
    left.redraw()
    a_fb = left.last[0]["a"].copy()
    w._swap_pair()
    assert (w.forward(), w.backward()) == ("Forw", "Back")
    left.redraw()
    assert np.allclose(left.last[0]["a"], -a_fb)
    w.close()


def test_gui_layout_view_menu_and_memory(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from pymusr.viewer import app as A
    except ImportError as e:
        pytest.skip(f"Qt not available: {e}")
    qapp = A.QtWidgets.QApplication.instance() or A.QtWidgets.QApplication([])
    A.ViewerWindow.SETTINGS_FILE = str(tmp_path / "viewer.ini")      # never touch the user's settings
    try:
        w = A.ViewerWindow(remember=True)
        w.show()
        qapp.processEvents()
        # the window fits the screen it opens on (maximised, run list hidden, if the screen is small)
        g = w.screen().availableGeometry()
        assert w.frameGeometry().width() <= g.width() + 20 and w.frameGeometry().height() <= g.height() + 40
        w.act_runs.setChecked(True)
        w.act_left.setChecked(False)
        assert not w.panels[0].isVisible() and w.panels[1].isVisible()
        w.act_right.setChecked(False)                                  # the last panel cannot be hidden
        assert w.panels[1].isVisible() and w.act_right.isChecked()
        w.act_runs.setChecked(False)                                   # smallest layout: one panel only
        w.setWindowState(A.Qt.WindowState.WindowNoState)
        w.layout().activate()
        need = w.minimumSizeHint()
        if need.width() + 20 > g.width() or need.height() + 20 > g.height():
            pytest.skip("test screen too small for the layout with the fonts available here")
        target = (need.width() + 20, need.height() + 20)
        w.resize(*target)
        qapp.processEvents()
        w.close()
        w2 = A.ViewerWindow(remember=True)                             # layout restored from the settings file
        assert not w2.act_left.isChecked() and not w2.act_runs.isChecked() and w2.act_right.isChecked()
        assert (w2.width(), w2.height()) == target
        w2.fit_layout()                                                # Ctrl+0 shows both panels again
        assert w2.act_left.isChecked() and w2.act_right.isChecked()
        w2.close()
    finally:
        A.ViewerWindow.SETTINGS_FILE = None


def test_toolbar_busy_accepts_string_and_enum_modes():
    pytest.importorskip("matplotlib")
    try:
        from pymusr.viewer.app import toolbar_busy
    except ImportError as e:
        pytest.skip(f"Qt not available: {e}")
    import enum

    class Mode(str, enum.Enum):          # as in matplotlib >= 3.3
        NONE = ""
        ZOOM = "zoom rect"

    class TB:
        def __init__(self, mode):
            self.mode = mode
    assert not toolbar_busy(TB(""))                  # older matplotlib: plain strings
    assert toolbar_busy(TB("zoom rect"))
    assert not toolbar_busy(TB(Mode.NONE))
    assert toolbar_busy(TB(Mode.ZOOM))
    assert not toolbar_busy(object())                # no mode attribute at all


def test_self_check_passes():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        import pymusr.viewer.app  # noqa: F401
    except ImportError as e:
        pytest.skip(f"Qt not available: {e}")
    from pymusr.viewer import diagnostics
    results = diagnostics.self_test(verbose=False)
    assert [r[0] for r in results] == ["computations", "Qt binding and application", "viewer window",
                                       "histogram window", "integrated asymmetry window"]
    assert all(ok for _, ok, _ in results), [r for r in results if not r[1]]
    assert "Python" in diagnostics.environment_report()


def test_command_line_version_and_missing_qt(monkeypatch, capsys):
    import sys
    from pymusr import viewer
    assert viewer.main(["--version"]) == 0
    assert "matplotlib" in capsys.readouterr().out
    # simulate a missing/broken Qt binding: hide the module from both the import system and the package
    monkeypatch.setitem(sys.modules, "pymusr.viewer.app", None)
    monkeypatch.delattr(viewer, "app", raising=False)
    with pytest.raises(ImportError):
        from pymusr.viewer import app  # noqa: F401
    assert viewer.main([]) == 1
    assert 'pip install "pymusr[gui]"' in capsys.readouterr().err


def test_shadowing_warnings_flags_packages_outside_the_environment(monkeypatch, tmp_path):
    import sys
    import types
    from pymusr.viewer import diagnostics
    assert isinstance(diagnostics.shadowing_warnings(), list)
    fake = types.ModuleType("PyQt5")
    fake.__file__ = str(tmp_path / "PyQt5" / "__init__.py")
    monkeypatch.setitem(sys.modules, "PyQt5", fake)
    w = diagnostics.shadowing_warnings()
    assert any(s.startswith("PyQt5 is loaded from") for s in w)
    assert "PYTHONNOUSERSITE" in w[-1]


def test_conda_qt_conflict_detection(monkeypatch, tmp_path, capsys):
    import sys
    from pymusr import viewer
    from pymusr.viewer import diagnostics
    base, venv = tmp_path / "conda_env", tmp_path / "venv"
    (base / "Library" / "bin").mkdir(parents=True)
    venv.mkdir()
    f = diagnostics.conda_qt_conflict
    assert f(str(venv), str(base), "nt") is None                     # base has no Qt
    (base / "Library" / "bin" / "Qt6Core.dll").write_bytes(b"")
    msg = f(str(venv), str(base), "nt")
    assert msg and "conda create -n pymusr" in msg and str(base) in msg
    assert f(str(base), str(base), "nt") is None                     # the conda env itself, not a venv
    assert f(str(venv), str(base), "posix") is None                  # Windows only
    # the hint reaches the user when the viewer cannot load Qt
    monkeypatch.setattr(diagnostics, "conda_qt_conflict", lambda: "CONFLICT-HINT")
    assert diagnostics.qt_import_hint(ImportError("x")) == "CONFLICT-HINT"
    monkeypatch.setitem(sys.modules, "pymusr.viewer.app", None)
    monkeypatch.delattr(viewer, "app", raising=False)
    assert viewer.main([]) == 1
    assert "CONFLICT-HINT" in capsys.readouterr().err
    monkeypatch.setattr(diagnostics, "conda_qt_conflict", lambda: None)
    assert "DLL" in diagnostics.qt_import_hint(ImportError("DLL load failed while importing QtCore"), "nt")
    assert diagnostics.qt_import_hint(ImportError("DLL load failed"), "posix") == ""
    assert diagnostics.qt_import_hint(ImportError("No module named 'PySide6'"), "nt") == ""


# ------------------------------------------------------------------------------ integrated asymmetry
def test_integrate_asymmetry_constant_signal_and_window():
    t = np.arange(0.005, 2.0, 0.01)
    a = np.full_like(t, 0.2)
    da = np.full_like(t, 0.01)
    r = pm.integrate_asymmetry(t, a, da, 0.01, t_min=0.5, t_max=1.5)
    assert r.n_bins == 100 and abs(r.span - 1.0) < 1e-9
    assert abs(r.integral - 0.2) < 1e-12 and abs(r.mean - 0.2) < 1e-12
    assert abs(r.error - 0.01 * 0.01 * np.sqrt(100)) < 1e-12 and abs(r.mean_error - r.error) < 1e-12
    a[10] = np.nan                                         # non-finite bins are skipped
    assert pm.integrate_asymmetry(t, a, da, 0.01).n_bins == len(t) - 1
    with pytest.raises(ValueError):
        pm.integrate_asymmetry(t, a, da, 0.01, t_min=5.0, t_max=6.0)


def test_integrated_asymmetry_scan_recovers_amplitude_and_alpha():
    runs = [demo_run(seed=i, a0=a0, nu=0.0, lam=0.0, n0=2e5, run_number=10 + i, temperature=T, alpha=0.9)
            for i, (a0, T) in enumerate([(0.20, 3.0), (0.10, 5.0), (0.05, 8.0)])]
    rows = pm.integrated_asymmetry_scan(runs, 50.0, 0.1, 4.0, alpha={10: 0.9, 11: 0.9, 12: 0.9})
    for r, a0 in zip(rows, (0.20, 0.10, 0.05)):
        assert abs(r["mean"] - a0) < 4 * r["mean_error"] + 2e-3, (r["mean"], a0)
        assert abs(r["integral"] - r["mean"] * r["span"]) < 1e-12
        assert r["temperature"] in (3.0, 5.0, 8.0) and r["alpha"] == 0.9
    raw = pm.integrated_asymmetry_scan(runs[:1], 50.0, 0.1, 4.0)          # alpha = 1: raw asymmetry is off
    assert abs(raw[0]["mean"] - 0.2) > 0.03
    bad = pm.integrated_asymmetry_scan(runs[:1], 50.0, 20.0, 30.0)         # beyond the data: reported, not raised
    assert "error_msg" in bad[0]


def test_integration_table_roundtrip_and_overrides(tmp_path):
    from pymusr.viewer.core import RunEntry, format_integration_table, integrate_entries, integration_xy
    es = [RunEntry.from_run(demo_run(seed=i, run_number=20 + i, temperature=T, field=B))
          for i, (T, B) in enumerate([(9.0, 0.0), (2.0, 100.0), (5.0, 50.0)])]
    es[0].set_hist("Back", good=(101, 6000))
    rows = integrate_entries(es, 20.0, 0.0, 3.0)
    x, y, dy, used = integration_xy(rows, "temperature", "integral")
    assert list(x) == [2.0, 5.0, 9.0] and [r["run_number"] for r in used] == [21, 22, 20]
    xb = integration_xy(rows, "field", "mean")[0]
    assert list(xb) == [0.0, 50.0, 100.0]
    assert list(integration_xy(rows, "run number")[0]) == [20, 21, 22]
    text = format_integration_table(rows, dict(window_us="0 to 3", pair="f = Back, b = Forw"))
    p = tmp_path / "int.txt"
    p.write_text(text, encoding="utf-8")
    d = np.loadtxt(p, ndmin=2)
    assert d.shape == (3, 13) and list(d[:, 0]) == [20, 21, 22]
    assert np.allclose(d[:, 6], [r["integral"] for r in rows], rtol=1e-5)
    assert list(d[:, 12]) == [1, 0, 0]
    assert "# window_us = 0 to 3" in text and "run 20 histogram settings changed" in text


# ------------------------------------------------------------------------------ settings and the model
def test_histogram_settings_are_validated_and_the_entry_is_unchanged_on_error():
    from pymusr.viewer.core import RunEntry
    run = demo_run()
    with pytest.raises(ValueError):
        pm.with_histogram_settings(run, {"Back": {"good": (500, 100)}})
    with pytest.raises(ValueError):
        pm.with_histogram_settings(run, {"Back": {"t0": 1e6}})
    with pytest.raises(KeyError):
        pm.with_histogram_settings(run, {"Left": {"t0": 100}})
    e = RunEntry.from_run(run)
    e.set_hist("Back", t0=102.0)
    with pytest.raises(ValueError):
        e.set_hist("Back", bkg=(50, 20 ** 6))
    assert e.overrides == {"Back": {"t0": 102.0}} and e.run.hist("Back").t0 == 102.0
    e.set_hist("Back", t0=100.001)                          # equal to the file value: override removed
    assert not e.modified and e.run is not None


def test_pair_helpers():
    from pymusr.viewer.core import pair_info, rebin_counts
    run = demo_run()
    assert pm.default_pair(["forw", "BACK"]) == ("Back", "Forw") and pm.default_pair(["L", "R"]) is None
    assert pm.histogram_pair(run, forward="Forw") == ("Forw", "Back")      # a given title is kept and
    assert pm.histogram_pair(run, backward="Back") == ("Forw", "Back")     # completed from the default pair
    assert pm.histogram_pair(run, forward="Back") == ("Back", "Forw")
    pi = pair_info(run, "Back")
    assert pi["pair"] == ("Back", "Forw") and pi["in_pair"] and pi["other"] == "Forw"
    assert pi["t0_diff"] == 0.0 and pi["whole_bins"] and pi["t_range"][0] > 0
    x, y = rebin_counts(np.arange(10), 3)
    assert list(x) == [1.0, 4.0, 7.0] and list(y) == [3.0, 12.0, 21.0]


# ------------------------------------------------------------------------------ layering
def test_core_does_not_import_a_gui():
    import subprocess
    import sys
    code = ("import sys, pymusr.viewer.core, pymusr.viewer;"
            "bad=[m for m in ('matplotlib','PySide6','PyQt6','PyQt5','PySide2') if m in sys.modules];"
            "print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_gui_modules_reach_the_library_only_through_core():
    """The Qt modules may import the viewer's core and each other, never pymusr's analysis modules directly:
    analysis stays testable without a GUI and every number shown has one implementation."""
    import ast
    import pymusr.viewer as V
    folder = os.path.dirname(V.__file__)
    for name in ("widgets", "panels", "histograms", "integration", "app"):
        tree = ast.parse(open(os.path.join(folder, name + ".py"), encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level >= 2:
                raise AssertionError(f"viewer/{name}.py imports from the library: from {'.' * node.level}"
                                     f"{node.module or ''}")
            if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").startswith("pymusr"):
                raise AssertionError(f"viewer/{name}.py imports {node.module}")


def test_gui_integration_window(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("matplotlib")
    try:
        from pymusr.viewer import app as A
    except ImportError as e:
        pytest.skip(f"Qt not available: {e}")
    qapp = A.QtWidgets.QApplication.instance() or A.QtWidgets.QApplication([])
    w = A.ViewerWindow()
    for i, (a0, T) in enumerate([(0.2, 2.0), (0.1, 6.0), (0.05, 4.0)]):
        e = A.RunEntry.from_run(demo_run(seed=i, a0=a0, nu=0.0, lam=0.0, run_number=30 + i, temperature=T),
                                A.COLORS[i])
        w.entries.append(e)
    w._refresh_hist_choices()
    w._refresh_limits()
    w.rebuild_table()
    left = w.panels[0]
    left.tmin.setValue(0.0, emit=False)
    left.tmax.setValue(2.0, emit=False)
    left.bin.setValue(20.0, emit=False)
    w.open_integration(left)
    W = w.integ_win
    assert W.runs.currentIndex() == 1                     # nothing selected: shown runs
    assert [r["run_number"] for r in W.rows] == [30, 31, 32]
    # points sorted by temperature, mean ~ a0
    W.quantity.setCurrentIndex(1)
    W.recompute()
    pts = [c for c in W.fig.axes[0].containers]
    assert len(pts) == 3
    assert abs(W.rows[0]["mean"] - 0.2) < 0.02
    # the panel's window is followed
    left.tmax.setValue(1.0, emit=False)
    left.redraw()
    W.recompute()
    assert all(r["t_last"] <= 1.0 for r in W.rows)
    # selected runs only
    w.table.selectRow(2)
    W.runs.setCurrentIndex(0)
    W.recompute()
    assert [r["run_number"] for r in W.rows] == [32]
    W.xaxis.setCurrentText("run number")
    W.recompute()
    assert W.table.rowCount() == 1
    W.write(tmp_path / "out.txt")
    d = np.loadtxt(tmp_path / "out.txt", ndmin=2)
    assert d.shape[0] == 1 and d[0, 0] == 32
    W.close()
    w.close()
