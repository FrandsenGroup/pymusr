"""Tests for the interactive viewer: the Qt-free computations, and a headless smoke test of the GUI."""
import os

import numpy as np
import pytest

import pymusr as pm
from pymusr.viewer.core import (apply_overrides, binned_asymmetry, demo_run, find_run_files, fourier_spectrum,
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
    assert parse_run_numbers("25303, 25310-25312 25320;25321") == [25303, 25310, 25311, 25312, 25320, 25321]
    assert parse_run_numbers("12:10") == [10, 11, 12]
    with pytest.raises(ValueError):
        parse_run_numbers("25303, abc")
    for n in ("025303.msr", "025310.msr", "025310.txt", "notes.msr"):
        (tmp_path / n).write_text("")
    found = find_run_files(str(tmp_path), [25303, 25310, 25399])
    assert sorted(found) == [25303, 25310]
    assert found[25310].endswith("025310.msr")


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
                                       "histogram window"]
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
