import struct

import numpy as np
import pytest

import pymusr as pm
from pymusr.io.mud import _Buf, _unpack_hist
from pymusr.selection import chi2_threshold, independent_frequencies, select_n


def test_alpha_round_trip():
    a = np.linspace(-0.3, 0.3, 7)
    for alpha in (0.8, 1.0, 1.2):
        r = pm.alpha_transform(a, alpha, 1.05)
        assert np.allclose(pm.alpha_correct(r, alpha, beta=1.05), a)


def test_vax_double():
    assert _Buf(struct.pack("<4H", 0x4080, 0, 0, 0)).f64() == 1.0
    assert _Buf(struct.pack("<4H", 0xC220, 0, 0, 0)).f64() == -10.0


def test_packed_histogram():
    raw = struct.pack("<HB", 3, 1) + bytes([1, 2, 3]) + struct.pack("<HB", 2, 0) + struct.pack("<HB", 1, 4) + struct.pack("<I", 70000)
    assert list(_unpack_hist(raw, 6, 0)) == [1, 2, 3, 0, 0, 70000]


def test_thresholds():
    n = independent_frequencies(0.5, 12.0, 1.5)
    assert n == 23
    assert chi2_threshold(3, 0.01, n) == pytest.approx(18.0, abs=0.1)
    assert chi2_threshold(3, 0.01) == pytest.approx(11.34, abs=0.01)
    n_sel, _ = select_n({0: 300.0, 1: 150.0, 2: 140.0, 3: 120.0}, trials_first=23)
    assert n_sel == 3
    n_sel, _ = select_n({0: 300.0, 1: 150.0, 2: 140.0, 3: 120.0}, trials_first=23, drop_cost={3: 5.0})
    assert n_sel == 1


def test_wtf_alpha_calibration(sim):
    B, lam, A0, alpha = 30.0, 0.05, 0.23, 0.9
    run = sim(lambda t: A0 * np.exp(-lam * t) * np.cos(pm.GAMMA_MU_RAD * B * t), alpha=alpha, n0=4000)
    a = pm.build_asymmetry(run, bin_ns=20, t_max=8)
    res = pm.calibration.calibrate_alpha_wtf(a)
    assert abs(res.values["alpha"] - alpha) < 4 * res.errors["alpha"]
    assert abs(res.values["A0"] - A0) < 4 * res.errors["A0"]
    assert abs(res.values["B"] - B) < 4 * res.errors["B"] + 0.05
    assert 0.8 < res.chi2_red < 1.2


def test_zf_kt_fit_with_bin_average(sim):
    Delta, A0 = 0.4, 0.22
    run = sim(lambda t: A0 * (1 / 3 + 2 / 3 * (1 - (Delta * t) ** 2) * np.exp(-0.5 * (Delta * t) ** 2)), alpha=1.0, seed=3)
    a = pm.concat(pm.build_asymmetry(run, bin_ns=10, t_max=1.0), pm.build_asymmetry(run, bin_ns=100, t_min=1.0, t_max=9.5))
    res = pm.fit_asymmetry(a, pm.models.kubo_toyabe_gauss, alpha=pm.Param(1.0, True), n_sub=8)
    assert abs(res.values["Delta"] - Delta) < 4 * res.errors["Delta"]
    assert 0.8 < res.chi2_red < 1.2


def test_global_shared(sim):
    Delta = 0.3
    runs = [sim(lambda t, A=A: A * np.exp(-0.5 * (Delta * t) ** 2), seed=s) for s, A in ((5, 0.2), (6, 0.15))]
    specs = [dict(asym=pm.build_asymmetry(r, bin_ns=50, t_max=8), model=pm.models.gaussian,
                  params={"A0": pm.Param(0.1, False, (0, 0.5))}, alpha=pm.Param(0.9, True)) for r in runs]
    g = pm.fit_global(specs, {"sigma": pm.Param(0.2, False, (0, 5))})
    assert abs(g.shared_values["sigma"] - Delta) < 4 * g.shared_errors["sigma"]
    assert g.runs[0].values["sigma"] == g.runs[1].values["sigma"]


def test_profile_interval():
    g = np.linspace(-3, 3, 61)
    lo, hi, closed = pm.profile_interval(g, g ** 2)
    assert closed and lo == pytest.approx(-1, abs=0.01) and hi == pytest.approx(1, abs=0.01)
