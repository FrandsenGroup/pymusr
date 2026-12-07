import time

import numpy as np
import pytest

import pymusr as pm
from pymusr import models as M
from pymusr.fitting import _eval


def _brute(f, t, w, p, n=2000):
    off = (np.arange(n) + 0.5) / n - 0.5
    ts = t[:, None] + off[None, :] * w[:, None]
    return f(ts.ravel(), **p).reshape(ts.shape).mean(1)


@pytest.mark.parametrize("shape", ["cos0", "cos"])
def test_oscillations_exact_bin_average(shape):
    base = M.exponential
    m = M.oscillations(2, shape, baseline=base, time_shift=True)
    p = dict(a0=0.05, nu0=100.0, lam0=3.0, a1=0.03, nu1=37.0, lam1=20.0, dt=0.0007, A0=0.1, lam=0.5)
    if shape == "cos":
        p["phi"] = 25.0
    t = np.arange(0.01, 0.5, 0.0015625)
    w = np.full_like(t, 0.0015625)
    lines_only = M.oscillations(2, shape, time_shift=True)
    pl = {k: v for k, v in p.items() if k in lines_only.params}
    exact = lines_only.binned(t, w, 4, **pl)
    assert np.max(np.abs(exact - _brute(lines_only, t, w, pl))) < 1e-6
    # full model: baseline sub-sampled, so compare with a looser tolerance
    full = m.binned(t, w, 64, **p)
    assert np.max(np.abs(full - _brute(m, t, w, p))) < 1e-6
    # the fitter uses binned() when n_sub > 1
    assert np.allclose(_eval(m, t, w, p, 64), full)


def test_exact_beats_midpoint_for_fast_line():
    m = M.oscillations(1, "cos0")
    p = dict(a0=0.05, nu0=100.0, lam0=1.0)
    t = np.arange(0.01, 0.3, 0.0015625)
    w = np.full_like(t, 0.0015625)
    ref = _brute(m, t, w, p, 4000)
    exact = m.binned(t, w, 2, **p)
    off = np.array([-0.25, 0.25])
    mid = m((t[:, None] + off[None, :] * w[:, None]).ravel(), **p).reshape(-1, 2).mean(1)
    err_mid, err_exact = np.max(np.abs(mid - ref)), np.max(np.abs(exact - ref))
    assert err_mid > 1e-4 and err_exact < 1e-6 and err_mid > 100 * err_exact


def test_time_shift_equivalent_to_phase():
    m0 = M.oscillations(1, "cos", time_shift=False)
    m1 = M.oscillations(1, "cos0", time_shift=True)
    t = np.linspace(0, 1, 200)
    nu, dt = 12.0, 0.004
    a = m1(t, a0=0.1, nu0=nu, lam0=0.5, dt=dt)
    b = m0(t, a0=0.1, nu0=nu, lam0=0.5, phi=-360 * nu * dt)
    assert np.allclose(a, b)
    assert "dt" in m1.params and m1.defaults["dt"] == 0.0


def test_sum_runs(sim):
    r1 = sim(lambda t: 0.2 * np.exp(-t), seed=1, run_number=101, temperature=5.0)
    r2 = sim(lambda t: 0.2 * np.exp(-t), seed=2, run_number=102, temperature=7.0)
    s = pm.sum_runs([r1, r2])
    assert s.meta["summed_runs"] == [101, 102]
    assert np.array_equal(s.hist("F").counts, r1.hist("F").counts + r2.hist("F").counts)
    assert 5.0 < s.temperature < 7.0
    a = pm.build_asymmetry(s, bin_ns=50, t_max=8)
    res = pm.fit_asymmetry(a, M.exponential, alpha=pm.Param(0.9, True))
    assert abs(res.values["lam"] - 1.0) < 4 * res.errors["lam"]
    r3 = sim(lambda t: 0.2 * np.exp(-t), seed=3, t0=1003.0)
    with pytest.raises(ValueError):
        pm.sum_runs([r1, r3])
    pm.sum_runs([r1, r3], check=False)


def test_rf_harmonics_and_flags():
    h = pm.selection.rf_harmonics("TRIUMF", 100)
    assert h[0] == pytest.approx(1e3 / 43.37) and len(h) == 4
    assert pm.selection.rf_harmonics(20.0, 100)[0] == pytest.approx(50.0)
    fl = pm.selection.flag_rf_lines([46.3, 30.0, 46.5], "TRIUMF", tol_mhz=1.0, widths=[0.5, 0.5, 40.0])
    assert [f[0] for f in fl] == [True, False, False]


def _search(asym, **kw):
    base = M.exponential
    bp = {"A0": pm.Param(0.1, False, (0, 0.4)), "lam": pm.Param(0.2, False, (0, 10))}
    return pm.LineSearch(asym, base, bp, alpha=pm.Param(1.0, True), n_sub=2, f_band=(2.0, 40.0), t_window=1.0,
                         k_peaks=3, lam_starts=(1.0, 5.0), **kw)


def test_linesearch_finds_two_lines(sim):
    t0 = time.time()
    truth = [(0.06, 8.0, 1.0), (0.04, 21.0, 2.0)]

    def A(t):
        return sum(a * np.cos(2 * np.pi * nu * t) * np.exp(-lam * t) for a, nu, lam in truth) + 0.08 * np.exp(-0.3 * t)
    run = sim(A, alpha=1.0, n0=20000, seed=11)
    asym = pm.build_asymmetry(run, bin_ns=3.125, t_min=0.005, t_max=1.5)
    res = _search(asym).run(n_max=3)
    assert res.n == 2
    for (a, nu, lam), (a0, nu0, lam0) in zip(res.lines, truth):
        assert abs(nu - nu0) < 0.2
    assert time.time() - t0 < 60


def test_linesearch_noise_gives_no_lines(sim):
    run = sim(lambda t: 0.15 * np.exp(-0.5 * t), alpha=1.0, n0=5000, seed=12)
    asym = pm.build_asymmetry(run, bin_ns=3.125, t_min=0.005, t_max=1.5)
    res = _search(asym, time_shift=True).run(n_max=2)
    assert res.n == 0
    assert res.chi2_by_n[0] >= res.chi2_by_n[2]
