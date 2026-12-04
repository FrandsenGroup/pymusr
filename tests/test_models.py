import numpy as np
import pytest

from pymusr import models as M
from pymusr.constants import GAMMA_MU_RAD


def test_zf_kt_limits():
    t = np.array([0.0, 100.0])
    v = M.kubo_toyabe_gauss(t, A0=1.0, Delta=1.0)
    assert v[0] == pytest.approx(1.0)
    assert v[1] == pytest.approx(1 / 3, abs=1e-12)


@pytest.mark.parametrize("B_over", [0.0, 1e-4, 0.3, 1.0, 3.0, 20.0])
def test_lf_kt_matches_powder_average(B_over):
    Delta = 0.5                                      # 1/us
    sigma = Delta / GAMMA_MU_RAD                     # G
    B = B_over * sigma
    t = np.linspace(0, 12, 400)
    analytic = M.lf_kt_static(t, Delta, B)
    bq, bw = np.polynomial.legendre.leggauss(300)
    bmax = 7 * sigma
    b = (bq + 1) / 2 * bmax
    w = bw * b ** 2 * np.exp(-0.5 * (b / sigma) ** 2)
    numeric = M.static_powder(t, b, w, B_L=B)
    assert np.max(np.abs(analytic - numeric)) < 2e-3


def test_lf_kt_decouples():
    t = np.linspace(0, 20, 200)
    assert np.allclose(M.lf_kt_static(t, 0.1, 5000.0), 1.0, atol=1e-3)


def test_p_inf_limits():
    assert M.p_inf(0.0, [100.0]) == pytest.approx(1 / 3, abs=1e-6)
    assert M.p_inf(1e5, [100.0]) == pytest.approx(1.0, abs=1e-3)


def test_strong_collision_limits():
    t = np.linspace(0, 10, 300)
    Delta = 1.0
    static = M.lf_kt_static(t, Delta, 0.0)
    assert np.allclose(M.kt_dynamic(t, Delta, 1e-6), static, atol=2e-3)
    nu = 50.0                                        # motional narrowing: exp(-2 Delta^2 t / nu)
    fast = M.kt_dynamic(t, Delta, nu)
    assert np.allclose(fast, np.exp(-2 * Delta ** 2 * t / nu), atol=5e-3)


def test_strong_collision_lf_suppresses_relaxation():
    t = np.linspace(0, 10, 200)
    zf = M.kt_dynamic(t, 1.0, 2.0, 0.0)
    lf = M.kt_dynamic(t, 1.0, 2.0, 300.0)
    assert np.all(lf[1:] >= zf[1:] - 1e-6)


def test_powder_basis_vs_direct():
    b = np.linspace(5, 600, 120)
    w = M.maxwell_weights(b, 100.0)
    basis = M.PowderBasis(b, B_L=50.0, t_max=3.0, dt=0.002)
    t = np.linspace(0.05, 2.9, 50)
    direct = M.static_powder(t, b, w, B_L=50.0)
    assert np.allclose(basis.evaluate(w, t), direct, atol=2e-3)


def test_oscillations_shapes():
    t = np.linspace(0, 1, 11)
    m = M.oscillations(2, "cos0", baseline=M.exponential)
    assert m.params == ("a0", "nu0", "lam0", "a1", "nu1", "lam1", "A0", "lam")
    v = m(t, a0=0.1, nu0=5, lam0=0, a1=0.05, nu1=2, lam1=0, A0=0.1, lam=0)
    assert v[0] == pytest.approx(0.25)
    mb = M.oscillations(1, "bessel")
    assert mb(np.array([0.0]), a0=0.1, nu0=5, lam0=1)[0] == pytest.approx(0.1)
    mc = M.oscillations(1, "cos")
    assert "phi" in mc.params


def test_combine_shared_and_multiply():
    m = M.combine(M.tf_exp, M.tf_gauss, shared=("B", "phi"))
    assert m.params == ("c1_A0", "B", "phi", "c1_lam", "c2_A0", "c2_sigma")
    p = M.multiply(M.kubo_toyabe_gauss, M.exp_relax)
    assert p.params == ("A0", "Delta", "f1_lam")
    assert p(np.array([0.0]), A0=0.2, Delta=1, f1_lam=1)[0] == pytest.approx(0.2)


def test_redfield():
    assert M.redfield_rate(0.0, 1.0, 10.0) == pytest.approx(0.2)


@pytest.mark.parametrize("nu,B", [(0.5, 0.0), (2.0, 0.0), (2.0, 100.0), (20.0, 30.0)])
def test_dynamic_kt_grid_convergence(nu, B):
    t = np.linspace(0, 10, 101)
    coarse = M.kt_dynamic(t, 1.0, nu, B, n_grid=1500)
    fine = M.kt_dynamic(t, 1.0, nu, B, n_grid=6000)
    assert np.max(np.abs(coarse - fine)) < 2e-3


def test_powder_basis_dynamics_matches_kt():
    sigma = 1.0 / 0.0851584                      # G, Delta = 1 / us
    bq, bw = np.polynomial.legendre.leggauss(160)
    b = (bq + 1) / 2 * 7 * sigma
    w = bw * M.maxwell_weights(b, sigma)
    basis = M.PowderBasis(b, B_L=0.0, t_max=8.0, dt=0.004)
    t = np.linspace(0.1, 7.5, 40)
    assert np.allclose(basis.evaluate(w, t, nu=1.0), M.kt_dynamic(t, 1.0, 1.0), atol=4e-3)
