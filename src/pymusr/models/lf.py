"""
Longitudinal-field (and general static/dynamic) relaxation functions.

Static powder function
----------------------
A muon in a static local field of magnitude b (isotropic orientation n) plus an applied
longitudinal field B_L z sees B_tot = b n + B_L z. Its polarization along z is

    p(t; b, B_L) = < cos^2 th' + sin^2 th' cos(gamma_mu |B_tot| t) >_n ,
    cos th' = (b u + B_L) / |B_tot|,  u = n.z uniform in [-1, 1].

A distribution of magnitudes w(b) gives P(t) = sum_b w(b) p(t; b, B_L). The long-time value
(static decoupling) for one magnitude depends only on x = B_L / b: 1/3 for x -> 0, 1 for
x >> 1. A Gaussian isotropic distribution of field components (rms sigma) has Maxwellian
magnitudes and gives the static LF Kubo-Toyabe function, also available in closed form
(Hayano et al., PRB 20, 850 (1979)).

Dynamics
--------
Strong-collision model: the local field jumps to a new, uncorrelated value at rate nu,

    P(t) = p(t) e^(-nu t) + nu int_0^t P(t - s) p(s) e^(-nu s) ds ,

solved here as a Volterra equation on a uniform grid. An applied longitudinal field can
only *reduce* the relaxation in this model; a fitted nu that grows with B_L rules it out.
In the fast-fluctuation limit (nu >> gamma B_loc) the relaxation is exponential with the
Redfield rate lam(B_L) = 2 Delta^2 nu / (nu^2 + (gamma_mu B_L)^2).

Units: t in us, fields in G, Delta / nu / rates in 1/us.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy.special import wofz

from ..constants import GAMMA_MU_RAD
from .core import bin_average_grid, model

# ------------------------------------------------------------------ static LF Kubo-Toyabe (closed form)

def lf_kt_static(t, Delta, B):
    """Static Gaussian Kubo-Toyabe in a longitudinal field B (G), normalised to 1 at t = 0.

    G(t) = 1 - (2 Delta^2/w^2) [1 - exp(-Delta^2 t^2/2) cos(w t)]
             + (2 Delta^4/w^3) int_0^t exp(-Delta^2 s^2/2) sin(w s) ds ,   w = gamma_mu B.

    The integral is evaluated in closed form with the Faddeeva function, which keeps the
    expression accurate down to w ~ 1e-3 Delta; below that the zero-field function is used.
    """
    t = np.asarray(t, float)
    Delta = abs(float(Delta))
    w = GAMMA_MU_RAD * abs(float(B))
    x2 = (Delta * t) ** 2
    if Delta == 0:
        return np.ones_like(t)
    if w < 1e-3 * Delta:
        return 1.0 / 3.0 + 2.0 / 3.0 * (1.0 - x2) * np.exp(-0.5 * x2)
    s = Delta / np.sqrt(2.0)
    beta = w / (2.0 * s)
    g = np.exp(-0.5 * x2)
    with np.errstate(over="ignore", invalid="ignore"):
        tail = np.where(g > 0, g * np.exp(1j * w * t) * wofz(beta + 1j * s * t), 0.0)
    integral = (np.sqrt(np.pi) / (2.0 * s) * (wofz(beta) - tail)).imag
    return 1.0 - 2.0 * Delta ** 2 / w ** 2 * (1.0 - g * np.cos(w * t)) + 2.0 * Delta ** 4 / w ** 3 * integral


@model(("A0", "Delta", "B"), dict(A0=0.2, Delta=0.1, B=0.0))
def kubo_toyabe_lf(t, A0, Delta, B):
    """A0 * static Gaussian Kubo-Toyabe in longitudinal field B (fix B at the applied field)."""
    return A0 * lf_kt_static(t, Delta, B)


# ------------------------------------------------------------------ general static powder functions
_UQ, _UW = np.polynomial.legendre.leggauss(48)
_UW = _UW / 2.0


def static_powder(t, b, weights=None, B_L=0.0, damping=None, cell=None, n_orient=48):
    """Static powder polarization for local-field magnitudes b (G) with weights, in an applied
    longitudinal field B_L (G). Returns P(t), normalised to 1 at t = 0.

    damping : optional rate (1/us) applied to the precessing part only
    cell    : optional time-cell width (us); each value is then the average over the cell
              (cos(w t) sinc(w cell/2)), so precession too fast to resolve averages out
              instead of aliasing
    """
    t = np.asarray(t, float)
    b = np.atleast_1d(np.asarray(b, float))
    wts = np.ones_like(b) / len(b) if weights is None else np.asarray(weights, float) / np.sum(weights)
    if n_orient == 48:
        uq, uw = _UQ, _UW
    else:
        uq, uw = np.polynomial.legendre.leggauss(n_orient)
        uw = uw / 2.0
    out = np.zeros(t.shape)
    for u, wu in zip(uq, uw):
        Bt = np.maximum(np.sqrt(b ** 2 + B_L ** 2 + 2 * b * B_L * u), 1e-12)
        c2 = ((b * u + B_L) / Bt) ** 2
        om = GAMMA_MU_RAD * Bt
        osc = np.cos(np.multiply.outer(t, om))
        if cell is not None:
            osc = osc * np.sinc(om * cell / 2 / np.pi)
        if damping is not None:
            osc = osc * np.exp(-damping * t)[..., None]
        out += wu * ((c2 + (1 - c2) * osc) @ wts)
    return out


def p_inf(B_L, b, weights=None, n_orient=200):
    """Long-time (static) polarization < cos^2 th' > for magnitudes b with weights in field B_L."""
    b = np.atleast_1d(np.asarray(b, float))
    wts = np.ones_like(b) / len(b) if weights is None else np.asarray(weights, float) / np.sum(weights)
    uq, uw = np.polynomial.legendre.leggauss(n_orient)
    uw = uw / 2.0
    Bt = np.maximum(np.sqrt(b[None] ** 2 + B_L ** 2 + 2 * b[None] * B_L * uq[:, None]), 1e-12)
    c2 = ((b[None] * uq[:, None] + B_L) / Bt) ** 2
    return float(uw @ c2 @ wts)


def maxwell_weights(b, sigma):
    """Magnitude weights of an isotropic Gaussian field distribution with rms component sigma (G)."""
    b = np.asarray(b, float)
    w = b ** 2 * np.exp(-0.5 * (b / max(sigma, 1e-12)) ** 2)
    return w / w.sum()


def gaussian_weights(b, b0, width):
    """Gaussian distribution of the field magnitude around b0 (G) with standard deviation width."""
    b = np.asarray(b, float)
    w = np.exp(-0.5 * ((b - b0) / max(width, 1e-12)) ** 2)
    if w.sum() <= 0:
        w = np.zeros_like(b)
        w[np.argmin(abs(b - b0))] = 1.0
    return w / w.sum()


def lorentzian_kt_weights(b, a_field):
    """Magnitude weights of an isotropic Lorentzian distribution of half-width a_field (G):
    P(b) ~ b^2 / (a^2 + b^2)^2 (Lorentzian Kubo-Toyabe)."""
    b = np.asarray(b, float)
    w = b ** 2 / (a_field ** 2 + b ** 2) ** 2
    return w / w.sum()


class PowderBasis:
    """Precomputed static powder functions on a grid of field magnitudes, for fast fits of
    field distributions (the weights change during a fit, the basis does not).

    basis = PowderBasis(b_grid, B_L, t_max=10, dt=0.0025)
    P = basis.evaluate(maxwell_weights(b_grid, 100.0), t, width)   # bin-averaged on the data bins
    P = basis.evaluate(w, t, width, nu=0.5)                         # with strong-collision dynamics
    """

    def __init__(self, b_grid, B_L=0.0, t_max=10.0, dt=0.0025, damping=None):
        self.b = np.asarray(b_grid, float)
        self.B_L = float(B_L)
        self.dt = float(dt)
        self.t_grid = np.arange(int(np.ceil(t_max / dt)) + 1) * dt          # points from t = 0
        self.basis = np.stack([static_powder(self.t_grid, [bb], None, B_L, damping, cell=dt) for bb in self.b])

    def static(self, weights):
        w = np.asarray(weights, float)
        return (w / w.sum()) @ self.basis

    def evaluate(self, weights, t, width=None, nu=0.0):
        """Polarization at data times t (bin-averaged over width if given), optionally with
        strong-collision dynamics at rate nu."""
        P = self.static(weights)
        if nu and nu > 0:
            P = strong_collision_grid(self.t_grid, P, nu)
        t = np.asarray(t, float)
        if width is None:
            return np.interp(t, self.t_grid, P)
        return bin_average_grid(self.t_grid, P, t, np.broadcast_to(width, t.shape))


# ------------------------------------------------------------------ dynamics

def _segment_integrals(u, pu, nu):
    """Exact integrals of p(s) exp(-nu s) over [u_m, u_m+1] for p linear between the points (u, pu)."""
    a, L = u[:-1], np.diff(u)
    pa, pb = pu[:-1], pu[1:]
    x = nu * L
    small = x < 1e-3
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        i0 = np.where(small, L * (1 - x / 2 + x ** 2 / 6 - x ** 3 / 24), -np.expm1(-x) / nu)        # int_0^L e^(-nu y) dy
        i1 = np.where(small, L ** 2 * (0.5 - x / 3 + x ** 2 / 8 - x ** 3 / 30),                     # int_0^L y e^(-nu y) dy
                      (1 - np.exp(-x) * (1 + x)) / nu ** 2)
    return np.exp(-nu * a) * (pa * i0 + (pb - pa) / L * i1)


def _sc_solve(p_half, h, nu):
    """Strong-collision solution on the grid t_k = k h from the static function on the half grid
    u_m = m h / 2 (p_half[0] = p(0) = 1). Product integration: the fast factor p(s) e^(-nu s) is
    integrated exactly over each cell (p linear), P is taken constant over a cell, which stays
    accurate in the fast-fluctuation limit where the trapezoid rule fails."""
    m = len(p_half)
    n = (m - 1) // 2 + 1
    u = np.arange(m) * (h / 2)
    S = _segment_integrals(u, p_half, nu)                 # 2(n-1) half-cell integrals
    W = np.zeros(n)                                       # full-cell integrals around s_j = j h
    W[0] = S[0]
    if n > 2:
        W[1:n - 1] = S[1:2 * n - 3:2] + S[2:2 * n - 2:2]
    q = p_half[::2][:n] * np.exp(-nu * np.arange(n) * h)
    P = np.empty(n)
    P[0] = q[0]
    denom = 1.0 - nu * S[0]
    for k in range(1, n):
        acc = S[2 * k - 1] * P[0]
        if k > 1:
            acc += np.dot(W[1:k], P[k - 1:0:-1])
        P[k] = (q[k] + nu * acc) / denom
    return P


def strong_collision_grid(t_grid, p, nu):
    """Strong-collision dynamics for a static function p sampled on a uniform grid t_grid that
    starts at 0 (p[0] = 1). Values between grid points are linearly interpolated."""
    p = np.asarray(p, float)
    if nu <= 0:
        return p
    t_grid = np.asarray(t_grid, float)
    if abs(t_grid[0]) > 1e-12:
        raise ValueError("strong_collision_grid needs a grid that starts at t = 0")
    h = t_grid[1] - t_grid[0]
    ph = np.empty(2 * len(p) - 1)
    ph[::2] = p
    ph[1::2] = 0.5 * (p[:-1] + p[1:])
    return _sc_solve(ph, h, nu)


def strong_collision(static: Callable, nu: float, t, n_grid: Optional[int] = None):
    """Strong-collision polarization at times t for a static function ``static(t_array)``
    (normalised to 1 at t = 0) and fluctuation rate nu (1/us). The grid must resolve the
    static function only, not 1/nu."""
    t = np.asarray(t, float)
    t_max = float(np.max(t)) if t.size else 1.0
    n = n_grid or 2000
    h = t_max * 1.0001 / (n - 1) + 1e-12
    u = np.arange(2 * n - 1) * (h / 2)
    P = _sc_solve(static(u), h, nu) if nu > 0 else static(u[::2])
    return np.interp(t, np.arange(n) * h, P)


def kt_dynamic(t, Delta, nu, B=0.0, n_grid=None):
    """Dynamic Gaussian Kubo-Toyabe (strong collision) in a longitudinal field B, normalised."""
    if nu <= 0:
        return lf_kt_static(t, Delta, B)
    t = np.asarray(t, float)
    if n_grid is None:
        w = GAMMA_MU_RAD * abs(B)
        t_max = float(np.max(t)) if t.size else 1.0
        n_grid = int(min(8000, max(1000, 40 * t_max * (Delta + w / 6 + 1.0))))
    return strong_collision(lambda tt: lf_kt_static(tt, Delta, B), nu, t, n_grid)


@model(("A0", "Delta", "nu", "B"), dict(A0=0.2, Delta=0.1, nu=0.1, B=0.0))
def kubo_toyabe_dynamic(t, A0, Delta, nu, B):
    """A0 * dynamic Gaussian Kubo-Toyabe (strong collision, rate nu) in longitudinal field B."""
    return A0 * kt_dynamic(t, Delta, nu, B)


def redfield_rate(B, Delta, nu):
    """Fast-fluctuation (Redfield) relaxation rate 2 Delta^2 nu / (nu^2 + (gamma_mu B)^2), in 1/us."""
    w = GAMMA_MU_RAD * np.asarray(B, float)
    return 2.0 * Delta ** 2 * nu / (nu ** 2 + w ** 2)


@model(("A0", "Delta", "nu", "B"), dict(A0=0.2, Delta=1.0, nu=100.0, B=0.0))
def redfield_exp(t, A0, Delta, nu, B):
    """A0 exp(-lam t) with the Redfield rate lam = 2 Delta^2 nu / (nu^2 + (gamma_mu B)^2)."""
    return A0 * np.exp(-redfield_rate(B, Delta, nu) * np.asarray(t, float))
