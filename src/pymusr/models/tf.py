"""Transverse-field models (precession in an applied field B)."""
from __future__ import annotations

import numpy as np

from ..constants import GAMMA_MU_RAD
from .core import model


def _cos(t, B, phi):
    return np.cos(GAMMA_MU_RAD * B * t + np.deg2rad(phi))


@model(("A0", "B", "phi", "lam"), dict(A0=0.2, B=30.0, phi=0.0, lam=0.1))
def tf_exp(t, A0, B, phi, lam):
    """A0 exp(-lam t) cos(gamma_mu B t + phi)."""
    return A0 * np.exp(-lam * t) * _cos(t, B, phi)


@model(("A0", "B", "phi", "sigma"), dict(A0=0.2, B=30.0, phi=0.0, sigma=0.1))
def tf_gauss(t, A0, B, phi, sigma):
    """A0 exp(-sigma^2 t^2 / 2) cos(gamma_mu B t + phi)."""
    return A0 * np.exp(-0.5 * (sigma * t) ** 2) * _cos(t, B, phi)


@model(("A0", "B", "phi", "lam", "beta"), dict(A0=0.2, B=30.0, phi=0.0, lam=0.1, beta=1.5))
def tf_stretched(t, A0, B, phi, lam, beta):
    """A0 exp(-(lam t)^beta) cos(gamma_mu B t + phi)."""
    return A0 * np.exp(-np.abs(lam * t) ** beta) * _cos(t, B, phi)


@model(("A0", "B", "phi", "lam", "sigma"), dict(A0=0.2, B=30.0, phi=0.0, lam=0.05, sigma=0.05))
def tf_exp_gauss(t, A0, B, phi, lam, sigma):
    """A0 exp(-lam t - sigma^2 t^2 / 2) cos(gamma_mu B t + phi)."""
    return A0 * np.exp(-lam * t - 0.5 * (sigma * t) ** 2) * _cos(t, B, phi)


@model(("B", "phi"), dict(B=30.0, phi=0.0))
def precession(t, B, phi):
    """cos(gamma_mu B t + phi): dimensionless factor for use with core.multiply."""
    return _cos(t, B, phi)
