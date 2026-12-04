"""Physical constants and unit conventions.

Units used throughout pymusr: time in microseconds, fields in gauss, rates in 1/us,
frequencies in MHz, phases in degrees.
"""
import numpy as np

GAMMA_MU = 0.01355388094            # muon gyromagnetic ratio / 2 pi, MHz per gauss (CODATA 2018; as in musrfit)
GAMMA_MU_RAD = 2 * np.pi * GAMMA_MU  # rad per (us G)
TAU_MU = 2.1969811                  # muon lifetime, us
RF_PERIOD_NS = {"TRIUMF": 43.37, "PSI": 19.75}  # accelerator RF periods (as in musrfit)


def field_to_freq(B):
    """Larmor frequency (MHz) for a field in gauss."""
    return GAMMA_MU * np.asarray(B)


def freq_to_field(nu):
    """Field (G) for a Larmor frequency in MHz."""
    return np.asarray(nu) / GAMMA_MU
