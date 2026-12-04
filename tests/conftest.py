import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest

from pymusr import Run
from pymusr.constants import TAU_MU


def simulate_run(asym_func, alpha=0.9, n0=2000.0, ns_per_bin=0.390625, n_bins=30000, t0=1000.0,
                 bkg=5.0, seed=1, **meta):
    """Poisson histograms with f = N0/alpha e^(-t/tau)(1 + A) and b = N0 e^(-t/tau)(1 - A),
    so that (alpha f - b)/(alpha f + b) = A (musrfit convention, beta = 1)."""
    rng = np.random.default_rng(seed)
    t = (np.arange(n_bins) - t0) * ns_per_bin * 1e-3
    A = np.where(t >= 0, asym_func(np.maximum(t, 0)), 0.0)
    decay = np.where(t >= 0, np.exp(-np.maximum(t, 0) / TAU_MU), 0.0)
    f = rng.poisson(n0 / alpha * decay * (1 + A) + bkg)
    b = rng.poisson(n0 * decay * (1 - A) + bkg)
    good = {"F": (int(t0) + 5, n_bins - 1), "B": (int(t0) + 5, n_bins - 1)}
    bk = {"F": (50, int(t0) - 50), "B": (50, int(t0) - 50)}
    return Run.from_arrays({"F": f, "B": b}, ns_per_bin, {"F": t0, "B": t0}, good, bk, **meta)


@pytest.fixture
def sim():
    return simulate_run
