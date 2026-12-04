"""Optional checks on a real TRIUMF MUD file. Set PYMUSR_TEST_MSR to the path of a .msr file."""
import os

import numpy as np
import pytest

import pymusr as pm

PATH = os.environ.get("PYMUSR_TEST_MSR")
pytestmark = pytest.mark.skipif(not PATH, reason="set PYMUSR_TEST_MSR to run")


def test_read_and_build():
    run = pm.read_run(PATH)
    assert run.histograms and run.run_number > 0
    a = pm.build_asymmetry(run, bin_ns=20)
    assert len(a) > 10 and np.all(np.isfinite(a.a)) and np.all(a.da > 0)
