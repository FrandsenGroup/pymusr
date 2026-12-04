"""muSR polarization / asymmetry models. See the submodules for details.

Every model is ``f(t, **params)`` with ``.params`` and ``.defaults``; t in us, fields in G,
rates in 1/us, frequencies in MHz, phases in degrees.
"""
from .core import model, combine, multiply, rename, bin_average_grid
from .tf import tf_exp, tf_gauss, tf_stretched, tf_exp_gauss, precession
from .zf import (exp_relax, gauss_relax, stretched_relax, exponential, gaussian, stretched_exp, constant,
                 kubo_toyabe_gauss, kubo_toyabe_lorentz, powder_order, powder_order_bessel, oscillations)
from .lf import (lf_kt_static, kubo_toyabe_lf, static_powder, p_inf, maxwell_weights, gaussian_weights,
                 lorentzian_kt_weights, PowderBasis, strong_collision, strong_collision_grid, kt_dynamic,
                 kubo_toyabe_dynamic, redfield_rate, redfield_exp)
