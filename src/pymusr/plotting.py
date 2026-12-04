"""Plots of fits (matplotlib is imported only when these functions are called)."""
from __future__ import annotations

import numpy as np


def plot_fit(result, ax=None, residuals=True, corrected=True, t_max=None, n_model=2000, title=None, **errkw):
    """Data with the fitted model; optionally a residual panel below.

    corrected : plot alpha-corrected data and the physical model (True), or raw asymmetry (False)
    Returns the list of axes.
    """
    import matplotlib.pyplot as plt
    if ax is None:
        if residuals:
            fig, axs = plt.subplots(2, 1, sharex=True, figsize=(7, 5), gridspec_kw=dict(height_ratios=(3, 1)))
        else:
            fig, ax0 = plt.subplots(figsize=(7, 4))
            axs = [ax0]
    else:
        axs = list(np.atleast_1d(ax))
    a = result.asym
    m = np.ones_like(a.t, bool) if t_max is None else a.t <= t_max
    if corrected:
        t, y, dy = result.corrected_data()
    else:
        t, y, dy = a.t, a.a, a.da
    t, y, dy = t[m], y[m], dy[m]
    kw = dict(fmt="o", ms=2.5, lw=0.6, color="0.25", alpha=0.8)
    kw.update(errkw)
    axs[0].errorbar(t, y, dy, **kw)
    tm = np.linspace(max(t.min(), 0), t.max(), n_model)
    ym = result.model_true(tm) if corrected else result.model_raw(tm)
    axs[0].plot(tm, ym, "-", color="C3", lw=1.3, label=f"fit, $\\chi^2_r$ = {result.chi2_red:.3f}")
    axs[0].set_ylabel("Asymmetry" if corrected else "Raw asymmetry")
    axs[0].legend(fontsize=8)
    if title:
        axs[0].set_title(title, fontsize=10)
    if residuals and len(axs) > 1:
        r = (a.a[m] - result.model_raw(a.t[m], a.width[m])) / a.da[m]
        axs[1].plot(a.t[m], r, ".", ms=2, color="0.3")
        axs[1].axhline(0, color="C3", lw=0.8)
        axs[1].set_ylabel("Resid. ($\\sigma$)")
    axs[-1].set_xlabel(r"t ($\mu$s)")
    return axs


def plot_fft(asym, ax=None, f_max=None, **kw):
    """Apodised FFT magnitude of an asymmetry spectrum (see fitting.fft_spectrum)."""
    import matplotlib.pyplot as plt
    from .fitting import fft_spectrum
    f, s = fft_spectrum(asym, **kw)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5))
    m = f <= (f_max or f.max())
    ax.plot(f[m], s[m], "-", lw=1)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("|FFT|")
    return ax
