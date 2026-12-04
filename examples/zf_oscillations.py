"""Find the number of ZF precession frequencies with chi2 tests (look-elsewhere corrected).

    python zf_oscillations.py RUN.msr --alpha 0.90 --A-tot 0.236 [--n-max 4] [--shape cos0|cos|bessel]

Model: lines a_i G(2 pi nu_i t) exp(-lam_i t) plus a baseline
       a_f exp(-lam_f t) + (A_tot - sum a_i - a_f) exp(-lam_t t)
(the fast term absorbs the unresolved part of the field distribution). A_tot and alpha are
fixed from a wTF calibration. For each n the fit starts from FFT peaks of the residuals and
from the n-1 solution; n is chosen by pymusr.selection.select_n.
"""
import argparse

import numpy as np

import pymusr as pm
from pymusr.models import model, oscillations
from pymusr.selection import independent_frequencies, select_n

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--alpha", type=float, required=True)
ap.add_argument("--A-tot", type=float, required=True)
ap.add_argument("--n-max", type=int, default=4)
ap.add_argument("--shape", default="cos0", choices=("cos0", "cos", "bessel"))
ap.add_argument("--bin-ns", type=float, default=10.0)
ap.add_argument("--t-min", type=float, default=0.01)
ap.add_argument("--t-max", type=float, default=1.5)
ap.add_argument("--f-max", type=float, default=12.0)
args = ap.parse_args()

run = pm.read_run(args.run)
asym = pm.build_asymmetry(run, bin_ns=args.bin_ns, t_min=args.t_min, t_max=args.t_max)
alpha = pm.Param(args.alpha, fixed=True)


def make(n):
    names = [f"a{i}" for i in range(n)]

    @model(("a_f", "lam_f", "lam_t") + tuple(names), dict(a_f=0.05, lam_f=20.0, lam_t=0.5))
    def baseline(t, a_f, lam_f, lam_t, **amps):
        rest = args.A_tot - sum(amps.values()) - a_f
        return a_f * np.exp(-lam_f * t) + rest * np.exp(-lam_t * t)
    lines = oscillations(n, args.shape)

    def f(t, **p):
        return lines(t, **{k: p[k] for k in lines.params}) + baseline(t, **{k: p[k] for k in baseline.params})
    f.params = tuple(lines.params) + ("a_f", "lam_f", "lam_t")
    f.defaults = dict(lines.defaults, **baseline.defaults)
    f.__name__ = f"zf_{n}_{args.shape}"
    return f


def bounds(n):
    b = {"a_f": (0, 0.3), "lam_f": (2, 300), "lam_t": (0, 30), "phi": (-180, 180)}
    for i in range(n):
        b.update({f"a{i}": (0, 0.3), f"nu{i}": (0.5, args.f_max), f"lam{i}": (0, 30)})
    return b


fits = {}
prev = None
for n in range(args.n_max + 1):
    m, b = make(n), bounds(n)
    starts = []
    peaks = pm.fft_peaks(asym, k=4, f_min=0.5, f_max=args.f_max, t_max=args.t_max, apod_tau=1.0)
    base = {k: (prev.values[k] if prev is not None and k in prev.values else m.defaults[k]) for k in m.params}
    for f0 in peaks or [5.0]:
        s = dict(base)
        if n:
            s[f"nu{n - 1}"], s[f"a{n - 1}"], s[f"lam{n - 1}"] = f0, 0.02, 1.0
        starts.append({k: pm.Param(np.clip(v, *b[k]), False, b[k]) for k, v in s.items()})
    fits[n] = pm.fit_multistart(asym, m, starts, alpha=alpha, n_sub=4)
    prev = fits[n]
    print(f"n = {n}: chi2 = {fits[n].chi2:.1f} / {fits[n].dof}  "
          + "  ".join(f"nu={fits[n].values[f'nu{i}']:.3f}" for i in range(n)))

trials = independent_frequencies(0.5, args.f_max, args.t_max - args.t_min)
n_best, notes = select_n({n: f.chi2 for n, f in fits.items()}, trials_first=trials)
print("\n".join(notes))
print(f"\nchosen n = {n_best} (first-line threshold with {trials} trials)\n")
print(fits[n_best].report())
