"""Global fit of a ZF + LF field scan with a static Gaussian Kubo-Toyabe (nuclear dipolar
fields) times an exponential, plus a fast-relaxing fraction:

    A(t) = A_tot [ f_x exp(-lam_x t) + (1 - f_x) G_KT(t; Delta, B_L) exp(-lam_e t) ]

    python lf_global_kt.py RUN1.msr:ALPHA1 RUN2.msr:ALPHA2 ... --A-tot 0.236

Each run is given with its calibrated alpha (alpha depends on the LF field). B_L is taken
from the run header (|B| < 20 G is treated as zero field). Delta, f_x, lam_x and lam_e are
shared; fine bins at early times and coarse bins later are joined with pymusr.concat.
"""
import argparse

import numpy as np

import pymusr as pm
from pymusr.models import lf_kt_static, model

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+", help="file:alpha")
ap.add_argument("--A-tot", type=float, required=True)
ap.add_argument("--zero-below", type=float, default=20.0)
args = ap.parse_args()


@model(("A_tot", "f_x", "lam_x", "Delta", "lam_e", "B"), dict(A_tot=0.23, f_x=0.1, lam_x=3.0, Delta=0.05, lam_e=0.01, B=0.0))
def fast_plus_lfkt(t, A_tot, f_x, lam_x, Delta, lam_e, B):
    return A_tot * (f_x * np.exp(-lam_x * t) + (1 - f_x) * lf_kt_static(t, Delta, B) * np.exp(-lam_e * t))


specs = []
for item in args.runs:
    path, a = item.rsplit(":", 1)
    run = pm.read_run(path)
    B = 0.0 if abs(run.field) < args.zero_below else abs(run.field)
    asym = pm.concat(pm.build_asymmetry(run, bin_ns=10, t_min=0.01, t_max=1.5),
                     pm.build_asymmetry(run, bin_ns=100, t_min=1.5, t_max=9.5))
    specs.append(dict(asym=asym, model=fast_plus_lfkt, params={"B": pm.Param(B, True)},
                      alpha=pm.Param(float(a), True), n_sub=4))
    print(f"run {run.run_number}: T = {run.temperature:.2f} K, B_L = {B:.0f} G, alpha = {a}")

shared = {"A_tot": pm.Param(args.A_tot, True), "f_x": pm.Param(0.1, False, (0, 1)),
          "lam_x": pm.Param(3.0, False, (0, 100)), "Delta": pm.Param(0.05, False, (0, 10)),
          "lam_e": pm.Param(0.01, False, (0, 10))}
g = pm.fit_global(specs, shared)
print(g.report().split("\n\n")[0])
