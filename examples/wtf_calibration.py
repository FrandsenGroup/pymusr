"""Calibrate alpha and the full asymmetry from a weak transverse-field run.

    python wtf_calibration.py RUN.msr [--B 23.4] [--bin-ns 10] [--t-max 10] [--out cal.json] [--plot fit.png]

The run must be in a phase where the whole asymmetry precesses (paramagnet or reference
sample). Repeat for each longitudinal field used later (alpha changes with field).
"""
import argparse

import pymusr as pm

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--B", type=float, default=None, help="TF field guess (G); default from the FFT")
ap.add_argument("--bin-ns", type=float, default=10.0)
ap.add_argument("--t-max", type=float, default=10.0)
ap.add_argument("--forward", default=None)
ap.add_argument("--backward", default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--plot", default=None)
args = ap.parse_args()

run = pm.read_run(args.run)
print(run.summary())
asym = pm.build_asymmetry(run, args.forward, args.backward, bin_ns=args.bin_ns, t_max=args.t_max)
res = pm.calibration.calibrate_alpha_wtf(asym, B_guess=args.B, n_sub=4)
print(res.report())
if args.out:
    pm.calibration.save_calibration(args.out, alpha=res.values["alpha"], alpha_err=res.errors["alpha"],
                                    A_tot=res.values["A0"], A_tot_err=res.errors["A0"], run=run.run_number,
                                    temperature=run.temperature, histograms=list(asym.hist_names))
if args.plot:
    import matplotlib
    matplotlib.use("Agg")
    from pymusr.plotting import plot_fit
    axs = plot_fit(res, t_max=4, title=f"run {run.run_number}, wTF calibration")
    axs[0].figure.savefig(args.plot, dpi=130)
