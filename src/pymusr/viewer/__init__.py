"""Interactive asymmetry / Fourier viewer.

``pymusr-view [files...]`` or ``python -m pymusr.viewer [files...]`` opens the GUI (needs PySide6 or PyQt6
and matplotlib: ``pip install "pymusr[gui]"``). ``pymusr-view --check`` prints the versions in use and runs a
self-test without opening a window. The computations are in :mod:`pymusr.viewer.core` and work without Qt.
"""
from .core import binned_asymmetry, demo_run, find_run_files, fourier_spectrum, parse_run_numbers  # noqa: F401

QT_MISSING = """The pymusr viewer needs a Qt binding for Python, and none could be loaded:
    {err}
Install the viewer's dependencies with
    pip install "pymusr[gui]"        (or: pip install PySide6 matplotlib)
then run  pymusr-view --check  to test the installation. It also reports old packages in the per-user
site-packages folder or on PYTHONPATH, which Python prefers over the environment's own packages."""


def main(argv=None):
    import argparse
    import sys
    p = argparse.ArgumentParser(prog="pymusr-view", description="Interactive muSR asymmetry and Fourier viewer.")
    p.add_argument("files", nargs="*", help="run files to open (wildcards allowed, e.g. data/0253*.msr)")
    p.add_argument("--check", action="store_true",
                   help="print the versions in use and run a self-test without opening a window")
    p.add_argument("--version", action="store_true", help="print the versions in use and exit")
    p.add_argument("--reset-layout", action="store_true",
                   help="forget the remembered window size and layout before starting")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)

    from . import diagnostics
    if args.version:
        print(diagnostics.environment_report())
        return 0
    if args.check:
        return diagnostics.run_check()
    try:
        from . import app
    except ImportError as ex:
        hint = diagnostics.qt_import_hint(ex)
        print(QT_MISSING.format(err=ex) + ("\n\n" + hint if hint else ""), file=sys.stderr)
        return 1
    if args.reset_layout:
        app.ViewerWindow.clear_settings()
    return app.main(args.files)
