"""Interactive asymmetry / Fourier viewer.

``pymusr-view [files...]`` or ``python -m pymusr.viewer [files...]`` opens the GUI (needs PySide6 or PyQt6
and matplotlib: ``pip install pymusr[gui]``). The computations are in :mod:`pymusr.viewer.core` and can be
used without Qt.
"""
from .core import binned_asymmetry, fourier_spectrum, parse_run_numbers, find_run_files  # noqa: F401


def main(argv=None):
    from .app import main as _main
    return _main(argv)
