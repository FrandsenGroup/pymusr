"""File readers. Each returns a facility-independent :class:`pymusr.run.Run`.

Currently supported: TRIUMF MUD (``.msr``). Readers for other formats (PSI ``.bin``/``.mdu``,
ISIS NeXus, ...) only need to fill a :class:`~pymusr.run.Run`; contributions are welcome.
"""
from __future__ import annotations

import os

from .mud import read_mud, read_mud_raw

READERS = {".msr": read_mud}


def read_run(path):
    """Read a run file, choosing the reader from the file extension."""
    ext = os.path.splitext(str(path))[1].lower()
    if ext not in READERS:
        raise NotImplementedError(f"No reader for '{ext}' files yet (supported: {sorted(READERS)}). "
                                  "Build the run with pymusr.Run.from_arrays, or add a reader to pymusr.io.")
    return READERS[ext](path)


__all__ = ["read_run", "read_mud", "read_mud_raw", "READERS"]
