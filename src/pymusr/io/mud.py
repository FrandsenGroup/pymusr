"""
Pure-Python reader for TRIUMF MUD (.msr) files.

No compiled extension (mud-py) or external converter binary is needed. The layout follows the TRIUMF MUD C library (mud.h, mud_all.c,
mud_gen.c), version 1.3:

* Every section begins with a 12-byte core: UINT32 size (total bytes of the
  section, including the core), UINT32 secID and UINT32 instanceID.
* A group section (secID 0x01010003) is followed by UINT32 num, UINT32 memSize
  and num index entries (offset, secID, instanceID, 12 bytes each). Its
  members come after it in the file, one section after another.
* Integers are little-endian. Strings are a UINT16 length followed by that
  many bytes.
* Histogram data with bytesPerBin == 0 are packed in variable-width runs:
  [UINT16 count][UINT8 width][count*width bytes]. A width of 0 means count zeros.
"""
from __future__ import annotations

import datetime as _dt
import os
import re
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..run import Histogram as _Hist, Run

# --- section identifiers (mud.h) -------------------------------------------
SEC_FIXED = 0x01010002
SEC_GRP = 0x01010003
SEC_EOF = 0x01010004
SEC_CMT = 0x01010005
SEC_GEN_RUN_DESC = 0x01020001
SEC_GEN_HIST_HDR = 0x01020002
SEC_GEN_HIST_DAT = 0x01020003
SEC_GEN_SCALER = 0x01020004
SEC_GEN_IND_VAR = 0x01020005
SEC_GEN_ARRAY = 0x01020007
SEC_TRI_TI_RUN_DESC = 0x02020001

FMT_TRI_TD = 0x02010000
FMT_TRI_TI = 0x02020000


class _Buf:
    """Little-endian cursor over a bytes object."""

    def __init__(self, data: bytes, pos: int = 0):
        self.data = data
        self.pos = pos

    def u32(self) -> int:
        v = struct.unpack_from("<I", self.data, self.pos)[0]
        self.pos += 4
        return v

    def f64(self) -> float:
        """Decode a MUD double, which is stored on disk as a VAX D-float.

        The value is four little-endian 16-bit words. In the first word, bit 15
        is the sign, bits 14-7 the exponent (bias 128) and bits 6-0 the top of
        the 55-bit fraction. Value = (0.5 + frac/2**56) * 2**(exp-128).
        """
        w0, w1, w2, w3 = struct.unpack_from("<4H", self.data, self.pos)
        self.pos += 8
        exp = (w0 >> 7) & 0xFF
        if exp == 0:
            return 0.0
        sign = -1.0 if (w0 & 0x8000) else 1.0
        frac = ((w0 & 0x7F) << 48) | (w1 << 32) | (w2 << 16) | w3
        return sign * (0.5 + frac / 2.0 ** 56) * 2.0 ** (exp - 128)

    def string(self) -> str:
        n = struct.unpack_from("<H", self.data, self.pos)[0]
        self.pos += 2
        s = self.data[self.pos:self.pos + n]
        self.pos += n
        return s.split(b"\x00", 1)[0].decode("latin-1").strip()

    def raw(self, n: int) -> bytes:
        s = self.data[self.pos:self.pos + n]
        self.pos += n
        return s


def _unpack_hist(raw: bytes, n_bins: int, bytes_per_bin: int) -> np.ndarray:
    """Decode MUD histogram bytes into a uint32 array of length n_bins."""
    if bytes_per_bin in (1, 2, 4):
        dt = {1: "<u1", 2: "<u2", 4: "<u4"}[bytes_per_bin]
        return np.frombuffer(raw, dtype=dt, count=n_bins).astype(np.int64)
    if bytes_per_bin != 0:
        raise ValueError(f"Unsupported bytesPerBin={bytes_per_bin}")
    out = np.zeros(n_bins, dtype=np.int64)
    pos = 0
    b = 0
    dts = {1: "<u1", 2: "<u2", 4: "<u4"}
    while b < n_bins:
        count, width = struct.unpack_from("<HB", raw, pos)
        pos += 3
        if width:
            out[b:b + count] = np.frombuffer(raw, dtype=dts[width], count=count, offset=pos)
            pos += count * width
        b += count
    return out


@dataclass
class MudHistogram:
    title: str
    counts: np.ndarray
    hist_type: int
    n_bins: int
    bytes_per_bin: int
    fs_per_bin: int
    t0_ps: int
    t0_bin: int
    good_bin1: int
    good_bin2: int
    bkgd1: int
    bkgd2: int
    n_events: int

    @property
    def ns_per_bin(self) -> float:
        """Bin width in ns, decoded as in MUD_getHistSecondsPerBin (mud_friendly.c).

        Small values of fsPerBin are codes for the standard TDC settings:
        below 16 means 0.078125 ns * 2**code, 16 to 28 means
        0.048828125 ns * 2**(code-16). Any larger value is the width in fs.
        """
        fs = self.fs_per_bin
        if fs < 16:
            return 0.078125 * 2.0 ** fs
        if fs < 29:
            return 0.048828125 * 2.0 ** (fs - 16)
        return fs * 1e-6

    @property
    def t0_exact_bin(self) -> float:
        """t0 in fractional bins, from t0_ps (more precise than t0_bin)."""
        if self.t0_ps:
            return self.t0_ps / (self.ns_per_bin * 1e3)
        return float(self.t0_bin)


@dataclass
class IndVar:
    name: str
    description: str
    units: str
    low: float
    high: float
    mean: float
    stddev: float
    skewness: float


@dataclass
class MudRun:
    path: str
    format_id: int = 0
    expt_number: int = 0
    run_number: int = 0
    time_begin: Optional[_dt.datetime] = None
    time_end: Optional[_dt.datetime] = None
    elapsed_sec: int = 0
    title: str = ""
    lab: str = ""
    area: str = ""
    method: str = ""
    apparatus: str = ""
    insert: str = ""
    sample: str = ""
    orient: str = ""
    das: str = ""
    experimenter: str = ""
    temperature_str: str = ""
    field_str: str = ""
    histograms: List[MudHistogram] = field(default_factory=list)
    scalers: Dict[str, int] = field(default_factory=dict)
    ind_vars: Dict[str, IndVar] = field(default_factory=dict)
    comments: List[dict] = field(default_factory=list)

    # ---- convenience -------------------------------------------------------
    def hist(self, title: str) -> MudHistogram:
        """Return the histogram whose title matches `title` (case-insensitive)."""
        for h in self.histograms:
            if h.title.lower() == title.lower():
                return h
        raise KeyError(f"No histogram '{title}' in run {self.run_number}; "
                       f"available: {[h.title for h in self.histograms]}")

    @property
    def hist_titles(self) -> List[str]:
        return [h.title for h in self.histograms]

    @staticmethod
    def _parse_value(s: str):
        """Parse strings such as '129.641(0.026)K' or '-1.01(0.07)G'."""
        m = re.match(r"\s*([-+]?[\d.]+(?:[eE][-+]?\d+)?)\s*(?:\(([\d.eE+-]+)\))?\s*([A-Za-z]*)", s or "")
        if not m:
            return np.nan, np.nan, ""
        val = float(m.group(1))
        err = float(m.group(2)) if m.group(2) else np.nan
        return val, err, m.group(3)

    @property
    def temperature(self) -> float:
        """Mean sample temperature (K) from the run header."""
        return self._parse_value(self.temperature_str)[0]

    @property
    def temperature_err(self) -> float:
        return self._parse_value(self.temperature_str)[1]

    @property
    def field(self) -> float:
        """Mean applied field (G) from the run header (sign is meaningful)."""
        val, _, unit = self._parse_value(self.field_str)
        if unit.lower() == "t":
            val *= 1e4
        elif unit.lower() == "mt":
            val *= 10.0
        return val

    @property
    def field_err(self) -> float:
        return self._parse_value(self.field_str)[1]

    def summary(self) -> str:
        lines = [f"Run {self.run_number}  ({os.path.basename(self.path)})",
                 f"  title      : {self.title}",
                 f"  sample     : {self.sample}   orient: {self.orient}",
                 f"  area/app   : {self.area} / {self.apparatus} / insert {self.insert}",
                 f"  T          : {self.temperature_str}",
                 f"  B          : {self.field_str}",
                 f"  start/end  : {self.time_begin} -> {self.time_end}  ({self.elapsed_sec} s)",
                 "  histograms :"]
        for h in self.histograms:
            lines.append(f"    {h.title:8s} nbins={h.n_bins} ns/bin={h.ns_per_bin:.6f} "
                         f"t0={h.t0_bin} ({h.t0_exact_bin:.2f}) good={h.good_bin1}-{h.good_bin2} "
                         f"bkgd={h.bkgd1}-{h.bkgd2} events={h.n_events}")
        return "\n".join(lines)


def _ts(t: int) -> Optional[_dt.datetime]:
    return _dt.datetime.fromtimestamp(t, tz=_dt.timezone.utc) if t else None


def read_mud_raw(path: str) -> MudRun:
    """Read a MUD (.msr) file into a MudRun that keeps every MUD header field."""
    with open(path, "rb") as f:
        data = f.read()
    run = MudRun(path=path)
    pending_hdr: Optional[dict] = None

    pos = 0
    n = len(data)
    while pos + 12 <= n:
        b = _Buf(data, pos)
        size, sec_id, inst = b.u32(), b.u32(), b.u32()
        if size < 12 or pos + size > n:
            break
        if sec_id == SEC_FIXED:
            b.u32()  # file size
            run.format_id = b.u32()
        elif sec_id == SEC_GRP:
            if run.format_id == 0 and pos == 0:
                run.format_id = inst
            # members follow sequentially; nothing to do but move on
        elif sec_id in (SEC_GEN_RUN_DESC, SEC_TRI_TI_RUN_DESC):
            run.expt_number = b.u32()
            run.run_number = b.u32()
            run.time_begin = _ts(b.u32())
            run.time_end = _ts(b.u32())
            run.elapsed_sec = b.u32()
            for name in ("title", "lab", "area", "method", "apparatus", "insert",
                         "sample", "orient", "das", "experimenter"):
                setattr(run, name, b.string())
            if sec_id == SEC_GEN_RUN_DESC:
                run.temperature_str = b.string()
                run.field_str = b.string()
        elif sec_id == SEC_GEN_HIST_HDR:
            keys = ("hist_type", "n_bytes", "n_bins", "bytes_per_bin", "fs_per_bin", "t0_ps",
                    "t0_bin", "good_bin1", "good_bin2", "bkgd1", "bkgd2", "n_events")
            pending_hdr = {k: b.u32() for k in keys}
            pending_hdr["title"] = b.string()
        elif sec_id == SEC_GEN_HIST_DAT:
            nbytes = b.u32()
            raw = b.raw(nbytes)
            if pending_hdr is None:
                raise ValueError(f"{path}: histogram data without header")
            h = pending_hdr
            counts = _unpack_hist(raw, h["n_bins"], h["bytes_per_bin"])
            run.histograms.append(MudHistogram(
                title=h["title"], counts=counts, hist_type=h["hist_type"], n_bins=h["n_bins"],
                bytes_per_bin=h["bytes_per_bin"], fs_per_bin=h["fs_per_bin"], t0_ps=h["t0_ps"],
                t0_bin=h["t0_bin"], good_bin1=h["good_bin1"], good_bin2=h["good_bin2"],
                bkgd1=h["bkgd1"], bkgd2=h["bkgd2"], n_events=h["n_events"]))
            pending_hdr = None
        elif sec_id == SEC_GEN_SCALER:
            c0, _c1 = b.u32(), b.u32()
            run.scalers[b.string()] = c0
        elif sec_id == SEC_GEN_IND_VAR:
            low, high, mean, std, skew = (b.f64() for _ in range(5))
            name, desc, units = b.string(), b.string(), b.string()
            run.ind_vars[name] = IndVar(name, desc, units, low, high, mean, std, skew)
        elif sec_id == SEC_CMT:
            cid, prev, nxt, t = b.u32(), b.u32(), b.u32(), b.u32()
            run.comments.append(dict(id=cid, time=_ts(t), author=b.string(),
                                     title=b.string(), body=b.string()))
        elif sec_id == SEC_EOF:
            break
        # unknown sections (e.g. SEC_GEN_ARRAY) are skipped via `size`
        pos += size
    return run


def _to_run(m: MudRun) -> Run:
    hs = []
    for h in m.histograms:
        dt_ps = h.ns_per_bin * 1e3
        # MUD bins are 1-based; t0_ps is the centre of the t0 bin, so the 0-based index is t0_ps/dt - 0.5
        t0 = h.t0_ps / dt_ps - 0.5 if h.t0_ps else h.t0_bin - 1.0
        good = (max(h.good_bin1 - 1, 0), min(h.good_bin2 - 1, h.n_bins - 1))
        bkg = (h.bkgd1 - 1, h.bkgd2 - 1) if h.bkgd2 > h.bkgd1 > 0 else None
        hs.append(_Hist(h.title, h.counts, h.ns_per_bin, float(t0), good, bkg, h.n_events,
                        meta=dict(t0_bin=h.t0_bin, t0_ps=h.t0_ps, fs_per_bin=h.fs_per_bin, hist_type=h.hist_type)))
    T, dT, _ = MudRun._parse_value(m.temperature_str)
    meta = dict(expt_number=m.expt_number, method=m.method, apparatus=m.apparatus, insert=m.insert,
                orient=m.orient, das=m.das, experimenter=m.experimenter, temperature_str=m.temperature_str,
                field_str=m.field_str, elapsed_sec=m.elapsed_sec, scalers=m.scalers, comments=m.comments,
                ind_vars={k: vars(v) for k, v in m.ind_vars.items()}, format_id=m.format_id)
    return Run(hs, run_number=m.run_number, title=m.title, sample=m.sample, temperature=T, temperature_err=dT,
               field=m.field, field_err=m.field_err, lab=m.lab, area=m.area, path=m.path,
               time_begin=m.time_begin, time_end=m.time_end, meta=meta)


def read_mud(path: str) -> Run:
    """Read a TRIUMF MUD (.msr) file into a facility-independent :class:`pymusr.run.Run`.

    MUD-specific header fields are kept in ``run.meta`` (independent variables such as
    magnet currents in ``run.meta["ind_vars"]``). Use :func:`read_mud_raw` for the raw MUD structures.
    """
    return _to_run(read_mud_raw(path))
