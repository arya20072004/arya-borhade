"""NMEA 0183 parsing ($--RMC and $--GGA), with checksum validation.

Sentences with a bad checksum are dropped: a single flipped digit in a
position or time field would otherwise look like a real event."""
from __future__ import annotations

from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd


def checksum_ok(sentence: str) -> bool:
    if not sentence.startswith("$") or "*" not in sentence:
        return False
    body, _, given = sentence[1:].partition("*")
    calc = reduce(lambda a, ch: a ^ ord(ch), body, 0)
    return given.strip()[:2].upper() == f"{calc:02X}"


def _deg(value: str, hemi: str) -> float:
    """ddmm.mmmm / dddmm.mmmm -> signed decimal degrees."""
    try:
        v = float(value)
    except ValueError:
        return np.nan
    d = int(v // 100)
    x = d + (v - 100 * d) / 60
    return -x if hemi in ("S", "W") else x


def parse_nmea(path: Path) -> tuple[pd.DataFrame, dict]:
    rows = []
    stats = {"lines": 0, "bad_checksum": 0, "void_fix": 0, "unparsed": 0}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for order, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            stats["lines"] += 1
            logger_s, _, sentence = line.partition(",")
            if not checksum_ok(sentence):
                stats["bad_checksum"] += 1
                continue
            f = sentence.split("*")[0].split(",")
            kind = f[0][-3:]
            t_log = pd.to_datetime(logger_s.strip(), errors="coerce")
            rec = {"order": order, "t_logger": t_log, "kind": kind, "gps_t": pd.NaT,
                   "lat": np.nan, "lon": np.nan, "alt": np.nan, "nsat": np.nan, "valid": False}
            try:
                if kind == "RMC" and len(f) >= 10:
                    rec["valid"] = f[2] == "A"
                    rec["lat"], rec["lon"] = _deg(f[3], f[4]), _deg(f[5], f[6])
                    if f[1] and f[9]:
                        rec["gps_t"] = pd.to_datetime(f[9] + f[1][:6], format="%d%m%y%H%M%S", errors="coerce")
                elif kind == "GGA" and len(f) >= 10:
                    rec["valid"] = f[6] not in ("", "0")
                    rec["lat"], rec["lon"] = _deg(f[2], f[3]), _deg(f[4], f[5])
                    rec["nsat"] = float(f[7]) if f[7] else np.nan
                    rec["alt"] = float(f[9]) if f[9] else np.nan
                else:
                    stats["unparsed"] += 1
                    continue
            except (ValueError, IndexError):
                stats["unparsed"] += 1
                continue
            if not rec["valid"]:
                stats["void_fix"] += 1
            rows.append(rec)
    df = pd.DataFrame(rows, columns=["order", "t_logger", "kind", "gps_t", "lat", "lon",
                                     "alt", "nsat", "valid"])
    return df, stats
