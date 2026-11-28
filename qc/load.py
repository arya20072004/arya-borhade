"""Reading a data pack. Tolerant of small format slips: a bad row is counted
and reported rather than crashing the run."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .gps import parse_nmea
from .model import Station

TS_FORMAT = "%Y-%m-%d %H:%M"


def _read_stations(pack: Path) -> pd.DataFrame:
    p = pack / "stations.csv"
    if not p.exists():
        return pd.DataFrame(columns=["station_id"])
    st = pd.read_csv(p, dtype=str).rename(columns=lambda c: c.strip())
    st["station_id"] = st["station_id"].str.strip()
    return st


def _num(x, default=float("nan")) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def load_pack(pack: Path) -> tuple[dict[str, Station], list[dict], list[str]]:
    """Returns (stations by id, maintenance-log entries, warnings)."""
    pack = Path(pack)
    warnings: list[str] = []
    sheet = _read_stations(pack)
    data_files = {p.stem.strip(): p for p in sorted((pack / "data").glob("*.csv"))}
    gps_files = {p.stem.strip(): p for p in sorted((pack / "gps").glob("*.nmea"))}

    ids = list(dict.fromkeys(list(sheet["station_id"]) + list(data_files)))
    stations: dict[str, Station] = {}
    for sid in ids:
        row = sheet[sheet["station_id"] == sid]
        st = Station(sid=sid)
        if len(row):
            r = row.iloc[0]
            st.lat = _num(r.get("lat"))
            st.lon = _num(r.get("lon"))
            st.elevation_m = _num(r.get("elevation_m"))
            st.interval_min = int(_num(r.get("logger_interval_min"), 10))
            st.name = str(r.get("name", ""))
            st.installed = pd.to_datetime(r.get("installed"), errors="coerce")
        else:
            warnings.append(f"{sid}: no row in stations.csv")
        if sid not in data_files:
            warnings.append(f"{sid}: listed in stations.csv but no data file")
            stations[sid] = st
            continue

        raw = pd.read_csv(data_files[sid], dtype=str, skipinitialspace=True)
        raw.columns = [c.strip() for c in raw.columns]
        ts_col = "timestamp_utc" if "timestamp_utc" in raw.columns else raw.columns[0]
        raw["t_logger"] = pd.to_datetime(raw[ts_col].str.strip(), format=TS_FORMAT, errors="coerce")
        # fall back to a lenient parse for odd formats
        if raw["t_logger"].isna().any():
            miss = raw["t_logger"].isna()
            raw.loc[miss, "t_logger"] = pd.to_datetime(raw.loc[miss, ts_col], errors="coerce")
        raw = raw.drop(columns=[ts_col])
        for c in raw.columns:
            if c != "t_logger":
                raw[c] = pd.to_numeric(raw[c], errors="coerce")
        raw["file_row"] = np.arange(len(raw)) + 2  # 1-based line number in the CSV
        n_bad_ts = int(raw["t_logger"].isna().sum())
        if n_bad_ts:
            warnings.append(f"{sid}: {n_bad_ts} rows with unreadable timestamps dropped")
        st.raw = raw[raw["t_logger"].notna()].reset_index(drop=True)

        if sid in gps_files:
            st.gps, st.gps_stats = parse_nmea(gps_files[sid])
        else:
            warnings.append(f"{sid}: no GPS file")
        stations[sid] = st

    log = read_logbook(pack / "maintenance_log.md")
    return stations, log, warnings


_LOG_LINE = re.compile(r"^\s*[-*]?\s*(\d{4}-\d{2}-\d{2})\s+(S\w+)\s+(.*\S)\s*$")


def read_logbook(path: Path) -> list[dict]:
    """Lines like '2025-03-21  S02  Swapped the pressure board...'."""
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _LOG_LINE.match(line)
        if m:
            d = pd.to_datetime(m.group(1), errors="coerce")
            if pd.notna(d):
                out.append({"date": d, "station_id": m.group(2), "text": m.group(3)})
    return out
