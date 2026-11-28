"""Checks that need only one station's own record."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import solar
from .model import Flag, Station

# Values outside these can't be real at a surface station here.
HARD_LIMITS = {
    "temp_c": (-50, 50),
    "rh_pct": (0, 102),          # sensors are +-2 %, so 100-102 is tolerated
    "pressure_hpa": (500, 1080),
    "wind_kmh": (0, 200),
    "wind_dir_deg": (0, 360),
    "rain_mm": (0, 30),          # per 10 min
    "ghi_wm2": (-5, 1500),
}
# Values loggers commonly write when a sensor is unplugged / not responding
# (85.0 is the power-on value of DS18B20-type probes, -40 the bottom of range).
ERROR_CODES = {"temp_c": [85.0, -40.0, -99.9, -999, -9999],
               "rh_pct": [-99.9, -999, -9999],
               "pressure_hpa": [-99.9, -999, -9999, 0.0]}
# A jump this big from the surrounding half hour and back is not weather.
SPIKE = {"temp_c": 8.0, "rh_pct": 35.0, "pressure_hpa": 4.0}
# Longest natural runs of identical values seen in this pack were 9 records
# (90 min) for temperature/humidity/pressure; these are well beyond that.
STUCK_RECORDS = {"temp_c": 24, "rh_pct": 24, "pressure_hpa": 24,
                 "wind_kmh": 12, "wind_dir_deg": 18}

UNITS = {"temp_c": " deg C", "rh_pct": " %", "pressure_hpa": " hPa", "wind_kmh": " km/h",
         "wind_dir_deg": " deg", "rain_mm": " mm", "ghi_wm2": " W/m2"}


def _runs(mask: pd.Series):
    """Yield sub-series for each contiguous True run."""
    mask = mask.fillna(False).astype(bool)
    rid = (mask != mask.shift()).cumsum()
    for _, r in mask[mask].groupby(rid[mask]):
        yield r


def _hours(n: int, st: Station) -> str:
    return f"{n * st.interval_min / 60:.1f} h"


def missing_values(st: Station, flags: list[Flag]) -> None:
    """Record present but a channel empty (gaps where the whole record is
    missing are reported by timing.build_grid)."""
    row_present = st.df.notna().any(axis=1)
    for c in st.channels:
        m = st.df[c].isna() & row_present
        for r in _runs(m):
            if len(r) >= 3:
                flags.append(Flag(st.sid, c, r.index.min(), r.index.max(), "channel empty", "exclude",
                                  f"{len(r)} records have no {c} value while other channels were logged.",
                                  check="missing"))


def hard_limits_and_spikes(st: Station, flags: list[Flag]) -> None:
    for c, (lo, hi) in HARD_LIMITS.items():
        if c not in st.df:
            continue
        x = st.masked(c)
        out = (x < lo) | (x > hi)
        codes = ERROR_CODES.get(c, [])
        med = x.rolling(7, center=True, min_periods=3).median()
        # median of neighbours excluding the point itself
        nb = pd.concat([x.shift(k) for k in (-3, -2, -1, 1, 2, 3)], axis=1).median(axis=1)
        # a spike leaves AND comes back: far from both the reading before and
        # the reading after, in the same direction (a real step only does one)
        thr = SPIKE.get(c, np.inf)
        up, dn = x - x.shift(1), x - x.shift(-1)
        spike = ((x - nb).abs() > thr) & (up.abs() > thr) & (dn.abs() > thr) & (np.sign(up) == np.sign(dn))
        is_code = x.isin(codes) & ((x - nb).abs() > 3)
        bad = out | spike | is_code
        if c == "rh_pct":
            bad = (out & (x < lo)) | spike | is_code   # >100 handled by humidity_saturation
        for r in _runs(bad):
            v = x[r.index]
            if v.isin(codes).all():
                issue = f"sensor error code {v.iloc[0]:g}"
                note = (f"Logged {v.iloc[0]:g}{UNITS.get(c, '')} while the readings either side are "
                        f"about {nb[r.index].median():.1f}; this is a value loggers write when the sensor does not answer.")
            elif ((v < lo) | (v > hi)).any():
                issue = "physically impossible value"
                note = (f"{c} = {v.iloc[0]:g} is outside the possible range {lo} to {hi}.")
            else:
                issue = "isolated spike"
                note = (f"{c} jumps to {v.iloc[0]:g} from about {nb[r.index].median():.1f} and straight back, "
                        "faster than the air can change.")
            flags.append(Flag(st.sid, c, r.index.min(), r.index.max(), issue, "exclude", note,
                              check="limits"))
            st.exclude(c, r.index.min(), r.index.max())


def stuck_values(st: Station, flags: list[Flag]) -> None:
    for c, n_min in STUCK_RECORDS.items():
        if c not in st.df:
            continue
        x = st.masked(c)
        same = x.eq(x.shift()) & x.notna()
        start_of_run = ~same
        rid = start_of_run.cumsum()
        size = x.groupby(rid).transform("size")
        cand = (size >= n_min) & x.notna()
        if c == "wind_kmh":
            cand &= x > 0          # calm spells handled separately
        if c == "rh_pct":
            cand &= x < 99.5       # saturation handled separately
        if c == "wind_dir_deg" and "wind_kmh" in st.df:
            # a vane at rest in calm air legitimately repeats its last direction
            moving = st.df["wind_kmh"].rolling(n_min, min_periods=1).mean() > 3
            cand &= moving.groupby(rid).transform("mean") > 0.8
        for r in _runs(cand):
            v = x[r.index[0]]
            flags.append(Flag(
                st.sid, c, r.index.min(), r.index.max(), "sensor stuck on one value", "exclude",
                f"{c} reads exactly {v:g}{UNITS.get(c, '')} for {len(r)} records in a row "
                f"({_hours(len(r), st)}); the longest natural repeat elsewhere is under 2 h.",
                check="stuck"))
            st.exclude(c, r.index.min(), r.index.max())


def humidity_saturation(st: Station, peers_rh: pd.Series | None, flags: list[Flag]) -> None:
    """RH stuck at/above 100 % for many hours while the air around is dry
    usually means a wet or failed humidity sensor."""
    if "rh_pct" not in st.df:
        return
    x = st.masked("rh_pct")
    sat = x >= 99
    for r in _runs(sat):
        n = len(r)
        mx = x[r.index].max()
        peer = peers_rh[r.index].median() if peers_rh is not None else np.nan
        if n >= 72:  # 12 h
            if not np.isfinite(peer) or peer < 85:
                extra = f" (up to {mx:g} %)" if mx > 100.5 else ""
                flags.append(Flag(
                    st.sid, "rh_pct", r.index.min(), r.index.max(), "humidity stuck at saturation",
                    "exclude",
                    f"Reads 100 %{extra} for {_hours(n, st)} without a break while the other stations "
                    f"average {peer:.0f} %, so the sensor is wet or failed rather than in fog.",
                    check="rh_saturation"))
                st.exclude("rh_pct", r.index.min(), r.index.max())
            else:
                flags.append(Flag(
                    st.sid, "rh_pct", r.index.min(), r.index.max(), "long spell at 100 % humidity",
                    "keep",
                    f"Saturated for {_hours(n, st)}, but the other stations average {peer:.0f} % too, "
                    "so this looks like real fog or cloud.", check="rh_saturation"))
        elif mx > 102:
            flags.append(Flag(
                st.sid, "rh_pct", r.index.min(), r.index.max(), "humidity above 100 %", "exclude",
                f"Reads {mx:g} %, more than a humidity sensor's tolerance allows.", check="rh_saturation"))
            st.exclude("rh_pct", r.index.min(), r.index.max())


def sunlight_vs_sun(st: Station, flags: list[Flag]) -> None:
    """Sunlight when the sun is down, or more than the sun can deliver."""
    if "ghi_wm2" not in st.df or not (np.isfinite(st.lat) and np.isfinite(st.lon)):
        return
    mid = st.df.index - st.step / 2
    elev = pd.Series(solar.elevation_deg(mid, st.lat, st.lon), index=st.df.index)
    # The sunshine values in a pack can be hourly averages smeared over the
    # hour, so test against the highest sun within +-1 h, not the instant.
    n = int(pd.Timedelta(hours=1) / st.step)
    elev = elev.rolling(2 * n + 1, center=True, min_periods=1).max()
    limit = np.maximum(0, 1.15 * 1361 * np.sin(np.deg2rad(elev))) + 40
    x = st.masked("ghi_wm2")
    night = (elev < -3) & (x > 30)
    over = (elev >= -3) & (x > limit)
    for mask, issue, how in ((night, "sunlight logged at night", "the sun was below the horizon"),
                             (over, "more sunlight than possible", "this exceeds what a clear sky can deliver")):
        for r in _runs(mask):
            flags.append(Flag(
                st.sid, "ghi_wm2", r.index.min(), r.index.max(), issue, "exclude",
                f"Up to {x[r.index].max():.0f} W/m2 logged when {how} at this site, even allowing an hour of timing slack.", check="ghi_sun"))
            st.exclude("ghi_wm2", r.index.min(), r.index.max())
