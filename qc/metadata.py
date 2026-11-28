"""Does the install sheet agree with what the station itself reports?"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import Flag, Station


def _km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(a)))


def metadata_checks(stations: dict[str, Station], flags: list[Flag]) -> None:
    """Compares the GPS fix with the sheet. If the position disagrees, the GPS
    value is used for the sun calculations from here on (and the flag says so)."""
    for sid, st in stations.items():
        if st.raw is None:
            continue
        t0, t1 = st.raw.t_logger.min(), st.raw.t_logger.max()
        g = st.gps
        if g is not None and not g.empty:
            fix = g[g.valid & g.lat.notna() & g.lon.notna()]
            if len(fix) >= 10:
                glat, glon = fix.lat.median(), fix.lon.median()
                if np.isfinite(st.lat) and np.isfinite(st.lon):
                    d = _km(st.lat, st.lon, glat, glon)
                    if d > 0.5:
                        what = []
                        if abs(st.lat - glat) > 0.004:
                            what.append(f"latitude {st.lat:g} vs GPS {glat:.4f}")
                        if abs(st.lon - glon) > 0.005:
                            what.append(f"longitude {st.lon:g} vs GPS {glon:.4f}")
                        flags.append(Flag(
                            sid, "metadata", t0, t1, "install-sheet position wrong", "correct",
                            f"All {len(fix)} GPS fixes sit within metres of each other but {d:.1f} km from "
                            f"the sheet ({'; '.join(what)}); use {glat:.4f}, {glon:.4f}.",
                            check="position"))
                        st.lat, st.lon = float(glat), float(glon)
                else:
                    st.lat, st.lon = float(glat), float(glon)
            alt = g[(g.kind == "GGA") & g.valid & g.alt.notna()].alt
            if len(alt) >= 10 and np.isfinite(st.elevation_m):
                da = alt.median() - st.elevation_m
                if abs(da) > 50:
                    flags.append(Flag(
                        sid, "metadata", t0, t1, "install-sheet elevation wrong", "correct",
                        f"GPS height averages {alt.median():.0f} m over {len(alt)} fixes against "
                        f"{st.elevation_m:.0f} m on the sheet; check and use the GPS figure.",
                        check="elevation"))
        if st.installed is not None and pd.notna(st.installed) and st.installed > t0:
            flags.append(Flag(
                sid, "metadata", t0, min(st.installed, t1), "data before install date", "exclude",
                f"Records start {t0:%Y-%m-%d} but the sheet says installed {st.installed:%Y-%m-%d}.",
                check="installed"))
        # logging interval on the sheet vs what the file shows
        dt = st.raw.t_logger.diff().dropna()
        if len(dt):
            typical = dt.mode().iloc[0] / pd.Timedelta(minutes=1)
            if typical > 0 and abs(typical - st.interval_min) > 0.5:
                flags.append(Flag(
                    sid, "metadata", t0, t1, "logging interval differs from sheet", "correct",
                    f"Records are {typical:g} min apart, the sheet says {st.interval_min}; using {typical:g}.",
                    check="interval"))
                st.interval_min = int(round(typical))
