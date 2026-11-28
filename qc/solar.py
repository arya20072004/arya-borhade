"""Sun position, good to a fraction of a degree (NOAA general solar position
equations). Used to tell day from night and to predict when the sun is highest,
which is an independent check on each logger's clock."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _angles(ts: pd.DatetimeIndex):
    doy = ts.dayofyear.values.astype(float)
    hr = ts.hour.values + ts.minute.values / 60 + ts.second.values / 3600
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)  # fractional year, rad
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))  # minutes
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
            - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))  # rad
    return hr, eot, decl


def elevation_deg(ts: pd.DatetimeIndex, lat: float, lon: float) -> np.ndarray:
    """Solar elevation angle (degrees) at UTC times ts. lon east-positive."""
    hr, eot, decl = _angles(ts)
    true_solar_min = hr * 60 + eot + 4 * lon
    ha = np.deg2rad(true_solar_min / 4 - 180)
    la = np.deg2rad(lat)
    s = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    return np.rad2deg(np.arcsin(np.clip(s, -1, 1)))


def solar_noon_utc_hours(days: pd.DatetimeIndex, lon: float) -> np.ndarray:
    """UTC hour (decimal) at which the sun is highest on each day."""
    noon_guess = days.normalize() + pd.Timedelta(hours=12) - pd.Timedelta(hours=lon / 15)
    _, eot, _ = _angles(pd.DatetimeIndex(noon_guess))
    return 12 - lon / 15 - eot / 60


def ghi_centroid_solar_day(ghi: pd.Series, lon: float, interval_min: int) -> pd.Series:
    """Per day, the sunlight-weighted mean time (UTC decimal hours) - a robust
    estimate of when the logger thinks the sun is highest.

    Each 'day' runs from solar midnight to solar midnight so the whole daylight
    period falls in one day (in Colorado, afternoon sun runs past 00 UTC).
    Values may exceed 24. Timestamps mark the END of each interval, so the
    interval midpoint is used. Days with <90 % of records return NaN."""
    shift_h = -lon / 15  # UTC hour of solar midnight
    g = ghi.clip(lower=0)
    mid = g.index - pd.Timedelta(minutes=interval_min / 2)
    rel = mid - pd.Timedelta(hours=shift_h)  # time since solar midnight
    day = pd.Series(rel.normalize(), index=g.index)
    h = pd.Series((rel - rel.normalize()) / pd.Timedelta(hours=1), index=g.index) + shift_h
    w = g.groupby(day).sum()
    c = (g * h).groupby(day).sum() / w
    n = g.groupby(day).count()
    full = 24 * 60 / interval_min
    ok = (n >= 0.9 * full) & (w > 0)
    c = c.where(ok)
    c.index = pd.DatetimeIndex(c.index)
    return c
