"""Shared data structures: a Station and a Flag."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

# Channels the checks know about. Any other numeric column is still loaded
# (and gets the generic missing-value check) but no physics-based checks.
KNOWN_CHANNELS = [
    "temp_c", "rh_pct", "pressure_hpa", "wind_kmh",
    "wind_dir_deg", "rain_mm", "ghi_wm2",
]

ACTIONS = ("exclude", "correct", "keep")


@dataclass
class Station:
    sid: str
    lat: float = float("nan")
    lon: float = float("nan")
    elevation_m: float = float("nan")
    interval_min: int = 10
    name: str = ""
    installed: Optional[pd.Timestamp] = None

    # raw logger records in file order; column 't_logger' = parsed timestamp
    raw: Optional[pd.DataFrame] = None
    # parsed GPS sentences (see gps.parse_nmea); None if no file
    gps: Optional[pd.DataFrame] = None
    gps_stats: dict = field(default_factory=dict)

    # cleaned series: regular grid indexed by true UTC (end of interval).
    # Clock corrections and de-duplication applied; values untouched.
    df: Optional[pd.DataFrame] = None
    # boolean frame, same shape as df: True = point excluded by a flag.
    # Peer comparisons ignore these points.
    bad: Optional[pd.DataFrame] = None

    @property
    def channels(self) -> list[str]:
        return [c for c in self.df.columns] if self.df is not None else []

    @property
    def step(self) -> pd.Timedelta:
        return pd.Timedelta(minutes=self.interval_min)

    def masked(self, channel: str) -> pd.Series:
        """Channel values with already-excluded points set to NaN."""
        s = self.df[channel]
        return s.where(~self.bad[channel])

    def exclude(self, channel: str, start, end) -> None:
        if channel == "all":
            self.bad.loc[start:end, :] = True
        elif channel in self.bad.columns:
            self.bad.loc[start:end, channel] = True


@dataclass
class Flag:
    station_id: str
    channel: str
    start: pd.Timestamp
    end: pd.Timestamp
    issue: str
    action: str
    note: str
    # internal: which check produced it (not written to flags.csv)
    check: str = ""

    def __post_init__(self):
        assert self.action in ACTIONS, self.action
        self.start = pd.Timestamp(self.start)
        self.end = pd.Timestamp(self.end)
        if self.end < self.start:
            self.start, self.end = self.end, self.start
