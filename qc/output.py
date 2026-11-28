"""Tidying flags and writing flags.csv."""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from .model import Flag

COLUMNS = ["station_id", "channel", "start_utc", "end_utc", "issue", "action", "note"]


def merge(flags: list[Flag], gap: pd.Timedelta = pd.Timedelta(hours=1)) -> list[Flag]:
    """Join flags of the same kind on the same channel that touch or overlap."""
    flags = sorted(flags, key=lambda f: (f.station_id, f.channel, f.check, f.issue, f.action, f.start))
    out: list[Flag] = []
    for f in flags:
        p = out[-1] if out else None
        if (p and p.station_id == f.station_id and p.channel == f.channel and p.check == f.check
                and p.issue == f.issue and p.action == f.action
                and f.start <= p.end + (pd.Timedelta(hours=30) if f.check == "ghi_sun" else gap)
                and p.check not in ("limits",)):
            p.end = max(p.end, f.end)
        else:
            out.append(f)
    return out


# Words that tie a volunteer note to a channel. A note only counts as
# evidence for a flag if it is about the same thing.
TOPICS = {
    "temp_c": r"temp|shield|paint|fence|sun|spider|radiation|hot|warm|cold",
    "rh_pct": r"humid|\brh\b|wet|fog|shield",
    "pressure_hpa": r"pressure|baro",
    "wind_kmh": r"wind|anemo|cup|spin",
    "wind_dir_deg": r"wind|vane|direction",
    "rain_mm": r"rain|gauge|funnel|bucket|leaves|nest|tip",
    "ghi_wm2": r"sun|solar|pyrano|radiation|light|snow",
    "all": r".",
}


def annotate_with_log(flags: list[Flag], log: list[dict]) -> None:
    """Add the matching volunteer note if one about the same topic falls in
    the flagged period (or the day either side). Problems found as gradual
    build-ups also look back a week, since the cause predates detection.
    Single-point flags are left alone: a routine visit near a one-off spike
    is coincidence, not evidence."""
    import re
    for f in flags:
        if f.channel == "metadata":
            continue
        if f.end - f.start < pd.Timedelta(hours=1) and f.check not in ("rain_dump",):
            continue
        back = 7 if f.check in ("temp_radiation", "rain_blocked") else 1
        lo = f.start.normalize() - pd.Timedelta(days=back)
        hi = f.end.normalize() + pd.Timedelta(days=1)
        pat = re.compile(TOPICS.get(f.channel, r"."), re.I)
        hits = [e for e in log if e["station_id"] == f.station_id and lo <= e["date"] <= hi
                and pat.search(e["text"])]
        if not hits:
            continue
        # prefer the entry closest to the start of the problem
        e = min(hits, key=lambda e: abs(e["date"] - f.start.normalize()))
        text = e["text"]
        if len(text) > 70:
            text = text[:67].rsplit(" ", 1)[0] + "..."
        f.note = f.note.rstrip(".") + f' (log {e["date"]:%Y-%m-%d}: "{text}").'
        # A bias that builds up gradually is only *statistically* visible some
        # days after it begins. If the volunteers wrote down a change to that
        # very thing shortly before, exclude from that date: losing a few good
        # days costs less than letting biased ones into the summary.
        if f.check == "temp_radiation" and f.action == "exclude" and e["date"] < f.start.normalize():
            detected = f.start
            f.start = e["date"]
            f.note = (f.note.rstrip(".") + f"; clearly detectable from {detected:%Y-%m-%d}, "
                      f"excluded from the log date to be safe.")


def write_csv(flags: list[Flag], path: Path) -> None:
    flags = sorted(flags, key=lambda f: (f.station_id, f.start, f.channel))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for f in flags:
            w.writerow([f.station_id, f.channel, f"{f.start:%Y-%m-%d %H:%M}", f"{f.end:%Y-%m-%d %H:%M}",
                        f.issue, f.action, f.note])
