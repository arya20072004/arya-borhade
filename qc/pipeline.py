"""The order the checks run in, and why.

1. metadata   - fix the station's position first: the sun checks need it.
2. timing     - put every record at its true UTC time, drop repeats,
                lay out a regular grid. Everything after compares stations
                at the same instant, so this must come first.
3. values     - single-station checks (impossible values, error codes,
                stuck sensors). These mark points as excluded so that...
4. peers/rain - ...the comparisons with neighbours use only good points.
Sun timing runs twice: once on the raw records of loggers without GPS
(to correct their clocks before anything else), and once on the grid as a
safety net, before the single-station sun checks can mask the evidence.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import metadata, peers, rain, timing, values
from .load import load_pack
from .model import Flag
from .output import annotate_with_log, merge


def run(pack: Path, verbose: bool = True) -> list[Flag]:
    stations, log, warnings = load_pack(Path(pack))
    flags: list[Flag] = []
    say = print if verbose else (lambda *a, **k: None)
    for w in warnings:
        say("note:", w)

    metadata.metadata_checks(stations, flags)

    recs = {}
    for sid, st in stations.items():
        if st.raw is None or st.raw.empty:
            continue
        recs[sid] = timing.correct_clock(st, flags)
    timing.solar_clock_correction(stations, recs, flags)
    recs = {sid: timing.dedupe(stations[sid], r, flags) for sid, r in recs.items()}
    if not recs:
        raise SystemExit("No station data found - is this the pack folder (with data/*.csv)?")
    start = min(r.t.min() for r in recs.values())
    end = max(r.t.max() for r in recs.values())
    for sid, r in recs.items():
        timing.build_grid(stations[sid], r, start, end, flags)

    live = {s: st for s, st in stations.items() if st.df is not None}
    timing.solar_timing_check(live, flags)
    for st in live.values():
        values.missing_values(st, flags)
        values.hard_limits_and_spikes(st, flags)
        values.stuck_values(st, flags)
    rh = pd.DataFrame({s: st.masked("rh_pct") for s, st in live.items() if "rh_pct" in st.df})
    for sid, st in live.items():
        others = rh.drop(columns=sid).median(axis=1) if sid in rh and rh.shape[1] > 2 else None
        values.humidity_saturation(st, others, flags)

    peers.pressure_check(live, flags)
    peers.wind_check(live, flags)
    rain.rain_checks(live, flags)
    peers.temperature_checks(live, flags)
    peers.sunlight_check(live, flags)
    for st in live.values():
        values.sunlight_vs_sun(st, flags)
    # where the clock itself is known to be wrong, "sun at night" is a
    # symptom of that, not a second problem
    clocks = [f for f in flags if f.check == "clock_residual"]
    flags = [f for f in flags if not (f.check == "ghi_sun" and any(
        c.station_id == f.station_id and c.start <= f.end and c.end >= f.start for c in clocks))]

    flags = merge(flags)
    annotate_with_log(flags, log)

    if verbose:
        for sid, st in stations.items():
            gs = st.gps_stats
            if gs:
                say(f"{sid}: GPS {gs['lines']} sentences, {gs['bad_checksum']} bad checksum "
                    f"(dropped), {gs['void_fix']} without a fix")
    return flags
