"""Tipping-bucket rain gauge checks.

Rain is patchy, so one station missing a shower proves nothing. The checks
only fire when the evidence is overwhelming: a whole wet day elsewhere with
not one tip here, or a downpour here that no other station saw at all."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import Flag, Station


def rain_checks(stations: dict[str, Station], flags: list[Flag]) -> None:
    R = pd.DataFrame({s: st.masked("rain_mm") for s, st in stations.items()
                      if st.df is not None and "rain_mm" in st.df})
    if R.shape[1] < 3:
        return
    for sid in R:
        st = stations[sid]
        x = R[sid]
        others = R.drop(columns=sid)

        # --- dumps: big 10-min totals with every neighbour dry for +-1 h
        near = others.rolling(13, center=True, min_periods=1).sum()
        wet_nb = (near > 0).sum(axis=1)
        dump = (x >= 3.0) & (wet_nb == 0)
        dump = dump | ((x > 0) & (dump.shift(1, fill_value=False) | dump.shift(-1, fill_value=False))
                       & (wet_nb == 0))
        dumps = []
        rid = (dump != dump.shift()).cumsum()
        for _, r in dump[dump].groupby(rid[dump]):
            tot = x[r.index].sum()
            dumps.append((r.index.min(), r.index.max()))
            flags.append(Flag(
                sid, "rain_mm", r.index.min(), r.index.max(), "rain burst no neighbour saw", "exclude",
                f"{tot:.1f} mm in {len(r) * st.interval_min} min while every other station was dry for "
                "an hour either side - water released from the gauge (cleaning or blockage), not rain.",
                check="rain_dump"))
            st.exclude("rain_mm", r.index.min(), r.index.max())

        # --- blocked funnel: dry here on days that were clearly wet elsewhere
        day_own = x.resample("1D").sum(min_count=130)
        day_oth = others.resample("1D").sum(min_count=130)
        peer_med = day_oth.median(axis=1)
        frac_wet = (day_oth >= 2).sum(axis=1) / day_oth.notna().sum(axis=1)
        missed = (day_own == 0) & (peer_med >= 4) & (frac_wet >= 0.6)
        # one dry day amid patchy showers proves little; need a real soaking missed
        if not missed.any() or peer_med[missed].sum() < 10:
            continue
        # group missed days that are separated only by days with ~no rain anywhere
        informative = (peer_med >= 1) | missed
        days = missed[informative]
        rid = (days != days.shift()).cumsum()
        for _, r in days[days].groupby(rid[days]):
            if peer_med[r.index].sum() < 10:
                continue
            first, last = r.index.min(), r.index.max()
            tips = x[x > 0]
            before = tips[tips.index < first]
            after = tips[tips.index > last + pd.Timedelta(days=1)]
            last_tip = before.index.max() if len(before) else x.index.min()
            # conservative start: right after the last tip, unless that's ages ago
            start = last_tip + st.step if first - last_tip <= pd.Timedelta(days=10) else first
            nxt = after.index.min() if len(after) else x.index.max()
            for a, b in dumps:  # if it ended in a dump, the dump is its own flag
                if a >= last and a <= nxt:
                    nxt = a
            end = nxt - st.step
            missed_mm = float(peer_med[r.index].sum())
            flags.append(Flag(
                sid, "rain_mm", start, end, "rain gauge blocked", "exclude",
                f"Not one tip on {len(r)} day(s) when the other stations' median was {missed_mm:.0f} mm "
                f"in total; the last tip before was {last_tip:%Y-%m-%d %H:%M}, so the funnel was likely blocked from then.",
                check="rain_blocked"))
            st.exclude("rain_mm", start, end)
