"""Checks that compare a station with the rest of the network.

Eight stations within ~130 km see the same weather systems, so a station that
suddenly starts disagreeing with the others - by a fixed amount, a fixed
factor, or only when the sun is out - has most likely changed, not the
weather. The comparison is always against the median of the OTHER stations,
using points not already excluded, so one bad station can't drag the
reference."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .changepoint import find_steps, refine_break, segments
from .model import Flag, Station

G, RD, LAPSE = 9.80665, 287.05, 0.0065


def _frame(stations: dict[str, Station], channel: str) -> pd.DataFrame:
    cols = {sid: st.masked(channel) for sid, st in stations.items()
            if st.df is not None and channel in st.df}
    return pd.DataFrame(cols)


def _others(df: pd.DataFrame, sid: str, min_n: int = 2) -> pd.Series:
    o = df.drop(columns=sid)
    return o.median(axis=1).where(o.notna().sum(axis=1) >= min_n)


# ---------------------------------------------------------------- pressure
def pressure_check(stations: dict[str, Station], flags: list[Flag]) -> None:
    sts = {s: st for s, st in stations.items()
           if st.df is not None and "pressure_hpa" in st.df and np.isfinite(st.elevation_m)}
    if len(sts) < 3:
        return
    z = pd.Series({s: st.elevation_m for s, st in sts.items()})
    zref = float(z.median())
    T = _frame(sts, "temp_c") if all("temp_c" in st.df for st in sts.values()) else None
    if T is not None:
        Tn = T.add(LAPSE * (z - zref), axis=1).median(axis=1).interpolate(limit=36)
    else:
        Tn = pd.Series(10.0, index=_frame(sts, "pressure_hpa").index)
    P = _frame(sts, "pressure_hpa")
    # hypsometric equation: bring every station to the network's median height
    red = pd.DataFrame({s: P[s] * np.exp(G * (z[s] - zref) /
                                         (RD * (Tn - LAPSE * (z[s] - zref) / 2 + 273.15)))
                        for s in sts})
    for sid, st in sts.items():
        resid = red[sid] - _others(red, sid)
        hourly = resid.resample("1h").mean().where(resid.resample("1h").count() >= 3)
        breaks = find_steps(hourly, min_size=24, min_shift=2.0, z=8)
        if not breaks and hourly.notna().sum() > 48 and abs(hourly.median()) > 3:
            implied = hourly.median() / (P[sid].median() / (RD * 280 / G))
            flags.append(Flag(
                sid, "metadata", resid.dropna().index.min(), resid.dropna().index.max(),
                "pressure does not fit listed elevation", "keep",
                f"Pressure is a steady {hourly.median():+.1f} hPa off what its listed {st.elevation_m:.0f} m "
                f"predicts from the other stations: either the elevation is ~{abs(implied):.0f} m "
                f"{'too high' if implied > 0 else 'too low'} or the barometer has a fixed offset.",
                check="pressure_level"))
            continue
        _level_shift_flags(st, sid, "pressure_hpa", resid, hourly, breaks, flags,
                           unit="hPa", window=pd.Timedelta(hours=3), min_shift=2.0)


def _level_shift_flags(st, sid, channel, resid10, coarse, breaks, flags, unit, window,
                       min_shift):
    refined = [refine_break(resid10, b, pd.Timedelta(hours=12), window) for b in breaks]
    segs = segments(resid10, [t for t, _, _ in refined])
    if len(segs) < 2:
        return
    base = min(range(len(segs)), key=lambda i: abs(segs[i][2]))
    b_level = segs[base][2]
    for i, (a, e, level, n) in enumerate(segs):
        if i == base:
            continue
        shift = level - b_level
        # an instrument fault (new board, bad calibration) persists for days;
        # a one-day blip against the neighbours is weather
        if abs(shift) < min_shift or (e - a) < pd.Timedelta(days=2):
            continue
        # was the change sudden (sensor swap / fault) or gradual (weather)?
        # Sudden = the jump at the edge carries most of the shift AND is far
        # bigger than such jumps normally are at this station.
        edges = []
        if i > 0:
            edges.append(refined[i - 1])
        if i < len(segs) - 1:
            edges.append(refined[i])
        sharp = any(abs(d) >= 0.6 * abs(shift) and z >= 6 for _, d, z in edges)
        if not sharp and len(edges) == 2:
            # in and out of a bump: two jumps of opposite sign, each carrying
            # the shift - weather rarely does that, a swapped-and-restored
            # sensor does
            (_, d1, z1), (_, d2, z2) = edges
            sharp = (np.sign(d1) == -np.sign(d2) and min(z1, z2) >= 3.5
                     and min(abs(d1), abs(d2)) >= 0.6 * abs(shift)
                     and (e - a) >= pd.Timedelta(days=3))
        seg_std = resid10[a:e].resample("1h").mean().std()
        base_std = resid10[segs[base][0]:segs[base][1]].resample("1h").mean().std()
        if not sharp:
            # A big departure that came on gradually is the weather (snow
            # cover, inversions), not the instrument. Say so, don't exclude.
            if abs(shift) >= 2 * min_shift and (e - a) >= pd.Timedelta(days=2):
                flags.append(Flag(
                    sid, channel, a, e, f"{abs(shift):.1f} {unit} {'above' if shift > 0 else 'below'} usual vs neighbours",
                    "keep",
                    f"Reads {abs(shift):.1f} {unit} {'higher' if shift > 0 else 'lower'} relative to the other "
                    f"stations than usual, but the difference builds and fades over hours like weather "
                    f"rather than jumping like a sensor fault, so it is treated as real.",
                    check=f"{channel}_drift"))
            continue
        stable = seg_std < 1.5 * base_std + 0.3
        act = "correct" if stable else "exclude"
        how = (f"subtract {shift:.1f} {unit}" if shift > 0 else f"add {abs(shift):.1f} {unit}")
        flags.append(Flag(
            sid, channel, a, e, f"sudden {abs(shift):.1f} {unit} {'jump' if shift > 0 else 'drop'} vs neighbours",
            act,
            f"Relative to the other stations it reads {segs[base][2]:+.1f} {unit} before and "
            f"{level:+.1f} {unit} after a step within one reading at {a:%Y-%m-%d %H:%M}, and holds "
            f"steady at the new level" + (f"; {how}." if act == "correct" else
                                           " but too unsteadily to correct, so exclude."),
            check=f"{channel}_step"))
        st.exclude(channel, a, e)


# -------------------------------------------------------------------- wind
UNIT_FACTORS = [(3.6, "readings look like m/s logged as km/h: multiply by 3.6"),
                (1 / 3.6, "readings look like km/h treated as m/s: divide by 3.6"),
                (1.852, "readings look like knots: multiply by 1.852"),
                (1.609, "readings look like mph: multiply by 1.609")]


def _wind_candidates(stations, W: pd.DataFrame) -> list[dict]:
    """Possible scale changes at every station, against current neighbours."""
    out = []
    for sid in W:
        st = stations[sid]
        peer = _others(W, sid)
        s6 = W[sid].resample("6h").sum(min_count=27)
        p6 = peer.resample("6h").sum(min_count=27)
        n6 = peer.resample("6h").count()
        ok = (p6 / n6) >= 4  # only windows with some wind to compare
        lr = np.log((s6 + 1) / (p6 + 1)).where(ok)
        breaks = find_steps(lr, min_size=4, min_shift=np.log(1.6), z=8)
        if not breaks:
            continue
        x10 = np.log((W[sid].rolling(6, min_periods=3).mean() + 0.5) /
                     (peer.rolling(6, min_periods=3).mean() + 0.5))
        refined = [refine_break(x10, b, pd.Timedelta(hours=12), pd.Timedelta(hours=12))[0] for b in breaks]
        edges = [W.index.min()] + refined + [W.index.max() + st.step]
        # level of each segment = total wind here / total at the neighbours.
        # (A median of short-window ratios is biased by calm spells.)
        segs = []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (W.index >= a) & (W.index < b) & W[sid].notna() & peer.notna()
            if m.sum() < 36:
                continue
            segs.append((a, b - st.step, float(W[sid][m].sum() / peer[m].sum())))
        if len(segs) < 2:
            continue
        base = min(range(len(segs)), key=lambda i: abs(np.log(segs[i][2])))
        for i, (a, e, ratio) in enumerate(segs):
            if i == base:
                continue
            factor = segs[base][2] / ratio
            if abs(np.log(factor)) < np.log(1.6):
                continue
            near = min(UNIT_FACTORS, key=lambda u: abs(np.log(factor / u[0])))
            unit = near if abs(np.log(factor / near[0])) < np.log(1.12) else None
            base_days = sum((sb - sa) / pd.Timedelta(days=1) for j, (sa, sb, _) in enumerate(segs) if j == base)
            out.append(dict(sid=sid, a=a, e=e, ratio=ratio, base=segs[base][2], factor=factor, unit=unit,
                            base_days=base_days))
    return out


def wind_check(stations: dict[str, Station], flags: list[Flag]) -> None:
    """Wind speed scale changes (new anemometer, wrong units).

    One broken station shifts the neighbour median that every other station
    is compared with, which can make a healthy station look broken. So this
    works like a person would: accept the most convincing fault, remove that
    station's bad stretch from the reference, and look again. A change that
    is exactly a unit conversion is the most convincing; an unexplained
    factor must be at least x3 and last 3 days to be called a fault at all."""
    for _ in range(12):
        W = _frame(stations, "wind_kmh")
        if W.shape[1] < 3:
            return
        cands = _wind_candidates(stations, W)
        unit = [c for c in cands if c["unit"]]
        # without a unit to explain it, only a big, lasting change counts:
        # ridge-top and valley winds can differ 2-3x for days in real storms
        other = [c for c in cands if not c["unit"] and abs(np.log(c["factor"])) >= np.log(3.0)
                 and (c["e"] - c["a"]) >= pd.Timedelta(days=3)]
        pick = (max(unit, key=lambda c: abs(np.log(c["factor"]))) if unit else
                max(other, key=lambda c: abs(np.log(c["factor"]))) if other else None)
        if pick is None:
            return
        c, st = pick, stations[pick["sid"]]
        if c["unit"]:
            short = (f"; only {c['base_days']:.0f} days of normal record to compare with, so the fit is rough"
                     if c["base_days"] < 7 else "")
            act, tail = "correct", f"{c['unit'][1]} (best fit from neighbours: x{c['factor']:.2f}{short})."
        else:
            act, tail = "exclude", f"no standard unit explains a factor of {c['factor']:.2f}, so exclude."
        flags.append(Flag(
            c["sid"], "wind_kmh", c["a"], c["e"], f"wind speed scale changed (x{1 / c['factor']:.2f})", act,
            f"From {c['a']:%Y-%m-%d %H:%M} total wind here is {c['ratio']:.2f} of the other stations' "
            f"median against {c['base']:.2f} in the rest of the record, an abrupt change; {tail}",
            check="wind_scale"))
        st.exclude("wind_kmh", c["a"], c["e"])


# ------------------------------------------------------------- temperature
def _solar_day(index: pd.DatetimeIndex, lon: float) -> pd.DatetimeIndex:
    return (index - pd.Timedelta(hours=-lon / 15 if np.isfinite(lon) else 7)).normalize()


def _pooled_sun_slopes(resid: pd.Series, ghi: pd.Series, day: pd.DatetimeIndex,
                       half_width: int = 3) -> pd.Series:
    """Per day, the slope of (station - neighbours) temperature against
    sunshine, fitted over a +-3-day window (one day alone is dominated by
    that day's weather). Units: deg C per 1000 W/m2."""
    df = pd.DataFrame({"r": resid, "g": ghi, "d": day}).dropna()
    df = df[df.g > 50]
    days = np.array(sorted(df.d.unique()))
    out = {}
    for i, d in enumerate(days):
        lo, hi = days[max(0, i - half_width)], days[min(len(days) - 1, i + half_width)]
        w = df[(df.d >= lo) & (df.d <= hi)]
        if len(w) >= 200 and w.g.max() - w.g.min() > 400:
            out[d] = np.polyfit(w.g, w.r, 1)[0] * 1000
    return pd.Series(out, dtype=float)


def temperature_checks(stations: dict[str, Station], flags: list[Flag]) -> None:
    sts = {s: st for s, st in stations.items()
           if st.df is not None and "temp_c" in st.df and np.isfinite(st.elevation_m)}
    if len(sts) < 3:
        return
    z = pd.Series({s: st.elevation_m for s, st in sts.items()})

    def lapse_adjusted():
        return _frame(sts, "temp_c").add(LAPSE * (z - z.median()), axis=1)

    T = lapse_adjusted()
    Gh = _frame(sts, "ghi_wm2") if all("ghi_wm2" in st.df for st in sts.values()) else None

    # --- (a) warm bias that grows with sunshine (radiation shield / siting).
    # Some stations always run a little warmer in sun; what matters is one
    # station pulling away from the rest on the same days.
    if Gh is not None:
        S = {}
        for sid, st in sts.items():
            resid = T[sid] - _others(T, sid)
            g = Gh[sid].fillna(_others(Gh, sid))
            S[sid] = _pooled_sun_slopes(resid, g, _solar_day(resid.index, st.lon))
        S = pd.DataFrame(S)
        for sid in S:
            rel = (S[sid] - S.drop(columns=sid).median(axis=1)).dropna()
            hot = rel > 2.5
            # must persist for a week (one-day gaps allowed): a few odd days
            # are weather, e.g. snow lying at one station only
            filled = hot | (hot.shift(1, fill_value=False) & hot.shift(-1, fill_value=False))
            run_len = filled.groupby((filled != filled.shift()).cumsum()).transform("sum")
            if not (run_len[filled] >= 7).any():
                continue
            hot = filled & (run_len >= 7)
            first = hot[hot].index.min()
            onset = first
            for d, v in rel[rel.index < first][::-1].items():
                if v > 1.0:
                    onset = d
                else:
                    break
            st = sts[sid]
            to_utc = pd.Timedelta(hours=-st.lon / 15 if np.isfinite(st.lon) else 7)
            a = onset + to_utc
            e = st.df.index.max() if hot.iloc[-3:].any() else hot[hot].index.max() + to_utc + pd.Timedelta(days=1)
            early = S[sid][S.index < onset].median()
            flags.append(Flag(
                sid, "temp_c", a, e, "reads too warm in sunshine (shield/siting)", "exclude",
                f"Its daytime excess over the other stations grows with sunshine from about {early:.1f} "
                f"to {S[sid].max():.1f} deg C per 1000 W/m2 (others: {S.drop(columns=sid).max().median():.1f}) "
                "while night readings still agree, so sunlight is reaching the sensor; too variable to correct.",
                check="temp_radiation"))
            st.exclude("temp_c", a, e)
        T = lapse_adjusted()

    # --- (b) sudden offsets (sensor swapped or recalibrated)
    for sid, st in sts.items():
        resid = T[sid] - _others(T, sid)
        hourly = resid.resample("1h").mean().where(resid.resample("1h").count() >= 3)
        breaks = find_steps(hourly, min_size=48, min_shift=1.5, z=8)
        if breaks:
            _level_shift_flags(st, sid, "temp_c", resid, hourly, breaks, flags,
                               unit="deg C", window=pd.Timedelta(hours=2), min_shift=1.5)


# ---------------------------------------------------------------- sunlight
def sunlight_check(stations: dict[str, Station], flags: list[Flag]) -> None:
    Gh = _frame(stations, "ghi_wm2")
    if Gh.shape[1] < 3:
        return
    for sid in Gh:
        st = stations[sid]
        day = _solar_day(Gh.index, st.lon)
        own = Gh[sid].groupby(day).sum(min_count=130) / 6       # Wh/m2
        peer = _others(Gh, sid).groupby(day).sum(min_count=130) / 6
        ratio = own / peer
        bad = (peer > 1500) & ((ratio < 0.4) | (ratio > 1.8))
        rid = (bad != bad.shift()).cumsum()
        for _, r in bad[bad].groupby(rid[bad]):
            a = r.index.min() + pd.Timedelta(hours=-st.lon / 15)
            e = r.index.max() + pd.Timedelta(hours=-st.lon / 15 + 24) - st.step
            rr = ratio[r.index]
            low = rr.median() < 1
            flags.append(Flag(
                sid, "ghi_wm2", a, e, "sunlight sensor covered or shaded" if low else "sunlight reads far too high",
                "exclude",
                f"Daily sunshine is {rr.median():.0%} of the other stations' on {len(r)} day(s) when they "
                "saw plenty of sun" + (" - snow, dirt or shade on the sensor." if low else "."),
                check="ghi_ratio"))
            st.exclude("ghi_wm2", a, e)
