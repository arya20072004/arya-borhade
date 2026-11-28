"""Is each record stamped with the right time?

Order matters: (1) fix logger-clock offsets using GPS, (2) then look for
repeated / conflicting records, (3) then put everything on a regular grid and
report gaps. Doing (2) before (1) would mistake a clock that jumped back for
duplicate data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import solar
from .model import Flag, Station


def _fmt_h(seconds: float) -> str:
    h = abs(seconds) / 3600
    if h >= 1:
        return f"{h:.1f} h"
    return f"{abs(seconds) / 60:.0f} min"


def _epochs(t: pd.Series, step: pd.Timedelta) -> np.ndarray:
    """Number the stretches of a file between backward time jumps."""
    back = t.diff() < -step / 2
    return back.cumsum().to_numpy()


def gps_offsets(st: Station) -> pd.DataFrame:
    """Logger-minus-GPS time for every valid RMC sentence, in file order."""
    if st.gps is None or st.gps.empty:
        return pd.DataFrame(columns=["t_logger", "offset_s", "epoch"])
    g = st.gps[(st.gps.kind == "RMC") & st.gps.valid & st.gps.gps_t.notna() & st.gps.t_logger.notna()]
    g = g.sort_values("order").copy()
    g["offset_s"] = (g.t_logger - g.gps_t).dt.total_seconds()
    g["epoch"] = _epochs(g.t_logger, st.step)
    return g[["t_logger", "offset_s", "epoch"]].reset_index(drop=True)


def _row_offsets(raw_t: pd.Series, raw_epoch: np.ndarray, g: pd.DataFrame) -> np.ndarray:
    """For each logger record, the clock offset implied by nearby GPS sentences.

    Within a matching epoch, interpolate linearly between neighbouring GPS
    sentences when they agree (slow drift) and hold the nearest one when they
    jump (a clock reset happened between them).
    """
    out = np.zeros(len(raw_t))
    if g.empty:
        return out
    t_all = g.t_logger.values.astype("datetime64[s]").astype(np.int64)
    o_all = g.offset_s.to_numpy()
    tr = raw_t.values.astype("datetime64[s]").astype(np.int64)
    for e in np.unique(raw_epoch):
        sel = raw_epoch == e
        cand = g.epoch.to_numpy() == e
        # use the GPS epoch with the same number only if the time ranges overlap
        if cand.any():
            lo, hi = t_all[cand].min() - 7200, t_all[cand].max() + 7200
            if not ((tr[sel] >= lo) & (tr[sel] <= hi)).mean() > 0.5:
                cand = np.ones_like(cand)
        else:
            cand = np.ones_like(cand)
        tc, oc = t_all[cand], o_all[cand]
        order = np.argsort(tc, kind="stable")
        tc, oc = tc[order], oc[order]
        x = tr[sel]
        j = np.searchsorted(tc, x)
        jl = np.clip(j - 1, 0, len(tc) - 1)
        jr = np.clip(j, 0, len(tc) - 1)
        ol, orr = oc[jl], oc[jr]
        tl, trr = tc[jl], tc[jr]
        agree = np.abs(orr - ol) < 120
        span = np.where(trr > tl, trr - tl, 1)
        w = np.clip((x - tl) / span, 0, 1)
        interp = ol + w * (orr - ol)
        nearest = np.where(np.abs(x - tl) <= np.abs(trr - x), ol, orr)
        out[sel] = np.where(agree, interp, nearest)
    return out


def correct_clock(st: Station, flags: list[Flag]) -> pd.DataFrame:
    """Returns raw records with a 't' column = best estimate of true UTC."""
    raw = st.raw.copy()
    g = gps_offsets(st)
    raw["epoch"] = _epochs(raw.t_logger, st.step)
    off = _row_offsets(raw.t_logger, raw.epoch.to_numpy(), g)
    tol = st.step.total_seconds() / 2  # less than half an interval: leave alone
    raw["offset_s"] = np.where(np.abs(off) >= tol, off, 0.0)
    t = raw.t_logger - pd.to_timedelta(raw.offset_s, unit="s")
    raw["t"] = t.dt.round(st.step)
    raw.loc[raw.offset_s == 0, "t"] = raw.loc[raw.offset_s == 0, "t_logger"]

    # one flag per contiguous run (file order) of records with ~the same offset
    shifted = raw.offset_s != 0
    if shifted.any():
        rounded = (raw.offset_s / st.step.total_seconds()).round()
        run_id = ((shifted != shifted.shift()) | (rounded != rounded.shift())).cumsum()
        for _, r in raw[shifted].groupby(run_id[shifted]):
            o = r.offset_s
            n_gps = int(((g.t_logger >= r.t_logger.min() - pd.Timedelta(hours=1)) &
                         (g.t_logger <= r.t_logger.max() + pd.Timedelta(hours=1)) &
                         (np.abs(g.offset_s - o.median()) < 600)).sum())
            behind = o.median() < 0
            how = (f"add {_fmt_h(o.median())}" if behind else f"subtract {_fmt_h(o.median())}")
            drift = o.max() - o.min() > st.step.total_seconds()
            if drift:
                how = f"shift each record by its GPS offset ({_fmt_h(o.min())} to {_fmt_h(o.max())})"
            solar_note = _solar_shift_note(st, raw, r)
            flags.append(Flag(
                st.sid, "all", r.t.min(), r.t.max(),
                f"logger clock {_fmt_h(o.median())} {'behind' if behind else 'ahead of'} UTC",
                "correct",
                f"{n_gps} GPS time fixes put the logger clock {_fmt_h(o.median())} "
                f"{'behind' if behind else 'ahead'} from logger time {r.t_logger.iloc[0]:%Y-%m-%d %H:%M}"
                f"{solar_note}; {how} to these records (times in this row are already corrected).",
                check="clock_gps"))
    return raw


def _has_gps_clock(st: Station) -> bool:
    g = st.gps
    return g is not None and int(((g.kind == "RMC") & g.valid & g.gps_t.notna()).sum()) >= 24


def _sun_deviation(t: pd.Series, ghi: pd.Series, st: Station) -> pd.Series:
    """Per day: (time of the sunshine peak on these timestamps) - solar noon, hours."""
    s = pd.Series(ghi.to_numpy(), index=pd.DatetimeIndex(t)).sort_index()
    s = s[~s.index.duplicated(keep="first")]
    c = solar.ghi_centroid_solar_day(s, st.lon, st.interval_min).dropna()
    return c - solar.solar_noon_utc_hours(c.index, st.lon)


def solar_clock_correction(stations: dict[str, Station], recs: dict[str, pd.DataFrame],
                           flags: list[Flag]) -> None:
    """Clock check for loggers WITHOUT usable GPS: the sun is the clock.

    The file is cut wherever its time jumps (backwards, or forwards by more
    than an hour). For each piece, compare when the sunshine peaks with when
    it peaks at the GPS-checked stations on the same days (the pack's
    sunshine values themselves are not exactly centred on solar noon, so the
    comparison must be relative). A whole offset of 45 min or more is
    corrected to the nearest quarter hour."""
    ref_parts = []
    for sid, r in recs.items():
        st = stations[sid]
        if _has_gps_clock(st) and "ghi_wm2" in r and np.isfinite(st.lon):
            ref_parts.append(_sun_deviation(r.t, r.ghi_wm2, st).rename(sid))
    ref = pd.concat(ref_parts, axis=1).median(axis=1) if ref_parts else None
    for sid, r in recs.items():
        st = stations[sid]
        if _has_gps_clock(st) or "ghi_wm2" not in r or not np.isfinite(st.lon):
            continue
        dt = r.t_logger.diff()
        cut = (dt < -st.step / 2) | (dt > pd.Timedelta(hours=1))
        piece = cut.cumsum()
        for p, idx in r.groupby(piece).groups.items():
            part = r.loc[idx]
            dev = _sun_deviation(part.t_logger, part.ghi_wm2, st)
            if ref is not None:
                dev = (dev - ref.reindex(dev.index)).dropna()
                limit = 0.75
            else:
                limit = 1.0  # no reference: absolute test, wider margin
            if len(dev) < 2 or abs(dev.median()) < limit:
                continue
            # The day windows assume roughly-right times, so a big offset
            # cuts the sunny period in two and is underestimated. Shift by
            # the estimate and measure again until it stops changing.
            total = float(dev.median())
            for _ in range(4):
                d2 = _sun_deviation(part.t_logger - pd.Timedelta(hours=total), part.ghi_wm2, st)
                if ref is not None:
                    d2 = (d2 - ref.reindex(d2.index)).dropna()
                if len(d2) < 2 or abs(d2.median()) < 0.05:
                    break
                total += float(d2.median())
            dev = dev * 0 + total
            hours = round(total * 4) / 4
            r.loc[idx, "offset_s"] = hours * 3600
            r.loc[idx, "t"] = (part.t_logger - pd.Timedelta(hours=hours)).dt.round(st.step)
            behind = hours < 0
            flags.append(Flag(
                sid, "all", r.loc[idx, "t"].min(), r.loc[idx, "t"].max(),
                f"logger clock {_fmt_h(hours * 3600)} {'behind' if behind else 'ahead of'} UTC (no GPS)",
                "correct",
                f"No usable GPS, but on {len(dev)} days the sunshine peaks {abs(dev.median()):.1f} h "
                f"{'earlier' if behind else 'later'} on this logger's clock than at the GPS-checked stations; "
                f"{'add' if behind else 'subtract'} {_fmt_h(hours * 3600)} from logger time "
                f"{part.t_logger.iloc[0]:%Y-%m-%d %H:%M} (good to about 15 min; times here already corrected).",
                check="clock_solar"))


def _solar_shift_note(st: Station, raw: pd.DataFrame, run: pd.DataFrame) -> str:
    """Independent confirmation from the sunlight curve, if available."""
    if "ghi_wm2" not in raw.columns or not np.isfinite(st.lon):
        return ""
    try:
        before = raw.loc[~raw.index.isin(run.index)].drop_duplicates("t_logger").set_index("t_logger").sort_index()
        during = run.drop_duplicates("t_logger").set_index("t_logger").sort_index()
        cb = solar.ghi_centroid_solar_day(before.ghi_wm2, st.lon, st.interval_min).dropna()
        cd = solar.ghi_centroid_solar_day(during.ghi_wm2, st.lon, st.interval_min).dropna()
        if len(cb) >= 2 and len(cd) >= 2:
            d = cd.median() - cb.median()
            if abs(d) > 0.5:
                return (f", and the logged midday sunshine peak moves {abs(d):.1f} h "
                        f"{'earlier' if d < 0 else 'later'}")
    except Exception:  # corroboration only; never fail the run on it
        pass
    return ""


def dedupe(st: Station, raw: pd.DataFrame, flags: list[Flag]) -> pd.DataFrame:
    value_cols = [c for c in raw.columns if c not in
                  ("t_logger", "t", "file_row", "epoch", "offset_s")]
    dup = raw.duplicated("t", keep=False)
    if not dup.any():
        return raw
    d = raw[dup]
    n_variants = d.groupby("t")[value_cols].nunique(dropna=False).max(axis=1)
    identical = n_variants[n_variants <= 1].index
    conflict = n_variants[n_variants > 1].index
    for times, identical_kind in ((identical, True), (conflict, False)):
        if len(times) == 0:
            continue
        ts = pd.Series(sorted(times))
        run = (ts.diff() > st.step).cumsum()
        for _, block in ts.groupby(run):
            rows = d[d.t.isin(block)]
            first_rows = rows.groupby("t").file_row.min()
            later_rows = rows.groupby("t").file_row.max()
            if identical_kind:
                flags.append(Flag(
                    st.sid, "all", block.min(), block.max(), "same records logged twice", "correct",
                    f"{len(block)} timestamps appear twice with identical values (file lines "
                    f"{first_rows.min()}-{first_rows.max()} repeated at {later_rows.min()}-{later_rows.max()}); "
                    "keep one copy.", check="duplicate"))
            else:
                flags.append(Flag(
                    st.sid, "all", block.min(), block.max(), "two different records for same time",
                    "exclude",
                    f"{len(block)} timestamps have two records with different values and nothing "
                    "says which is right.", check="duplicate_conflict"))
    keep = raw.drop_duplicates("t", keep="first")
    # conflicting duplicates: drop both copies' values
    if len(conflict):
        keep = keep.copy()
        keep.loc[keep.t.isin(conflict), value_cols] = np.nan
    return keep


def build_grid(st: Station, recs: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
               flags: list[Flag]) -> None:
    """Regular grid from network start to end; missing records become NaN."""
    value_cols = [c for c in recs.columns if c not in
                  ("t_logger", "t", "file_row", "epoch", "offset_s")]
    df = recs.set_index("t")[value_cols].sort_index()
    off_grid = (df.index.floor(st.step) != df.index).sum()
    if off_grid:
        df.index = df.index.round(st.step)
        df = df[~df.index.duplicated(keep="first")]
    idx = pd.date_range(start, end, freq=st.step)
    df = df.reindex(idx)
    st.df = df
    st.bad = pd.DataFrame(False, index=df.index, columns=df.columns)

    present = recs.t.dt.round(st.step)
    missing = ~idx.isin(present)
    if not missing.any():
        return
    m = pd.Series(missing, index=idx)
    run = (m != m.shift()).cumsum()
    for _, r in m[m].groupby(run[m]):
        n = len(r)
        if n < 3:  # under 30 min: not worth a flag
            continue
        hours = n * st.step / pd.Timedelta(hours=1)
        flags.append(Flag(
            st.sid, "all", r.index.min(), r.index.max(), "no data recorded", "exclude",
            f"{n} consecutive records ({hours:.1f} h) are missing, so daily means and totals "
            "for these dates are incomplete.", check="gap"))


def solar_timing_check(stations: dict[str, Station], flags: list[Flag]) -> None:
    """After GPS correction, does each station's sunshine still peak when the
    sun is highest? Compares each station with the rest of the network (the
    source data's sunshine peak is not exactly at solar noon, so an absolute
    test would be biased). Catches clock errors at stations whose GPS is
    missing or broken, and badly wrong longitudes."""
    dev = {}
    for sid, st in stations.items():
        if st.df is None or "ghi_wm2" not in st.df or not np.isfinite(st.lon):
            continue
        # unmasked on purpose: a clock error makes sunshine look "wrong" to the
        # single-station sun checks, which must not hide the evidence from this one
        c = solar.ghi_centroid_solar_day(st.df["ghi_wm2"], st.lon, st.interval_min)
        noon = pd.Series(solar.solar_noon_utc_hours(c.index, st.lon), index=c.index)
        dev[sid] = c - noon
    if len(dev) < 3:
        return
    D = pd.DataFrame(dev)
    for sid in D:
        others = D.drop(columns=sid).median(axis=1)
        r = (D[sid] - others).dropna()
        badday = r.abs() > 0.75
        run = (badday != badday.shift()).cumsum()
        for _, rr in r[badday].groupby(run[badday]):
            if len(rr) < 2:
                continue
            st = stations[sid]
            already = any(f.station_id == sid and f.check in ("clock_gps", "clock_solar") and
                          f.start <= rr.index.max() + pd.Timedelta(days=1) and
                          f.end >= rr.index.min() for f in flags)
            if already:
                continue
            shift = rr.median()
            flags.append(Flag(
                sid, "all", rr.index.min(), rr.index.max() + pd.Timedelta(hours=23, minutes=50),
                f"timestamps about {abs(shift):.1f} h {'late' if shift > 0 else 'early'}", "exclude",
                f"On {len(rr)} days the sunshine peaks {abs(shift):.1f} h "
                f"{'later' if shift > 0 else 'earlier'} than at the other stations (relative to "
                "solar noon) and GPS does not explain it; check the logger clock and the listed longitude.",
                check="clock_residual"))
