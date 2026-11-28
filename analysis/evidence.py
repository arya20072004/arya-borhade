"""Evidence behind the judgement calls (report + DECISIONS.md).

    python analysis/evidence.py <path-to-data-pack>

Prints the numbers each decision rests on. Uses the checker's own loading and
clock correction, so times are true UTC.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qc import metadata, timing  # noqa: E402
from qc.load import load_pack  # noqa: E402
from qc.peers import LAPSE  # noqa: E402

MDT = pd.Timedelta(hours=-6)  # Colorado local (daylight) time from 9 March 2025


def load(pack):
    st, log, _ = load_pack(Path(pack))
    flags = []
    metadata.metadata_checks(st, flags)
    recs = {s: timing.correct_clock(x, flags) for s, x in st.items() if x.raw is not None}
    timing.solar_clock_correction(st, recs, flags)
    recs = {s: timing.dedupe(st[s], r, flags) for s, r in recs.items()}
    a = min(r.t.min() for r in recs.values())
    b = max(r.t.max() for r in recs.values())
    for s, r in recs.items():
        timing.build_grid(st[s], r, a, b, flags)
    return st


def frame(st, c):
    return pd.DataFrame({s: x.df[c] for s, x in st.items()})


def hdr(t):
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def main(pack):
    st = load(pack)
    z = pd.Series({s: x.elevation_m for s, x in st.items()})
    T = frame(st, "temp_c")
    Ta = T.add(LAPSE * (z - z.median()), axis=1)
    G = frame(st, "ghi_wm2")
    res = {s: Ta[s] - Ta.drop(columns=s).median(axis=1) for s in Ta}

    # ------------------------------------------------------------- S04 temp
    hdr("S04 temperature: when does the sunshine bias start, and what shape is it?")
    r, g = res["S04"], G["S04"]
    sunny_mid = (g > 600)
    night = (g <= 0)
    d = pd.DataFrame({"sun": r[sunny_mid].resample("D").mean(),
                      "night": r[night].resample("D").mean(),
                      "ghi_max": g.resample("D").max()})
    d["sun_minus_night"] = d.sun - d.night
    print("Daily S04 minus neighbours (lapse-adjusted, deg C): strong sun vs night")
    print(d["2025-03-08":"2025-03-24"].round(1).to_string())
    for a, b, lab in [("2025-03-01", "2025-03-14", "before repaint (03-01..03-14)"),
                      ("2025-03-16", "2025-03-25", "03-16..03-25"),
                      ("2025-03-26", "2025-04-04", "03-26..04-04"),
                      ("2025-04-05", "2025-04-11", "04-05..04-11")]:
        x = d[a:b]
        print(f"  {lab:32} sun-night excess median {x.sun_minus_night.median():+.1f}  "
              f"(night {x.night.median():+.1f})")
    # time of day: reflection from a fence depends on where the sun is
    rr = r["2025-03-26":]
    hours = (rr.index + MDT).hour
    prof = rr.groupby(hours).mean()
    base = r[:"2025-03-14"].groupby((r[:"2025-03-14"].index + MDT).hour).mean()
    print("\nS04 excess by LOCAL hour (after 03-26 minus before 03-14), deg C:")
    print("  " + "  ".join(f"{h:02d}:{(prof - base)[h]:+.1f}" for h in range(6, 20)))
    # how warm is S04's daily maximum vs what neighbours suggest, late period
    tmax = T.resample("D").max()
    print("\nS04 daily max minus mean of other stations' max (lapse-adjusted) by week:")
    tmax_a = tmax.add(LAPSE * (z - z.median()), axis=1)
    dm = tmax_a.S04 - tmax_a.drop(columns="S04").median(axis=1)
    print("  " + "  ".join(f"{i:%m-%d}:{v:+.1f}" for i, v in dm.resample("W").mean().items()))

    # ------------------------------------------------------------- S04 rain
    hdr("S04 rain: how much did the blocked gauge miss, and is the dump that water?")
    R = frame(st, "rain_mm")
    win = R["2025-03-23 06:00":"2025-04-02 16:00"].sum()
    print("Rain 03-23 06:00 .. 04-02 16:00 UTC by station (mm):", win.round(1).to_dict())
    print(f"  neighbours' median {win.drop('S04').median():.1f} mm; "
          f"S04 dump at cleaning {R.S04['2025-04-02 16:10':'2025-04-02 16:30'].sum():.1f} mm "
          f"(16:10 UTC = {pd.Timestamp('2025-04-02 16:10') + MDT:%H:%M} local; log: 'around 10')")
    after = R["2025-04-02 17:00":].sum()
    print("Rain after cleaning by station (mm):", after.round(1).to_dict())

    # ------------------------------------------------------------- S02 pres
    hdr("S02 pressure: which side of the board swap is right?")
    P = frame(st, "pressure_hpa")
    sw = pd.Timestamp("2025-03-21 17:20")
    for s in ["S03", "S07", "S05"]:
        diff = P.S02 - P[s]
        dz = z["S02"] - z[s]
        # expected difference from height alone (hypsometric, ~ -p/H per metre)
        Tm = T[[s, "S02"]].mean(axis=1) + 273.15
        exp = (P[s] * (np.exp(-9.80665 * dz / (287.05 * Tm)) - 1))
        print(f"  S02-{s}: height diff {dz:+.0f} m -> expected {exp[:sw].mean():+.1f} hPa; "
              f"observed {diff[:sw - pd.Timedelta(minutes=10)].mean():+.1f} before swap, "
              f"{diff[sw:].mean():+.1f} after")
    print(f"  swap at {sw:%H:%M} UTC = {sw + MDT:%H:%M} local (log: 'around 11 am')")
    print(f"  S02 station pressure averages {P.S02.mean():.0f} hPa; sea-level pressure on TV/apps "
          "is ~1013 hPa - a likely reason it 'looked a bit off' before the swap")

    # ------------------------------------------------------------- S07 wind
    hdr("S07 wind: was the old cracked anemometer already reading low?")
    W = frame(st, "wind_kmh")
    ratio = (W.S07.resample("W").sum() / W.drop(columns="S07").median(axis=1).resample("W").sum())
    print("  weekly S07 / neighbour-median wind:", "  ".join(f"{i:%m-%d}:{v:.2f}" for i, v in ratio.items()))
    swp = pd.Timestamp("2025-03-26 15:50")
    print(f"  swap at {swp:%H:%M} UTC = {swp + MDT:%H:%M} local")

    # ------------------------------------------------------------- S05 RH
    hdr("S05 humidity: did the sensor recover after the saturated spell?")
    H = frame(st, "rh_pct")
    hr = H.S05 - H.drop(columns="S05").median(axis=1)
    for a, b, lab in [("2025-03-01", "2025-03-07 11:00", "before"),
                      ("2025-03-11 00:10", "2025-03-25", "after, 2 weeks"),
                      ("2025-03-25", "2025-04-12", "late")]:
        print(f"  {lab:15} S05 minus neighbours RH: mean {hr[a:b].mean():+.1f} %, "
              f"S05 max {H.S05[a:b].max():.0f} %")
    print(f"  just after recovery: {H.S05['2025-03-11 00:00':'2025-03-11 01:00'].tolist()}")

    # ------------------------------------------------------------- S03
    hdr("S03 temperature sensor: how much is lost and is it still failing?")
    t3 = T.S03
    codes = t3[(t3 >= 84.9) | (t3 <= -39.9)]
    print("  error codes at:", [f"{i:%m-%d %H:%M} ({v:g})" for i, v in codes.items()])
    print(f"  stuck at 6.5: {((t3 == 6.5) & (t3.shift() == 6.5)).sum()} records in a row max run ~80 h (03-18..03-21)")
    lost = (codes.size + 481) / t3.notna().sum()
    print(f"  share of S03 temperature lost so far: {lost:.1%}; last failure 04-08, 3 days before end of pack")
    # anything around the stuck run in the other channels?
    print("  S03 humidity during stuck temperature (should still move):",
          H.S03["2025-03-18 06:00":"2025-03-21 14:00"].describe()[["min", "max"]].to_dict())

    # ------------------------------------------------------------- S06/S08
    hdr("S06 clock and S08 gap")
    print(f"  S06: logger now on local daylight time (UTC-6); every new record is 6 h off until reset")
    print(f"  S08 gap 03-16 14:00 .. 03-18 01:30 UTC = {pd.Timestamp('2025-03-16 14:00') + MDT:%m-%d %H:%M} .. "
          f"{pd.Timestamp('2025-03-18 01:30') + MDT:%m-%d %H:%M} local (log: stopped 'yesterday morning', back 'in the evening')")

    # ------------------------------------------------------------- summary
    hdr("Share of each station-channel usable for the spring summary (after corrections)")
    import io, contextlib
    from qc.pipeline import run
    with contextlib.redirect_stdout(io.StringIO()):
        flags = run(Path(pack), verbose=False)
    chans = ["temp_c", "rh_pct", "pressure_hpa", "wind_kmh", "rain_mm", "ghi_wm2"]
    idx = next(iter(st.values())).df.index
    rows = {}
    for s in st:
        bad = pd.DataFrame(False, index=idx, columns=chans)
        for f in flags:
            if f.station_id != s or f.action != "exclude":
                continue
            cols = chans if f.channel == "all" else [f.channel] if f.channel in chans else []
            for c in cols:
                bad.loc[f.start:f.end, c] = True
        rows[s] = (1 - bad.mean()).round(3)
    print((pd.DataFrame(rows).T * 100).round(0).astype(int).to_string())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    main(sys.argv[1])
