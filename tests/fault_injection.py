"""Does the checker find problems it has never seen?

Builds test packs from a real pack by planting known faults - different
stations, dates, sizes and kinds from the ones in the real pack - then runs
the checker and scores it against the answer key:

  * recall: every planted fault must be flagged on the right station and
    channel, overlapping the right time, with the expected action;
  * false alarms: flags that are neither in the baseline run (the real
    pack's own problems) nor explained by a planted fault.

    python tests/fault_injection.py <path-to-real-pack>

Test packs are written to tests/_tmp/ (git-ignored: they contain pack data).
Exit code 1 if any planted fault is missed.
"""
from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qc.pipeline import run  # noqa: E402

TMP = ROOT / "tests" / "_tmp"
FMT = "%Y-%m-%d %H:%M"


@dataclass
class Truth:
    station: str
    channel: str
    start: str
    end: str
    actions: tuple  # acceptable actions
    what: str
    issue_has: str = ""  # the flag's issue must contain this (right diagnosis)


# ------------------------------------------------------------ pack editing
class Pack:
    def __init__(self, src: Path, dst: Path):
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        self.dir = dst
        self.truth: list[Truth] = []

    def data(self, sid) -> pd.DataFrame:
        d = pd.read_csv(self.dir / "data" / f"{sid}.csv")
        d["t"] = pd.to_datetime(d.timestamp_utc)
        return d

    def save(self, sid, d: pd.DataFrame):
        d = d.copy()
        d["timestamp_utc"] = d.t.dt.strftime(FMT)
        d.drop(columns="t").to_csv(self.dir / "data" / f"{sid}.csv", index=False)

    def edit(self, sid, fn):
        d = self.data(sid)
        d = fn(d)
        self.save(sid, d)

    def plant(self, *a):
        self.truth.append(Truth(*a))


def _between(d, a, b):
    return (d.t >= pd.Timestamp(a)) & (d.t <= pd.Timestamp(b))


def nmea_checksum(body: str) -> str:
    return f"{reduce(lambda x, ch: x ^ ord(ch), body, 0):02X}"


def shift_gps_logger_clock(pack: Pack, sid: str, after: str, hours: float):
    """Logger clock error: the logger's own timestamps move, GPS time doesn't."""
    p = pack.dir / "gps" / f"{sid}.nmea"
    out = []
    for line in p.read_text().splitlines():
        ts, _, s = line.partition(",")
        t = pd.Timestamp(ts)
        if t >= pd.Timestamp(after):
            t = t + pd.Timedelta(hours=hours)
        out.append(f"{t:%Y-%m-%d %H:%M:%S},{s}")
    p.write_text("\n".join(out) + "\n")


def shift_whole_pack_dates(pack: Pack, days: int):
    """Move every date in the pack (data, GPS logger time AND GPS sentence
    dates with recomputed checksums, sheet, log) - an 'unseen' season."""
    dt = pd.Timedelta(days=days)
    for f in (pack.dir / "data").glob("*.csv"):
        d = pd.read_csv(f)
        d["timestamp_utc"] = (pd.to_datetime(d.timestamp_utc) + dt).dt.strftime(FMT)
        d.to_csv(f, index=False)
    for f in (pack.dir / "gps").glob("*.nmea"):
        out = []
        for line in f.read_text().splitlines():
            ts, _, s = line.partition(",")
            ts = f"{pd.Timestamp(ts) + dt:%Y-%m-%d %H:%M:%S}"
            body, star, ck = s[1:].partition("*")
            good = ck.strip().upper() == nmea_checksum(body)
            fld = body.split(",")
            if fld[0].endswith("RMC") and len(fld) > 9 and fld[9]:
                fld[9] = f"{pd.to_datetime(fld[9], format='%d%m%y') + dt:%d%m%y}"
            body = ",".join(fld)
            # keep deliberately corrupt sentences corrupt
            ck = nmea_checksum(body) if good else "00"
            out.append(f"{ts},${body}*{ck}")
        f.write_text("\n".join(out) + "\n")
    st = pd.read_csv(pack.dir / "stations.csv")
    st["installed"] = (pd.to_datetime(st.installed) + dt).dt.strftime("%Y-%m-%d")
    st.to_csv(pack.dir / "stations.csv", index=False)
    log = pack.dir / "maintenance_log.md"
    lines = []
    for line in log.read_text(encoding="utf-8").splitlines():
        if line[:4].isdigit():
            line = f"{pd.Timestamp(line[:10]) + dt:%Y-%m-%d}" + line[10:]
        lines.append(line)
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")


def rename_stations(pack: Pack, mapping: dict[str, str], keep_only=True):
    for sub, ext in (("data", "csv"), ("gps", "nmea")):
        for f in (pack.dir / sub).glob(f"*.{ext}"):
            if f.stem in mapping:
                f.rename(f.with_name(f"{mapping[f.stem]}.{ext}"))
            elif keep_only:
                f.unlink()
    st = pd.read_csv(pack.dir / "stations.csv")
    if keep_only:
        st = st[st.station_id.isin(mapping)]
    st["station_id"] = st.station_id.map(lambda s: mapping.get(s, s))
    st.to_csv(pack.dir / "stations.csv", index=False)
    log = pack.dir / "maintenance_log.md"
    text = log.read_text(encoding="utf-8")
    for a, b in mapping.items():
        text = text.replace(f"  {a}  ", f"  {b}  ")
    log.write_text(text, encoding="utf-8")


# ----------------------------------------------------------- the test packs
def pack_a(src: Path) -> Pack:
    """Many fault kinds, at stations/dates the real pack has none."""
    p = Pack(src, TMP / "A_many_faults")

    # uncalibrated barometer, smaller than the real one, mid-record, at S03
    def f(d):
        m = d.t >= "2025-03-28 10:00"
        d.loc[m, "pressure_hpa"] = (d.loc[m, "pressure_hpa"] + 3.5).round(1)
        return d
    p.edit("S03", f)
    p.plant("S03", "pressure_hpa", "2025-03-28 10:00", "2025-04-11 23:50", ("correct",), "+3.5 hPa offset", "jump")

    # anemometer logging knots as km/h at S08, early in the record
    def f(d):
        m = d.t >= "2025-03-05 12:00"
        d.loc[m, "wind_kmh"] = (d.loc[m, "wind_kmh"] / 1.852).round(1)
        return d
    p.edit("S08", f)
    p.plant("S08", "wind_kmh", "2025-03-05 12:00", "2025-04-11 23:50", ("correct",), "knots logged as km/h", "scale")

    # logger clock jumps 1 h ahead (e.g. a DST setting) at S01; GPS sees it
    def f(d):
        m = d.t >= "2025-04-01 00:00"
        d.loc[m, "t"] = d.loc[m, "t"] + pd.Timedelta(hours=1)
        return d
    p.edit("S01", f)
    shift_gps_logger_clock(p, "S01", "2025-04-01 00:00", 1)
    p.plant("S01", "all", "2025-04-01 00:00", "2025-04-11 23:50", ("correct",), "clock 1 h ahead", "clock")

    # temperature sensor frozen for 10 h at S02
    def f(d):
        m = _between(d, "2025-03-09 02:00", "2025-03-09 12:00")
        d.loc[m, "temp_c"] = 3.2
        return d
    p.edit("S02", f)
    p.plant("S02", "temp_c", "2025-03-09 02:00", "2025-03-09 12:00", ("exclude",), "frozen temperature", "stuck")

    # humidity sensor saturated for 2 days of dry weather at S06
    def f(d):
        m = _between(d, "2025-03-03 06:00", "2025-03-05 06:00")
        d.loc[m, "rh_pct"] = np.where(np.arange(m.sum()) % 3 == 0, 101.0, 100.0)
        return d
    p.edit("S06", f)
    p.plant("S06", "rh_pct", "2025-03-03 06:00", "2025-03-05 06:00", ("exclude",), "wet humidity sensor", "saturation")

    # blocked rain gauge at S05 over the big 03-29/30 storm
    def f(d):
        m = _between(d, "2025-03-28 00:00", "2025-03-31 23:50")
        d.loc[m, "rain_mm"] = 0.0
        return d
    p.edit("S05", f)
    p.plant("S05", "rain_mm", "2025-03-29 00:00", "2025-03-30 23:50", ("exclude",), "blocked gauge", "blocked")

    # snow on the sun sensor at S07 for two days
    def f(d):
        m = _between(d, "2025-03-12 07:00", "2025-03-14 06:50")
        d.loc[m, "ghi_wm2"] = (d.loc[m, "ghi_wm2"] * 0.08).round()
        return d
    p.edit("S07", f)
    p.plant("S07", "ghi_wm2", "2025-03-12 07:00", "2025-03-14 06:50", ("exclude",), "covered sun sensor", "covered")

    # one 85.0 error code at S08
    def f(d):
        d.loc[d.t == pd.Timestamp("2025-03-22 04:30"), "temp_c"] = 85.0
        return d
    p.edit("S08", f)
    p.plant("S08", "temp_c", "2025-03-22 04:30", "2025-03-22 04:30", ("exclude",), "85.0 error code", "error code")

    # temperature sensor swapped for a mis-calibrated one for 10 days, then back
    def f(d):
        m = _between(d, "2025-03-10 15:00", "2025-03-20 15:00")
        d.loc[m, "temp_c"] = (d.loc[m, "temp_c"] + 2.5).round(1)
        return d
    p.edit("S07", f)
    p.plant("S07", "temp_c", "2025-03-10 15:00", "2025-03-20 15:00", ("correct", "exclude"), "+2.5 C offset", "jump")

    # reflection warm bias growing with sunshine at S03 from 04-01
    def f(d):
        m = d.t >= "2025-04-01 00:00"
        d.loc[m, "temp_c"] = (d.loc[m, "temp_c"] + 3.5 * d.loc[m, "ghi_wm2"] / 1000).round(1)
        return d
    p.edit("S03", f)
    p.plant("S03", "temp_c", "2025-04-01 00:00", "2025-04-11 23:50", ("exclude",), "sunshine warm bias", "sunshine")

    # 5 h comms gap at S02
    p.edit("S02", lambda d: d[~_between(d, "2025-04-07 09:00", "2025-04-07 13:50")])
    p.plant("S02", "all", "2025-04-07 09:00", "2025-04-07 13:50", ("exclude",), "5 h gap", "no data")

    # a re-sent hour with DIFFERENT values at S01 (can't tell which is right)
    def f(d):
        blk = d[_between(d, "2025-03-15 10:00", "2025-03-15 10:50")].copy()
        blk["temp_c"] = blk.temp_c + 4
        return pd.concat([d, blk])
    p.edit("S01", f)
    p.plant("S01", "all", "2025-03-15 10:00", "2025-03-15 10:50", ("exclude",), "conflicting duplicates", "different records")

    # sheet longitude typo at S07
    st = pd.read_csv(p.dir / "stations.csv")
    st.loc[st.station_id == "S07", "lon"] = -105.3212
    st.to_csv(p.dir / "stations.csv", index=False)
    p.plant("S07", "metadata", "2025-03-01 00:00", "2025-04-11 23:50", ("correct",), "sheet longitude typo", "position")
    return p


def pack_b(src: Path) -> Pack:
    """A clock error the GPS can't reveal: S05's GPS file is missing and its
    logger switches to local standard time (UTC-7) on 03-12."""
    p = Pack(src, TMP / "B_no_gps_clock")
    (p.dir / "gps" / "S05.nmea").unlink()

    def f(d):
        m = d.t >= "2025-03-12 12:00"
        d.loc[m, "t"] = d.loc[m, "t"] - pd.Timedelta(hours=7)
        return d
    p.edit("S05", f)
    p.plant("S05", "all", "2025-03-13 00:00", "2025-04-10 00:00", ("exclude", "correct"), "clock 7 h behind, no GPS", "7.0 h behind")
    return p


def pack_c(src: Path) -> Pack:
    """A different 'network': 6 stations, new ids, a year later."""
    p = Pack(src, TMP / "C_other_network")
    rename_stations(p, {"S01": "N11", "S02": "N12", "S03": "N13", "S05": "N15", "S07": "N17", "S08": "N18"})
    shift_whole_pack_dates(p, 365)

    def f(d):
        m = d.t >= "2026-03-18 08:00"
        d.loc[m, "pressure_hpa"] = (d.loc[m, "pressure_hpa"] - 4.0).round(1)
        return d
    p.edit("N12", f)
    p.plant("N12", "pressure_hpa", "2026-03-18 08:00", "2026-04-11 23:50", ("correct",), "-4 hPa offset", "drop")

    def f(d):
        # mid-record: a scale fault present from day one can't be seen by
        # comparing with neighbours (nothing says what "normal" was) - see README
        m = d.t >= "2026-03-20 06:00"
        d.loc[m, "wind_kmh"] = (d.loc[m, "wind_kmh"] / 1.609).round(1)
        return d
    p.edit("N13", f)
    p.plant("N13", "wind_kmh", "2026-03-20 06:00", "2026-04-11 23:50", ("correct",), "mph logged as km/h", "scale")
    return p


# ------------------------------------------------------------------ scoring
def flags_df(flags) -> pd.DataFrame:
    return pd.DataFrame([{"station": f.station_id, "channel": f.channel, "start": f.start, "end": f.end,
                          "action": f.action, "issue": f.issue} for f in flags])


def overlaps(r, a, b) -> bool:
    return r.start <= pd.Timestamp(b) and r.end >= pd.Timestamp(a)


def score(name: str, pack: Pack, baseline: pd.DataFrame, rename: dict | None = None,
          day_shift: int = 0, expect_lost: tuple = ()) -> tuple[int, int, int]:
    got = flags_df(run(pack.dir, verbose=False))
    hit_rows = set()
    missed = 0
    print(f"\n=== {name}: {len(pack.truth)} planted faults, {len(got)} flags")
    for t in pack.truth:
        m = got[(got.station == t.station) & got.apply(lambda r: overlaps(r, t.start, t.end), axis=1)
                & (got.channel == t.channel)]
        if t.issue_has:
            m = m[m.issue.str.contains(t.issue_has, case=False)]
        ok = m[m.action.isin(t.actions)]
        if len(ok):
            r = ok.iloc[0]
            hit_rows.update(ok.index)
            print(f"  HIT   {t.station} {t.channel:12} {t.what:26} -> {r.action}: {r.issue} "
                  f"({r.start:%m-%d %H:%M} to {r.end:%m-%d %H:%M})")
        else:
            missed += 1
            extra = f" (found with wrong action: {m.action.tolist()})" if len(m) else ""
            print(f"  MISS  {t.station} {t.channel:12} {t.what:26}{extra}")
        hit_rows.update(m.index)
    # false alarms: not planted, not in the real pack's own baseline flags
    base = baseline.copy()
    if rename:
        base = base[base.station.isin(rename)]
        base["station"] = base.station.map(rename)
    if day_shift:
        base["start"] += pd.Timedelta(days=day_shift)
        base["end"] += pd.Timedelta(days=day_shift)
    fa = 0
    for i, r in got.iterrows():
        if i in hit_rows:
            continue
        known = base[(base.station == r.station) & (base.channel == r.channel)]
        if any(overlaps(r, b.start, b.end) for _, b in known.iterrows()):
            continue
        fa += 1
        print(f"  EXTRA {r.station} {r.channel:12} {r.action:8} {r.issue} ({r.start:%m-%d %H:%M} to {r.end:%m-%d %H:%M})")
    lost = 0
    if not rename:  # baseline flags that vanished (planted faults must not mask real ones)
        # 'keep' rows are information, not actions: they may shift when
        # nearby data is edited, which is fine
        for _, b in base[base.action != "keep"].iterrows():
            if (b.station, b.channel) in expect_lost:
                continue
            same = got[(got.station == b.station) & (got.channel == b.channel)]
            if not any(overlaps(r, b.start, b.end) for _, r in same.iterrows()):
                lost += 1
                print(f"  LOST  baseline flag {b.station} {b.channel} {b.issue}")
    return missed, fa, lost


def main(argv) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    src = Path(argv[0])
    TMP.mkdir(parents=True, exist_ok=True)
    baseline = flags_df(run(src, verbose=False))
    print(f"baseline (real pack): {len(baseline)} flags")
    results = [
        score("A: many fault kinds", pack_a(src), baseline),
        # deleting S05's GPS file necessarily removes the GPS position check
        score("B: clock error, no GPS", pack_b(src), baseline, expect_lost=(("S05", "metadata"),)),
        score("C: other network, a year later", pack_c(src), baseline,
              rename={"S01": "N11", "S02": "N12", "S03": "N13", "S05": "N15", "S07": "N17", "S08": "N18"},
              day_shift=365),
    ]
    missed = sum(r[0] for r in results)
    fa = sum(r[1] for r in results)
    lost = sum(r[2] for r in results)
    print(f"\nTOTAL: {missed} missed, {fa} false alarms, {lost} real flags lost")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
