FULL NAME (todo)
EMAIL (todo)
VIDEO LINK (todo)
Run: python check.py <path-to-data-pack>

# Ridgeline network data checker

Reads a Ridgeline-format data pack (`stations.csv`, `data/Sxx.csv`, `gps/Sxx.nmea`,
`maintenance_log.md`) and writes `flags.csv` into the folder you run it from, one row
per problem: `station_id, channel, start_utc, end_utc, issue, action, note`.

## Setup

```
pip install -r requirements.txt        # pandas, numpy
python check.py path/to/ridgeline_data_pack
```

Takes a few seconds. Runs on any pack in the same format: nothing is tied to these
stations or dates. `gps/` and `maintenance_log.md` are optional (checks that need them are skipped).

## What each check does

Checks run in this order because later ones depend on earlier ones (see `qc/pipeline.py`).

| Module | Check | Catches |
|---|---|---|
| `metadata.py` | GPS fix vs install sheet (position, height), install date, logging interval | wrong coordinates on the sheet |
| `timing.py` | logger timestamp vs GPS RMC time, record by record | logger clock jumped / drifted (corrected) |
| `timing.py` | no usable GPS: when the sunshine peaks vs the GPS-checked stations, per stretch of file between time jumps | clock errors on loggers without GPS (corrected to ~15 min) |
| `timing.py` | repeated timestamps: identical (keep one) vs conflicting (exclude) | re-sent days |
| `timing.py` | regular 10-min grid, runs of 30+ min missing | comms outages |
| `values.py` | hard physical limits, logger error codes (85, -40...), two-sided spikes | dead / unplugged sensors |
| `values.py` | identical value repeated 3-4 h+ (natural max here is 90 min) | frozen sensors |
| `values.py` | RH at 100 % for 12 h+ while neighbours are dry | wet / failed humidity sensor |
| `values.py` | sunlight at night or above clear-sky maximum (1 h timing slack) | sun sensor / clock problems |
| `peers.py` | pressure reduced to a common height (hypsometric), compared with neighbours; sudden steps | swapped / uncalibrated barometer |
| `peers.py` | wind total vs neighbours, sudden scale change; snapped to the nearest unit factor (3.6, 1.852, 1.609). Clearest fault first, then that station is removed from the reference and the rest re-checked | anemometer swapped, wrong units |
| `peers.py` | temperature vs neighbours (lapse-rate adjusted): slope against sunshine pooled over 7 days | radiation shield / reflection warm bias |
| `peers.py` | temperature sudden offsets; gradual departures reported as `keep` (weather) | sensor swaps vs real local weather |
| `peers.py` | daily sunshine vs neighbours | covered / shaded sun sensor |
| `rain.py` | big 10-min totals no neighbour saw within 1 h | gauge emptied / cleaned |
| `rain.py` | no tips on days clearly wet elsewhere (10 mm+ missed) | blocked funnel |
| `timing.py` | sunshine peak vs solar noon, relative to network | clock errors where GPS can't help |

Every neighbour comparison uses the median of the *other* stations and ignores points
already excluded, so one broken station can't distort the reference. A change is called a
fault only when it is *sudden* (the jump at the break is many times bigger than such jumps
normally are at that station, or it jumps in and back out by the same amount) and *lasting*
(2+ days; instrument faults persist, weather blips don't). Gradual departures are reported
as `keep`.

## Testing on packs it has never seen

```
python tests/fault_injection.py path/to/ridgeline_data_pack
```

Builds three test packs from the real one in `tests/_tmp/` (git-ignored), plants known
faults that differ in station, date, size and kind from the real ones, runs the checker
and scores it against the answer key: right station, channel, time, diagnosis and action.

| Pack | What it tests |
|---|---|
| A | 13 fault kinds: barometer offset, knots-as-km/h, clock 1 h ahead, frozen sensor, wet RH sensor, blocked gauge, snow on sun sensor, error code, sensor swapped and restored, sunshine warm bias, gap, conflicting duplicates, sheet longitude typo |
| B | clock 7 h behind with the GPS file missing (only the sun can tell) |
| C | a different network: 6 stations, new ids, every date a year later (GPS sentence dates rewritten with new checksums), pressure and mph faults |

Current result: 16/16 planted faults found, 0 false alarms, 0 of the real pack's flags lost.
It also reports false alarms against the real pack's own flags; several thresholds below
were set because an earlier version raised false alarms here (see `ai_logs/`).

`correct` rows say how in the note. Times in `flags.csv` are true UTC, i.e. after any clock
correction. Volunteer log entries are quoted in the note when one on the same topic falls in
the flagged period.

## The report

`report.html` (repo root, two A4 pages, print from any browser) answers the coordinator's two
questions. The words are written by hand in `report/template.html`; the two charts are drawn
from the data so they can be rebuilt:

```
python report/build.py path/to/ridgeline_data_pack      # rewrites report.html
python analysis/evidence.py path/to/ridgeline_data_pack # the numbers behind each judgement call
```

## Assumptions

- A gap (no records) is flagged `exclude` on channel `all`: there is nothing to remove, but
  daily figures for those dates are incomplete.
- When a station's level changes, the segment that agrees best with the neighbours (after
  allowing for height) is taken as correct.

## Known limits

- A fault present **from the very start** of a record (e.g. an anemometer in the wrong units
  all along) can't be found by neighbour comparison: nothing shows what normal was. With a
  short normal stretch the correction factor is rough, and the note says so.
- Wind ratios between a ridge-top and valley station swing 2-3x for days in real storms, so
  a wind scale change that is *not* a unit conversion is only flagged at 3x+ for 3+ days.
- When a sensor fault coincides with unusual weather, the flagged period can be shorter
  than the real fault (the weather hides part of it).
- Most thresholds were tuned on one six-week spring pack from one region.

## What I did not get to

(todo)
