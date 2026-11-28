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
| `timing.py` | repeated timestamps: identical (keep one) vs conflicting (exclude) | re-sent days |
| `timing.py` | regular 10-min grid, runs of 30+ min missing | comms outages |
| `values.py` | hard physical limits, logger error codes (85, -40...), two-sided spikes | dead / unplugged sensors |
| `values.py` | identical value repeated 3-4 h+ (natural max here is 90 min) | frozen sensors |
| `values.py` | RH at 100 % for 12 h+ while neighbours are dry | wet / failed humidity sensor |
| `values.py` | sunlight at night or above clear-sky maximum (1 h timing slack) | sun sensor / clock problems |
| `peers.py` | pressure reduced to a common height (hypsometric), compared with neighbours; sudden steps | swapped / uncalibrated barometer |
| `peers.py` | wind total vs neighbours, sudden scale change; snapped to unit factors (3.6, 1.852, 1.609) | anemometer swapped, wrong units |
| `peers.py` | temperature vs neighbours (lapse-rate adjusted): slope against sunshine pooled over 7 days | radiation shield / reflection warm bias |
| `peers.py` | temperature sudden offsets; gradual departures reported as `keep` (weather) | sensor swaps vs real local weather |
| `peers.py` | daily sunshine vs neighbours | covered / shaded sun sensor |
| `rain.py` | big 10-min totals no neighbour saw within 1 h | gauge emptied / cleaned |
| `rain.py` | no tips on days clearly wet elsewhere (10 mm+ missed) | blocked funnel |
| `timing.py` | sunshine peak vs solar noon, relative to network | clock errors where GPS can't help |

Every neighbour comparison uses the median of the *other* stations and ignores points
already excluded, so one broken station can't distort the reference. A change is called a
fault only when it is *sudden*: the jump at the break must be many times bigger than such
jumps normally are at that station. Gradual departures are left as weather.

`correct` rows say how in the note. Times in `flags.csv` are true UTC, i.e. after any clock
correction. Volunteer log entries are quoted in the note when one on the same topic falls in
the flagged period.

## Assumptions

- A gap (no records) is flagged `exclude` on channel `all`: there is nothing to remove, but
  daily figures for those dates are incomplete.
- When a station's level changes, the segment that agrees best with the neighbours (after
  allowing for height) is taken as correct.

## What I did not get to

(todo)
