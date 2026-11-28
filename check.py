"""Ridgeline data checker.

    python check.py <path-to-data-pack>

Writes flags.csv into the current folder: one row per problem found.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from qc.output import write_csv
from qc.pipeline import run


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack", type=Path, help="data pack folder (contains stations.csv, data/, gps/)")
    ap.add_argument("-o", "--out", type=Path, default=Path("flags.csv"), help="output file (default ./flags.csv)")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args(argv)
    if not (a.pack / "data").is_dir():
        ap.error(f"{a.pack} has no data/ folder - pass the pack's top folder")
    flags = run(a.pack, verbose=not a.quiet)
    write_csv(flags, a.out)
    if not a.quiet:
        by = Counter((f.station_id, f.action) for f in flags)
        print(f"\nwrote {len(flags)} flags to {a.out.resolve()}")
        for sid in sorted({s for s, _ in by}):
            parts = ", ".join(f"{by[(sid, k)]} {k}" for k in ("exclude", "correct", "keep") if by[(sid, k)])
            print(f"  {sid}: {parts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
