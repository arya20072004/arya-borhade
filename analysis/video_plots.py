"""Plots for the screen recording: the evidence behind two flags.

    python analysis/video_plots.py <path-to-data-pack> s02    # proudest flag
    python analysis/video_plots.py <path-to-data-pack> s04    # least certain flag

Opens a zoomable window (use the magnifier in the toolbar to zoom on the swap
day / the repaint week). Add --save to write PNGs instead.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence import LAPSE, frame, load  # noqa: E402


def s02(st, ax):
    P, T = frame(st, "pressure_hpa"), frame(st, "temp_c")
    for other, col in (("S03", "#2468c9"), ("S07", "#8a63d2")):
        d = P.S02 - P[other]
        dz = st["S02"].elevation_m - st[other].elevation_m
        Tm = T[["S02", other]].mean(axis=1) + 273.15
        exp = float((P[other] * (np.exp(-9.80665 * dz / (287.05 * Tm)) - 1)).mean())
        ax.plot(d.index, d, lw=0.8, color=col, label=f"S02 minus {other}")
        ax.axhline(exp, color=col, lw=1.2, ls=(0, (6, 3)), label=f"height difference predicts {exp:.1f}")
    sw = pd.Timestamp("2025-03-21 17:20")
    ax.axvline(sw, color="k", lw=1)
    ax.text(sw, ax.get_ylim()[1], "  board swapped 17:20 UTC (11:20 local)", va="top")
    ax.set_ylabel("pressure difference, hPa")
    ax.set_title("S02: the ORIGINAL board matched physics; the spare is ~6.7 hPa high")


def s04(st, ax):
    z = pd.Series({s: x.elevation_m for s, x in st.items()})
    T = frame(st, "temp_c").add(LAPSE * (z - z.median()), axis=1)
    G = frame(st, "ghi_wm2")
    r = T.S04 - T.drop(columns="S04").median(axis=1)
    ax.plot(r.index, r, lw=0.5, color="#999", label="S04 minus neighbours (every 10 min)")
    sunny = r.where(G.S04 > 600)
    ax.plot(sunny.index, sunny, ".", ms=2.5, color="#e4692a", label="... when the sun is strong (>600 W/m2)")
    night = r.where(G.S04 <= 0).resample("D").mean()
    ax.plot(night.index + pd.Timedelta(hours=12), night, "o-", ms=3, lw=1, color="#1c2333", label="night average")
    ax.axhline(0, color="k", lw=0.8)
    for t, lab in (("2025-03-15", "15 Mar repaint (log)"), ("2025-03-20", "20 Mar: statistically clear")):
        ax.axvline(pd.Timestamp(t), color="#e4692a", lw=1)
        ax.text(pd.Timestamp(t), ax.get_ylim()[1], " " + lab, va="top", rotation=90, fontsize=8)
    ax.set_ylabel("deg C (height-adjusted)")
    ax.set_title("S04: too warm only in sunshine, growing; nights agree - but when did it start?")


def main(argv):
    if len(argv) < 2 or argv[1] not in ("s02", "s04"):
        print(__doc__)
        return 2
    st = load(argv[0])
    fig, ax = plt.subplots(figsize=(13, 5.5))
    {"s02": s02, "s04": s04}[argv[1]](st, ax)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if "--save" in argv:
        out = Path(f"video_{argv[1]}.png")
        fig.savefig(out, dpi=130)
        print("wrote", out.resolve())
    else:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
