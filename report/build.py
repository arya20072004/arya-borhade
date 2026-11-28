"""Builds report.html (repo root) from report/template.html.

    python report/build.py <path-to-data-pack>

The words in the template are written by hand. This script only draws the two
charts from the data (so they can be rebuilt if the checker changes) and drops
them into the template.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
from evidence import LAPSE, frame, load  # noqa: E402

LOCAL = pd.Timedelta(hours=-6)  # MDT; the coordinator thinks in local time

INK = "#1c2333"
INK2 = "#626a7a"
GRID = "#e4e6ea"
AXIS = "#b9bec7"
QUIET = "#c9cdd4"
WARM = "#e4692a"      # emphasis: 'too warm'
LINE = "#2468c9"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;")


def chart_s04(st) -> str:
    """S04's daily high minus what its neighbours' highs suggest."""
    z = pd.Series({s: x.elevation_m for s, x in st.items()})
    tmax = frame(st, "temp_c").resample("D").max().add(LAPSE * (z - z.median()), axis=1)
    ex = (tmax.S04 - tmax.drop(columns="S04").median(axis=1)).dropna()
    W, H = 640, 132
    L, R, T, B = 34, 10, 14, 22
    lo, hi = -2.0, 7.0
    n = len(ex)
    step = (W - L - R) / n
    bw = min(9.0, step - 2)

    def y(v):
        return T + (hi - v) / (hi - lo) * (H - T - B)

    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="S04 daily high temperature compared with '
           f'its neighbours, 1 March to 11 April 2025">']
    for v in range(-2, 8, 2):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID if v else AXIS}" stroke-width="1"/>')
        out.append(f'<text x="{L - 6}" y="{y(v) + 3.5:.1f}" text-anchor="end" class="tick">{v:+d}°</text>'
                   if v else f'<text x="{L - 6}" y="{y(v) + 3.5:.1f}" text-anchor="end" class="tick">0</text>')
    repaint = pd.Timestamp("2025-03-15")
    for i, (d, v) in enumerate(ex.items()):
        x = L + i * step + (step - bw) / 2
        col = WARM if d >= repaint else QUIET
        top, bot = (y(v), y(0)) if v >= 0 else (y(0), y(v))
        h = max(bot - top, 0.8)
        r = min(2.0, h / 2)
        # rounded data end, square at the baseline
        if v >= 0:
            path = (f"M{x:.1f},{bot:.1f} V{top + r:.1f} Q{x:.1f},{top:.1f} {x + r:.1f},{top:.1f} "
                    f"H{x + bw - r:.1f} Q{x + bw:.1f},{top:.1f} {x + bw:.1f},{top + r:.1f} V{bot:.1f} Z")
        else:
            path = (f"M{x:.1f},{top:.1f} V{bot - r:.1f} Q{x:.1f},{bot:.1f} {x + r:.1f},{bot:.1f} "
                    f"H{x + bw - r:.1f} Q{x + bw:.1f},{bot:.1f} {x + bw:.1f},{bot - r:.1f} V{top:.1f} Z")
        out.append(f'<path d="{path}" fill="{col}"><title>{d:%a %d %b}: {v:+.1f} °C</title></path>')
    # x labels: first of each week (Mondays) + annotation
    for i, d in enumerate(ex.index):
        if (d.month == 3 and d.day in (1, 8, 15, 22, 29)) or (d.month == 4 and d.day == 5):
            x = L + i * step + step / 2
            out.append(f'<text x="{x:.1f}" y="{H - 6}" text-anchor="middle" class="tick">{d.day} {d:%b}</text>')
    i15 = list(ex.index).index(repaint)
    xa = L + i15 * step
    out.append(f'<line x1="{xa:.1f}" x2="{xa:.1f}" y1="{T - 4}" y2="{y(0):.1f}" stroke="{INK2}" stroke-width="1"/>')
    out.append(f'<text x="{xa + 5:.1f}" y="{T + 5}" class="note">15 Mar: fence and shield post repainted</text>')
    late = ex[ex.index >= "2025-04-05"].mean()
    xl = L + (n - 4) * step
    out.append(f'<text x="{xl:.1f}" y="{y(late + 2.2):.1f}" text-anchor="middle" class="note strong">'
               f'last week: {late:+.1f} °C</text>')
    out.append("</svg>")
    return "\n".join(out)


def chart_s02(st) -> str:
    """S02 pressure minus S03 pressure, against what their height difference predicts."""
    P = frame(st, "pressure_hpa")
    T = frame(st, "temp_c")
    d = (P.S02 - P.S03).resample("3h").mean().dropna()
    dz = st["S02"].elevation_m - st["S03"].elevation_m
    import numpy as np
    Tm = (T[["S02", "S03"]].mean(axis=1) + 273.15)
    expect = float((P.S03 * (np.exp(-9.80665 * dz / (287.05 * Tm)) - 1)).mean())
    W, H = 300, 150
    L, R, T_, B = 30, 8, 12, 24
    lo, hi = -14.0, 0.0
    t0, t1 = d.index.min(), d.index.max()

    def x(t):
        return L + (t - t0) / (t1 - t0) * (W - L - R)

    def y(v):
        return T_ + (hi - v) / (hi - lo) * (H - T_ - B)

    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Pressure at S02 minus S03, March to April 2025">']
    for v in (-12, -8, -4, 0):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{L - 5}" y="{y(v) + 3.5:.1f}" text-anchor="end" class="tick">{v}</text>')
    out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(expect):.1f}" y2="{y(expect):.1f}" stroke="{INK}" stroke-width="1.2"/>')
    # label below the reference line on the right, where the data has left it
    out.append(f'<text x="{W - R}" y="{y(expect) + 12:.1f}" text-anchor="end" class="note">'
               f'where the height difference</text>')
    out.append(f'<text x="{W - R}" y="{y(expect) + 22:.1f}" text-anchor="end" class="note">'
               f'says it should be ({expect:.1f})</text>')
    pts = " ".join(f"{x(t):.1f},{y(v):.1f}" for t, v in d.items())
    out.append(f'<polyline points="{pts}" fill="none" stroke="{LINE}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
    sw = pd.Timestamp("2025-03-21 17:20")
    out.append(f'<line x1="{x(sw):.1f}" x2="{x(sw):.1f}" y1="{T_}" y2="{H - B}" stroke="{INK2}" stroke-width="1"/>')
    # label to the LEFT of the swap line, in the empty space above the old level
    out.append(f'<text x="{x(sw) - 4:.1f}" y="{y(-2.0):.1f}" text-anchor="end" class="note">board swapped</text>')
    out.append(f'<text x="{x(sw) - 4:.1f}" y="{y(-2.0) + 10:.1f}" text-anchor="end" class="note">21 Mar, 11:20</text>')
    for lab, t in (("1 Mar", "2025-03-01"), ("15 Mar", "2025-03-15"), ("1 Apr", "2025-04-01")):
        out.append(f'<text x="{x(pd.Timestamp(t)):.1f}" y="{H - 8}" text-anchor="middle" class="tick">{lab}</text>')
    out.append("</svg>")
    return "\n".join(out)


def main(pack: str) -> None:
    st = load(pack)
    html = (ROOT / "report" / "template.html").read_text(encoding="utf-8")
    html = html.replace("{{CHART_S04}}", chart_s04(st)).replace("{{CHART_S02}}", chart_s02(st))
    (ROOT / "report.html").write_text(html, encoding="utf-8")
    print("wrote", ROOT / "report.html")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    main(sys.argv[1])
