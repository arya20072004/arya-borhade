"""Finding where a station's difference-from-neighbours suddenly changes level.

Plain binary segmentation on a (roughly hourly or daily) residual series:
split where the means either side differ most, keep the split if the shift
is big enough to matter and stands well above the noise, recurse.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _best_split(y: np.ndarray, min_size: int):
    n = len(y)
    if n < 2 * min_size:
        return None, 0.0, 0.0
    c = np.cumsum(y)
    k = np.arange(min_size, n - min_size + 1)
    m1 = c[k - 1] / k
    m2 = (c[-1] - c[k - 1]) / (n - k)
    shift = m2 - m1
    # noise from the scatter around the two-segment fit is too costly to do
    # per k; use a robust global scale instead
    score = np.abs(shift) * np.sqrt(k * (n - k) / n)
    i = int(np.argmax(score))
    return int(k[i]), float(shift[i]), float(score[i])


def _best_bump(y: np.ndarray, min_size: int):
    """Best inner segment [i, j) that differs from everything outside it.
    A fault that starts and later stops (sensor swapped, then swapped back)
    is invisible to a single split: its effect averages out on both sides."""
    n = len(y)
    if n < 3 * min_size:
        return None, None, 0.0, 0.0
    c = np.concatenate([[0.0], np.cumsum(y)])
    total = c[-1]
    best = (None, None, 0.0, 0.0)
    for i in range(min_size, n - 2 * min_size + 1):
        j = np.arange(i + min_size, n - min_size + 1)
        n_in = j - i
        n_out = n - n_in
        m_in = (c[j] - c[i]) / n_in
        m_out = (total - (c[j] - c[i])) / n_out
        d = m_in - m_out
        s = np.abs(d) * np.sqrt(n_in * n_out / n)
        k = int(np.argmax(s))
        if s[k] > best[3]:
            best = (i, int(j[k]), float(d[k]), float(s[k]))
    return best


def find_steps(y: pd.Series, min_size: int, min_shift: float, z: float = 6.0,
               max_depth: int = 3) -> list[pd.Timestamp]:
    """Break times (first timestamp of each new level)."""
    y = y.dropna()
    if len(y) < 2 * min_size:
        return []
    v = y.to_numpy(dtype=float)
    # noise scale: robust spread of the series around a 1-day rolling median
    resid = v - pd.Series(v).rolling(max(3, min_size), center=True, min_periods=1).median().to_numpy()
    sigma = 1.4826 * np.median(np.abs(resid - np.median(resid))) or np.std(v) or 1.0
    breaks: list[int] = []

    def rec(lo: int, hi: int, depth: int):
        if depth > max_depth:
            return
        k, shift, score = _best_split(v[lo:hi], min_size)
        bi, bj, bshift, bscore = _best_bump(v[lo:hi], min_size)
        if bi is not None and bscore > 1.2 * score and abs(bshift) >= min_shift and bscore / sigma >= z:
            breaks.extend([lo + bi, lo + bj])
            rec(lo, lo + bi, depth + 1)
            rec(lo + bi, lo + bj, depth + 1)
            rec(lo + bj, hi, depth + 1)
            return
        if k is None:
            return
        if abs(shift) >= min_shift and score / sigma >= z:
            breaks.append(lo + k)
            rec(lo, lo + k, depth + 1)
            rec(lo + k, hi, depth + 1)

    rec(0, len(v), 0)
    return [y.index[b] for b in sorted(breaks)]


def segments(y: pd.Series, breaks: list[pd.Timestamp]):
    """[(start, end, median level, n)] between breaks."""
    y = y.dropna()
    edges = [y.index.min()] + list(breaks) + [None]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = y[(y.index >= a) & ((y.index < b) if b is not None else True)]
        if len(seg):
            out.append((seg.index.min(), seg.index.max(), float(seg.median()), len(seg)))
    return out


def window_jumps(x: pd.Series, window: pd.Timedelta) -> pd.Series:
    """D(t) = mean of x over [t, t+window) minus mean over [t-window, t),
    for every t on x's (regular) grid."""
    step = x.index[1] - x.index[0]
    n = max(2, int(window / step))
    before = x.rolling(n, min_periods=max(2, n // 2)).mean().shift(1)
    after = x[::-1].rolling(n, min_periods=max(2, n // 2)).mean()[::-1]
    return after - before


def refine_break(x: pd.Series, around: pd.Timestamp, search: pd.Timedelta,
                 window: pd.Timedelta) -> tuple[pd.Timestamp, float, float]:
    """Pin a break down to the native resolution: within +-search of `around`,
    the time that maximises |mean(after window) - mean(before window)|.

    Returns (time, that jump, how unusual it is) where 'how unusual' is the
    jump divided by the robust spread of the same quantity over the whole
    record. Weather moves a neighbour difference around too; a sensor swap
    or fault moves it far more within one reading than weather ever does.
    """
    D = window_jumps(x, window)
    scale = 1.4826 * (D - D.median()).abs().median()
    near = D[(D.index >= around - search) & (D.index <= around + search)].dropna()
    if near.empty or not np.isfinite(scale) or scale == 0:
        return around, 0.0, 0.0
    t = near.abs().idxmax()
    return t, float(near[t]), float(abs(near[t]) / scale)
