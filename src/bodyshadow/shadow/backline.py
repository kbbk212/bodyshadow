"""The back line: shape and line breaks (phase 7m, `docs/phase7m_analysis_plan.md` §1-2).

Depth is metres from the team's own goal line. Matrices are `(T, R)`, one column per listed player, NaN when
the player has no position.
"""

import warnings

import numpy as np


def _nan(fn, a: np.ndarray, **kw) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fn(a, **kw)


def modal_count(counts: np.ndarray, low: int, high: int) -> int | None:
    """The most common positive line size, or None when it is outside `[low, high]`."""
    c = np.asarray(counts)
    c = c[c > 0]
    if c.size == 0:
        return None
    values, n = np.unique(c, return_counts=True)
    m = int(values[n.argmax()])
    return m if low <= m <= high else None


def shape(depth: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """`height`, `stagger` and `max_gap` of the listed players, per frame."""
    d = np.asarray(depth, np.float64)
    gaps = np.diff(np.sort(np.asarray(y, np.float64), axis=1), axis=1)
    return {
        "height": _nan(np.nanmean, d, axis=1),
        "stagger": _nan(np.nanmax, d, axis=1) - _nan(np.nanmin, d, axis=1),
        "max_gap": _nan(np.nanmax, gaps, axis=1),
    }


def break_starts(
    frames: np.ndarray,
    possession: np.ndarray,
    behind: np.ndarray,
    known: np.ndarray,
    hold: int,
    clear: int,
    step: int,
) -> np.ndarray:
    """Indices where a break begins: at least `hold` consecutive `behind` frames, after `clear` frames of the
    same possession with a known line and the ball in front."""
    f, p, b, k = map(np.asarray, (frames, possession, behind, known))
    linked = (np.diff(f) == step) & (p[1:] == p[:-1])
    out, i, n = [], 0, f.size
    while i < n:
        if not b[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and b[j + 1] and linked[j]:
            j += 1
        if j - i + 1 >= hold and i >= clear:
            a = i - clear
            if linked[a:i].all() and k[a:i].all() and not b[a:i].any():
                out.append(i)
        i = j + 1
    return np.asarray(out, dtype=np.int64)


def nearest_player(y: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Column of the listed player nearest in y to `target`, per frame; every frame needs one position."""
    dist = np.abs(np.asarray(y, np.float64) - np.asarray(target, np.float64)[:, None])
    return np.nanargmin(np.where(np.isnan(dist), np.inf, dist), axis=1)


def break_in_window(
    frames: np.ndarray,
    possession: np.ndarray,
    break_frames: np.ndarray,
    break_possession: np.ndarray,
    window: int,
) -> np.ndarray:
    """True when a break of the same possession begins in `(frame, frame + window]`."""
    f, p = np.asarray(frames), np.asarray(possession)
    bf, bp = np.asarray(break_frames), np.asarray(break_possession)
    if bf.size == 0:
        return np.zeros(f.size, bool)
    j = np.searchsorted(bf, f, side="right")
    ok = j < bf.size
    out = np.zeros(f.size, bool)
    out[ok] = (bf[j[ok]] <= f[ok] + window) & (bp[j[ok]] == p[ok])
    return out


def recent_break(frames: np.ndarray, break_frames: np.ndarray, window: int) -> np.ndarray:
    """True when a break began in `[frame - window, frame]`."""
    f, bf = np.asarray(frames), np.asarray(break_frames)
    if bf.size == 0:
        return np.zeros(f.size, bool)
    j = np.searchsorted(bf, f, side="right") - 1
    out = j >= 0
    out[out] = bf[j[out]] >= f[out] - window
    return out
