"""Raw order flow as model input: no engineered features, only bars at three resolutions.

Each sample sees 48 tokens of 8 channels: sixteen 250 ms bars, sixteen 1 s bars and sixteen
4 s bars, 84 seconds in all, ending at the forecast time.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .market import DATA, N_GRID, Panel
from .tickdata import BAR_S, BARS, read_tf

LEVELS = ((1, 16), (4, 16), (16, 16))      # (bars per token, tokens)
N_TOK, N_CH = sum(n for _, n in LEVELS), len(BARS)
_SUM = np.array([b in ("ret", "ofi", "tflow") for b in BARS])


def tokens_for_day(bars: np.ndarray, k: np.ndarray) -> np.ndarray:
    """bars [slices, 8]; k = number of bars completed at each forecast time. -> [n, 48, 8], oldest first."""
    c = np.concatenate([np.zeros((1, N_CH)), np.cumsum(bars.astype(np.float64), 0)])
    parts, end = [], k.copy()
    for width, n in LEVELS:
        edges = end[:, None] - width * np.arange(n + 1)[None, :]      # newest first
        block = c[edges[:, :-1]] - c[edges[:, 1:]]
        parts.append(np.where(_SUM, block, block / width)[:, ::-1])
        end = end - width * n
    return np.concatenate(parts[::-1], 1).astype(np.float32)


def load(p: Panel, rows: np.ndarray, data: Path = DATA) -> np.ndarray:
    """Tokens for the given panel rows, unscaled float32 [len(rows), 48, 8]."""
    out = np.empty((len(rows), N_TOK, N_CH), np.float32)
    for d in np.unique(p.day[rows]):
        sel = np.flatnonzero(p.day[rows] == d)
        f = read_tf(data / p.symbol / f"{p.days[d]}.tf")
        if not len(f.bars):
            raise ValueError(f"{p.symbol}: rebuild with --bars")
        t = f.col("t")[rows[sel] - d * N_GRID] - f.qc["day0"]
        out[sel] = tokens_for_day(np.asarray(f.bars), (t / (1000 * BAR_S)).round().astype(np.int64))
    return out


def scale(train: np.ndarray, *arrays: np.ndarray) -> list[np.ndarray]:
    """Standardise per token group and channel on training rows, clip at six."""
    g = np.repeat(np.arange(len(LEVELS))[::-1], [n for _, n in LEVELS][::-1])
    m = np.stack([train[:, g == i].mean((0, 1)) for i in range(len(LEVELS))])[g]
    s = np.stack([train[:, g == i].std((0, 1)) for i in range(len(LEVELS))])[g] + 1e-4
    return [np.clip((a - m) / s, -6, 6).astype(np.float32) for a in arrays]
