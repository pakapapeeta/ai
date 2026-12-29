"""Reader for the binary files written by cpp/tickforge."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

TAUS = (0.25, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
GRID_S, MID_S, BAR_S = 10.0, 0.5, 0.25
_MAGIC = 0x3147464B43495431


def _names() -> list[str]:
    t = [f"{x:g}s" for x in TAUS]
    n = [f"ofi_{x}" for x in t] + [f"tflow_{x}" for x in t] + [f"ret_{x}" for x in t]
    n += [f"lvol_{x}" for x in t[:-1]] + ["lvol_level"] + [f"imb_{x}" for x in t[:6]]
    n += [f"{k}_{x}" for k in ("qrate", "trate", "vrate") for x in ("1s", "10s", "100s")]
    n += ["imb", "lbid", "lask", "lspread", "micro", "lastmove", "vol_in_ticks", "sin_day", "cos_day"]
    return n


FEATURES = _names()
AUX = (
    ["t", "mid", "tick", "spread"]
    + [f"rv_{x:g}s" for x in TAUS]
    + ["c_ofi", "c_aofi", "c_tsv", "c_tv", "n_quotes", "n_trades", "depth", "quote_age", "floor_var", "logmid"]
)
BARS = ["ret", "ofi", "labs_ofi", "tflow", "lvolume", "imb", "lspread", "lcount"]


@dataclass
class Day:
    x: np.ndarray  # [n, 56] features, float16
    aux: np.ndarray  # [n, 22] float64, see AUX
    mids: np.ndarray  # log-mid path in bp, every 0.5 s from midnight UTC
    bars: np.ndarray  # [345600, 8] or empty
    qc: dict

    def col(self, name: str) -> np.ndarray:
        return self.aux[:, AUX.index(name)]


def read_tf(path: str | Path) -> Day:
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    h = np.frombuffer(raw[:128], dtype=np.int64)
    if h[0] != _MAGIC:
        raise ValueError(f"{path}: not a tickforge file")
    n, nf, na, nm, nb, slices = (int(v) for v in h[1:7])
    if nf != len(FEATURES) or na != len(AUX):
        raise ValueError(f"{path}: layout mismatch, rebuild it")
    o = 128

    def take(count, dtype, shape):
        nonlocal o
        size = count * np.dtype(dtype).itemsize
        a = np.frombuffer(raw[o : o + size], dtype=dtype).reshape(shape)
        o += size
        return a

    aux = take(n * na, np.float64, (n, na))
    mids = take(nm, np.float32, (nm,))
    x = take(n * nf, np.float16, (n, nf))
    bars = take(slices * nb, np.float16, (slices if nb else 0, nb or 8))
    qc = dict(
        zip(
            ("day0", "quotes", "trades", "repeated", "crossed", "late_quote", "late_trade", "max_gap_ms", "tick_e8"),
            (int(v) for v in h[7:16]),
        )
    )
    return Day(x, aux, mids, bars, qc)
