"""From tickforge files to training arrays: features, volatility-normalised labels, splits.

Time discipline
  * features at time t use events up to t;
  * the volatility forecast uses past realised variance with coefficients fitted on training days;
  * labels use prices after t and never cross midnight, so splits by day cannot leak.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from .tickdata import AUX, FEATURES, MID_S, read_tf

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "tf"
SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "LINKUSDT",
    "AVAXUSDT",
    "LTCUSDT",
]
FIRST_FULL_DAY = "2023-05-18"  # the vendor's first two days start mid-session
TRAIN = (FIRST_FULL_DAY, "2023-12-31")
VALID = ("2024-01-01", "2024-01-20")
TEST = ("2024-01-21", "2024-03-30")
N_GRID = 8429  # samples in a complete day
PATH_S = (0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 45, 60, 90, 120, 180, 300)
LEAD_S = (1, 3, 10, 30, 60)
_FLOW = [i for i, n in enumerate(FEATURES) if n.startswith(("ofi_", "tflow_", "ret_"))]


def leaders(sym: str) -> tuple[str, str]:
    """Two large markets whose order flow every model may look at."""
    return tuple(s for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT") if s != sym)[:2]


def days_available(sym: str, lo: str, hi: str, data: Path = DATA) -> list[str]:
    return [p.stem for p in sorted((data / sym).glob("*.tf")) if lo <= p.stem <= hi]


@dataclass
class Panel:
    symbol: str
    days: list[str]
    X: np.ndarray  # [N, F] float16, raw features then leaders' flow
    day: np.ndarray  # [N] index into days
    path: np.ndarray  # [N, len(PATH_S)] future log-mid change in bp
    rv: np.ndarray  # [N, 8] past variance estimates, bp^2 per second
    floor: np.ndarray  # [N] variance floor, bp^2 per second
    cum: np.ndarray  # [N, 4] running totals of ofi, |ofi|, signed and total traded volume
    ticks: np.ndarray  # [N] tick size in bp
    ok: np.ndarray  # [N] False near outages
    rv_next: np.ndarray  # [N, 3] realised variance over the next 10, 30, 60 s (0.5 s returns), bp^2
    lead: np.ndarray  # [N, 2, len(LEAD_S)] the leaders' future log-mid change in bp
    names: list[str] = field(default_factory=list)

    def ret(self, h: float) -> np.ndarray:
        return self.path[:, PATH_S.index(h)]


def load(sym: str, lo: str, hi: str, data: Path = DATA) -> Panel:
    lead = leaders(sym)
    days = [d for d in days_available(sym, lo, hi, data) if all((data / s / f"{d}.tf").exists() for s in lead)]
    cols = {k: [] for k in ("X", "day", "path", "rv", "floor", "cum", "ticks", "ok", "rvn", "lead")}
    used = []
    for d in days:
        a = read_tf(data / sym / f"{d}.tf")
        ls = [read_tf(data / s / f"{d}.tf") for s in lead]
        if len(a.aux) != N_GRID or any(len(b.aux) != N_GRID for b in ls):
            continue  # incomplete day
        k = ((a.col("t") - a.qc["day0"]) / (1000 * MID_S)).round().astype(np.int64)
        m = a.mids.astype(np.float64)
        cols["X"].append(np.concatenate([a.x] + [b.x[:, _FLOW] for b in ls], 1))
        cols["path"].append(np.stack([m[k + int(h / MID_S)] - m[k] for h in PATH_S], 1).astype(np.float32))
        cols["lead"].append(
            np.stack([np.stack([b.mids[k + int(h / MID_S)] - b.mids[k] for h in LEAD_S], 1) for b in ls], 1)
        )
        c2 = np.r_[0, np.cumsum(np.diff(m) ** 2)]
        cols["rvn"].append(np.stack([c2[k + int(h / MID_S)] - c2[k] for h in (10, 30, 60)], 1).astype(np.float32))
        cols["rv"].append(a.aux[:, 4:12].astype(np.float32))
        cols["floor"].append(a.col("floor_var").astype(np.float32))
        cols["cum"].append(a.aux[:, AUX.index("c_ofi") : AUX.index("c_ofi") + 4].copy())
        cols["ticks"].append((a.col("tick") / a.col("mid") * 1e4).astype(np.float32))
        # An outage anywhere from ten seconds before a sample to sixty seconds after it spoils it.
        stale = np.r_[False, a.col("quote_age") > 10_000, np.zeros(6, bool)]
        cols["ok"].append(~np.lib.stride_tricks.sliding_window_view(stale, 8).any(1))
        cols["day"].append(np.full(N_GRID, len(used), np.int32))
        used.append(d)
    c = {k: np.concatenate(v) for k, v in cols.items()}
    names = list(FEATURES) + [f"{s[:3].lower()}_{FEATURES[i]}" for s in lead for i in _FLOW]
    return Panel(
        sym,
        used,
        c["X"],
        c["day"],
        c["path"],
        c["rv"],
        c["floor"],
        c["cum"],
        c["ticks"],
        c["ok"],
        c["rvn"],
        c["lead"],
        names,
    )


_ARRAYS = ("X", "day", "path", "rv", "floor", "cum", "ticks", "ok", "rv_next", "lead")


def cached(sym: str, lo: str = FIRST_FULL_DAY, hi: str = TEST[1], data: Path = DATA) -> Panel:
    """load(), kept as memory-mapped arrays under data/cache."""
    d = data.parent / "cache" / f"{sym}_{lo}_{hi}"
    if not (d / "done").exists():
        d.mkdir(parents=True, exist_ok=True)
        p = load(sym, lo, hi, data)
        for a in _ARRAYS:
            np.save(d / f"{a}.npy", getattr(p, a))
        (d / "days").write_text("\n".join(p.days))
        (d / "names").write_text("\n".join(p.names))
        (d / "done").touch()
    a = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in _ARRAYS}
    return Panel(
        symbol=sym, days=(d / "days").read_text().split("\n"), names=(d / "names").read_text().split("\n"), **a
    )


# ------------------------------------------------------------ volatility ----


@dataclass
class VolModel:
    """Forecast variance = floor + non-negative mix of past variances at eight time scales."""

    beta: np.ndarray
    h: float

    @classmethod
    def fit(cls, p: Panel, rows: np.ndarray, h: float) -> "VolModel":
        A = np.c_[p.rv[rows], p.floor[rows]].astype(np.float64)
        y = p.ret(h)[rows].astype(np.float64) ** 2 / h
        w = 1 / (A[:, 5] + p.floor[rows] * 10)  # start from a two-minute average
        for _ in range(6):  # quasi-likelihood by reweighting
            b, _ = nnls(A * w[:, None], y * w)
            w = 1 / np.maximum(A @ b, 1e-12)
        return cls(b, h)

    def sigma(self, p: Panel) -> np.ndarray:
        """Forecast standard deviation of the h-second return, in bp."""
        v = p.rv @ self.beta[:8].astype(np.float32) + p.floor * np.float32(self.beta[8])
        return np.sqrt(np.maximum(v, p.floor) * self.h).astype(np.float32)


# --------------------------------------------------------------- scaling ----


@dataclass
class Scaler:
    mean: np.ndarray
    sd: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray, rows: np.ndarray) -> "Scaler":
        x = X[rows].astype(np.float32)
        return cls(x.mean(0), x.std(0) + 1e-3)

    def __call__(self, X: np.ndarray, block: int = 200_000) -> np.ndarray:
        out = np.empty(X.shape, np.float16)
        for i in range(0, len(X), block):
            out[i : i + block] = np.clip((X[i : i + block].astype(np.float32) - self.mean) / self.sd, -6, 6)
        return out


def outcomes(p: Panel, unit: np.ndarray, flow: bool) -> np.ndarray:
    """What happened after each forecast, in units of forecast volatility. For labels only.

    `unit` is the forecast volatility per square-root second. Columns: the asset's own path
    to 60 s, realised against forecast variance and the two leaders' returns; with `flow`,
    also the asset's order flow and trade imbalance over the next 10 and 20 s (zero where
    that window would cross midnight).
    """
    u = unit[:, None]
    hs = [h for h in PATH_S if h <= 60]
    own = p.path[:, : len(hs)] / (u * np.sqrt(np.array(hs, np.float32)))
    rv = np.log((p.rv_next / np.array([10, 30, 60], np.float32) + 0.05 * u**2) / u**2)
    lead = p.lead.reshape(len(u), -1) / (u * np.sqrt(np.array(LEAD_S * 2, np.float32)))
    cols = [own, rv, lead]
    if flow:
        c = np.asarray(p.cum)
        fl = np.zeros((len(c), 4), np.float32)
        for j, step in enumerate((1, 2)):
            d = c[step:] - c[:-step]
            same = p.day[step:] == p.day[:-step]
            fl[:-step, 2 * j] = np.where(same, d[:, 0] / (d[:, 1] + 1e-9), 0)
            fl[:-step, 2 * j + 1] = np.where(same, d[:, 2] / (d[:, 3] + 1e-9), 0)
        cols.append(fl)
    return np.clip(np.concatenate(cols, 1), -8, 8).astype(np.float32)


def between(p: Panel, lo: str, hi: str) -> np.ndarray:
    """Row indices of usable samples from days lo..hi inclusive."""
    keep = np.array([lo <= d <= hi for d in p.days])
    return np.flatnonzero(keep[p.day] & p.ok)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64) - a.mean(), b.astype(np.float64) - b.mean()
    return float((a @ b) / np.sqrt((a @ a) * (b @ b) + 1e-300))
