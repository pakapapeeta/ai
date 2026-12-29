"""ctypes front end for cpp/swarm.cpp: train lists of small MLPs in parallel."""

from __future__ import annotations

import ctypes as C
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_DIR = Path(__file__).resolve().parent.parent / "cpp"
_P, _I64, _I32, _F = C.c_void_p, C.c_int64, C.c_int32, C.c_float


class _Job(C.Structure):
    _fields_ = (
        [
            ("X", _P),
            ("y", _P),
            ("w", _P),
            ("order", _P),
            ("n_order", _I64),
            ("edges", _P),
            ("log_prior", _P),
            ("readout", _P),
            ("Xe", _P),
            ("n_eval", _I64),
            ("ckpt", _P),
            ("out", _P),
            ("init", _P),
            ("final_w", _P),
            ("seed", C.c_uint64),
            ("steps", _I64),
        ]
        + [(k, _I32) for k in ("n_ckpt", "D", "half", "width", "depth", "K", "n_read", "batch", "loss", "warm", "sgd")]
        + [(k, _F) for k in ("p0", "p1", "gain", "lr", "wd", "b1", "b2", "last_scale")]
    )


_IDS = {"mse": 0, "weighted": 1, "clipped": 2, "huber": 3, "mae": 4, "sign": 5, "student": 6, "tokens": 7}
_lib = None


def lib():
    global _lib
    if _lib is None:
        so = _DIR / "libswarm.so"
        if not so.exists():
            subprocess.run(["make", "-s", "-C", str(_DIR), "libswarm.so"], check=True)
        _lib = C.CDLL(str(so))
        assert _lib.swarm_job_size() == C.sizeof(_Job), "stale libswarm.so: run make -C cpp clean all"
    return _lib


@dataclass
class LossSpec:
    """kind: mse | weighted | clipped | huber | mae | sign | student | tokens."""

    kind: str
    p0: float = 0.0
    p1: float = 1.0
    gain: float = 1.0
    edges: np.ndarray | None = None  # tokens: K-1 inner edges
    log_prior: np.ndarray | None = None  # tokens: log of bin frequencies
    readout: np.ndarray | None = None  # tokens: [K, n_read]

    @property
    def K(self) -> int:
        return len(self.edges) + 1 if self.kind == "tokens" else 1

    @property
    def n_read(self) -> int:
        return self.readout.shape[1] if self.kind == "tokens" else 1


@dataclass
class Fit:
    X: np.ndarray  # [N, D] float32 or float16
    y: np.ndarray  # [N] float32
    loss: LossSpec
    Xe: np.ndarray  # [Ne, D], same dtype as X
    w: np.ndarray | None = None
    order: np.ndarray | None = None  # row indices, reused cyclically; default 0..N-1
    width: int = 64
    depth: int = 2
    steps: int = 400
    batch: int = 512
    lr: float = 3e-3
    wd: float = 0.0
    b1: float = 0.9
    b2: float = 0.99
    warm: int = 20
    sgd: bool = False
    seed: int = 0
    ckpt: tuple[int, ...] | None = None  # steps at which to forecast Xe; default: the end
    last_scale: float = 0.01
    init: np.ndarray | None = None
    keep_weights: bool = False


def n_params(D: int, width: int, depth: int, K: int = 1) -> int:
    d = [D] + [width] * depth + [K]
    return sum(a * b + b for a, b in zip(d[:-1], d[1:]))


def forward(w: np.ndarray, X: np.ndarray, width: int, depth: int, K: int = 1) -> np.ndarray:
    """Raw outputs [n, K] of a network from its flat weight vector (NumPy, for small jobs)."""
    d, k, h = [X.shape[1]] + [width] * depth + [K], 0, X
    for i, (a, b) in enumerate(zip(d[:-1], d[1:])):
        h = h @ w[k : k + a * b].reshape(a, b) + w[k + a * b : k + a * b + b]
        k += a * b + b
        if i < depth:
            h = h / (1 + np.exp(-np.clip(h, -60, 60)))
    return h


def run(fits: list[Fit], threads: int | None = None) -> list[np.ndarray]:
    """Forecasts of shape [n_ckpt, Ne, n_read] for every fit (plus weights if kept)."""
    keep, jobs, outs = [], (_Job * len(fits))(), []

    def ptr(a, dt):
        if a is None:
            return None
        a = np.ascontiguousarray(a, dtype=dt)
        keep.append(a)
        return a.ctypes.data

    for j, f in zip(jobs, fits):
        assert f.X.ndim == 2 and f.X.shape[1] == f.Xe.shape[1] and len(f.y) == len(f.X)
        assert f.width % 16 == 0, "width must be a multiple of 16"
        assert f.loss.K <= 1024, "at most 1,024 tokens"
        half = f.X.dtype == np.float16
        dt = np.float16 if half else np.float32
        ck = np.array(f.ckpt if f.ckpt is not None else (f.steps,), dtype=np.int64)
        assert (np.diff(ck) > 0).all() and ck[-1] <= f.steps
        out = np.empty((len(ck), len(f.Xe), f.loss.n_read), dtype=np.float32)
        fw = np.empty(n_params(f.X.shape[1], f.width, f.depth, f.loss.K), dtype=np.float32) if f.keep_weights else None
        if f.init is not None:
            assert f.init.size == n_params(f.X.shape[1], f.width, f.depth, f.loss.K)
        j.X, j.y, j.w = ptr(f.X, dt), ptr(f.y, np.float32), ptr(f.w, np.float32)
        j.order, j.n_order = ptr(f.order, np.int64), len(f.order) if f.order is not None else len(f.X)
        j.edges, j.log_prior, j.readout = (
            ptr(f.loss.edges, np.float32),
            ptr(f.loss.log_prior, np.float32),
            ptr(f.loss.readout, np.float32),
        )
        j.Xe, j.n_eval, j.ckpt, j.n_ckpt = ptr(f.Xe, dt), len(f.Xe), ptr(ck, np.int64), len(ck)
        j.out, j.init = out.ctypes.data, ptr(f.init, np.float32)
        j.final_w = fw.ctypes.data if fw is not None else None
        j.D, j.half, j.width, j.depth, j.K, j.n_read = f.X.shape[1], half, f.width, f.depth, f.loss.K, f.loss.n_read
        j.steps, j.batch, j.loss, j.warm, j.sgd, j.seed = f.steps, f.batch, _IDS[f.loss.kind], f.warm, f.sgd, f.seed
        j.p0, j.p1, j.gain, j.lr, j.wd, j.b1, j.b2, j.last_scale = (
            f.loss.p0,
            f.loss.p1,
            f.loss.gain,
            f.lr,
            f.wd,
            f.b1,
            f.b2,
            f.last_scale,
        )
        outs.append((out, fw) if f.keep_weights else out)
    lib().swarm_run(jobs, len(fits), threads or os.cpu_count() or 1)
    return outs
