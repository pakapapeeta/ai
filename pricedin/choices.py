"""The training choices compared on real order flow, each defined exactly once.

`fit` freezes everything that has to be estimated (bin edges, readouts, outcome model) on
training days. `build` then turns any rows into labels, weights and pulls. The pricing
script reads the pulls; the measurement script trains on the labels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import pricing as pr
from . import swarm
from .market import PATH_S, Panel, Scaler, VolModel, outcomes
from .swarm import LossSpec

SHORTER = {10: 3, 30: 10, 60: 20}
NU = 3.0
GAIN = 0.35  # output scale of token models; larger values go unstable at large batch (see synth_tokens.py)


@dataclass
class Choice:
    name: str
    spec: LossSpec
    label: np.ndarray
    pull: np.ndarray                 # per-sample gradient at a null forecast, for pricing
    weight: np.ndarray | None = None
    read: int = 0                    # which readout column holds this choice's forecast


ORDER = ["squared error", "raw returns", "clipped at 3", "Huber", "absolute error", "direction only", "Student-t",
         "3 tokens", "16 tokens, mean", "16 tokens, matched", "shorter horizon", "realised-vol label",
         "best label, return only", "best label, price path", "best label, path and flow"]
PATHS = {"best label, price path": False, "best label, path and flow": True}


def ridge(X: np.ndarray, y: np.ndarray, lam: float = 3e3) -> np.ndarray:
    A, b = np.zeros((X.shape[1] + 1,) * 2), np.zeros((X.shape[1] + 1, *y.shape[1:]))
    for i in range(0, len(X), 100_000):
        x = np.c_[X[i:i + 100_000].astype(np.float32), np.ones(len(X[i:i + 100_000]), np.float32)].astype(np.float64)
        A += x.T @ x
        b += x.T @ y[i:i + 100_000]
    A[np.diag_indices(len(b) - 1)] += lam
    return np.linalg.solve(A, b)


def apply_ridge(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.concatenate([X[i:i + 200_000].astype(np.float32) @ w[:-1].astype(np.float32) + np.float32(w[-1])
                           for i in range(0, len(X), 200_000)])


@dataclass
class Frozen:
    """Everything estimated from training days before the choices can be written down."""

    h: int
    vol: VolModel
    scale_t: float
    edges3: np.ndarray
    edges16: np.ndarray
    mean3: np.ndarray
    mean16: np.ndarray
    match3: np.ndarray
    match16: np.ndarray
    prior3: np.ndarray
    prior16: np.ndarray
    fine_edges: np.ndarray
    fine_match: np.ndarray
    path: dict[str, tuple]           # per outcome model: network weights, input scaler, (mean, sd)


def fit(p: Panel, h: int, vol: VolModel, pilot: np.ndarray, rows: np.ndarray, seed: int = 0) -> Frozen:
    """`pilot` must be out of sample on `rows`."""
    sig = vol.sigma(p)
    z, f = (p.ret(h) / sig)[rows], pilot[rows] - pilot[rows].mean()
    f = f / f.std()
    out = {}
    for K in (3, 16):
        e = pr.quantile_edges(z, K)
        one = np.ones_like(z)
        n = np.bincount(np.searchsorted(e, z, side="right"), minlength=len(e) + 1)
        out[K] = (e, pr.binned_mean(e, z, z), pr.binned_mean(e, z, f), np.log(n / n.sum()).astype(np.float32))
    fe = pr.quantile_edges(z, 64)
    # Best label given a set of outcomes: regress the pilot on what happened afterwards.
    path = {}
    for name, flow in PATHS.items():
        O = outcomes(p, sig / np.sqrt(h), flow)[rows]
        sc = Scaler(O.mean(0), O.std(0) + 1e-3)
        o = ((O - sc.mean) / sc.sd).clip(-6, 6).astype(np.float32)
        order = np.random.default_rng(seed).permutation(len(o))
        _, w = swarm.run([swarm.Fit(o, f.astype(np.float32), LossSpec("mse"), o[:1], order=order, width=32, steps=3000,
                                    batch=max(256, len(o) // 1000), lr=4e-3, seed=seed, keep_weights=True)])[0]
        g = swarm.forward(w, o, 32, 2)[:, 0]
        path[name] = (w, sc, (float(g.mean()), float(g.std())))
    return Frozen(h, vol, pr.student_scale(z, NU), out[3][0], out[16][0], out[3][1], out[16][1], out[3][2], out[16][2],
                  out[3][3], out[16][3], fe, pr.binned_mean(fe, z, f), path)


def build(p: Panel, F: Frozen, only: list[str] | None = None) -> dict[str, Choice]:
    """Labels and pulls for every row of the panel (cheap, so no row subsetting here)."""
    sig = F.vol.sigma(p)
    z = (p.ret(F.h) / sig).astype(np.float32)
    want = lambda n: only is None or n in only
    C: dict[str, Choice] = {}

    def add(name, spec, label, pull, **k):
        if want(name):
            C[name] = Choice(name, spec, np.asarray(label, np.float32), pull, **k)

    add("squared error", LossSpec("mse"), z, z)
    w = sig ** 2
    w = (w / w.mean(dtype=np.float64)).astype(np.float32)
    add("raw returns", LossSpec("weighted"), z, w * z, weight=w)
    add("clipped at 3", LossSpec("clipped", 3.0), z, z.clip(-3, 3))
    add("Huber", LossSpec("huber", 1.0), z, z.clip(-1, 1))
    add("absolute error", LossSpec("mae"), z, np.sign(z))
    add("direction only", LossSpec("sign", gain=1.6), z, np.sign(z))
    add("Student-t", LossSpec("student", NU, F.scale_t), z, z / (NU + (z / F.scale_t) ** 2))
    b3, b16 = np.searchsorted(F.edges3, z, side="right"), np.searchsorted(F.edges16, z, side="right")
    add("3 tokens", LossSpec("tokens", edges=F.edges3, log_prior=F.prior3, readout=F.match3[:, None].astype(np.float32), gain=GAIN),
        z, F.match3[b3])
    spec16 = LossSpec("tokens", edges=F.edges16, log_prior=F.prior16,
                      readout=np.stack([F.mean16, F.match16], 1).astype(np.float32), gain=GAIN)
    add("16 tokens, mean", spec16, z, F.mean16[b16], read=0)
    add("16 tokens, matched", spec16, z, F.match16[b16], read=1)
    s = SHORTER[F.h]
    zs = (p.ret(s) / (sig * np.float32(np.sqrt(s / F.h)))).astype(np.float32)
    add("shorter horizon", LossSpec("mse"), zs, zs)
    rv = p.rv_next[:, (10, 30, 60).index(F.h)]
    zr = (p.ret(F.h) / np.sqrt(rv + 0.1 * sig ** 2)).astype(np.float32)
    zr = zr / zr.std(dtype=np.float64).astype(np.float32)
    add("realised-vol label", LossSpec("mse"), zr, zr)
    if want("best label, return only"):
        y = F.fine_match[np.searchsorted(F.fine_edges, z, side="right")].astype(np.float32)
        y = (y - y.mean()) / y.std()
        add("best label, return only", LossSpec("mse"), y, y)
    for name, flow in PATHS.items():
        if want(name):
            w, sc, (m, sd) = F.path[name]
            O = outcomes(p, sig / np.sqrt(F.h), flow)
            y = np.concatenate([swarm.forward(w, ((O[i:i + 200_000] - sc.mean) / sc.sd).clip(-6, 6).astype(np.float32), 32, 2)[:, 0]
                                for i in range(0, len(O), 200_000)])
            y = ((y - m) / sd).astype(np.float32)
            add(name, LossSpec("mse"), y, y)
    return C
