"""The price of a training choice, computed without training anything.

Weak-signal setting. A label z depends on the inputs x only through a small shift
of its distribution,

    p(z | x) = p0(z) [1 + mu(x) h(z)],        h = signal direction, E0[h] = 0,

and a loss trains the forecast f(x) through its per-sample pull at a null forecast,

    g(z) = -d loss / d f  at f = f0,          f0 = best constant forecast.

To first order the minibatch gradient is that of clean squared-error regression on
mu(x) with label-noise variance E[g^2] / E[g h]^2. Everything the optimiser sees
depends on the loss through that one number, so a loss acts as a multiplier on the
number of training samples. Relative to squared error the multiplier is

    price(loss) = corr(g, mu)^2 / corr(z, mu)^2.

No loss beats g = h (Cauchy-Schwarz); at that point the price is sigma^2 times the
Fisher information of the noise.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Callable

import numpy as np
from scipy import stats

Array = np.ndarray


class Law:
    """A noise distribution on a fine quantile grid, with its location score h."""

    def __init__(self, name: str, dist=None, *, grid: tuple[Array, Array, Array] | None = None, n: int = 400_001):
        self.name = name
        if grid is not None:
            self.z, self.w, self.h = grid
        else:
            # Quantile midpoints resolve the centre; a sinh map carries mass far into the tails.
            t = (np.arange(n) + 0.5) / n
            v = np.tanh(6.0 * (2 * t - 1)) / np.tanh(6.0)
            u = 0.5 * (1 + v)
            jac = 6.0 * (1 - (v * np.tanh(6.0)) ** 2) / np.tanh(6.0)
            u = np.clip(u, 1e-15, 1 - 1e-15)
            self.z, self.w = dist.ppf(u), jac / jac.sum()
            eps = 1e-5 * (1 + np.abs(self.z))
            self.h = -(dist.logpdf(self.z + eps) - dist.logpdf(self.z - eps)) / (2 * eps)
            self._dist = dist
        self.h = self.h - self.mean(self.h)

    def mean(self, a: Array) -> float:
        return float(np.sum(self.w * a))

    @cached_property
    def var(self) -> float:
        return self.mean(self.z ** 2) - self.mean(self.z) ** 2

    @cached_property
    def fisher(self) -> float:
        return self.mean(self.h ** 2)

    def ppf(self, u: Array) -> Array:
        return self._dist.ppf(u)


def rounded(law: Law, tick: float) -> Law:
    """The same law seen through a price grid: z is rounded to multiples of `tick`."""
    d = law._dist
    k = np.arange(-4000, 4001)
    lo, hi = (k - 0.5) * tick, (k + 0.5) * tick
    p = np.maximum(d.cdf(hi) - d.cdf(lo), 0)
    keep = p > 1e-14
    k, lo, hi, p = k[keep], lo[keep], hi[keep], p[keep]
    h = -(d.pdf(hi) - d.pdf(lo)) / p
    out = Law(f"{law.name}, ticks", grid=(k * tick, p / p.sum(), h))
    out.ppf = lambda u: np.round(d.ppf(u) / tick) * tick
    return out


def unit_t(nu: float) -> Law:
    return Law(f"Student-t{nu:g}", stats.t(nu, scale=np.sqrt((nu - 2) / nu)))


GAUSS = Law("Gaussian", stats.norm())
LAPLACE = Law("Laplace", stats.laplace(scale=np.sqrt(0.5)))
T3, T5 = unit_t(3.0), unit_t(5.0)


@dataclass(frozen=True)
class Pull:
    """A loss reduced to its per-sample pull g(z, f) = -d loss / d f for a scalar forecast."""

    name: str
    g: Callable[[Array, float], Array]


def mse() -> Pull:
    return Pull("MSE", lambda z, f: z - f)


def clipped_mse(c: float) -> Pull:
    return Pull(f"MSE, labels clipped at {c:g}", lambda z, f: np.clip(z, -c, c) - f)


def huber(d: float) -> Pull:
    return Pull(f"Huber({d:g})", lambda z, f: np.clip(z - f, -d, d))


def mae() -> Pull:
    return Pull("MAE", lambda z, f: np.sign(z - f))


def sign_logistic() -> Pull:
    return Pull("sign (logistic)", lambda z, f: 0.5 * (np.sign(z) + 1) - 1 / (1 + np.exp(-f)))


def student(nu: float, scale: float) -> Pull:
    def g(z, f):
        r = (z - f) / scale
        return (nu + 1) * r / (nu + r * r) / scale
    return Pull(f"Student-t({nu:g})", g)


def null_forecast(pull: Pull, law: Law) -> float:
    """The best constant forecast: the root of E[g(z, f)] = 0."""
    lo, hi = -5.0, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if law.mean(pull.g(law.z, mid)) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def efficiency(g: Array, law: Law) -> float:
    """E[g h]^2 / Var g: information about mu per sample that survives in g."""
    g = g - law.mean(g)
    return law.mean(g * law.h) ** 2 / law.mean(g * g)


def price(pull: Pull, law: Law) -> float:
    """Data multiplier of a scalar loss relative to squared error on the same labels."""
    return efficiency(pull.g(law.z, null_forecast(pull, law)), law) / efficiency(law.z, law)


# --------------------------------------------------------------- tokens ----


@dataclass
class Tokens:
    """Labels cut into K bins, a model trained with cross-entropy, a linear readout."""

    edges: Array   # K-1 inner edges
    p: Array       # bin probabilities
    mean: Array    # mean label inside each bin
    h: Array       # mean signal direction inside each bin

    @classmethod
    def equal_mass(cls, law: Law, K: int) -> "Tokens":
        c = np.cumsum(law.w) - 0.5 * law.w
        order = np.argsort(law.z, kind="stable")
        z, w, h = law.z[order], law.w[order], law.h[order]
        c = np.cumsum(w) - 0.5 * w
        edges = np.unique(np.interp(np.arange(1, K) / K, c, z))
        b = np.searchsorted(edges, z, side="right")
        p = np.bincount(b, w, len(edges) + 1)
        ok = np.maximum(p, 1e-300)
        return cls(edges, p, np.bincount(b, w * z, len(p)) / ok, np.bincount(b, w * h, len(p)) / ok)

    def efficiency(self, readout: Array) -> float:
        a = readout - np.sum(self.p * readout)
        return float(np.sum(self.p * a * self.h) ** 2 / np.sum(self.p * a * a))

    def price(self, law: Law, readout: str) -> float:
        a = {"mean": self.mean, "matched": self.h}[readout]
        return self.efficiency(a) / efficiency(law.z, law)


# -------------------------------------------------------------- weights ----


def kish(w: Array) -> float:
    """Kish's effective sample size as a fraction of n.

    Squared error on raw returns r = sigma z is squared error on z with weights sigma^2,
    so its price relative to volatility-normalised labels is kish(sigma^2).
    """
    w = np.asarray(w, dtype=np.float64)
    return float(w.mean() ** 2 / np.mean(w * w))
