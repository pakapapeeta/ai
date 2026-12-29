"""A laboratory where the true signal is known, so model error is measured without label noise.

Labels are z = sqrt(snr) * mu(x) + noise with unit-variance noise. A trained network is
scored by 1 - corr(forecast, mu)^2 on held-out inputs: the share of the true signal it
misses, free of any scale convention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch

from . import swarm
from .losses import Loss
from .nets import Adam, MLPs, cosine

Tensor = torch.Tensor


class Teacher:
    """mu(x) = a linear trend plus a random tanh network, standardised to unit variance."""

    def __init__(self, d: int = 12, hidden: int = 16, bend: float = 1.0, linear: float = 0.6, seed: int = 7):
        g = torch.Generator().manual_seed(seed)
        self.d = d
        self.A = bend * torch.randn(d, hidden, generator=g) / math.sqrt(d) * 1.5
        self.b, self.v = torch.randn(hidden, generator=g), torch.randn(hidden, generator=g)
        u = torch.randn(d, generator=g)
        x = torch.randn(200_000, d, generator=g)
        nl = self._net(x)
        self.nm, self.ns = nl.mean(), nl.std()
        self.u, self.lin = u / u.norm(), linear
        f = self._raw(x)
        self.m, self.s = f.mean(), f.std()

    def _net(self, x):
        return torch.tanh(x @ self.A + self.b) @ self.v

    def _raw(self, x):
        return self.lin * (x @ self.u) + math.sqrt(1 - self.lin**2) * (self._net(x) - self.nm) / self.ns

    def __call__(self, x: Tensor) -> Tensor:
        return (self._raw(x) - self.m) / self.s


class SequenceTeacher:
    """mu depends on a whole path: a fast average, gated by the sign of a slow one."""

    def __init__(self, d: int = 4, length: int = 16, seed: int = 3):
        g = torch.Generator().manual_seed(seed)
        self.d, self.length = d, length
        self.dir = torch.randn(d, 3, generator=g)
        self.dir = self.dir / self.dir.norm(dim=0)
        k = torch.arange(length - 1, -1, -1.0)
        self.kern = torch.stack([torch.exp(-k / tau) for tau in (2.0, 3.0, 8.0)])
        self.kern = self.kern / self.kern.norm(dim=1, keepdim=True)
        f = self._raw(torch.randn(200_000, length, d, generator=g))
        self.m, self.s = f.mean(), f.std()

    def _raw(self, x):
        a = torch.einsum("...td,dk,kt->...k", x, self.dir, self.kern)
        return a[..., 0] + 1.2 * torch.tanh(1.5 * a[..., 2]) * a[..., 1]

    def __call__(self, x: Tensor) -> Tensor:
        return (self._raw(x) - self.m) / self.s


def noise(kind: str, shape: Sequence[int], g: torch.Generator) -> Tensor:
    """Unit-variance noise. `t2.5` etc. are Student-t; `X/tick` is rounded by the caller."""
    if kind == "Gaussian":
        return torch.randn(shape, generator=g)
    if kind == "Laplace":
        u = torch.rand(shape, generator=g) - 0.5
        return -torch.sign(u) * torch.log1p(-2 * u.abs().clamp(max=0.49999997)) / math.sqrt(2)
    if kind.startswith("t"):
        nu = float(kind[1:])
        chi2 = 2 * torch._standard_gamma(torch.full(tuple(shape), nu / 2), generator=g)
        return torch.randn(shape, generator=g) / torch.sqrt(chi2 / nu) * math.sqrt((nu - 2) / nu)
    raise ValueError(kind)


@dataclass
class Condition:
    """One row of an experiment: a loss trained on one kind of noise at one signal strength."""

    loss: Loss
    kind: str = "Gaussian"
    snr: float = 0.02
    vol: float = 0.0  # log-sd of a known volatility; the loss then receives (z, weight)


def run(
    conds: list[Condition],
    T: int,
    *,
    teacher: Teacher,
    lrs: Sequence[float],
    seeds: int = 8,
    steps: int = 400,
    width: int = 64,
    depth: int = 2,
    seed: int = 0,
    n_test: int = 4096,
    opt: Callable = Adam,
    chunk: int = 2048,
    make_net: Callable | None = None,
) -> np.ndarray:
    """Single-pass training on T fresh samples. Returns missed signal [conditions, lrs, seeds].

    All conditions share inputs and initialisation; conditions with equal noise share labels.
    """
    out_dim = {c.loss.out_dim for c in conds}
    assert len(out_dim) == 1, "group conditions by output width"
    C, L = len(conds), len(lrs)
    shape = (teacher.length, teacher.d) if hasattr(teacher, "length") else (teacher.d,)
    net = (make_net or MLPs)(
        C * L * seeds, teacher.d, width, depth, out_dim.pop(), seed=1000 + seed, members_per_seed=seeds
    )
    lr = torch.tensor(lrs, dtype=torch.float32).repeat_interleave(seeds).repeat(C)[:, None, None]
    o = opt(lr=lr)
    o.init(net.P)
    B, g = max(1, T // steps), torch.Generator().manual_seed(77 + seed)
    kinds = sorted({(c.kind) for c in conds})
    for t in range(steps):
        acc = None
        for lo in range(0, B, chunk):  # micro-batches keep memory flat at large B
            b = min(chunk, B - lo)
            x = torch.randn(seeds, b, *shape, generator=g)
            mu = teacher(x)
            eps = {k: noise(k, (seeds, b), g) for k in kinds}
            out = net(x)
            with torch.no_grad():
                o_view = out.view(C, L, seeds, b, -1)
                pull = torch.empty_like(o_view)
                for i, c in enumerate(conds):
                    z = math.sqrt(c.snr) * mu + eps[c.kind]
                    if c.vol:
                        w = torch.exp(2 * c.vol * torch.randn(z.shape, generator=g) - 2 * c.vol**2)
                        z = (z, w)
                    for j in range(L):
                        pull[i, j] = c.loss.back(o_view[i, j], z)
            G = torch.autograd.grad(out, net.P, -pull.view_as(out) / B)
            acc = list(G) if acc is None else torch._foreach_add(acc, G)
        o.step(net.P, acc, cosine(t, steps))
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        x = torch.randn(n_test, *shape, generator=g)
        mu = teacher(x)
        out = torch.cat([net(p.expand(seeds, *p.shape)) for p in x.split(1024)], 1).view(C, L, seeds, n_test, -1)
        f = torch.stack([c.loss.forecast(out[i]) for i, c in enumerate(conds)])
        return missed(f, mu).numpy()


def missed(f: Tensor, mu: Tensor) -> Tensor:
    f, m = f - f.mean(-1, keepdim=True), mu - mu.mean()
    c = (f * m).sum(-1) / (f.norm(dim=-1) * m.norm() + 1e-20)
    return 1 - c.clamp(min=0) ** 2


# ------------------------------------------------------------ fast path ----


@dataclass
class Row:
    """A condition for the C++ trainer. `label` maps (z, rng) to labels, `weight` likewise."""

    spec: swarm.LossSpec
    kind: str = "Gaussian"
    snr: float = 0.02
    label: Callable[[np.ndarray, np.random.Generator], np.ndarray] | None = None
    vol: float = 0.0  # log-sd of a known volatility multiplying the label; weight = vol^2


def curves(
    rows: list[Row],
    Ts: Sequence[int],
    *,
    teacher: Teacher,
    lrs: Sequence[float],
    seeds: int = 12,
    steps: int = 400,
    width: int = 48,
    depth: int = 2,
    n_test: int = 4096,
    seed0: int = 0,
    batch_of: Callable[[Row, int], int] | None = None,
    threads: int | None = None,
) -> np.ndarray:
    """Missed signal, shape [rows, Ts, lrs, seeds, readouts]. Rows share inputs, noise draws and initial weights."""
    g = torch.Generator().manual_seed(5)
    xt = torch.randn(n_test, teacher.d, generator=g)
    mut = teacher(xt)
    xt = xt.numpy()
    R = max(r.spec.n_read for r in rows)
    E = np.full((len(rows), len(Ts), len(lrs), seeds, R), np.nan)
    for i, T in enumerate(Ts):
        for s in range(seeds):
            g.manual_seed(10_000 * (seed0 + 1) + 100 * i + s)
            rng = np.random.default_rng(g.initial_seed())
            x = torch.randn(T, teacher.d, generator=g)
            mu, x = teacher(x), x.numpy()
            eps = {k: noise(k, (T,), g) for k in sorted({r.kind for r in rows})}
            vols = {v: rng.lognormal(0, v, T).astype(np.float32) for v in sorted({r.vol for r in rows if r.vol})}
            fits, where = [], []
            for a, r in enumerate(rows):
                z = (math.sqrt(r.snr) * mu + eps[r.kind]).numpy()
                y = r.label(z, rng) if r.label else z
                w = vols[r.vol] ** 2 / np.mean(vols[r.vol] ** 2) if r.vol else None
                for b, lr in enumerate(lrs):
                    n = steps if batch_of is None else T // batch_of(r, T)
                    fits.append(
                        swarm.Fit(
                            x,
                            y,
                            r.spec,
                            xt,
                            w=w,
                            width=width,
                            depth=depth,
                            steps=n,
                            batch=max(1, T // n),
                            lr=lr,
                            seed=s,
                        )
                    )
                    where.append((a, b))
            for (a, b), f in zip(where, swarm.run(fits, threads)):
                e = missed(torch.from_numpy(f[0].T.copy()), mut).numpy()
                E[a, i, b, s, : len(e)] = e
    return E


# --------------------------------------------------- horizontal shifts ----


def envelope(e: np.ndarray) -> np.ndarray:
    """[..., lrs, seeds] -> tuned risk per seed block, picking one rate per condition on the seed mean.

    A rate at which any seed diverged (NaN) counts as the worst one.
    """
    best = np.nan_to_num(e.mean(-1), nan=np.inf).argmin(-1)
    return np.take_along_axis(e, best[..., None, None], axis=-2)[..., 0, :], best


def shift(logT: np.ndarray, ref: np.ndarray, y: np.ndarray, min_points: int = 3) -> float:
    """Multiplier k with y(T) = ref(k T), by least squares between log-log curves.

    The reference is interpolated, never extrapolated. If the best k sits where the two
    curves barely overlap, the data do not determine it and the answer is NaN.
    """
    lr, ly, grid = np.log(ref), np.log(y), np.linspace(-6, 6, 2401)
    X = logT[None, :] + grid[:, None]
    tol = 1e-9
    inside = (X >= logT[0] - tol) & (X <= logT[-1] + tol)
    n = inside.sum(1)
    sse = np.where(inside, (np.interp(X, logT, lr) - ly[None, :]) ** 2, 0).sum(1) / np.maximum(n, 1)
    ok = np.flatnonzero(n >= min_points)
    if len(ok) < 3:
        return float("nan")
    best = ok[np.argmin(sse[ok])]
    return float("nan") if best in (ok[0], ok[-1]) else float(np.exp(grid[best]))
