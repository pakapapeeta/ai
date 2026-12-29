"""Many small networks trained in parallel on shared input batches.

Every ensemble member sees the same inputs at the same step, so differences between
members come from the loss and the label noise alone. On four CPU cores this trains
tens of thousands of small models an hour.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

Tensor = torch.Tensor


class MLPs:
    """M independent MLPs with a shared input batch. Weights are [M, in, out]."""

    def __init__(
        self, M: int, d_in: int, width: int, depth: int, d_out: int, seed: int = 0, members_per_seed: int | None = None
    ):
        g = torch.Generator().manual_seed(seed)
        S = members_per_seed or M  # number of distinct initialisations; repeated across losses
        dims = [d_in] + [width] * depth + [d_out]
        self.P: list[Tensor] = []
        for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
            last = i == len(dims) - 2
            w = torch.randn(S, a, b, generator=g) * (0.01 if last else 1.0) / math.sqrt(a)
            self.P += [w.repeat(M // S, 1, 1), torch.zeros(M, 1, b)]
        for p in self.P:
            p.requires_grad_(True)
        self.M, self.d_in, self.width = M, d_in, width

    def __call__(self, x: Tensor) -> Tensor:
        """x: [B, D] shared by everyone, or [S, B, D] shared by blocks of M/S members."""
        W, b = self.P[0], self.P[1]
        if x.dim() == 2:
            h = (x @ W.permute(1, 0, 2).reshape(self.d_in, -1)).view(x.shape[0], self.M, -1).permute(1, 0, 2) + b
        else:
            S, B, D = x.shape
            R = self.M // S  # one big matmul per seed instead of R small ones
            w = W.view(R, S, D, -1).permute(1, 2, 0, 3).reshape(S, D, -1)
            h = torch.bmm(x, w).view(S, B, R, -1).permute(2, 0, 1, 3).reshape(self.M, B, -1) + b
        for i in range(2, len(self.P), 2):
            h = torch.baddbmm(self.P[i + 1], torch.nn.functional.silu(h), self.P[i])
        return h

    @property
    def n_params(self) -> int:
        return sum(p[0].numel() for p in self.P)


@dataclass
class Adam:
    lr: float | Tensor = 3e-3  # a tensor [M, 1, 1] gives every member its own rate
    b1: float = 0.9
    b2: float = 0.99
    wd: float = 0.0

    def init(self, P):
        self.m, self.v = [torch.zeros_like(p) for p in P], [torch.zeros_like(p) for p in P]
        self.t = 0

    @torch.no_grad()
    def step(self, P, G, scale):
        """G holds gradients of the loss; `scale` is the schedule in [0, 1]."""
        self.t += 1
        c1, c2 = 1 - self.b1**self.t, 1 - self.b2**self.t
        lr = self.lr * scale
        for p, g, m, v in zip(P, G, self.m, self.v):
            m.lerp_(g, 1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            if self.wd:
                p.mul_(1 - lr * self.wd)
            p.sub_(m / (v / c2).sqrt_().add_(1e-12) * (lr / c1))


@dataclass
class SGD:
    lr: float | Tensor = 0.1
    mom: float = 0.9

    def init(self, P):
        self.m = [torch.zeros_like(p) for p in P]

    @torch.no_grad()
    def step(self, P, G, scale):
        for p, g, m in zip(P, G, self.m):
            p.sub_(m.mul_(self.mom).add_(g) * (self.lr * scale))


@dataclass
class Muon:
    """Orthogonalised momentum for matrices (Newton-Schulz), Adam for biases and the head."""

    lr: float | Tensor = 0.02
    mom: float = 0.95

    def init(self, P):
        self.mat = [i for i in range(len(P)) if i % 2 == 0 and i < len(P) - 2]
        self.rest = [i for i in range(len(P)) if i not in self.mat]
        self.m = [torch.zeros_like(P[i]) for i in self.mat]
        self.adam = Adam(lr=self.lr * 0.15)
        self.adam.init([P[i] for i in self.rest])

    @torch.no_grad()
    def step(self, P, G, scale):
        for m, i in zip(self.m, self.mat):
            m.mul_(self.mom).add_(G[i])
            x = m / (torch.linalg.matrix_norm(m, keepdim=True) + 1e-12)
            for _ in range(5):
                x = 1.875 * x - 1.25 * x @ (x.mT @ x) + 0.375 * x @ (x.mT @ x) @ (x.mT @ x)
            P[i].sub_(x * self.lr * scale)
        self.adam.step([P[i] for i in self.rest], [G[i] for i in self.rest], scale)


def cosine(t: int, n: int, warm: int = 20) -> float:
    return 0.5 * (1 + math.cos(math.pi * t / n)) * min(1.0, (t + 1) / warm)


# ------------------------------------------------------ sequence models ----


def _rep(t: Tensor, M: int) -> Tensor:
    return t.repeat(M // t.shape[0], *[1] * (t.dim() - 1)).requires_grad_(True)


class GRUs:
    """M independent single-layer GRUs reading x [S, B, L, D]; the last state feeds a linear head."""

    def __init__(
        self, M: int, d_in: int, width: int, depth: int, d_out: int, seed: int = 0, members_per_seed: int | None = None
    ):
        g, S = torch.Generator().manual_seed(seed), members_per_seed or M
        r = lambda a, b, s=1.0: _rep(torch.randn(S, a, b, generator=g) * s / math.sqrt(a), M)
        z = lambda b, v=0.0: _rep(torch.full((S, 1, b), v), M)
        self.P = [r(d_in, 3 * width), r(width, 3 * width), z(3 * width), r(width, d_out, 0.01), z(d_out)]
        self.M, self.w = M, width

    def __call__(self, x: Tensor) -> Tensor:
        S, B, T, D = x.shape
        x = x.repeat(self.M // S, 1, 1, 1)
        Wx, Wh, b, V, c = self.P
        inp = torch.bmm(x.reshape(self.M, B * T, D), Wx).view(self.M, B, T, -1) + b[:, None]
        h, w = x.new_zeros(self.M, B, self.w), self.w
        for t in range(T):
            hh = torch.bmm(h, Wh)
            i = inp[:, :, t]
            z = torch.sigmoid(i[..., :w] + hh[..., :w] - 1.0)
            r = torch.sigmoid(i[..., w : 2 * w] + hh[..., w : 2 * w] + 1.0)
            n = torch.tanh(i[..., 2 * w :] + r * hh[..., 2 * w :])
            h = h + z * (n - h)
        return torch.baddbmm(c, h, V)


class Transformers:
    """M independent pre-norm causal transformers; the last token feeds a linear head."""

    def __init__(
        self,
        M: int,
        d_in: int,
        width: int,
        depth: int,
        d_out: int,
        seed: int = 0,
        members_per_seed: int | None = None,
        length: int = 16,
        heads: int = 2,
    ):
        g, S = torch.Generator().manual_seed(seed), members_per_seed or M
        r = lambda a, b, s=1.0: _rep(torch.randn(S, a, b, generator=g) * s / math.sqrt(a), M)
        z = lambda b: _rep(torch.zeros(S, 1, b), M)
        d, res = width, 1 / math.sqrt(2 * depth)
        self.P = [r(d_in, d), z(d), _rep(torch.randn(S, length, d, generator=g) * 0.1, M)]
        for _ in range(depth):
            self.P += [r(d, 3 * d), r(d, d, res), r(d, 2 * d), z(2 * d), r(2 * d, d, res)]
        self.P += [r(d, d_out, 0.01), z(d_out)]
        self.M, self.d, self.depth, self.heads = M, d, depth, heads
        self.mask = torch.full((length, length), float("-inf")).triu(1)

    @staticmethod
    def _norm(x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)

    def __call__(self, x: Tensor) -> Tensor:
        S, B, T, D = x.shape
        M, d, H = self.M, self.d, self.heads
        lin = lambda h, W: torch.bmm(h.reshape(M, B * T, -1), W).view(M, B, T, -1)
        h = lin(x.repeat(M // S, 1, 1, 1), self.P[0]) + self.P[1][:, None] + self.P[2][:, None]
        for l in range(self.depth):
            Wq, Wo, U, u, D2 = self.P[3 + 5 * l : 8 + 5 * l]
            q, k, v = (t.reshape(M * B, T, H, d // H).transpose(1, 2) for t in lin(self._norm(h), Wq).chunk(3, -1))
            a = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=self.mask)
            h = h + lin(a.transpose(1, 2).reshape(M, B, T, d), Wo)
            h = h + lin(torch.nn.functional.silu(lin(self._norm(h), U) + u[:, None]), D2)
        return torch.baddbmm(self.P[-1], self._norm(h[:, :, -1]), self.P[-2])
