"""Training losses as per-sample pulls, for ensembles of networks trained side by side.

A loss maps raw network outputs `out` [..., K] and a label batch to -dloss/dout, and
knows how to turn outputs into one scalar forecast. `gain` rescales the raw output;
it only moves the best learning rate, and every loss gets its own learning-rate sweep.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

Tensor = torch.Tensor


@dataclass
class Loss:
    name: str
    gain: float = 1.0
    out_dim: int = 1

    def pull(self, f: Tensor, y: Tensor) -> Tensor:  # f, y: [...]; returns -dloss/df
        raise NotImplementedError

    def back(self, out: Tensor, y: Tensor) -> Tensor:
        """-dloss/dout for raw outputs [..., out_dim]."""
        return self.gain * self.pull(self.gain * out[..., 0], y)[..., None]

    def forecast(self, out: Tensor) -> Tensor:
        return self.gain * out[..., 0]


@dataclass
class MSE(Loss):
    """Squared error; `weight` lets labels carry per-sample weights as y = (z, w)."""

    def pull(self, f, y):
        return y - f


@dataclass
class WeightedMSE(Loss):
    def back(self, out, y):
        z, w = y
        return self.gain * (w * (z - self.gain * out[..., 0]))[..., None]


@dataclass
class ClippedMSE(Loss):
    c: float = 3.0

    def pull(self, f, y):
        return y.clamp(-self.c, self.c) - f


@dataclass
class Huber(Loss):
    d: float = 1.0

    def pull(self, f, y):
        return (y - f).clamp(-self.d, self.d)


@dataclass
class MAE(Loss):
    def pull(self, f, y):
        return torch.sign(y - f)


@dataclass
class SignLogistic(Loss):
    def pull(self, f, y):
        return 0.5 * (torch.sign(y) + 1) - torch.sigmoid(f)


@dataclass
class StudentT(Loss):
    nu: float = 3.0
    scale: float = 1.0

    def pull(self, f, y):
        r = (y - f) / self.scale
        return (self.nu + 1) * r / (self.nu + r * r) / self.scale


@dataclass
class TokenCE(Loss):
    """Cross-entropy over K label bins. The readout is applied after training."""

    edges: np.ndarray = field(default_factory=lambda: np.zeros(1))
    log_prior: np.ndarray = field(default_factory=lambda: np.zeros(2))
    readout: np.ndarray = field(default_factory=lambda: np.array([-1.0, 1.0]))

    def __post_init__(self):
        self.out_dim = len(self.edges) + 1
        self._e = torch.as_tensor(np.asarray(self.edges), dtype=torch.float32)
        self._lp = torch.as_tensor(np.asarray(self.log_prior), dtype=torch.float32)

    def back(self, out, y):
        g = -self.probs(out)
        idx = torch.bucketize(y.contiguous(), self._e, right=True)
        g.scatter_add_(-1, idx[..., None], torch.ones_like(idx[..., None], dtype=g.dtype))
        return self.gain * g

    def probs(self, out: Tensor) -> Tensor:
        return torch.softmax(self.gain * out + self._lp.to(out.dtype), -1)

    def forecast(self, out: Tensor, readout: np.ndarray | None = None) -> Tensor:
        a = torch.as_tensor(np.asarray(self.readout if readout is None else readout), dtype=out.dtype)
        return self.probs(out) @ a
