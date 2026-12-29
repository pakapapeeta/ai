"""The C++ trainer must follow PyTorch step for step, for every loss."""

import numpy as np
import pytest
import torch

from pricedin import losses as L
from pricedin import swarm
from pricedin.nets import cosine

R = np.random.default_rng(0)
D, W, N = 7, 32, 4000
X = R.normal(size=(N, D)).astype(np.float32)
Y = (0.4 * np.tanh(X[:, 0] - X[:, 1]) + R.standard_t(3, N) * 0.6).astype(np.float32)
WT = R.lognormal(0, 0.7, N).astype(np.float32)
EDGES = np.array([-1.0, -0.3, 0.0, 0.4, 1.1], dtype=np.float32)
PRIOR = np.log(np.bincount(np.searchsorted(EDGES, Y, side="right"), minlength=6) / N).astype(np.float32)
READ = np.stack([np.linspace(-1.5, 1.5, 6), np.array([-1, -1, 0, 0, 1, 1])], 1).astype(np.float32)

CASES = {
    "mse": (swarm.LossSpec("mse"), L.MSE("")),
    "weighted": (swarm.LossSpec("weighted"), L.WeightedMSE("")),
    "clipped": (swarm.LossSpec("clipped", 1.0), L.ClippedMSE("", c=1.0)),
    "huber": (swarm.LossSpec("huber", 0.5), L.Huber("", d=0.5)),
    "sign": (swarm.LossSpec("sign", gain=1.6), L.SignLogistic("", gain=1.6)),
    "student": (swarm.LossSpec("student", 3.0, 0.6), L.StudentT("", nu=3.0, scale=0.6)),
    "tokens": (
        swarm.LossSpec("tokens", edges=EDGES, log_prior=PRIOR, readout=READ, gain=2.0),
        L.TokenCE("", edges=EDGES, log_prior=PRIOR, readout=READ[:, 0], gain=2.0),
    ),
}


def torch_train(loss, K, init, steps, B, lr, wd, half=False):
    dims, P, o = [D, W, W, K], [], 0
    for a, b in zip(dims[:-1], dims[1:]):
        P.append(torch.tensor(init[o : o + a * b].reshape(a, b), dtype=torch.float64))
        o += a * b
        P.append(torch.tensor(init[o : o + b], dtype=torch.float64))
        o += b
    P = [p.requires_grad_() for p in P]
    m, v = [torch.zeros_like(p) for p in P], [torch.zeros_like(p) for p in P]
    x, y, w = (torch.tensor(a, dtype=torch.float64) for a in (X, Y, WT))

    def fwd(x):
        h = torch.nn.functional.silu(x @ P[0] + P[1])
        return torch.nn.functional.silu(h @ P[2] + P[3]) @ P[4] + P[5]

    for t in range(steps):
        i = torch.arange(t * B, (t + 1) * B) % N
        out = fwd(x[i])
        with torch.no_grad():
            pull = loss.back(out, (y[i], w[i]) if isinstance(loss, L.WeightedMSE) else y[i])
        g = torch.autograd.grad(out, P, -pull.to(torch.float64) / B)
        lr_t = lr * cosine(t, steps, 5)
        with torch.no_grad():
            for p, gg, mm, vv in zip(P, g, m, v):
                mm.lerp_(gg, 0.1)
                vv.mul_(0.99).addcmul_(gg, gg, value=0.01)
                p.mul_(1 - lr_t * wd).sub_(
                    lr_t / (1 - 0.9 ** (t + 1)) * mm / ((vv / (1 - 0.99 ** (t + 1))).sqrt() + 1e-12)
                )
    with torch.no_grad():
        return loss.forecast(fwd(x[:500])).numpy()


@pytest.mark.parametrize("name", CASES)
def test_matches_pytorch(name):
    spec, loss = CASES[name]
    init = (R.normal(size=swarm.n_params(D, W, 2, spec.K)) * 0.2).astype(np.float32)
    f = swarm.Fit(
        X,
        Y,
        spec,
        X[:500],
        w=WT if name == "weighted" else None,
        width=W,
        steps=60,
        batch=100,
        lr=3e-3,
        wd=0.01,
        warm=5,
        init=init,
    )
    got = swarm.run([f])[0][0, :, 0]
    want = torch_train(loss, spec.K, init, 60, 100, 3e-3, 0.01)
    assert np.std(want) > 0.02
    assert np.abs(got - want).max() < 2e-3 * max(1, np.abs(want).max())


def test_half_precision_inputs_order_and_checkpoints():
    f = dict(y=Y, loss=swarm.LossSpec("mse"), width=W, steps=40, batch=64, seed=3, ckpt=(0, 20, 40))
    order = R.permutation(N)
    (a,) = swarm.run([swarm.Fit(X[order], Xe=X[:100], **{**f, "y": Y[order]})])
    (b,) = swarm.run([swarm.Fit(X, Xe=X[:100], order=order, **f)])
    (c,) = swarm.run([swarm.Fit(X.astype(np.float16), Xe=X[:100].astype(np.float16), order=order, **f)])
    assert a.shape == (3, 100, 1) and np.array_equal(a, b)
    assert np.abs(a - c).max() < 5e-3 and np.abs(a[2] - a[1]).max() > 1e-3


def test_threads_do_not_change_results():
    fs = [swarm.Fit(X, Y, swarm.LossSpec("mse"), X[:50], width=W, steps=30, batch=64, seed=s) for s in range(6)]
    for a, b in zip(swarm.run(fs, 1), swarm.run(fs, 4)):
        assert np.array_equal(a, b)


def test_saved_weights_reproduce_the_forecast():
    f = swarm.Fit(X, Y, swarm.LossSpec("mse"), X[:80], width=W, steps=30, batch=64, seed=1, keep_weights=True)
    out, w = swarm.run([f])[0]
    (again,) = swarm.run([swarm.Fit(X[:1], Y[:1], swarm.LossSpec("mse"), X[:80], width=W, steps=0, batch=1, init=w)])
    assert np.array_equal(out, again)
    assert np.abs(swarm.forward(w, X[:80], W, 2)[:, 0] - out[0, :, 0]).max() < 1e-5


@pytest.mark.parametrize("K", [1, 6])
def test_linear_model_without_hidden_layers(K):
    spec = CASES["tokens"][0] if K == 6 else swarm.LossSpec("mse")
    out, w = swarm.run(
        [swarm.Fit(X, Y, spec, X[:80], width=W, depth=0, steps=200, batch=400, lr=0.01, keep_weights=True)]
    )[0]
    lin = X[:80] @ w[: D * K].reshape(D, K) + w[D * K :]
    if K == 6:
        lin = 2.0 * lin + PRIOR
        p = np.exp(lin - lin.max(1, keepdims=True))
        lin = p / p.sum(1, keepdims=True) @ READ
    assert np.abs(out[0] - lin).max() < 1e-4
