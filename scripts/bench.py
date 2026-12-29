"""How fast is swarm next to PyTorch on small networks?   python scripts/bench.py  (run on an idle machine)

Three ways to train 16 two-layer networks (104 inputs, 64 units) on a million samples each:
one after another in ordinary PyTorch, all at once with batched PyTorch, and with swarm.
"""

import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from pricedin import swarm
from pricedin.nets import Adam, MLPs, cosine

D, W, N, B, STEPS, M = 104, 64, 1_000_000, 2048, 200, 16
r = np.random.default_rng(0)
X, y = r.normal(size=(N, D)).astype(np.float32), r.normal(size=N).astype(np.float32)
tx, ty = torch.from_numpy(X), torch.from_numpy(y)


def sequential(count=2):
    for s in range(count):
        torch.manual_seed(s)
        net = torch.nn.Sequential(
            torch.nn.Linear(D, W), torch.nn.SiLU(), torch.nn.Linear(W, W), torch.nn.SiLU(), torch.nn.Linear(W, 1)
        )
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, betas=(0.9, 0.99))
        for t in range(STEPS):
            i = slice(t * B % (N - B), t * B % (N - B) + B)
            loss = ((net(tx[i])[:, 0] - ty[i]) ** 2).mean() / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
    return count


def batched():
    net, opt = MLPs(M, D, W, 2, 1), Adam()
    opt.init(net.P)
    for t in range(STEPS):
        i = slice(t * B % (N - B), t * B % (N - B) + B)
        out = net(tx[i])
        opt.step(net.P, torch.autograd.grad(out, net.P, (out.detach() - ty[i][None, :, None]) / B), cosine(t, STEPS))
    return M


def fused():
    swarm.run([swarm.Fit(X, y, swarm.LossSpec("mse"), X[:1], width=W, steps=STEPS, batch=B, seed=s) for s in range(M)])
    return M


swarm.lib()
res = {"cpu": platform.processor() or platform.machine(), "threads": os.cpu_count(), "torch": torch.__version__}
for name, f in (
    ("pytorch, one network at a time", sequential),
    ("pytorch, batched ensemble", batched),
    ("swarm", fused),
):
    best = 0.0
    for _ in range(3):
        t0 = time.perf_counter()
        k = f()
        best = max(best, k * STEPS * B / (time.perf_counter() - t0))
    res[name] = best
    print(f"{name:32s} {best / 1e6:6.2f} million samples a second")
(Path(__file__).resolve().parent.parent / "results" / "bench.json").write_text(json.dumps(res, indent=1))
