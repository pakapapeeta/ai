"""Does it matter how a tokenised model is read? Linear theory says yes; deep networks say no.

A model trained with cross-entropy on 64 return tokens can be read by the expected value of
its predicted distribution or by projecting the probabilities on the efficient score. In
linear theory the K outputs are separate noisy estimates and only the second readout
collects the efficiency of cross-entropy. We test this on a linear softmax model and on a
network, and measure how much of the logits' variance lies along one direction.
"""

import numpy as np
import torch
from common import Clock, args, measure, save, tuned

from pricedin import swarm
from pricedin import theory as th
from pricedin.swarm import LossSpec
from pricedin.synth import Teacher, missed, noise

a, clock = args(), Clock()
SNR, W, K, STEPS = 0.02, 48, 64, 400
LRS, seeds = [2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2], 12
Ts = [12800 * 2**k for k in range(6)]
if a.quick:
    Ts, LRS, seeds = Ts[:5], [8e-3], 2
tk = th.Tokens.equal_mass(th.T3, K)
ce = LossSpec("tokens", edges=tk.edges, log_prior=np.log(tk.p), readout=np.stack([tk.mean, tk.h], 1), gain=0.3)
SPECS = {"squared error": LossSpec("mse"), "Student-t": LossSpec("student", 3.0, float(np.sqrt(1 / 3))), "tokens": ce}
LINES = ["squared error", "Student-t", "tokens, expected value", "tokens, matched"]


def one_direction(Z: np.ndarray) -> tuple[float, float]:
    """Share of the logits' variance along their first principal axis, and that axis's
    squared cosine with the efficient score (both in the Fisher metric of the bins)."""
    Z = (Z - (Z * tk.p).sum(1, keepdims=True)) * np.sqrt(tk.p)
    Z = Z - Z.mean(0)
    _, s, Vt = np.linalg.svd(Z, full_matrices=False)
    h = tk.h * np.sqrt(tk.p)
    return float(s[0] ** 2 / (s**2).sum()), float((Vt[0] @ h) ** 2 / (h @ h))


out = {}
for model, depth, teacher in (("linear softmax", 0, Teacher(d=64, linear=1.0)), ("two-layer network", 2, Teacher())):
    g = torch.Generator().manual_seed(9)
    xt = torch.randn(8192, teacher.d, generator=g)
    mt, xt = teacher(xt), xt.numpy()
    E = np.full((len(LINES), len(Ts), len(LRS), seeds), np.nan)
    D = np.full((len(Ts), len(LRS), seeds, 2), np.nan)
    for t, T in enumerate(Ts):
        for s in range(seeds):
            g.manual_seed(70_000 + 100 * t + s)
            x = torch.randn(T, teacher.d, generator=g)
            z = (np.sqrt(SNR) * teacher(x) + noise("t3", (T,), g)).numpy()
            x = x.numpy()
            jobs = [(n, j) for n in SPECS for j in range(len(LRS))]
            res = swarm.run(
                [
                    swarm.Fit(
                        x,
                        z,
                        SPECS[n],
                        xt,
                        width=W,
                        depth=depth,
                        steps=STEPS,
                        batch=T // STEPS,
                        lr=LRS[j],
                        seed=s,
                        keep_weights=True,
                    )
                    for n, j in jobs
                ],
                a.threads,
            )
            for (n, j), (f, w) in zip(jobs, res):
                e = missed(torch.from_numpy(f[0].T.copy()), mt).numpy()
                if n == "tokens":
                    E[2, t, j, s], E[3, t, j, s] = e
                    D[t, j, s] = one_direction(swarm.forward(w, xt[:2048], W, depth, K).astype(np.float64))
                else:
                    E[LINES.index(n), t, j, s] = e[0]
    ref, _ = tuned(E[0])
    rows = []
    for i, n in enumerate(LINES):
        c, best = tuned(E[i])
        k, lo, hi = measure(Ts, ref, c) if i else (1.0, 1.0, 1.0)
        want = [1.0, th.T3.fisher * th.T3.var, tk.price(th.T3, "mean"), tk.price(th.T3, "matched")][i]
        rows.append(
            {
                "line": n,
                "predicted": want,
                "measured": k,
                "lo": lo,
                "hi": hi,
                "curve": c.mean(1),
                "lr": [LRS[q] for q in best],
            }
        )
        print(
            f"{model:18s} {n:24s} linear theory {want:.2f}  measured {k:.2f} [{lo:.2f}, {hi:.2f}]  "
            + " ".join(f"{v:.3f}" for v in c.mean(1))
        )
    _, best = tuned(E[3])
    d = np.stack([D[t, best[t]].mean(0) for t in range(len(Ts))])
    print(
        f"{model:18s} logit variance on one axis "
        + " ".join(f"{v:.2f}" for v in d[:, 0])
        + "   cos^2 with the efficient score "
        + " ".join(f"{v:.2f}" for v in d[:, 1])
    )
    out[model] = {"rows": rows, "one_axis": d[:, 0], "alignment": d[:, 1]}
    clock(model)
save("synth_readout", {"T": Ts, "K": K, "models": out}, a.quick)
