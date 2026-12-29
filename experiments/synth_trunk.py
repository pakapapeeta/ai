"""Where does a tokenised model keep its efficiency: in the readout or in the features?

Linear theory says cross-entropy over many bins, read by expected value, is worth little
more than squared error. Trained networks do better than that. This experiment separates
the last layer from everything before it: freeze the trained features, refit the last
layer against the true signal without noise, and see how much of the signal the features
themselves have lost.
"""
import numpy as np
import torch

from common import Clock, args, measure, save, tuned
from pricedin import swarm
from pricedin import theory as th
from pricedin.swarm import LossSpec
from pricedin.synth import Teacher, missed, noise

a, clock = args(), Clock()
SNR, W, STEPS = 0.02, 48, 400
Ts, LRS, seeds = [12800 * 2 ** k for k in range(6)], [2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2], 12
if a.quick:
    Ts, LRS, seeds = Ts[:5], [8e-3], 2
te, sc = Teacher(), float(np.sqrt(1 / 3))
tk = th.Tokens.equal_mass(th.T3, 64)
ce = LossSpec("tokens", edges=tk.edges, log_prior=np.log(tk.p), readout=np.stack([tk.mean, tk.h], 1), gain=64 ** 0.25)
LOSSES = {"squared error": LossSpec("mse"), "Student-t": LossSpec("student", 3.0, sc), "64 tokens": ce}


def features(x, w):
    """Activations of the last hidden layer."""
    k, h = 0, x
    for i, o in ((x.shape[1], W), (W, W)):
        h = h @ w[k:k + i * o].reshape(i, o) + w[k + i * o:k + i * o + o]
        k += i * o + o
        h = h / (1 + np.exp(-h))
    return h


g = torch.Generator().manual_seed(9)
xp, xt = torch.randn(20_000, te.d, generator=g), torch.randn(8192, te.d, generator=g)
mp, mt = te(xp).numpy().astype(np.float64), te(xt)
xp, xt = xp.numpy(), xt.numpy()
KEYS = ["squared error", "squared error: features", "Student-t", "Student-t: features", "64 tokens: expected value", "64 tokens: matched", "64 tokens: features"]
E = np.full((len(KEYS), len(Ts), len(LRS), seeds), np.nan)
for t, T in enumerate(Ts):
    for s in range(seeds):
        g.manual_seed(50_000 + 100 * t + s)
        x = torch.randn(T, te.d, generator=g)
        z = (np.sqrt(SNR) * te(x) + noise("t3", (T,), g)).numpy()
        x = x.numpy()
        jobs = [(n, j) for n in LOSSES for j in range(len(LRS))]
        out = swarm.run([swarm.Fit(x, z, LOSSES[n], xt, width=W, steps=STEPS, batch=T // STEPS, lr=LRS[j], seed=s, keep_weights=True) for n, j in jobs], a.threads)
        for (n, j), (f, w) in zip(jobs, out):
            tot = missed(torch.from_numpy(f[0].T.copy()), mt).numpy()
            Fp = np.c_[features(xp, w), np.ones(len(xp))].astype(np.float64)
            b = np.linalg.solve(Fp.T @ Fp + 1e-6 * len(xp) * np.eye(W + 1), Fp.T @ mp)
            feat = float(missed(torch.from_numpy((np.c_[features(xt, w), np.ones(len(xt))] @ b).astype(np.float32))[None], mt)[0])
            for key, v in (zip(("64 tokens: expected value", "64 tokens: matched"), tot) if n == "64 tokens" else [(n, tot[0])]):
                E[KEYS.index(key), t, j, s] = v
            E[KEYS.index(f"{n}: features"), t, j, s] = feat
    clock(f"T={T}")
rows = []
for base, names in (("squared error", [k for k in KEYS if "features" not in k]), ("squared error: features", [k for k in KEYS if "features" in k])):
    ref, _ = tuned(E[KEYS.index(base)])
    for n in names:
        c, best = tuned(E[KEYS.index(n)])
        k, lo, hi = measure(Ts, ref, c) if n != base else (1.0, 1.0, 1.0)
        rows.append({"name": n, "relative_to": base, "measured": k, "lo": lo, "hi": hi, "curve": c.mean(1), "lr": [LRS[i] for i in best]})
        print(f"{n:28s} vs {base:24s} {k:.2f} [{lo:.2f}, {hi:.2f}]   " + " ".join(f"{v:.3f}" for v in c.mean(1)))
save("synth_trunk", {"T": Ts, "rows": rows, "theory": {"expected value": tk.price(th.T3, "mean"), "matched": tk.price(th.T3, "matched")}}, a.quick)
