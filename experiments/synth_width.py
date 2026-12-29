"""How big a network should a compute budget buy when labels are noisy?

Compute is parameters times samples. If quality depends on samples only through
T x SNR, then the best network for budget C at signal-to-noise s is the best network for
budget s C on clean labels. We measure missed signal over width and T at two noise levels
and read off the best width for each budget.
"""

import numpy as np
from common import Clock, args, save, tuned

from pricedin.swarm import LossSpec, n_params
from pricedin.synth import Row, Teacher, curves

a, clock = args(), Clock()
WIDTHS, SNR, seeds = [16, 32, 64, 128, 256], [0.3, 0.03], 10
TEFF, LRS = [256 * 2**k for k in range(8)], [2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2]
if a.quick:
    WIDTHS, SNR, seeds, TEFF, LRS = [16, 64], [0.3], 2, [512, 2048], [8e-3]
te, out = Teacher(hidden=48, linear=0.3, seed=11), {}
P = [n_params(te.d, w, 2) for w in WIDTHS]
for s in SNR:
    Ts = [int(t / s) for t in TEFF]
    G = np.stack(
        [
            tuned(
                curves(
                    [Row(LossSpec("mse"), "Gaussian", s)],
                    Ts,
                    teacher=te,
                    lrs=LRS,
                    seeds=seeds,
                    width=w,
                    threads=a.threads,
                )[0, ..., 0]
            )[0].mean(1)
            for w in WIDTHS
        ]
    )
    # Best width along lines of constant parameters x samples, interpolating each curve in log T.
    lt, budgets, best = np.log(Ts), [], []
    for C in np.exp(np.linspace(np.log(P[-1] * Ts[0]), np.log(P[0] * Ts[-1]), 9)):
        q = np.log(C / np.array(P))
        ok = (q >= lt[0] - 1e-9) & (q <= lt[-1] + 1e-9)
        y = np.array([np.interp(v, lt, np.log(g)) if k else np.inf for v, g, k in zip(q, G, ok)])
        budgets.append(C)
        best.append(int(np.argmin(y)))
    out[s] = {"T": Ts, "missed": G, "budget": budgets, "best_params": [P[i] for i in best]}
    clock(f"snr {s}")
    print(np.round(G, 3))
    print("  budget x snr -> best parameters: " + "  ".join(f"{C * s:.1e}:{P[i]}" for C, i in zip(budgets, best)))
save("synth_width", {"widths": WIDTHS, "params": P, "teff": TEFF, "runs": out}, a.quick)
