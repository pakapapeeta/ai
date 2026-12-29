"""How many tokens, and how should a tokenised model be read? Fat-tailed labels, 2% signal.

Many tokens turn out to have a start-up cost that no efficiency argument contains: with little
data the network has yet to learn what each token means. The curves are saved to show it.
"""

import numpy as np
from common import Clock, args, measure, save, tuned

from pricedin import theory as th
from pricedin.swarm import LossSpec
from pricedin.synth import Row, Teacher, curves

a, clock = args(), Clock()
KS, LRS, seeds = [2, 3, 5, 8, 16, 32, 64, 128, 256], [2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2], 12
Ts = [12800 * 2**k for k in range(6)]
if a.quick:
    KS, LRS, seeds, Ts = [3, 16], [8e-3], 2, Ts[:5]
kw = dict(teacher=Teacher(), lrs=LRS, seeds=seeds, threads=a.threads)
ref, _ = tuned(curves([Row(LossSpec("mse"))], Ts, **kw)[0, ..., 0])
clock("reference")
rows = []
for K in KS:
    t = th.Tokens.equal_mass(th.T3, K)
    spec = LossSpec(
        "tokens",
        edges=t.edges,
        log_prior=np.log(t.p),
        readout=np.stack([t.mean, t.h], 1),
        gain=min(0.35, 2.4 / np.sqrt(K)),
    )
    E = curves([Row(spec, "t3")], Ts, **kw)[0]
    rec = {"K": K}
    for j, r in enumerate(("mean", "matched")):
        c, best = tuned(E[..., j])
        k, lo, hi = measure(Ts, ref, c)
        rec[r] = {"predicted": t.price(th.T3, r), "measured": k, "lo": lo, "hi": hi, "lr": [LRS[i] for i in best]}
        rec[r]["missed"] = c.mean(1)
    rows.append(rec)
    clock(
        f"K={K:3d}  mean {rec['mean']['predicted']:.2f} -> {rec['mean']['measured']:.2f}   matched {rec['matched']['predicted']:.2f} -> {rec['matched']['measured']:.2f}  lr {rec['matched']['lr']}"
    )
fine = [
    {
        "K": K,
        "mean": th.Tokens.equal_mass(th.T3, K).price(th.T3, "mean"),
        "matched": th.Tokens.equal_mass(th.T3, K).price(th.T3, "matched"),
    }
    for K in (2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512)
]
save(
    "synth_tokens",
    {"T": Ts, "squared_error": ref.mean(1), "rows": rows, "theory": fine, "fisher": th.T3.fisher * th.T3.var},
    a.quick,
)
