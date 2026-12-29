"""Predicted against measured price for eleven training choices under six noise laws.

Predictions use only the noise law. Measurements are horizontal shifts between learning
curves of trained networks. Nothing is fitted between the two.
"""

import numpy as np
from common import Clock, args, measure, save, tuned

from pricedin import theory as th
from pricedin.swarm import LossSpec
from pricedin.synth import Row, Teacher, curves

a, clock = args(), Clock()
SNR, LRS = 0.02, [2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2]
Ts, seeds = [6400 * 2**k for k in range(8)], 16
LAWS = {"Gaussian": th.GAUSS, "t5": th.T5, "Laplace": th.LAPLACE, "t3": th.T3, "t2.5": th.unit_t(2.5)}
if a.quick:
    Ts, LRS, seeds, LAWS = Ts[:6], [8e-3], 2, {"t3": th.T3}


def tokens(law, K):
    t = th.Tokens.equal_mass(law, K)
    spec = LossSpec("tokens", edges=t.edges, log_prior=np.log(t.p), readout=np.stack([t.mean, t.h], 1), gain=0.35)
    return spec, {"mean": t.price(law, "mean"), "matched": t.price(law, "matched")}


te = Teacher()
rows, meta = [Row(LossSpec("mse"), "Gaussian", SNR)], [("MSE", "Gaussian", {"": 1.0})]
for kind, law in LAWS.items():
    nu = float(kind[1:]) if kind[0] == "t" else 3.0
    sc = float(np.sqrt((nu - 2) / nu))
    scal = [
        ("MSE", LossSpec("mse"), th.mse()),
        ("clip 3", LossSpec("clipped", 3.0), th.clipped_mse(3)),
        ("Huber 1", LossSpec("huber", 1.0), th.huber(1)),
        ("MAE", LossSpec("mae"), th.mae()),
        ("sign", LossSpec("sign", gain=1.6), th.sign_logistic()),
        ("Student-t", LossSpec("student", nu, sc), th.student(nu, sc)),
    ]
    for name, spec, pull in scal:
        if (name, kind) != ("MSE", "Gaussian"):
            rows.append(Row(spec, kind, SNR))
            meta.append((name, kind, {"": th.price(pull, law)}))
    for K in (3, 16):
        spec, pr = tokens(law, K)
        rows.append(Row(spec, kind, SNR))
        meta.append((f"{K} tokens", kind, pr))
for v in (0.3, 0.5, 0.7):  # squared error on raw returns: volatility-squared weights
    rows.append(Row(LossSpec("weighted"), "Gaussian", SNR, vol=v))
    meta.append((f"raw returns, vol sd {v:g}", "Gaussian", {"": float(np.exp(-4 * v * v))}))

parts = []
for i in range(0, len(rows), 6):
    e = curves(rows[i : i + 6], Ts, teacher=te, lrs=LRS, seeds=seeds, threads=a.threads)
    parts.append(np.pad(e, [(0, 0)] * 4 + [(0, 2 - e.shape[-1])], constant_values=np.nan))
    clock(f"{min(i + 6, len(rows))}/{len(rows)} rows")
E = np.concatenate(parts, 0)
ref, _ = tuned(E[0, ..., 0])
out = []
for (name, kind, pr), e in zip(meta, E):
    for j, (read, p) in enumerate(pr.items()):
        c, best = tuned(e[..., j])
        k, lo, hi = measure(Ts, ref, c)
        out.append(
            {
                "choice": name,
                "readout": read,
                "law": kind,
                "predicted": p,
                "measured": k,
                "lo": lo,
                "hi": hi,
                "curve": c.mean(1),
                "lr": [LRS[q] for q in best],
            }
        )
        print(f"{name:26s} {read:8s} {kind:9s} predicted {p:5.2f}  measured {k:5.2f}  [{lo:.2f}, {hi:.2f}]")
p, m = np.array([(o["predicted"], o["measured"]) for o in out[1:] if np.isfinite(o["measured"])]).T
err = np.abs(np.log(m / p))
print(
    f"\n{len(p)} comparisons: median error {100 * (np.exp(np.median(err)) - 1):.0f}%, 90th percentile {100 * (np.exp(np.quantile(err, 0.9)) - 1):.0f}%, "
    f"log-correlation {np.corrcoef(np.log(p), np.log(m))[0, 1]:.3f}"
)
save("synth_prices", {"T": Ts, "snr": SNR, "reference": ref.mean(1), "rows": out}, a.quick)
