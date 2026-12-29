"""Two questions about the size of the noise.

1. When does the loss matter? The price of a Student-t loss on Student-t labels, from
   nearly clean labels (SNR 10) to market-like ones (SNR 0.01).
2. What does noise do to the optimiser? Learning rate against batch size at SNR 1, 0.1
   and 0.01 with the same T x SNR: the same map, with the batch axis moved by 1/SNR.
"""

import numpy as np
from common import Clock, args, measure, save, tuned

from pricedin.swarm import LossSpec
from pricedin.synth import Row, Teacher, curves

a, clock = args(), Clock()
q, te = a.quick, Teacher()
SC = float(np.sqrt(1 / 3))
SNR = [0.1] if q else [10, 3, 1, 0.3, 0.1, 0.03, 0.01]
LRS, seeds = ([8e-3], 2) if q else ([1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2], 12)
part1 = []
for s in SNR:
    Ts = [int(256 * 2**k * max(1 / s, 4)) for k in range(5 if q else 6)]
    E = curves(
        [Row(LossSpec("mse"), "t3", s), Row(LossSpec("student", 3.0, SC), "t3", s)],
        Ts,
        teacher=te,
        lrs=LRS,
        seeds=seeds,
        threads=a.threads,
    )[..., 0]
    (r, _), (c, _) = tuned(E[0]), tuned(E[1])
    k, lo, hi = measure(Ts, r, c)
    part1.append({"snr": s, "T": Ts, "price": k, "lo": lo, "hi": hi, "mse": r.mean(1), "student": c.mean(1)})
    clock(f"snr {s:<5g} price of the Student-t loss {k:.2f} [{lo:.2f}, {hi:.2f}]")
TEFF, STEPS = 4096, [50, 200] if q else [25, 50, 100, 200, 400, 800, 1600]
LR2 = [4e-3] if q else [5e-4, 1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2, 6.4e-2]
part2 = []
for s in [0.1] if q else [1.0, 0.1, 0.01]:
    T = int(TEFF / s)
    g = np.stack(
        [
            curves(
                [Row(LossSpec("mse"), "Gaussian", s)], [T], teacher=te, lrs=LR2, seeds=seeds, steps=n, threads=a.threads
            )[0, 0, :, :, 0].mean(-1)
            for n in STEPS
        ]
    )
    part2.append({"snr": s, "T": T, "batch": [T / n for n in STEPS], "missed": g})
    b = np.unravel_index(g.argmin(), g.shape)
    clock(
        f"snr {s:<5g} best batch {T / STEPS[b[0]]:.0f}, rate {LR2[b[1]]:g}, missed {g.min():.4f}; largest batch within 10%: {T / STEPS[int(np.argmax(g.min(1) < 1.1 * g.min()))]:.0f}"
    )
save("synth_regimes", {"loss_vs_snr": part1, "teff": TEFF, "steps": STEPS, "lrs": LR2, "maps": part2}, q)
