"""Learning curves at signal-to-noise ratios from 1 to 0.003 fall on one line in T x SNR."""
import numpy as np

from common import Clock, args, save, tuned
from pricedin.swarm import LossSpec
from pricedin.synth import Row, Teacher, curves

a, clock = args(), Clock()
SNR = [1.0, 0.3, 0.1, 0.03, 0.01, 0.003]
TEFF = [512, 1024, 2048, 4096, 8192, 16384]
LRS = [1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2]
seeds = 12
if a.quick:
    SNR, TEFF, LRS, seeds = [0.3, 0.03], [1024, 2048], [4e-3, 8e-3], 2
te, out = Teacher(), {}
for s in SNR:
    Ts = [int(round(t / s)) for t in TEFF]
    E = curves([Row(LossSpec("mse"), "Gaussian", s)], Ts, teacher=te, lrs=LRS, seeds=seeds, threads=a.threads)[0, ..., 0]
    e, best = tuned(E)
    out[s] = {"T": Ts, "missed": e, "lr": [LRS[i] for i in best]}
    clock(f"snr {s:<6g} " + " ".join(f"{v:.3f}" for v in e.mean(1)))
save("synth_collapse", {"teff": TEFF, "curves": out}, a.quick)
