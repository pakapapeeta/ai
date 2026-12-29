"""The price belongs to the label, not to the network or the optimiser.

Seven training choices, priced once from the noise law, then measured with MLPs of
different size, with SGD, Adam and Muon, and with GRUs and transformers on sequences.
"""

import sys

import numpy as np
import torch
from common import Clock, args, measure, save, tuned

from pricedin import losses as L
from pricedin import theory as th
from pricedin.nets import GRUs, MLPs, Muon, Transformers
from pricedin.swarm import LossSpec
from pricedin.synth import Condition, Row, SequenceTeacher, Teacher, curves, run

only = [x for x in sys.argv[1:] if not x.startswith("--") and not x.isdigit()]
sys.argv = [x for x in sys.argv if x not in only]
a, clock = args(), Clock()
torch.set_num_threads(a.threads or 4)
SC = float(np.sqrt(1 / 3))
TK = th.Tokens.equal_mass(th.T3, 16)
CASES = {  # name: (noise, predicted price, swarm loss, torch loss, vol)
    "MSE": ("Gaussian", 1.0, LossSpec("mse"), L.MSE(""), 0),
    "MAE, Gaussian": ("Gaussian", th.price(th.mae(), th.GAUSS), LossSpec("mae"), L.MAE(""), 0),
    "raw returns": ("Gaussian", float(np.exp(-1.0)), LossSpec("weighted"), L.WeightedMSE(""), 0.5),
    "sign, t3": (
        "t3",
        th.price(th.sign_logistic(), th.T3),
        LossSpec("sign", gain=1.6),
        L.SignLogistic("", gain=1.6),
        0,
    ),
    "Huber, t3": ("t3", th.price(th.huber(1), th.T3), LossSpec("huber", 1.0), L.Huber("", d=1.0), 0),
    "Student-t, t3": (
        "t3",
        th.price(th.student(3, SC), th.T3),
        LossSpec("student", 3.0, SC),
        L.StudentT("", nu=3.0, scale=SC),
        0,
    ),
    "16 tokens, t3": (
        "t3",
        TK.price(th.T3, "matched"),
        LossSpec("tokens", edges=TK.edges, log_prior=np.log(TK.p), readout=TK.h[:, None], gain=0.35),
        L.TokenCE("", edges=TK.edges, log_prior=np.log(TK.p), readout=TK.h, gain=0.35),
        0,
    ),
}


def fast(snr, Ts, seeds, lrs, width=48, depth=2, sgd=False):
    import pricedin.swarm as sw

    rows = [Row(c[2], c[0], snr, vol=c[4]) for c in CASES.values()]
    if not sgd:
        return curves(rows, Ts, teacher=Teacher(), lrs=lrs, seeds=seeds, width=width, depth=depth, threads=a.threads)[
            ..., 0
        ]
    base = sw.Fit
    sw.Fit = lambda *p, **k: base(*p, **{**k, "sgd": True})
    try:
        return curves(rows, Ts, teacher=Teacher(), lrs=lrs, seeds=seeds, width=width, depth=depth, threads=a.threads)[
            ..., 0
        ]
    finally:
        sw.Fit = base


def slow(snr, Ts, seeds, lrs, teacher, **kw):
    E = np.empty((len(CASES), len(Ts), len(lrs), seeds))
    scal = [i for i, c in enumerate(CASES.values()) if c[3].out_dim == 1]
    toks = [i for i in range(len(CASES)) if i not in scal]
    for grp in (scal, toks):
        cs = [
            Condition(list(CASES.values())[i][3], list(CASES.values())[i][0], snr, vol=list(CASES.values())[i][4])
            for i in grp
        ]
        for t, T in enumerate(Ts):
            E[grp, t] = run(cs, T, teacher=teacher, lrs=lrs, seeds=seeds, seed=t, **kw)
            clock(f"  T={T}")
    return E


q = a.quick
T8, T5 = [6400 * 2**k for k in range(2, 4 if q else 8)], [12800 * 2**k for k in range(4 if q else 5)]
if q:
    T8 = [6400 * 2**k for k in range(5)]
ADAM = [8e-3] if q else [2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2]
n = 2 if q else 12
SETUPS = {
    "MLP, width 16": lambda: (T8, ADAM, fast(0.02, T8, n, ADAM, width=16)),
    "MLP, width 256": lambda: (T8, ADAM, fast(0.02, T8, max(2, n // 2), ADAM[1:4] or ADAM, width=256)),
    "MLP, 4 layers": lambda: (T8, ADAM, fast(0.02, T8, n, ADAM, depth=4)),
    "MLP, SGD": lambda: (
        T8,
        [0.1, 0.2, 0.4, 0.8, 1.6][: len(ADAM)],
        fast(0.02, T8, n, [0.1, 0.2, 0.4, 0.8, 1.6][: len(ADAM)], sgd=True),
    ),
    "MLP, Muon": lambda: (
        T5,
        [0.01, 0.03, 0.1][: len(ADAM)],
        slow(
            0.05,
            T5,
            max(2, n // 2),
            [0.01, 0.03, 0.1][: len(ADAM)],
            Teacher(),
            opt=Muon,
            make_net=MLPs,
            width=32,
            steps=200,
        ),
    ),
    "GRU": lambda: (
        T5,
        [4e-3, 8e-3, 1.6e-2][: len(ADAM)],
        slow(
            0.05,
            T5,
            max(2, n // 2),
            [4e-3, 8e-3, 1.6e-2][: len(ADAM)],
            SequenceTeacher(),
            make_net=GRUs,
            width=24,
            steps=200,
            n_test=8192,
        ),
    ),
    "Transformer": lambda: (
        T5,
        [2e-3, 4e-3, 8e-3][: len(ADAM)],
        slow(
            0.05,
            T5,
            max(2, n // 2),
            [2e-3, 4e-3, 8e-3][: len(ADAM)],
            SequenceTeacher(),
            make_net=Transformers,
            width=24,
            steps=200,
            n_test=8192,
        ),
    ),
}
for name, f in SETUPS.items():
    key = name.lower().replace(",", "").replace(" ", "_")
    if only and key not in only:
        continue
    Ts, lrs, E = f()
    ref, _ = tuned(E[0])
    out = []
    for (case, c), e in zip(CASES.items(), E):
        cur, best = tuned(e)
        k, lo, hi = measure(Ts, ref, cur) if case != "MSE" else (1.0, 1.0, 1.0)
        out.append(
            {
                "choice": case,
                "predicted": c[1],
                "measured": k,
                "lo": lo,
                "hi": hi,
                "curve": cur.mean(1),
                "lr": [lrs[i] for i in best],
            }
        )
        print(f"{name:16s} {case:16s} predicted {c[1]:5.2f}  measured {k:5.2f}  [{lo:.2f}, {hi:.2f}]", flush=True)
    clock(name)
    save(f"synth_arch_{key}", {"setup": name, "T": Ts, "rows": out}, q)
