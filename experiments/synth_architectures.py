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


def slow(snr, Ts, seeds, lrs, teacher, skip=(), **kw):
    """The PyTorch trainer. Token models have their own output width, so they form a second group."""
    E = np.full((len(CASES), len(Ts), len(lrs), seeds), np.nan)
    use = [(i, c) for i, (n, c) in enumerate(CASES.items()) if n not in skip]
    for grp in ([i for i, c in use if c[3].out_dim == 1], [i for i, c in use if c[3].out_dim > 1]):
        cs = [Condition(c[3], c[0], snr, vol=c[4]) for i, c in use if i in grp]
        for t, T in enumerate(Ts):
            E[grp, t] = run(cs, T, teacher=teacher, lrs=lrs, seeds=seeds, seed=t, **kw)
            clock(f"  T={T}")
    return E


q = a.quick
T8, T5 = [6400 * 2**k for k in range(2, 8)], [12800 * 2**k for k in range(4 if q else 5)]
if q:
    T8 = [6400 * 2**k for k in range(5)]
n, few = (2, 2) if q else (12, 6)
grid = lambda lo, k: [lo * 2**i for i in range(k)]


def mlp(lrs, seeds=n, **kw):
    """Fast trainer, two-layer or deeper MLPs, SNR 0.02."""
    lrs = lrs[1:2] if q else lrs
    return lambda: (T8, lrs, fast(0.02, T8, seeds, lrs, **kw))


def net(lrs, teacher, seeds=few, Ts=T5, steps=200, **kw):
    """PyTorch, SNR 0.05."""
    lrs = lrs[1:2] if q else lrs
    return lambda: (Ts, lrs, slow(0.05, Ts, seeds, lrs, teacher, steps=steps, **kw))


# A small transformer needs about 400,000 samples before it finds this signal, so its ladder starts
# where the others stop, and two of the seven choices are left out to pay for it.
TF = dict(make_net=Transformers, width=24, depth=1, n_test=8192, skip=("MAE, Gaussian", "Huber, t3"))
TF |= dict(Ts=T5) if q else dict(Ts=[4 * T for T in T5], seeds=4, steps=400)
SETUPS = {
    "MLP, width 16": mlp(grid(4e-3, 5), width=16),
    "MLP, width 256": mlp(grid(1e-3, 4), seeds=few, width=256),
    "MLP, 4 layers": mlp(grid(2e-3, 6), depth=4),
    "MLP, SGD": mlp(grid(0.1, 7), sgd=True),
    "MLP, Muon": net([0.01, 0.03, 0.1], Teacher(), opt=Muon, make_net=MLPs, width=32),
    "GRU": net(grid(8e-3, 4), SequenceTeacher(), seeds=2 if q else 4, make_net=GRUs, width=24, n_test=8192),
    "Transformer": net(grid(4e-3, 3), SequenceTeacher(), **TF),
}
for name, f in SETUPS.items():
    key = name.lower().replace(",", "").replace(" ", "_")
    if only and key not in only:
        continue
    Ts, lrs, E = f()
    ref, _ = tuned(E[0])
    out = []
    for (case, c), e in zip(CASES.items(), E):
        if np.isnan(e).all():
            continue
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
        edge = sum(b in (0, len(lrs) - 1) for b in best) if len(lrs) > 1 else 0
        print(
            f"{name:16s} {case:16s} predicted {c[1]:5.2f}  measured {k:5.2f}  [{lo:.2f}, {hi:.2f}]"
            + (f"   rate at the edge of its grid for {edge} of {len(best)} sizes" if edge else ""),
            flush=True,
        )
    clock(name)
    save(f"synth_arch_{key}", {"setup": name, "T": Ts, "rows": out}, q)
