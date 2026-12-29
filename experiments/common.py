"""Shared plumbing for the experiment scripts: paths, saving, and price measurement."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"

from pricedin.synth import envelope, shift  # noqa: E402


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="tiny version for smoke tests; writes nothing to results/")
    p.add_argument("--threads", type=int, default=None)
    return p.parse_args()


def save(name: str, obj: dict, quick: bool) -> None:
    def conv(o):
        if isinstance(o, np.ndarray):
            return conv(o.tolist())
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return None if not np.isfinite(o) else float(f"{float(o):.6g}")
        return o.item() if isinstance(o, np.generic) else o

    if quick:
        print(f"[quick] {name}: ok")
        return
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(conv(obj), separators=(",", ":")))
    print(f"saved results/{name}.json", flush=True)


def tuned(E: np.ndarray):
    """[T, lr, seed] -> (risk [T, seed] at the best rate per T, index of that rate)."""
    return envelope(E)


def measure(Ts, ref: np.ndarray, cur: np.ndarray, boot: int = 400, seed: int = 0):
    """Data multiplier of `cur` relative to `ref`, both [T, seed], with a paired seed bootstrap."""
    lt, r = np.log(np.asarray(Ts, float)), np.random.default_rng(seed)
    k = shift(lt, ref.mean(1), cur.mean(1))
    n = ref.shape[1]
    b = []
    for _ in range(boot):
        i = r.integers(0, n, n)
        b.append(shift(lt, ref[:, i].mean(1), cur[:, i].mean(1)))
    return k, *np.nanquantile(b, [0.05, 0.95])


class Clock:
    def __init__(self):
        self.t = time.time()

    def __call__(self, msg=""):
        print(f"[{time.time() - self.t:6.1f}s] {msg}", flush=True)
