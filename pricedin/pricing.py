"""Price any training label from data, before training on it.

    price(label) = corr(pull, pilot)^2 / corr(z, pilot)^2

`pull` is the loss's per-sample gradient at a null forecast and `pilot` any forecast made
without seeing the labels it is scored on. The pilot's own errors are unrelated to later
label noise, so they cancel in the ratio: a weak pilot gives a noisy price, not a biased one.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


def day_moments(pull: np.ndarray, pilot: np.ndarray, day: np.ndarray) -> np.ndarray:
    """Per-day sums that determine a correlation; resampling days then costs nothing."""
    g, f = pull.astype(np.float64), pilot.astype(np.float64)
    _, d = np.unique(day, return_inverse=True)
    return np.stack([np.bincount(d, v) for v in (np.ones_like(g), g, f, g * g, f * f, g * f)], 1)


def corr2(m: np.ndarray) -> np.ndarray:
    """Squared correlation from (summed) moments [..., 6]."""
    n, g, f, gg, ff, gf = np.moveaxis(m, -1, 0)
    c = gf / n - g * f / n**2
    return c * np.abs(c) / ((gg / n - (g / n) ** 2) * (ff / n - (f / n) ** 2))


def price(pull: np.ndarray, z: np.ndarray, pilot: np.ndarray, day: np.ndarray, boot: int = 1000, seed: int = 0):
    """(price, 5%, 95%) relative to squared error on z, with a bootstrap over whole days."""
    a, b = day_moments(pull, pilot, day), day_moments(z, pilot, day)
    k = corr2(a.sum(0)) / corr2(b.sum(0))
    i = np.random.default_rng(seed).integers(0, len(a), (boot, len(a)))
    r = corr2(a[i].sum(1)) / corr2(b[i].sum(1))
    return float(k), *(float(q) for q in np.quantile(r, [0.05, 0.95]))


def price_table(
    labels: dict[str, np.ndarray], target: np.ndarray, pilot: np.ndarray, day: np.ndarray, boot: int = 1000
) -> str:
    """Price several candidate labels (or per-sample pulls) and lay them out as text.

    target  the quantity you want to forecast, in units where its noise is roughly constant
    pilot   any forecast of it made without seeing these rows
    day     a block id per row; whole blocks are resampled for the intervals
    """
    lines = [f"{'label':28s} {'price':>6s}   90% interval"]
    for name, g in labels.items():
        k, lo, hi = price(np.asarray(g, float), target, pilot, day, boot)
        lines.append(f"{name:28s} {k:6.2f}   {lo:.2f} to {hi:.2f}")
    return "\n".join(lines)


def extend(lt: np.ndarray, ic: np.ndarray):
    """IC as a function of log T: interpolated inside the data, I / sqrt(1 + (T0/T)^b) beyond.

    A quiet label is worth more samples than there are, so using a price needs the squared-error
    curve a little to the right of the last measured point.
    """
    law = lambda q, x: q[0] - 0.5 * np.log1p(np.exp(np.clip(np.exp(q[2]) * (q[1] - x), -50, 50)))
    y = np.log(np.maximum(ic, 1e-4))
    q = min(
        (
            least_squares(
                lambda q: law(q, lt) - y,
                [y[-1] + 0.05, lt[0], np.log(b)],
                bounds=([-12, -5, np.log(0.15)], [0, 20, np.log(1.5)]),
            )
            for b in (0.3, 0.7)
        ),
        key=lambda r: r.cost,
    ).x
    lift = y[-1] - law(q, lt[-1])  # join smoothly at the last measured point
    return lambda x: np.where(x <= lt[-1], np.interp(x, lt, ic, left=np.nan), np.exp(law(q, x) + lift))


def affordable_tokens(samples: int, r2: float, units: float = 4) -> int:
    """Largest vocabulary of return tokens that `samples` non-overlapping labels can pay for.

    `r2` is the share of the return's variance that a good forecast explains. A network has to
    learn what each token means first; that costs at most about 3% of the correlation once
    samples x SNR reaches four per token (experiments/synth_vocabulary.py). Networks reading
    raw order flow needed eight.
    """
    return int(samples * r2 / (1 - r2) / units)


# ---------------------------------------------------------------- pulls ----


def student_scale(z: np.ndarray, nu: float, iters: int = 60) -> float:
    """Maximum-likelihood scale of a centred Student-t with fixed nu (EM)."""
    s2 = float(np.median(z**2)) + 1e-3
    z2 = z.astype(np.float64) ** 2
    for _ in range(iters):
        s2 = float(np.mean((nu + 1) * z2 / (nu + z2 / s2)))
    return float(np.sqrt(s2))


def quantile_edges(z: np.ndarray, K: int) -> np.ndarray:
    """Inner edges of up to K equally filled bins. Ties (returns of exactly zero) share a bin."""
    q = np.quantile(z, np.arange(1, K) / K)
    return np.unique(np.where(np.abs(q) < 1e-6, np.where(np.arange(1, K) / K <= 0.5, -1e-6, 1e-6), q)).astype(
        np.float32
    )


def binned_mean(edges: np.ndarray, z: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Average of v inside each bin of z."""
    b = np.searchsorted(edges, z, side="right")
    K = len(edges) + 1
    return np.bincount(b, v.astype(np.float64), K) / np.maximum(np.bincount(b, minlength=K), 1)
