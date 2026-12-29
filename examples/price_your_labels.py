"""Price candidate labels on your own data before training on any of them.

You need three arrays: the return you want to forecast (volatility-normalised), any rough
forecast of it made out of sample, and a day id for the error bars. Here all three are
simulated: a signal that is realised within ten seconds, a sixty-second target, fat tails.
"""

import numpy as np

from pricedin import pricing as pr

r = np.random.default_rng(0)
days, per_day = 200, 5_000
n = days * per_day
day = np.repeat(np.arange(days), per_day)

signal = r.normal(size=n)
steps = r.standard_t(3, size=(n, 6)) / np.sqrt(3 * 6)  # six ten-second moves of fat-tailed noise
steps[:, 0] += 0.10 * signal  # the forecastable part arrives in the first ten seconds
target = steps.sum(1)

pilot = 0.5 * signal + r.normal(size=n)  # a mediocre forecast is good enough

print(
    pr.price_table(
        {
            "squared error": target,
            "clipped at 2": np.clip(target, -2, 2),
            "direction only": np.sign(target),
            "first 10 s of the move": steps[:, 0],
            "first 10 s, direction only": np.sign(steps[:, 0]),
        },
        target,
        pilot,
        day,
    )
)
