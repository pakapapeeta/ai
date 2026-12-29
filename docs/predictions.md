# Registered predictions for real order flow

*Committed before any of the fourteen alternatives to squared error was trained on, and before
anything was scored on the test period (21 January to 30 March 2024). The predictions use
training days only (18 May to 31 December 2023). The one market model trained earlier was the
squared-error baseline, on three symbols and scored on validation days, to pick the network
size.*

## What is being predicted

Ten Binance perpetual futures, three horizons (10, 30 and 60 seconds), fifteen ways to train the
same two-layer network. Quality is the IC: the correlation between forecast and
volatility-normalised return on the test days.

Each training choice gets two numbers in advance.

- **Price κ.** The squared correlation of the loss's per-sample pull with a pilot forecast,
  relative to squared error. It says how many samples of squared-error training one sample is
  worth.
- **Alignment A.** Some labels are easy to learn because they reward a slightly different thing.
  One ridge solve per label, on 120 days, measures how useful the function it teaches is for the
  return we want, relative to squared error.

Then every learning curve follows from the squared-error curve alone:

    IC(choice, T) = A × IC(squared error, κ T)

## The numbers

Geometric mean of κ and mean of A over the ten symbols, as "κ · A". The 450 individual
predictions are in [`results/market_predicted_prices.json`](../results/market_predicted_prices.json).

| training choice | 10 s | 30 s | 60 s |
|---|---|---|---|
| raw returns | <0.05 · 0.30 | <0.05 · 0.21 | <0.05 · 0.16 |
| clipped at 3 | 1.11 · 1.00 | 1.09 · 1.00 | 1.09 · 1.00 |
| Huber | 1.20 · 0.99 | 1.17 · 0.98 | 1.17 · 0.96 |
| absolute error | 1.08 · 0.96 | 1.02 · 0.96 | 1.01 · 0.92 |
| direction only | 1.08 · 0.96 | 1.02 · 0.96 | 1.01 · 0.92 |
| Student-t | 1.06 · 0.96 | 1.12 · 0.96 | 1.13 · 0.92 |
| 3 tokens | 1.09 · 0.97 | 1.07 · 0.96 | 1.07 · 0.93 |
| 16 tokens, mean | 1.10 · 1.00 | 1.09 · 1.00 | 1.09 · 0.99 |
| 16 tokens, matched | 1.24 · 0.98 | 1.21 · 0.97 | 1.23 · 0.94 |
| shorter horizon | 1.53 · 0.97 | 2.00 · 0.99 | 2.23 · 1.01 |
| realised-vol label | 1.27 · 0.97 | 1.32 · 0.96 | 1.42 · 0.91 |
| best label, return only | 1.25 · 0.98 | 1.22 · 0.97 | 1.24 · 0.93 |
| best label, price path | 3.85 · 0.95 | 7.16 · 0.94 | 11.35 · 0.95 |
| best label, path and flow | 5.52 · 0.98 | 10.86 · 0.97 | 17.63 · 0.98 |

## What I expect

1. For the choices that only transform the return (clipping to 16 tokens, and the return-only
   best label) the measured κ, after dividing out A, tracks the registered κ symbol by symbol.
   Pass: log-correlation above 0.7 and a median error under 25%.
2. Squared error on raw returns is the worst choice everywhere. A few crash minutes own the loss.
3. "Direction only" beats squared error where κ says so (BTC and ETH at 10 s) and loses where it
   says so (LINK and AVAX at 60 s).
4. The two path labels win by a wide margin when data is short, because κ is 4 to 18. At full
   data the squared-error curve has flattened, A takes over, and the margin shrinks or reverses.
5. Absolute error breaks the formula at 10 s. Up to 48% of returns are exactly zero there, the
   median is zero whatever the inputs say, and the network should learn close to nothing.
6. Both readouts of the 16-token network score the same, against the linear theory's 1.10
   versus 1.24. The synthetic experiments already showed this.

## Protocol

Two hidden layers of 64 units, Adam, two passes, learning rate chosen per choice and sample size
on validation days (1 to 20 January 2024). Architecture and passes were picked for squared error
alone, so the baseline had first pick. Samples are spaced one horizon apart so labels never
overlap. Intervals resample whole test days.
