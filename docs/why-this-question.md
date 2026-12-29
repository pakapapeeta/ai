# Why this question

*Written before the experiments. The predictions section is what the project was meant to
test; the [README](../README.md) says how it came out.*

## What the job is

Hudson River Trading's AI Researcher posting describes "foundation models for markets" that
"ingest and train on vast amounts of market data", and asks for people who can improve "every
part of our models: from featurization of data, to architecture design, to training dynamics,
to how trading decisions are made." It also says that translating methods between fields is
highly valued.

So the project had to be about training models on order flow, it had to run on four CPU cores
with no GPU, and it had to be answerable. A 10-million-parameter order-book transformer on a
CPU would only show that I had less compute than the people reading it.

## What was crossed off

**A generative order-book model.** TradeFM, LOBERT, M3, ReLOBGen, FlowLOB and others appeared
between November 2025 and September 2026. Joining that queue without a GPU adds nothing.

**What do order-book models learn?** J.P. Morgan published a controlled study with synthetic
books in October 2026 and Oxford took apart a state-space model the same month.

**Model size against latency.** Two 2026 papers time their networks but neither charges them for
the alpha that decays while they think. A good gap. It needs nanosecond timestamps, though;
Binance stamps in milliseconds, and IEX's archive now requires a login.

**A strategy with a backtest.** Everybody has one, and nobody believes them.

## The question

Training labels for a market model are future returns, and future returns are 95 to 99 percent
noise. Practitioners have a drawer full of fixes: divide by volatility, clip, use Huber,
predict direction instead of size, cut returns into tokens and use cross-entropy, train on a
shorter horizon than the one you trade. Each is defended by folklore or by a backtest.

These look like separate tricks. They may be one thing. If noise is what limits learning, the only
job of a loss function is to pull signal out of each label, and then a better loss is worth
exactly some number of extra days of data. Statistics has had a name for that number since
Fisher: relative efficiency. It is computed from the noise alone, without fitting a model.

Does that survive contact with neural networks trained by Adam? On real order flow?

## Predictions, and what would sink them

1. Learning curves at different noise levels are one curve, in units of samples times
   signal-to-noise ratio. *Sunk if they fan out.*
2. A loss shifts the learning curve sideways by its statistical efficiency. *Sunk if measured
   shifts miss the prediction by more than about 25% where the theory should hold.*
3. The shift belongs to the label. Same for an MLP and a transformer, SGD and Muon.
4. A model trained on return tokens gains nothing from cross-entropy if its forecast is the
   expected value of the predicted distribution. The gain is collected at readout.
5. On real order flow, prices computed from training days alone predict which training choice
   wins on later days, and by how much.

Number 5 is the one that matters, and the easiest to fool yourself about. The predicted prices
were therefore [committed to this repository](predictions.md) before the choices they describe
were trained on.
