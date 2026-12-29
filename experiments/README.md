# The experiments, in the order they were run

Each script writes one file to `results/`, and every number quoted anywhere is read from there. Times are for
four CPU cores with nothing else running. Add `--quick` for a smoke test that writes nothing.

## The laboratory: the true signal is known

| script | question | minutes |
|---|---|---|
| `synth_collapse.py` | Does only samples × signal-to-noise count? | 4 |
| `synth_regimes.py` | At what noise level does the loss start to matter, and what does noise do to the best batch? | 4 |
| `synth_prices.py` | Do prices computed from the noise law match trained networks? | 20 |
| `synth_architectures.py` | Do they still match with other sizes, SGD, Muon, a GRU, a transformer? | 50 |
| `synth_readout.py` | Does it matter how a tokenised model is read, and why not? | 1 |
| `synth_tokens.py` | Price against the number of tokens | 3 |
| `synth_vocabulary.py` | How much signal per token does a vocabulary need? | 4 |

## Order flow: registered, then measured

| script | what it does | minutes |
|---|---|---|
| `market_price.py` | Computes prices and alignments from training days. Its output was committed first. | 9 |
| `market_measure.py` | Trains 450 learning curves and scores them on the test days. | 120 |
| `market_analyse.py` | Sets one beside the other. | 1 |

## Order flow: not registered

These came after the test period had been looked at. Read them as explanations and suggestions.

| script | question | minutes |
|---|---|---|
| `market_describe.py` | How did ticks and zero returns change between training and test? | 1 |
| `market_diagnose.py` | Why is the formula too kind when data is plentiful? | 13 |
| `market_tails.py` | Do robust losses lose on ordinary moves or on large ones? | 4 |
| `market_twostep.py` | Pretrain on the quiet label, fine-tune on the return? | 15 |
| `market_checks.py` | Is there a leak, does the gain live in the first second, is there an edge before costs? | 5 |
| `market_latency.py` | What if the label's clock starts when you can trade? | 15 |
| `market_rates.py` | Would a wider learning-rate grid change anything? | 30 |
| `market_rawflow.py` | Do the registered prices hold when networks read raw order flow, and for a transformer? | 60 |
