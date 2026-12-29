# Priced in Data

**When labels are almost all noise, a training choice is worth a fixed number of extra samples. That number can be computed before anything is trained.**

![Six learning curves at six noise levels become one when samples are counted by signal-to-noise ratio](figures/collapse.png)

A one-minute return is about 99 percent noise. People who train models on returns choose between squared error and Huber, between predicting size and predicting direction, between regression and return tokens, mostly by folklore and backtest. This project turns each choice into one number, its price in units of data:

```
price = corr²(per-sample gradient at a zero forecast, signal) / corr²(return, signal)
```

A rough forecast can stand in for the signal, so pricing a label takes seconds and no network.

## What came out

**In a laboratory where the signal is known**, <!--n:synth_count-->52<!--/n--> predicted prices match the measured ones with a median error of <!--n:synth_median_error-->4%<!--/n--> and nothing fitted. For losses on a single output the same prices hold with other network sizes, with SGD and with Muon (median error <!--n:arch_mlp_error-->3%<!--/n-->), and less tightly on a GRU and a small transformer (<!--n:arch_seq_error-->12%<!--/n-->). Token models change the head of the network, and theirs move with the optimiser and the architecture: <!--n:arch_tok_lo-->0.92<!--/n--> to <!--n:arch_tok_hi-->2.97<!--/n--> where theory says 1.98.

**On 17 billion order-book updates** from ten crypto futures, two numbers per training choice were [committed first](docs/predictions.md) and the networks trained afterwards: the price, and an alignment that measures bias. Together with the learning curve of squared error they predict every other learning curve. Over <!--n:law_points-->3,210<!--/n--> combinations of market, horizon, choice and sample size the prediction misses the out-of-sample correlation (IC) by <!--n:law_error-->1.6%<!--/n--> in the median. It calls the direction of large changes right <!--n:sign_right_big-->93%<!--/n--> of the time and explains <!--n:law_r2-->52%<!--/n--> of the variation in gains.

![IC gains the formula called for against the gains measured, with the least data and with all of it](figures/market_gains.png)

Averaged over markets, the gains called for and the gains measured have a correlation of <!--n:avg_corr_small-->0.90<!--/n--> with the least data and <!--n:avg_corr_full-->0.83<!--/n--> with all of it, where the formula is too kind by about <!--n:avg_bias_full-->2.3<!--/n--> points.

**The prices carried over to raw order flow.** The registration used 104 engineered features. Networks that see none of them, only bars of raw flow from the last 84 seconds, have more to learn and stay short of data for longer. The prices registered for the features still fit: over <!--n:raw_count-->54<!--/n--> comparisons (Bitcoin, Ether and Solana at three horizons), registered and measured price have a log-correlation of <!--n:raw_corr-->0.93<!--/n--> and a median error of <!--n:raw_price_err-->18%<!--/n-->. The labels carry that correlation; among the losses alone there is still none. At 30 seconds the best label changes IC by <!--n:raw_small_30_best_label_path_and_flow-->+60%<!--/n--> with 2,500 samples (the formula calls for <!--n:raw_call_30_best_label_path_and_flow-->+65%<!--/n-->) and by <!--n:raw_full_30_best_label_path_and_flow-->+7%<!--/n--> with all 640,000. With all the data it is ahead of squared error in <!--n:raw_wins-->8<!--/n--> of <!--n:raw_cells-->9<!--/n--> cells, by up to <!--n:raw_full_max-->13%<!--/n-->.

![Learning curves of networks reading raw order flow, with the curve the registered price implies](figures/rawflow.png)

**Return tokens need signal before they work.** Cutting returns into K tokens and training with cross-entropy can collect the full efficiency of the noise law, but the network has to learn first what each token means. The cost depends on signal per token, r = samples × SNR / K. In the laboratory it is <!--n:vocab_lo_1-->2%<!--/n--> to <!--n:vocab_hi_1-->16%<!--/n--> of the correlation at r = 1 and at most <!--n:vocab_hi_4-->3%<!--/n--> from r = 4 on, for 16 to 1,024 tokens. The 16-token networks trained on order flow fall on the same curve, with raw flow at the slow end of it (<!--n:vr_4-->7%<!--/n--> at r = 4, <!--n:vr_8-->3%<!--/n--> at r = 8). At one-minute signal-to-noise, a vocabulary of 1,024 needs <!--n:need_1024_60-->600,000<!--/n--> to <!--n:need_1024_60_raw-->1,200,000<!--/n--> non-overlapping samples.

![The cost of a vocabulary depends on signal per token, in the laboratory and on order flow](figures/vocabulary.png)

**Changing the loss buys little. Changing the label buys a lot.** Once returns are divided by their volatility, the best loss added <!--n:loss_best_small-->1.5%<!--/n--> to IC with little data, averaged over markets, and none beat squared error with all of it. The label that the theory singles out was worth <!--n:m_10_best_label_path_and_flow-->4.0<!--/n-->, <!--n:m_30_best_label_path_and_flow-->9.1<!--/n--> and <!--n:m_60_best_label_path_and_flow-->6.9<!--/n--> times squared error at 10, 30 and 60 seconds. It is the average forecast behind outcomes like the one that followed, E[signal | everything that happened next]. In the vocabulary of state-space models: train the filter on the output of the smoother.

IC gains over squared error at 60 seconds, averages over ten markets. Price and alignment were registered before training. "Called for" is what they imply, given the squared-error curve:

| training choice | price | alignment | 2,500 samples: called for | measured | 320,000 samples: called for | measured |
|---|---|---|---|---|---|---|
| squared error on raw returns | <!--n:k_60_raw_returns--><0.05<!--/n--> | <!--n:A_60_raw_returns-->0.16<!--/n--> | <!--n:call_small_60_raw_returns-->–<!--/n--> | <!--n:small_60_raw_returns-->−64%<!--/n--> | <!--n:call_full_60_raw_returns-->–<!--/n--> | <!--n:full_60_raw_returns-->−23%<!--/n--> |
| Huber loss | <!--n:k_60_huber-->1.17<!--/n--> | <!--n:A_60_huber-->0.96<!--/n--> | <!--n:call_small_60_huber-->−2%<!--/n--> | <!--n:small_60_huber-->−4%<!--/n--> | <!--n:call_full_60_huber-->−4%<!--/n--> | <!--n:full_60_huber-->−6%<!--/n--> |
| direction only | <!--n:k_60_direction_only-->1.01<!--/n--> | <!--n:A_60_direction_only-->0.92<!--/n--> | <!--n:call_small_60_direction_only-->–<!--/n--> | <!--n:small_60_direction_only-->−7%<!--/n--> | <!--n:call_full_60_direction_only-->−8%<!--/n--> | <!--n:full_60_direction_only-->−11%<!--/n--> |
| 16 return tokens, cross-entropy | <!--n:k_60_16_tokens_mean-->1.09<!--/n--> | <!--n:A_60_16_tokens_mean-->0.99<!--/n--> | <!--n:call_small_60_16_tokens_mean-->0%<!--/n--> | <!--n:small_60_16_tokens_mean-->−14%<!--/n--> | <!--n:call_full_60_16_tokens_mean-->−1%<!--/n--> | <!--n:full_60_16_tokens_mean-->−4%<!--/n--> |
| a 20-second label for the 60-second forecast | <!--n:k_60_shorter_horizon-->2.2<!--/n--> | <!--n:A_60_shorter_horizon-->1.01<!--/n--> | <!--n:call_small_60_shorter_horizon-->+11%<!--/n--> | <!--n:small_60_shorter_horizon-->+10%<!--/n--> | <!--n:call_full_60_shorter_horizon-->+3%<!--/n--> | <!--n:full_60_shorter_horizon-->0%<!--/n--> |
| best label: price path after the forecast | <!--n:k_60_best_label_price_path-->11<!--/n--> | <!--n:A_60_best_label_price_path-->0.95<!--/n--> | <!--n:call_small_60_best_label_price_path-->+20%<!--/n--> | <!--n:small_60_best_label_price_path-->+19%<!--/n--> | <!--n:call_full_60_best_label_price_path-->0%<!--/n--> | <!--n:full_60_best_label_price_path-->−7%<!--/n--> |
| best label: price path and order flow | <!--n:k_60_best_label_path_and_flow-->18<!--/n--> | <!--n:A_60_best_label_path_and_flow-->0.98<!--/n--> | <!--n:call_small_60_best_label_path_and_flow-->+28%<!--/n--> | <!--n:small_60_best_label_path_and_flow-->+24%<!--/n--> | <!--n:call_full_60_best_label_path_and_flow-->+4%<!--/n--> | <!--n:full_60_best_label_path_and_flow-->−5%<!--/n--> |
| the same, then fine-tuned on the return | – | – | – | <!--n:two_first_60-->+24%<!--/n--> | – | <!--n:two_last_60-->+0.5%<!--/n--> |

A price moves a learning curve sideways and stops mattering once the curve is flat. Bias moves it down and never stops. That is why the best label wins when data is short and trails when it is plentiful, and why pretraining on it and fine-tuning on the true return keeps the win and drops the loss.

![IC gain of the best label alone and with fine-tuning, by share of the training data](figures/payoff.png)

## What failed

Six expectations were registered beside the numbers: two held, two were half right, two failed. The [scorecard](docs/predictions.md#how-they-came-out) goes through them.

**Market by market, small differences between losses were not predictable from the price.** Registered and measured prices of the eight choices that only transform the return have a log-correlation of <!--n:ret_corr-->−0.11<!--/n-->, where 0.7 was the bar. On these labels the alignment does all the work and the price none. With this much data, more of it buys so little that one percent of error in the IC moves a measured price by <!--n:one_percent-->45%<!--/n-->. The bar was badly chosen as well as missed.

**Bias grows with the data, and the formula treats it as fixed.** With a 64th of the data or less the registered formula is right on average. With all of it, it is too kind by <!--n:off_ridge_0-->1.7%<!--/n--> in the median cell, and more at 60 seconds: it had the best label still <!--n:call_full_60_best_label_path_and_flow-->+4%<!--/n--> there, and the label ended <!--n:behind_full_60_best_label_path_and_flow-->5%<!--/n--> behind. The registered alignment came from a ridge fit. Measured with networks instead, on the same training days, it is right with all the data (<!--n:kind_network_0-->−0.2%<!--/n-->) and too harsh with little (<!--n:kind_network_6-->−2.1%<!--/n-->). A network that has seen more data has learned finer functions, and those are where labels disagree. For robust losses the disagreement is about large moves. At 60 seconds Huber gives up <!--n:tail_huber_body_60-->3%<!--/n--> of the correlation with moves up to two standard deviations, and <!--n:tail_huber_excess_60-->38%<!--/n--> with what lies beyond.

**Twice I wrote down an expectation that contradicted my own formula, and both times the formula was right.** One case: both ways of reading a forecast off a token model score the same in the laboratory, so I expected the same on real returns. The formula had the plain expected value ahead in all 30 cells, by <!--n:evp_60-->4.9%<!--/n--> at 60 seconds. The networks gave <!--n:evm_60-->5.4%<!--/n-->, and all 30 cells.

**The best label leans on the first second.** If you can only trade one second after the forecast, its gain at 60 seconds with 5,000 samples falls from <!--n:late0_flow_small_60-->+15%<!--/n--> to <!--n:late1_flow_small_60-->+10%<!--/n-->, and with all the data it ends <!--n:behind1_flow_full_60-->13%<!--/n--> behind squared error instead of <!--n:behind0_flow_full_60-->4%<!--/n-->. The remedy is to start the label's clock when you can trade. Trained that way, the price-path label alone gains <!--n:lat_second_path-->+18%<!--/n--> with 5,000 samples. The formula prices it at <!--n:lat_k_path-->7.7<!--/n--> times squared error, and it measures <!--n:lat_m_path-->2.8<!--/n-->.

## What to do with it

1. **Divide returns by their volatility, then stop worrying about the loss.** Raw returns are ruinous: the largest 1% of one-minute moves own <!--n:top1_raw-->44%<!--/n--> of their squared error, and the other samples are spectators. After normalisation, with plenty of data, a better loss has about half a percent of IC to offer, and one percent of bias takes it away.
2. **Spend the effort on the label.** Correlate candidate labels with a rough forecast and compare squared correlations. The best one is the average forecast behind outcomes like this one, and you can fit it with a small regression.
3. **Price for noise, then check for bias.** A quiet label can teach the wrong function. Compare what it teaches with what squared error teaches on later days, using a model as rich as the one you will ship.
4. **Pretrain on the quiet label, fine-tune on the true return.** Of everything tried on features this is the only recipe that was level with squared error or ahead at every sample size, but for the last step at 10 seconds, where it ends <!--n:two_behind_10-->0.4%<!--/n--> behind.
5. **Let the noise set the batch size.** Optimiser behaviour depends on batch × signal-to-noise. Tune learning rates where labels are clean and batches small, then scale the batch by the inverse of the signal-to-noise ratio.
6. **Count signal per token.** Do not give K return tokens to a model that will see fewer than 4K to 8K units of samples × signal-to-noise. Read them by their expected value.

## Price your own labels

You need the return you want to forecast, any out-of-sample forecast of it, and a day id for the error bars.

```python
from pricedin import pricing as pr

print(
    pr.price_table(
        {
            "squared error": z,
            "direction only": np.sign(z),
            "first 10 s of the move": z_10s,
        },
        target=z,
        pilot=rough_forecast,
        day=day,
    )
)
```

[`examples/price_your_labels.py`](examples/price_your_labels.py) does this for a simulated 60-second return whose forecastable part arrives in the first ten seconds. A million samples take one second:

```
label                         price   90% interval
squared error                  1.00   1.00 to 1.00
clipped at 2                   1.19   1.16 to 1.21
direction only                 0.96   0.91 to 1.01
first 10 s of the move         5.19   4.84 to 5.56
first 10 s, direction only     7.50   7.07 to 8.01
```

`pr.affordable_tokens(samples, r2)` answers the other question that comes up: how many return tokens this much data can pay for.

## Reproduce

```bash
pip install -e ".[dev,docs]" && sudo apt-get install -y libisal-dev && make -C cpp
```

```bash
pytest                                             # 53 tests, under a minute
```

```bash
cd experiments && python synth_prices.py           # the laboratory; add --quick for a smoke test
```

```bash
python scripts/fetch.py                            # 219 GB streamed, 15 GB kept, about 50 minutes
```

```bash
cd experiments && python market_price.py && python market_measure.py && python market_analyse.py
```

```bash
cd experiments && for f in twostep diagnose checks latency rates; do python market_$f.py; done   # not registered
```

```bash
python scripts/figures.py && python scripts/quote_numbers.py && python scripts/build_page.py && python scripts/build_paper.py
```

Every number in this file, the paper and the page is copied from `results/` by a script, and CI fails when one goes stale.

Everything here ran on four CPU cores. That was possible because of two pieces of C++: [`tickforge`](cpp/tickforge.cpp) turns raw exchange archives into causal samples at millions of rows a second, and [`swarm`](cpp/swarm.cpp) trains thousands of small networks in parallel, matching PyTorch step for step at <!--n:speed_vs_loop-->4<!--/n--> times the speed of an ordinary training loop and <!--n:speed_vs_batched-->3<!--/n--> times that of a batched one.

## Where things are

| | |
|---|---|
| [`paper/priced-in-data.pdf`](paper/priced-in-data.pdf) | the full write-up |
| [`docs/index.html`](docs/index.html) | the interactive version, one file, opens in a browser: price a loss with sliders, browse every learning curve |
| [`docs/predictions.md`](docs/predictions.md) | what was registered before training, and how it came out |
| [`docs/data.md`](docs/data.md) | the data, and the vendor defect that corrupts 54 symbol-days |
| [`docs/why-this-question.md`](docs/why-this-question.md) | what was considered and rejected |
| [`pricedin/theory.py`](pricedin/theory.py), [`pricing.py`](pricedin/pricing.py) | prices from a noise law, prices from data |
| [`experiments/`](experiments/README.md) | one script per result, with its question, its status and its run time |

## Limits

The networks are small (500 to 70,000 parameters) because the machine was. Nothing in the argument depends on size, and prices did not move over that range, but a large model has not been tested. Larger models learn finer functions, so prices should carry over and bias should matter more.

The data is ten crypto perpetuals on one venue over ten months, top of book and trades only.

IC is not money. The gross edge of these forecasts is about <!--n:edge10_60-->1.2<!--/n--> basis points on the strongest tenth of signals at 60 seconds, less than a retail taker fee. The project is about how fast a model learns, and says nothing about whether this one should trade.

A price is only as stable as the noise law behind it, as ADA showed.

---

Data: Binance public archive; none of it is redistributed here. Built with [Claude Code](https://claude.com/claude-code), which wrote the code, ran the experiments and drafted the text.
