#let N = json("numbers.json")
#let n(key) = { if key in N { N.at(key) } else { text(red)[?#key?] } }
#let SNR = math.op("SNR")

= A prediction that failed in the laboratory

The argument about tokens in Section 2 makes a sharp forecast. With 64 tokens and fat-tailed labels, cross-entropy read by expected value should be worth only #n("rt_two_layer_tokens_expected_value") times squared error, against #n("rt_two_layer_tokens_matched") with the matched readout, and adding tokens should make the first number worse.

A linear softmax model keeps the gap. It measures #n("ro_linear_tokens_expected_value") and #n("ro_linear_tokens_matched"), so the matched readout is worth #n("gap_linear") times the other, where theory says #n("gapt_linear"). In a two-layer network the gap is gone: #n("ro_two_layer_tokens_expected_value") and #n("ro_two_layer_tokens_matched"). From 3 tokens to 256 the readout makes no difference (@freadout, left).

#figure(image("../figures/readout.svg", width: 100%), caption: [Left: price of cross-entropy against the number of tokens, for two readouts. Dashed lines are linear theory, dots are trained networks with 90% intervals. Middle: share of the variance of 64 logits that lies along one axis. Right: learning curves for few and many tokens.]) <freadout>

The flaw is in the word "independent". The outputs of a network share every layer but the last, and networks trained from small weights tend to learn one direction in output space before any other #cite(<saddle>). In these runs #n("axis_two_layer_lo") to #n("axis_two_layer_hi") of the variance of the 64 logits lies on a single axis, and that axis is the efficient score $h$. In the linear model the share starts at #n("axis_linear_lo") and needs the largest sample to reach #n("axis_linear_hi") (@freadout, middle). Once every output carries the same function of $x$, any readout returns that function. The network has found the matched filter by itself.

So in these networks cross-entropy over a moderate number of return tokens does deliver the efficiency of the noise law, whichever way it is read. That may be part of why replacing regression by classification helps in other noisy problems, such as value estimation in reinforcement learning #cite(<farebrother>) #cite(<rowland>).

*What a vocabulary costs.* Many tokens have a price of another kind. With 12,800 samples the network with 256 tokens misses #n("tok256_first") of the signal, more than squared error (#n("tokmse_first")). With 410,000 it is level with 16 tokens (#n("tok256_last") and #n("tok16_last")). A network has to learn what each token means before tokens can help it.

#figure(image("../figures/vocabulary.svg", width: 100%), caption: [Correlation with the signal lost to a large vocabulary, relative to five tokens. Right: the same runs against signal per token, with the 16-token networks trained on order flow (Section 5), whose loss is measured against the registered formula and averaged in octaves.]) <fvocab>

The scale of that cost is signal per token, $r = T times SNR \/ K$ (@fvocab). Vocabularies of 16 to 1,024 tokens at two noise levels lose up to #n("vocab_worst") of the correlation when $r$ is far below one, between #n("vocab_lo_1") and #n("vocab_hi_1") at $r = 1$, and at most #n("vocab_hi_4") at $r = 4$. The 16-token networks trained on order flow lie on the same curve, although nobody was looking for it when they were trained. With engineered features they fall #n("vf_1") short of the registered formula at $r = 1$ and #n("vf_2") at $r = 2$, and are level with it at $r = 8$. On raw flow the cost lasts longer: #n("vr_4") at $r = 4$ and #n("vr_8") at $r = 8$. A vocabulary of $K$ return tokens is therefore affordable once $T times SNR$ exceeds $4 K$ to $8 K$. At the average SNR of the one-minute returns used below, 1,024 tokens need #n("need_1024_60") to #n("need_1024_60_raw") samples that do not overlap. Hu et al. #cite(<vocabulary>) derive a square-root law for the output vocabulary of count tables. It has no noise level in it, and they leave trained networks as an open hypothesis.

= Real order flow

*Data.* Ten Binance perpetual futures from 18 May 2023 to 30 March 2024: 17.1 billion changes of the best quote and 1.4 billion trades, streamed from the exchange's public archive and reduced to one sample every ten seconds. Each sample carries 104 features: order-flow imbalance #cite(<cks>), trades and price moves at eight time scales, volatility and the state of the book, plus the order flow of two large markets. The label is the return over the next 10, 30 or 60 seconds divided by a volatility forecast. Networks have two hidden layers of 64 units. They train on 2023, pick learning rates on 1–20 January 2024 and are scored once, on 21 January to 30 March. Quality is the information coefficient (IC), the correlation between forecast and normalised return.

*What was registered.* For fifteen training choices, three horizons and ten markets, two numbers were computed from training days and committed to the repository before the alternatives to squared error were trained on. The first is the price $kappa$, with a ridge regression as pilot. The second allows for bias. Real labels need not all lean on the same function of the inputs, so a label can be easy to learn because it rewards something slightly different. One ridge solve per label gives its alignment $A$, the usefulness of what it teaches relative to squared error. Every learning curve is then predicted from the squared-error curve:
$ "IC"("choice", T) = A dot "IC"("squared error", kappa T). $ <law>

#figure(image("../figures/market_curves.svg", width: 100%), caption: [All ten markets at the 60-second horizon. Grey: squared error. Dashed: the curve registered in advance for the label built from the price path and order flow after the forecast. Dots: networks trained on that label.]) <fcurves>

*How the best label is fitted.* The first 60 training days give the pilot, a ridge regression on squared error. On the next 60 days a small network regresses the pilot's forecast on what happened after it: the asset's own price path at twelve delays up to 60 seconds, realised volatility, the moves of two leading markets and, in the second version, order flow over the next 20 seconds. The fitted value estimates @best up to a constant and becomes the label on all days. Prices are then measured on the training days that remain.

*How the formula did.* Over #n("law_points") combinations of market, horizon, choice and sample size, @law misses the measured IC by #n("law_error") in the median. Assuming that the choice makes no difference misses by #n("law_null"). It calls the direction of the change right #n("sign_right") of the time, and #n("sign_right_big") of the time when it calls for more than 2%. It explains #n("law_r2") of the variation in IC gains. @fcurves shows its boldest prediction in all ten markets, and @fgains the averages over markets. With the least data the gains called for and the gains measured have a correlation of #n("avg_corr_small") and a median difference of #n("avg_miss_small") points. For the best label the formula called for #n("call_small_10_best_label_path_and_flow"), #n("call_small_30_best_label_path_and_flow") and #n("call_small_60_best_label_path_and_flow") at the three horizons, and the networks gave #n("small_10_best_label_path_and_flow"), #n("small_30_best_label_path_and_flow") and #n("small_60_best_label_path_and_flow"). With all the data the formula still ranks the choices (correlation #n("avg_corr_full")) but is too kind to them, by #n("avg_bias_full") points in the median.

#figure(image("../figures/market_gains.svg", width: 100%), caption: [IC gains over squared error, called for in advance and measured, averaged over ten markets. Each point is one training choice at one horizon. Choices are shown where the formula applies in at least five markets; absolute error and raw returns are left out.]) <fgains>

Neither half of the formula does this alone (@thalves). For choices that only transform the return, such as a robust loss, the alignment explains everything there is to explain and the price adds nothing: these labels are close enough to Gaussian that a loss is worth at most a quarter more data. For labels built from other outcomes, either half alone is worse than assuming no difference, and together they explain #n("r2_out_both").

#figure(
  table(
    columns: (auto, auto, auto, auto),
    align: (left, right, right, right),
    stroke: none,
    inset: (x: 7pt, y: 4pt),
    table.hline(stroke: 0.6pt),
    [], [price $kappa$ alone], [alignment $A$ alone], [both],
    table.hline(stroke: 0.4pt),
    [eight choices that transform the return], [#n("r2_ret_price")], [#n("r2_ret_alignment")], [#n("r2_ret_both")],
    [four labels built from other outcomes], [#n("r2_out_price")], [#n("r2_out_alignment")], [#n("r2_out_both")],
    [all twelve], [#n("r2_all_price")], [#n("r2_all_alignment")], [#n("r2_all_both")],
    table.hline(stroke: 0.6pt),
  ),
  caption: [Share of the variation in IC gains explained by each half of @law. A negative number is worse than assuming that the choice makes no difference.],
) <thalves>

Six expectations in words were registered beside the numbers. Two held, two were half right and two failed; the repository goes through them one by one. In two of the four misses the formula had been right and the words wrong. I had written that both readouts of the token model would score the same, because they do in the laboratory. The formula, whose alignment knows that the matched readout is biased on real returns, had the expected value ahead in all 30 cells, by #n("evp_10"), #n("evp_30") and #n("evp_60") at the three horizons. The networks gave #n("evm_10"), #n("evm_30") and #n("evm_60"), and agreed in #n("mean_beats_matched") of 30 cells.

#figure(image("../figures/market_prices.svg", width: 100%), caption: [Prices registered before training (hollow) and measured afterwards (filled, geometric mean over ten markets with a 90% interval).]) <fmarket>

*The loss or the label.* @fmarket shows the prices. Among losses they lie between #n("k_60_direction_only") and #n("k_10_16_tokens_matched"), and such prices buy little, because data itself buys little. At the smallest sample sizes, doubling the data raises the IC of squared error by #n("double_small_10") at 10 seconds and #n("double_small_60") at 60. At the largest it is #n("double_full_10") and #n("double_full_60"). So with all the data a loss worth 1.2 times as much has about half a percent of IC to offer at best, and one percent of bias takes it away. Averaged over markets, the best loss gained #n("loss_best_small") with the least data, and none gained anything with all of it. Dividing the return by its volatility is another matter: leaving that out costs #n("behind_small_60_raw_returns") of IC at 60 seconds with the least data, and still #n("behind_full_60_raw_returns") with all of it.

Labels are where the large prices are. The best label @best, built from the price path and the order flow after the forecast, was registered at #n("k_10_best_label_path_and_flow"), #n("k_30_best_label_path_and_flow") and #n("k_60_best_label_path_and_flow") times squared error at the three horizons, and measured #n("m_10_best_label_path_and_flow"), #n("m_30_best_label_path_and_flow") and #n("m_60_best_label_path_and_flow"). With 2,500 samples it raises the IC by a fifth at 30 seconds and by a quarter at 60. With all the data it ends #n("behind_full_30_best_label_path_and_flow") and #n("behind_full_60_best_label_path_and_flow") behind squared error. Price moves a curve sideways and stops mattering once the curve is flat. Alignment moves it down, and never stops.

*What failed.* Across the 240 return-only prices, registered and measured values have a log-correlation of #n("ret_corr"). I had asked for 0.7. The bar was badly set: the registered prices differ by #n("ret_spread") and a measured price is uncertain by as much, so a perfect forecast would have reached about #n("ret_best_corr"). A price is also fragile to measure once a curve is flat. In the upper half of these curves, one percent of error in the IC moves it by #n("one_percent"). And the noise law moved between training and test. In ADA the tick fell from #n("tick_ADA_train") to #n("tick_ADA_test") basis points and the share of zero returns over ten seconds from #n("zero_ADA_train") to #n("zero_ADA_test").

The formula also treats alignment as a constant, and it is not one. @falign splits the error by sample size. With a 64th of the data the registered formula is right on average; with all of it, it is too kind by #n("off_ridge_0"). If alignment is measured with networks trained on 120 days instead of ridge, the picture flips. It is right with all the data (#n("kind_network_0")) and too harsh with a 64th (#n("kind_network_6")). A network that has seen more data has learned finer functions of its inputs, and those are where labels disagree. So the bias of a label has to be measured with a model and a sample like the ones that will be used.

#figure(image("../figures/alignment.svg", width: 64%), caption: [How far the IC called for exceeds the IC measured, by sample size, with the alignment from ridge (as registered) and from networks trained on 120 days (computed afterwards, still on training days only).]) <falign>

For robust losses the disagreement is about large moves. Split each test return at two standard deviations into a body and an excess. At 60 seconds Huber's network trails squared error by #n("tail_huber_body_60") in its correlation with the body and by #n("tail_huber_excess_60") in its correlation with the excess. For direction only it is #n("tail_dir_body_60") and #n("tail_dir_excess_60"). Large moves are partly forecastable, and these losses are built to ignore them.

Absolute error fell outside the formula, as expected. At ten seconds between #n("zero_SOL_train") and #n("zero_ADA_train") of returns are exactly zero. The median is then zero for most inputs, and the loss gives the network little to learn from. It ends #n("behind_full_10_absolute_error") behind. Ridge could not see that coming. The network alignment of #n("AN_10_absolute_error") does.

*Pretrain on the quiet label, fine-tune on the true one.* The two halves of the formula suggest a remedy. Let the quiet label do what it is good at, which is finding the features, and let the true return take out its bias. We pretrain on the path-and-flow label, rescale the output to predict the return, and go on training on the return with the same rows. The fine-tuning rate is chosen on the validation days, and zero is one of the options.

#figure(image("../figures/payoff.svg", width: 100%), caption: [IC gain over squared error, averaged over ten markets, with 90% intervals from resampling markets and test days. Not registered.]) <fpayoff>

@fpayoff has the result. Where data is short the two-step network keeps all of the quiet label's gain, #n("two_first_30") at 30 seconds and #n("two_first_60") at 60. Where data is plentiful it gives back the bias. With everything, the quiet label alone ends at #n("path_last_30") and #n("path_last_60"), the two-step network at #n("two_last_30") and #n("two_last_60"). The last two are ties (90% intervals #n("two_lo_30") to #n("two_hi_30") and #n("two_lo_60") to #n("two_hi_60")). At 10 seconds it ends #n("two_last_10"), a small loss. Everywhere else it is level with squared error or ahead.

*Raw order flow.* If a price belongs to the label, it should not care what the network reads. The registration used 104 engineered features. Now the network gets none of them, only 48 bars of raw flow in 8 channels covering the last 84 seconds. We kept such bars for Bitcoin, Ether and Solana. The prices stay as registered, and alignment is measured on the new input by the same recipe. Over #n("raw_count") comparisons at three horizons, registered and measured price have a log-correlation of #n("raw_corr") and a median error of #n("raw_price_err") (@fraw). A network that must build its own features is short of data for longer, so a price buys more. With the least data the best label changes the IC at 30 seconds by #n("raw_small_30_best_label_path_and_flow"), where the formula calls for #n("raw_call_30_best_label_path_and_flow"), and at 60 seconds by #n("raw_small_60_best_label_path_and_flow"). With all of it the changes are still #n("raw_full_30_best_label_path_and_flow") and #n("raw_full_60_best_label_path_and_flow"), and the best label is ahead of squared error in #n("raw_wins") of #n("raw_cells") cells. Where the signal is weakest, in SOL, the dashed curve overshoots. The ridge fit behind the alignment itself learns better from a quiet label, so there it returns a value above one and counts part of the price twice. This test was planned but not registered; the prices in it were. Choices that only transform the return cannot be told apart here either (log-correlation #n("raw_ret_corr") among themselves).

A small causal transformer on the same bars is a better reader. In ETH, with 2,500 samples and squared error, it reaches an IC of #n("tf_start") where the two-layer network has #n("raw_start"). Its curve is flatter from the start, so a price buys less. The best label still leads at every size tried, by #n("tf_gains_30_best_label_path_and_flow") from 2,500 to 160,000 samples, where the formula calls for #n("tf_call_30_best_label_path_and_flow") at the first of them. A better network and a better label buy the same thing, and whoever has one needs less of the other.

#figure(image("../figures/rawflow.svg", width: 100%), caption: [Networks that read raw order flow, 30-second horizon. Dashed: the squared-error curve moved by the price registered for engineered features and the alignment on raw flow.]) <fraw>

*Four questions a sceptic should ask.* _Is there a leak?_ Networks trained on labels from the wrong week, one to six weeks off, have an average test IC of #n("placebo") over six settings and never more than #n("placebo_worst"). The right labels give #n("real_lo") to #n("real_hi").

_Was everything tuned equally?_ Every choice picked its learning rate on the validation days, from three values, at every sample size. The network and the number of passes had been picked for squared error. Widening the grid to five rates, from 0.0003 to 0.027, moves no average by more than #n("rates_max") (16 tokens at 60 seconds with the least data) and most of them not at all.

_Does the best label live in the first instant?_ In part. At 60 seconds and with 5,000 samples it gains #n("late0_flow_small_60") if the trade starts at the forecast, #n("late1_flow_small_60") if it starts one second later and #n("late3_flow_small_60") after three. With all the data, one second turns a deficit of #n("behind0_flow_full_60") into #n("behind1_flow_full_60"). The cure is to price the label for the trade that can be made. We start every clock one second after the forecast, so that neither the target nor the label sees the first second. The price-path label then gains #n("lat_second_path") with 5,000 samples and #n("lat_first_path") with 2,500. It is worth #n("lat_k_path") times squared error by the formula and #n("lat_m_path") measured, and it still ends #n("lat_behind_path") behind with all the data.

_Is it money?_ Before costs, the strongest tenth of forecasts earns #n("edge10_60") basis points at 60 seconds and the strongest hundredth #n("edge1_60"). A retail taker pays more than that.

= What to do with this

Divide returns by a volatility forecast and leave the loss alone. On raw returns the largest 1% of one-minute moves own #n("top1_raw") of the squared error. After that is fixed there is little left for a loss to win, and robust losses pay for it in bias.

Put the effort into the label. A candidate costs one correlation against any rough forecast made out of sample, which takes seconds, so dozens can be priced before the first network is trained. The best one is two small regressions away: forecast the return, then regress that forecast on what happened next.

Price for noise, then check for bias, with a model as rich as the one that will be shipped. The ridge fit used here missed the bias that hurt robust losses most.

Pretrain on the quiet label and fine-tune on the true return.

Count signal per token. A vocabulary of $K$ return tokens wants $T times SNR$ of $4 K$ to $8 K$. Read it by its expected value.

Tune where labels are clean. Optimisers feel $B times SNR$, so a learning rate found with small batches at high SNR carries over to noisy labels once the batch is multiplied by the ratio of the two SNRs.

= Limits

The networks are small, 500 to 70,000 parameters, because everything ran on four CPU cores. Nothing in the argument mentions size and prices did not move over that range, but a large model has not been tested. Larger models learn finer functions of their inputs, so I expect prices to carry over and alignment to matter more.

The data are ten crypto perpetuals on one venue over ten months, top of book and trades only.

The IC is not money. A forecast earns #n("edge10_60") basis points before costs on its strongest tenth of signals at 60 seconds, less than a retail taker fee. This is a study of how fast a model learns, and it does not say whether this one should trade.

A price is only as stable as the noise law behind it. And registered is not the same as blind: predictions and measurements were made by the same hands within a day, with the commit history as the only witness.

= Related work

Relative efficiency is Fisher's #cite(<fisher>), robust losses are Huber's #cite(<huber>), and the effective sample size of a weighted mean is Kish's #cite(<kish>). What is added here is that these classical numbers survive as sideways shifts between the learning curves of trained networks, that they can be read off a rough forecast on real data, and where they stop working. The best label has relatives. Econometrics replaces a slow outcome by its expectation given quick ones and calls it the surrogate index #cite(<surrogate>). A teacher that sees the future is a teacher with privileged information #cite(<privileged>). Maringgele #cite(<ladder>) supervises tabular foundation models with probabilities averaged over the hidden variables of a simulator, which is the same bargain where the generator is known. That noise shrinks the effective batch was seen by Rolnick et al. #cite(<rolnick>); the gradient noise scale of McCandlish et al. #cite(<mccandlish>) measures the same quantity during training. Cui et al. #cite(<cui>) work out when kernel regression crosses from the clean to the noisy regime. In finance, Song et al. #cite(<horizon>) show that the best training horizon can differ from the forecast horizon and explain it by signal and noise; the price turns that into a number for any label.
