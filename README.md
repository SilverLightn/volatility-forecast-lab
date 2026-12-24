# Does the VIX term structure improve S&P 500 risk forecasts?

The VIX curve reduced 21-session volatility MAE from **5.94 to 5.65 annualized percentage points** versus a model with the VIX level alone. Its variance QLIKE deteriorated slightly, from **0.5290 to 0.5304**, and raw VIX had the best QLIKE of the five forecasts. The nominal 90% upper bound covered **84.7%** of realized outcomes for the curve model.

![Point forecasts, estimated upper bounds and realized 21-session volatility](results/test_volatility.png)

## Experiment

- **Sources.** [Kaggle S&P 500 historical closes](https://www.kaggle.com/datasets/rezanematpour/historical-s-and-p-500-gspc-index-data-19272025) and [Cboe daily VIX series](https://www.cboe.com/tradable_products/vix/vix_historical_data). The run records the Kaggle archive hash and canonical hashes of the three volatility series clipped to the final equity observation. Source data are downloaded at run time.
- **Target.** Once session t’s S&P 500 and Cboe closes are available, forecast the annualized average of squared close-to-close log returns over the next 21 trading sessions. Every training label must mature before the model’s annual fit date.
- **Benchmarks.** Trailing 21-session realized variance, squared VIX, and a HAR-style log-variance regression using trailing 1-, 5- and 21-session variance. Add VIX level, then log ratios VIX9D/VIX and VIX3M/VIX. All regressions have the same fixed ridge penalty and apply a training-residual smearing correction.
- **Upper estimates.** Update a multiplicative 90% residual bound from the latest 252 matured out-of-sample observations. A forecast may enter that calibration sample only after its full forward window closes. Rolling time dependence means the bound has no distribution-free coverage guarantee here.
- **Evaluation.** Annual refits start in 2018. The 1,402 evaluated forecasts span 2 January 2020–31 July 2025, with outcomes observed through 29 August 2025. Daily evaluation windows overlap, so the QLIKE contrast uses a 63-session moving-block interval. Refit schedules and metric choice affect the comparison.

## Holdout results

| Forecast | QLIKE ↓ | Volatility MAE (pp) ↓ | 90% upper coverage |
|---|---:|---:|---:|
| Trailing variance | 0.6949 | 6.83 | 87.4% |
| VIX squared | **0.4747** | 7.07 | 84.3% |
| HAR realized variance | 0.5560 | 5.94 | 87.7% |
| HAR + VIX | 0.5290 | 5.94 | 84.5% |
| HAR + VIX curve | 0.5304 | **5.65** | 84.7% |

The incremental QLIKE improvement from the curve was **−0.00145**, with a 63-session block bootstrap 95% interval of **[−0.0436, +0.0302]**. The [annual results](results/annual_qlike.csv) show heavy sensitivity to 2020. A 21-session equity outcome also only approximates the VIX methodology’s 30-calendar-day horizon.

## Does weighting recent errors improve the upper bound?

I kept the same curve point forecasts and last 252 matured residuals, then compared the rolling bound with a weighted 90th percentile. Weights halve every 63 observations, roughly one quarter. Each residual becomes eligible at its 21-session outcome date. The two methods are scored on the same 1,402 dates.

| Forecast-time VIX | Sessions | Rolling coverage | Weighted coverage |
|---|---:|---:|---:|
| All | 1,402 | 84.7% | 85.5% |
| Below 20 | 747 | 79.7% | 79.1% |
| At least 20 | 655 | 90.4% | 92.8% |

Coverage rose by **0.86 pp**, with a 63-session block bootstrap interval of **[−1.36, +3.28] pp**. The weighted bound was higher on average (28.52% versus 26.97% annualized volatility) and its variance pinball loss worsened (0.02223 versus 0.01819). Both methods missed the 90% target when VIX was below 20. This is a retrospective sensitivity check on the original holdout. [Calibration metrics](results/calibration.csv)

## Can delayed feedback improve the forecast combination?

A fixed 50/50 geometric blend of VIX-squared and HAR-curve variance is hard to beat. I compared it with a deliberately simple online ensemble: eleven candidate log-variance blends (VIX weights 0.0, 0.1, …, 1.0), scored on the last 252 fully matured out-of-sample forecast errors. A softmax over negative mean QLIKE with temperature 0.20 determines the candidate weights; the ensemble is geometric, so the resulting VIX weight is the probability-weighted grid average. No future realized variance can change the weight until its full 21-session window closes.

![VIX weights and cumulative QLIKE difference from the raw VIX benchmark](results/ensemble/weight_path.png)

| Forecast | QLIKE ↓ | Volatility MAE (pp) ↓ |
|---|---:|---:|
| VIX squared | **0.4747** | 7.07 |
| HAR + VIX curve | 0.5304 | **5.65** |
| 50/50 log blend | 0.4881 | 6.22 |
| Delayed-feedback log blend | 0.4976 | 6.35 |

The adaptive blend's VIX weight ranged from 0.411 to 0.733. It underperformed the fixed blend by 0.00955 QLIKE (paired circular 63-session block bootstrap 95% interval for **fixed minus adaptive**: [−0.02054, −0.00086]). Relative to raw VIX, the improvement was −0.02292 [−0.14113, +0.04437]. More flexible weighting did not improve the overall forecast. The delayed weights can respond slowly to changing regimes, especially because the outcome itself arrives three to four weeks after the forecast. This is a new retrospective sensitivity check on the **same** 1,402 previously examined dates, not a fresh independent evaluation or a tuned strategy. The two hyperparameters were fixed before this run, not optimized on the reported interval.

Run `python ensemble.py` to regenerate the [annual and regime metrics](results/ensemble/metrics.csv), [paired contrasts](results/ensemble/run.json), figure, and date-level predictions. Tests perturb an unmatured label, assert that the current weight remains unchanged, and verify that the geometric blend stays inside the component forecast range. An independent forward holdout would be required before selecting a weighting rule.

## Reproduce

```bash
python -m pip install -r requirements.txt
python research.py
python -m unittest -q
```

[Holdout metrics](results/holdout.csv) · [Annual QLIKE](results/annual_qlike.csv) · [Run metadata](results/run.json)

Independent research prototype prepared with AI assistance, December 2026.
