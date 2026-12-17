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

## Reproduce

```bash
python -m pip install -r requirements.txt
python research.py
python -m unittest -q
```

[Holdout metrics](results/holdout.csv) · [Annual QLIKE](results/annual_qlike.csv) · [Run metadata](results/run.json)

Independent research prototype prepared with AI assistance, December 2026.
