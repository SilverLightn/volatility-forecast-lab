"""Forecast S&P 500 realized variance with and without the VIX term structure."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HORIZON = 21
KAGGLE_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/rezanematpour/"
    "historical-s-and-p-500-gspc-index-data-19272025?datasetVersionNumber=1"
)
EQUITY_SHA256 = "cacd411f13a599a2729b46ef39d922be88a84e82630a762ab80440cf4a4ee316"
CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"
INDICES = ("VIX", "VIX9D", "VIX3M")
HAR = ["log_rv_1", "log_rv_5", "log_rv_21"]
SPECIFICATIONS = {
    "har_rv": HAR,
    "har_rv_vix": HAR + ["log_vix2"],
    "har_rv_vix_curve": HAR + ["log_vix2", "short_slope", "long_slope"],
}


def download(url, destination):
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".download")
        urlretrieve(url, temporary)
        temporary.replace(destination)


def build_panel(close, implied):
    """Align lagged and future squared close-to-close returns on trading sessions."""
    daily_variance = np.log(close).diff().pow(2) * 252
    f = pd.DataFrame(index=close.index)
    for lag in (1, 5, 21):
        f[f"log_rv_{lag}"] = np.log(daily_variance.rolling(lag).mean().clip(lower=1e-8))
    f["actual"] = daily_variance.rolling(HORIZON).mean().shift(-HORIZON)
    f["label_available"] = close.index.to_series().shift(-HORIZON)
    f = f.join(implied, how="left")
    f["vix_squared"] = (f["VIX"] / 100) ** 2
    f["log_vix2"] = np.log(f["vix_squared"])
    f["short_slope"] = np.log(f["VIX9D"] / f["VIX"])
    f["long_slope"] = np.log(f["VIX3M"] / f["VIX"])
    return f.replace([np.inf, -np.inf], np.nan).dropna()


def annual_predictions(panel):
    chunks = []
    for year in range(2018, panel.index.year.max() + 1):
        boundary = pd.Timestamp(year=year, month=1, day=1)
        train = panel.loc[panel["label_available"] < boundary]
        current = panel.loc[panel.index.year == year]
        if len(train) < 1_000 or current.empty:
            raise ValueError(f"Insufficient training or prediction rows in {year}")
        result = current[["actual", "label_available"]].copy()
        result["trailing_rv_21"] = np.exp(current["log_rv_21"])
        result["vix_implied"] = current["vix_squared"]
        log_target = np.log(train["actual"].clip(lower=1e-8))
        for name, columns in SPECIFICATIONS.items():
            model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            model.fit(train[columns], log_target)
            smear = np.exp(log_target - model.predict(train[columns])).mean()
            result[name] = np.exp(model.predict(current[columns])) * smear
        chunks.append(result)
    return pd.concat(chunks).sort_index()


def upper_forecasts(predictions, model, window=252, level=0.90):
    """Forecast-time-calibrated multiplicative bounds with labels delayed by HORIZON."""
    history = predictions[[model, "actual", "label_available"]].copy()
    ratios = (history["actual"] / history[model]).to_numpy()
    arrived = history["label_available"].to_numpy()
    upper = np.full(len(history), np.nan)
    for i, t in enumerate(history.index):
        available = ratios[arrived <= t.to_datetime64()][-window:]
        if len(available) == window:
            rank = min(window, int(np.ceil((window + 1) * level)))
            upper[i] = history[model].iloc[i] * np.partition(available, rank - 1)[rank - 1]
    return upper


def qlike(actual, forecast):
    ratio = actual / forecast
    return ratio - np.log(ratio) - 1


def block_interval(values, block=63):
    n = len(values)
    rng = np.random.default_rng(42)
    start = rng.integers(n, size=(3_000, int(np.ceil(n / block))))
    idx = (start[:, :, None] + np.arange(block)) % n
    sampled = values[idx.reshape(len(start), -1)[:, :n]].mean(axis=1)
    return np.quantile(sampled, [0.025, 0.975]).tolist()


def read_inputs(root):
    equity = root / "equity.zip"
    download(KAGGLE_URL, equity)
    digest = hashlib.sha256(equity.read_bytes()).hexdigest()
    if digest != EQUITY_SHA256:
        raise ValueError(f"Unexpected Kaggle ZIP SHA-256: {digest}")
    stocks = pd.read_csv(equity, usecols=["Date", "Close"])
    stocks["Date"] = pd.to_datetime(stocks["Date"], format="%m/%d/%Y")
    close = stocks.set_index("Date")["Close"].sort_index()
    if close.index.has_duplicates or close.isna().any() or close.le(0).any():
        raise ValueError("Invalid S&P price series")
    end = close.index.max()
    indices = {}
    hashes = {}
    for symbol in INDICES:
        path = root / f"{symbol}.csv"
        download(CBOE_URL.format(symbol), path)
        raw = pd.read_csv(path, usecols=["DATE", "CLOSE"])
        raw["DATE"] = pd.to_datetime(raw["DATE"], format="%m/%d/%Y")
        series = raw.set_index("DATE")["CLOSE"].sort_index().loc[:end]
        if series.index.has_duplicates or series.dropna().le(0).any():
            raise ValueError(f"Invalid index series: {symbol}")
        indices[symbol] = series
        canonical = series.to_csv(header=False, date_format="%Y-%m-%d", float_format="%.8f")
        hashes[symbol] = hashlib.sha256(canonical.encode()).hexdigest()
    return close, pd.DataFrame(indices), hashes


def run(root, output):
    close, implied, data_hashes = read_inputs(root)
    panel = build_panel(close, implied)
    predictions = annual_predictions(panel)
    models = ["trailing_rv_21", "vix_implied", *SPECIFICATIONS]
    bounds = {model: upper_forecasts(predictions, model) for model in models}
    test = predictions.loc["2020":].copy()
    actual = test["actual"]
    rows = []
    losses = {}
    for model in models:
        p = test[model]
        upper_all = pd.Series(bounds[model], index=predictions.index)
        upper = upper_all.loc[test.index]
        losses[model] = qlike(actual, p)
        asymmetric = actual - upper
        pinball = np.maximum(0.9 * asymmetric, -0.1 * asymmetric)
        rows.append({
            "model": model,
            "mean_qlike": losses[model].mean(),
            "volatility_mae_pp": 100 * (np.sqrt(actual) - np.sqrt(p)).abs().mean(),
            "upper_90_coverage_pct": 100 * (actual[upper.notna()] <= upper.dropna()).mean(),
            "upper_90_pinball_var": pinball.mean(),
            "bound_rows": int(upper.notna().sum()),
        })
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "holdout.csv", index=False, float_format="%.8f")
    annual = pd.DataFrame(losses).groupby(test.index.year).mean()
    annual.index.name = "year"
    annual.to_csv(output / "annual_qlike.csv", float_format="%.8f")
    change = (losses["har_rv_vix"] - losses["har_rv_vix_curve"]).to_numpy()
    meta = {
        "train_start": str(panel.index.min().date()), "first_retrain_year": 2018,
        "test_first_forecast": str(test.index.min().date()),
        "test_last_forecast": str(test.index.max().date()),
        "test_last_label_available": str(test["label_available"].max().date()),
        "test_sessions": len(test), "horizon_sessions": HORIZON,
        "equity_archive_sha256": EQUITY_SHA256, "cboe_through_equity_end_sha256": data_hashes,
        "curve_incremental_qlike_improvement": float(change.mean()),
        "curve_incremental_qlike_improvement_block63_ci95": block_interval(change),
    }
    (output / "run.json").write_text(json.dumps(meta, indent=2) + "\n")

    key = "har_rv_vix_curve"
    u = pd.Series(bounds[key], index=predictions.index).loc[test.index]
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    ax.plot(test.index, 100 * np.sqrt(u), color="#c66123", alpha=0.9, lw=0.9, label="90% upper forecast")
    ax.plot(test.index, 100 * np.sqrt(actual), color="#234d75", alpha=0.85, lw=1.1, label="Realized")
    ax.plot(test.index, 100 * np.sqrt(test[key]), color="#388056", lw=1.0, label="Point forecast")
    ax.set(title="21-session S&P 500 volatility forecasts", ylabel="Annualized volatility (%)",
           xlabel="Forecast date")
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(output / "test_volatility.png", dpi=150)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.data, args.output)


if __name__ == "__main__":
    main()
