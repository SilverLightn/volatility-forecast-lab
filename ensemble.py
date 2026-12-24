"""Retrospective delayed-feedback ensemble of implied and HAR variance forecasts."""
from argparse import ArgumentParser
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research import annual_predictions, block_interval, build_panel, qlike, read_inputs

VIX = 'vix_implied'
HAR = 'har_rv_vix_curve'
GRID = np.linspace(0, 1, 11)  # weight on VIX in a log-variance blend
WINDOW = 252
TEMPERATURE = 0.20


def ensemble(predictions, window=WINDOW, temperature=TEMPERATURE):
    """Mix candidate log-variance blends using only matured forecast errors.

    At forecast time t, a previous label may influence weights iff its
    label_available date is <= t. Defaults chosen before running this sensitivity
    check; not optimized over the reported evaluation period.
    """
    if window < 1 or temperature <= 0:
        raise ValueError('window and temperature must be positive')
    if not predictions.index.is_monotonic_increasing or predictions.index.has_duplicates:
        raise ValueError('forecast timestamps must be sorted and unique')
    if (predictions['label_available'] <= predictions.index).any():
        raise ValueError('forward labels must mature after forecast time')
    data = predictions[['actual', VIX, HAR]].to_numpy(dtype=float)
    if not np.isfinite(data).all() or (data <= 0).any():
        raise ValueError('actual variance and both forecasts must be finite and positive')
    actual, vix, har = data.T
    log_candidates = np.log(vix)[:, None] * GRID + np.log(har)[:, None] * (1 - GRID)
    candidate_loss = qlike(actual[:, None], np.exp(log_candidates))
    arrived = predictions['label_available'].to_numpy()
    result = pd.DataFrame(index=predictions.index)
    result['equal_log_blend'] = np.sqrt(vix * har)
    result['adaptive_log_blend'] = np.nan
    result['vix_weight'] = np.nan
    for i, t in enumerate(predictions.index):
        available = np.flatnonzero(arrived <= t.to_datetime64())[-window:]
        if len(available) < window:
            continue
        avg_loss = candidate_loss[available].mean(axis=0)
        # stable softmax over negative historical losses, no winner-take-all
        score = -(avg_loss - avg_loss.min()) / temperature
        probs = np.exp(score)
        probs /= probs.sum()
        weight = float(probs @ GRID)
        result.iloc[i, 1] = np.exp(weight * np.log(vix[i]) + (1 - weight) * np.log(har[i]))
        result.iloc[i, 2] = weight
    return result


def evaluate(predictions):
    sample = predictions.join(ensemble(predictions)).loc['2020':].dropna()
    models = [VIX, HAR, 'equal_log_blend', 'adaptive_log_blend']
    losses = pd.DataFrame({m: qlike(sample['actual'], sample[m]) for m in models})
    groups = {'all': sample.index, **{str(y): g.index for y, g in sample.groupby(sample.index.year)},
              'vix_below_20': sample.index[sample[VIX] < .20**2],
              'vix_at_least_20': sample.index[sample[VIX] >= .20**2]}
    rows = []
    for period, idx in groups.items():
        frame = sample.loc[idx]
        for model in models:
            rows.append({'period': period, 'model': model, 'sessions': len(frame),
                         'mean_qlike': losses.loc[idx, model].mean(),
                         'volatility_mae_pp': 100 * (np.sqrt(frame['actual']) - np.sqrt(frame[model])).abs().mean(),
                         'mean_vix_weight': (frame['vix_weight'].mean() if model == 'adaptive_log_blend'
                                             else {VIX: 1., HAR: 0., 'equal_log_blend': .5}[model])})
    contrasts = []
    for m in (HAR, 'equal_log_blend', VIX):
        change = (losses[m] - losses['adaptive_log_blend']).to_numpy()
        lo, hi = block_interval(change)
        contrasts.append({'baseline': m, 'qlike_improvement': float(change.mean()),
                          'block63_ci95': [lo, hi]})
    return sample, pd.DataFrame(rows), contrasts


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('results/ensemble'))
    args = parser.parse_args()
    close, implied, hashes = read_inputs(args.data)
    sample, metrics, contrasts = evaluate(annual_predictions(build_panel(close, implied)))
    args.output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output / 'metrics.csv', index=False, float_format='%.8f')
    sample[['actual', 'label_available', VIX, HAR, 'equal_log_blend',
            'adaptive_log_blend', 'vix_weight']].to_csv(args.output / 'predictions.csv', float_format='%.10f')
    meta = {'window_matured_forecasts': WINDOW, 'temperature': TEMPERATURE, 'vix_weight_grid': GRID.tolist(),
            'test_first_forecast': str(sample.index.min().date()), 'test_last_forecast': str(sample.index.max().date()),
            'sessions': len(sample), 'weights_min_max': [float(sample['vix_weight'].min()), float(sample['vix_weight'].max())],
            'cboe_through_equity_end_sha256': hashes, 'paired_qlike_contrasts': contrasts}
    (args.output / 'run.json').write_text(json.dumps(meta, indent=2) + '\n')
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 4.8), layout='constrained')
    axes[0].plot(sample.index, sample['vix_weight'], color='#185a83', lw=1.2)
    axes[0].axhline(.5, linestyle='--', color='0.5'); axes[0].set_ylabel('VIX weight')
    diff = qlike(sample['actual'], sample[VIX]) - qlike(sample['actual'], sample['adaptive_log_blend'])
    axes[1].plot(sample.index, diff.cumsum(), color='#388056', lw=1.2)
    axes[1].axhline(0, linestyle='--', color='0.5'); axes[1].set_ylabel('Cumulative QLIKE\nimprovement vs VIX'); axes[1].set_xlabel('Forecast date')
    axes[0].set_title('Delayed-feedback variance ensemble (retrospective holdout)')
    fig.savefig(args.output / 'weight_path.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
