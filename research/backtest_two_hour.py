"""Walk-forward test of direction and barrier labels on public Bybit candles.

Run from the repository root: python -m research.backtest_two_hour /path/to/cache
Optional --fold 1, 2 or 3 runs a single fixed fold. No order endpoints are used.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.bybit_history import SYMBOLS, TEST_START, VALIDATION_DAYS, load_first_validation_funding, load_symbol

HORIZON = 8
TARGET = .008
STOP = .004
TAKER = .00055
BASE_SLIPPAGE = .0002
NOTIONAL = 150.
INITIAL_EQUITY = 50_000.
HOLD, LONG, SHORT = 0, 1, 2
STRIDE = 4
SEED = 42
MODEL_VARIANTS = (('current', 0), ('large', 1), ('large-balanced', 1))
FILTERED = 'large-confidence'
ATR_FILTERED = 'large-atr'
COMBINED = 'large-confidence-atr'
VOLUME_FILTERED = 'large-volume'
ATR_VOLUME_FILTERED = 'large-atr-volume'
CONFIDENCE_GRID = (0., .35, .40, .45, .50, .55, .60, .65, .70)
ATR_PCT_GRID = (0., .15, .20, .25, .30, .35, .40, .50, .60, .75, 1.)
VOLUME_LOOKBACK = 20
VOLUME_RATIO_GRID = (0., 1., 1.25, 1.5, 1.75, 2., 2.5, 3., 4., 5.)
MIN_VALIDATION_TRADES = 25


@dataclass(frozen=True)
class Exit:
    bar: int
    price: float
    reason: str
    ambiguous: bool = False


def exit_path(bars, entry_bar, entry_fill, direction):
    stop = entry_fill * (1 - STOP * direction)
    target = entry_fill * (1 + TARGET * direction)
    for i in range(entry_bar, entry_bar + HORIZON):
        opening, high, low, close = bars[i, :4]
        if direction * (opening - stop) <= 0:
            return Exit(i, opening, 'stop')
        if direction * (opening - target) >= 0:
            return Exit(i, target, 'target')
        adverse, favorable = (low, high) if direction == 1 else (high, low)
        hit_stop = direction * (adverse - stop) <= 0
        hit_target = direction * (favorable - target) >= 0
        if hit_stop:
            return Exit(i, stop, 'stop', bool(hit_target))
        if hit_target:
            return Exit(i, target, 'target')
    return Exit(i, close, 'timeout')


def price_at_entry(bars, entry_bar, direction, slip):
    return bars[entry_bar, 0] * (1 + slip * direction)


def large_move_label(bars, first):
    long = exit_path(bars, first, price_at_entry(bars, first, 1, BASE_SLIPPAGE), 1).reason == 'target'
    short = exit_path(bars, first, price_at_entry(bars, first, -1, BASE_SLIPPAGE), -1).reason == 'target'
    return LONG if long and not short else SHORT if short and not long else HOLD


def simulate(prices, rates, signals, slip):
    """Use assumed fills and mark open positions at each 15-minute close."""
    count = len(next(iter(prices.values())))
    cash = np.zeros(count)
    marks = np.zeros(count)
    trades = []
    for symbol, values in prices.items():
        bars = values.to_numpy()
        funding = rates[symbol].reindex(values.index, fill_value=0.).to_numpy()
        occupied_until = -1
        for bar, signal in signals[symbol]:
            if signal == HOLD or bar <= occupied_until:
                continue
            direction = 1 if signal == LONG else -1
            entry = price_at_entry(bars, bar, direction, slip)
            result = exit_path(bars, bar, entry, direction)
            exit_fill = result.price * (1 - slip * direction)
            qty = NOTIONAL / entry
            entry_fee = NOTIONAL * TAKER
            fees = entry_fee + qty * exit_fill * TAKER
            fund = -direction * qty * funding[bar + 1:result.bar + 1] * bars[bar + 1:result.bar + 1, 0]
            gross = direction * qty * (result.price - bars[bar, 0])
            slippage = direction * qty * ((entry - bars[bar, 0]) + (result.price - exit_fill))
            net = gross - slippage - fees + fund.sum()
            assert np.isclose(net, direction * qty * (exit_fill - entry) - fees + fund.sum())
            cash[result.bar] += net
            if result.bar > bar:
                funding_to_mark = np.concatenate(([0.], np.cumsum(fund[:-1])))
                marks[bar:result.bar] += direction * qty * (bars[bar:result.bar, 3] - entry) - entry_fee + funding_to_mark
            occupied_until = result.bar
            trades.append(dict(symbol=symbol, side='long' if direction == 1 else 'short',
                               pnl=float(net), fee=float(fees), funding=float(fund.sum()),
                               slippage=float(slippage), gross=float(gross), reason=result.reason,
                               ambiguous=result.ambiguous))
    curve = np.cumsum(cash) + marks
    assert np.isclose(curve[-1], sum(row['pnl'] for row in trades))
    return curve, trades


def metrics(curve, trades):
    equity = INITIAL_EQUITY + np.r_[0., curve]
    high = np.maximum.accumulate(equity)
    by_side = Counter(row['side'] for row in trades)
    by_reason = Counter(row['reason'] for row in trades)
    wins = [row['pnl'] for row in trades if row['pnl'] > 0]
    losses = [row['pnl'] for row in trades if row['pnl'] < 0]
    return dict(pnl=float(equity[-1] - INITIAL_EQUITY),
                trade_count=len(trades), wins=len(wins), losses=len(losses),
                breakeven=len(trades) - len(wins) - len(losses),
                winning_pnl=sum(wins), losing_pnl=sum(losses),
                drawdown_usdt=float((high - equity).max()), drawdown_pct=float(((high - equity) / high).max() * 100),
                gross=sum(row['gross'] for row in trades), fees=sum(row['fee'] for row in trades),
                funding=sum(row['funding'] for row in trades), slippage=sum(row['slippage'] for row in trades),
                sides=dict(by_side), exits=dict(by_reason), ambiguous=sum(row['ambiguous'] for row in trades))


def build_examples(features, bars, stride):
    from data_utils import TIME_STEPS

    values = features.to_numpy(dtype=np.float32)
    raw = bars.to_numpy()
    if not np.isfinite(values).all() or not features.index.equals(bars.index):
        raise ValueError('Invalid features or misaligned prices')
    end_indices = np.arange(TIME_STEPS - 1, len(raw) - HORIZON, stride)
    windows = np.lib.stride_tricks.sliding_window_view(values, TIME_STEPS, axis=0).swapaxes(1, 2)
    windows = windows[end_indices - TIME_STEPS + 1].copy()
    direction = (raw[end_indices + 1, 3] > raw[end_indices, 3]).astype(np.int32)
    large = np.array([large_move_label(raw, i + 1) for i in end_indices], dtype=np.int32)
    return windows, direction, large, end_indices + 1


def balanced_focal_alpha(labels):
    counts = np.bincount(labels, minlength=3)
    if counts.size != 3 or (counts == 0).any():
        raise ValueError('Balanced focal loss requires all three training classes')
    # Give each class equal total base weight and keep the mean sample weight at 0.5.
    return (.5 * len(labels) / (3 * counts)).tolist()


def fit_lstm(train, val, mode, alpha):
    import tensorflow as tf
    from keras_tuner import HyperParameters
    from models import LSTMHyperModel

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    hp = HyperParameters()
    settings = dict(units1=32, units2=32, dense_units=32, dropout1=.3, dropout2=.3)
    for name, value in settings.items():
        hp.Fixed(name, value)
    lstm = LSTMHyperModel().build(hp)
    if mode != 'current':
        lstm.pop()
        lstm.add(tf.keras.layers.Dense(3, activation='softmax'))
        lstm.compile(optimizer='adam', loss=tf.keras.losses.CategoricalFocalCrossentropy(alpha=alpha, gamma=2),
                     metrics=['accuracy'])
        y_train, y_val = np.eye(3)[train[1]], np.eye(3)[val[1]]
    else:
        y_train, y_val = train[1], val[1]
    lstm.fit(train[0], y_train, validation_data=(val[0], y_val), epochs=10, batch_size=128, verbose=0,
             callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', mode='max', patience=5,
                                                         restore_best_weights=True)])
    return lstm


def pack_signals(period, predictions):
    signals = {}
    start = 0
    for symbol, examples in zip(SYMBOLS, period):
        entries = examples[3]
        signals[symbol] = list(zip(entries, predictions[start:start + len(entries)]))
        start += len(entries)
    assert start == len(predictions)
    return signals


def confidence_signals(lstm, forest, thresholds):
    left, right = lstm.argmax(axis=1), forest.argmax(axis=1)
    allowed = (left == right) & (lstm.max(axis=1) >= thresholds[0]) & (forest.max(axis=1) >= thresholds[1])
    return np.where(allowed, left, HOLD)


def select_validation_filter(prices, funding, period, variants, *, include_baseline=True):
    unfiltered = None
    candidates = []
    for threshold, predictions in variants:
        curve, trades = simulate(prices, funding, pack_signals(period, predictions), BASE_SLIPPAGE)
        report = metrics(curve, trades)
        is_baseline = unfiltered is None
        if is_baseline:
            unfiltered = report
        if report['trade_count'] >= MIN_VALIDATION_TRADES and (include_baseline or not is_baseline):
            rank = (report['pnl'], -report['drawdown_usdt'], report['trade_count'])
            candidates.append((rank, threshold, report))
    if not candidates:
        raise ValueError('No threshold met the minimum validation trade count')
    _, threshold, report = max(candidates, key=lambda candidate: candidate[0])
    return threshold, report, unfiltered, len(candidates)


def select_confidence_thresholds(prices, funding, period, lstm, forest):
    variants = ((thresholds, confidence_signals(lstm, forest, thresholds))
                for thresholds in product(CONFIDENCE_GRID, repeat=2))
    thresholds, report, unfiltered, eligible = select_validation_filter(prices, funding, period, variants)
    return dict(thresholds=thresholds, filtered=report, unfiltered=unfiltered, eligible_pairs=eligible)


def prior_atr_pct(features, entries):
    prior = features.iloc[entries - 1]
    return 100 * (prior['atr'] / prior['close']).to_numpy()


def prior_volume_ratio(features, entries):
    volume = features['volume']
    historical_mean = volume.shift(1).rolling(VOLUME_LOOKBACK).mean()
    ratio = volume / historical_mean.where(historical_mean > 0)
    return ratio.iloc[entries - 1].to_numpy()


def minimum_signals(predictions, values, minimum):
    if minimum == 0:
        return predictions
    return np.where(values >= minimum, predictions, HOLD)


def select_minimum_threshold(prices, funding, period, predictions, values, grid):
    variants = ((minimum, minimum_signals(predictions, values, minimum)) for minimum in grid)
    threshold, report, unfiltered, eligible = select_validation_filter(prices, funding, period, variants)
    return dict(threshold=threshold, filtered=report, unfiltered=unfiltered, eligible_thresholds=eligible)


def select_atr_volume_thresholds(prices, funding, period, predictions, atr_pct, volume_ratio, atr_baseline):
    def variants():
        yield (atr_baseline, 0.), minimum_signals(predictions, atr_pct, atr_baseline)
        for atr_minimum, volume_minimum in product(ATR_PCT_GRID[1:], VOLUME_RATIO_GRID[1:]):
            atr_filtered = minimum_signals(predictions, atr_pct, atr_minimum)
            yield (atr_minimum, volume_minimum), minimum_signals(atr_filtered, volume_ratio, volume_minimum)

    thresholds, report, atr_only, eligible = select_validation_filter(
        prices, funding, period, variants(), include_baseline=False)
    return dict(thresholds=thresholds, filtered=report, atr_only=atr_only, eligible_pairs=eligible)


def score_signals(output, mode, period, predictions, prices, funding):
    signals = pack_signals(period, predictions)
    output['signals'][mode] = np.bincount(predictions, minlength=3).tolist()
    for bps in (0, 2, 5):
        key = f'{mode}-{bps}'
        curve, trades = simulate(prices, funding, signals, bps / 10000)
        output['curves'][key] = curve.tolist()
        output['trades'][key] = trades
        print(key, metrics(curve, trades), flush=True)


def run_fold(cache, index):
    import tensorflow as tf
    from sklearn.preprocessing import StandardScaler
    from data_utils import prepare_data
    from trainer import fit_random_forest

    tf.config.threading.set_intra_op_parallelism_threads(3)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    day = pd.Timedelta(days=1)
    start = TEST_START + (index - 1) * 14 * day
    cutoffs = [start - (42 + VALIDATION_DAYS) * day, start - VALIDATION_DAYS * day, start, start + 14 * day]
    periods = [[], [], []]
    validation_period = []
    validation_atr, test_atr = [], []
    validation_volume, test_volume = [], []
    train_rows = []
    validation_prices, prices, funding = {}, {}, {}
    for symbol in SYMBOLS:
        bars, rates = load_symbol(symbol, cache / 'data')
        features = prepare_data(bars.loc[bars.index < cutoffs[-1]])
        if index == 1:
            rates = pd.concat([load_first_validation_funding(symbol, cache / 'data'), rates])
        funding[symbol] = rates
        for i, (a, b) in enumerate(zip(cutoffs, cutoffs[1:])):
            part = features.loc[(features.index >= a) & (features.index < b)]
            raw = bars.loc[part.index]
            if i == 0:
                train_rows.append(part.to_numpy(dtype=np.float32))
            if i == 2:
                prices[symbol] = raw
            if i == 1:
                validation_prices[symbol] = raw
                examples = build_examples(part, raw, 1)
                validation_period.append(examples)
                validation_atr.append(prior_atr_pct(part, examples[3]))
                validation_volume.append(prior_volume_ratio(part, examples[3]))
                periods[i].append(tuple(values[::STRIDE] for values in examples))
            else:
                examples = build_examples(part, raw, STRIDE if i == 0 else 1)
                periods[i].append(examples)
                if i == 2:
                    test_atr.append(prior_atr_pct(part, examples[3]))
                    test_volume.append(prior_volume_ratio(part, examples[3]))
    scaler = StandardScaler().fit(np.concatenate(train_rows))
    features, labels = [], []
    for period in periods:
        X = np.concatenate([part[0] for part in period])
        features.append(scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape))
        labels.append([np.concatenate([part[i] for part in period]) for i in (1, 2)])
    print(f'Fold {index}: test {start.date()} – {cutoffs[-1].date()} UTC; samples {[len(x) for x in features]}', flush=True)
    print('Training class counts', [np.bincount(y).tolist() for y in labels[0]], flush=True)
    alpha = balanced_focal_alpha(labels[0][1])
    print('Balanced focal alpha [hold, long, short]', alpha, flush=True)
    output = dict(date=str(start.date()), n_signals=len(features[2]), trades={}, curves={}, signals={}, models={},
                  balanced_alpha=alpha)
    forests = {}
    for mode, label_index in MODEL_VARIANTS:
        train = features[0], labels[0][label_index]
        val = features[1], labels[1][label_index]
        lstm_model = fit_lstm(train, val, mode, alpha if mode == 'large-balanced' else [.5] * 3)
        lstm_probs = lstm_model.predict(features[2], verbose=0, batch_size=256)
        if label_index not in forests:
            rf, rf_scaler = fit_random_forest(train)
            flat = features[2].reshape(len(features[2]), -1)
            forests[label_index] = rf, rf_scaler, rf.predict_proba(rf_scaler.transform(flat))
        rf, rf_scaler, forest_probs = forests[label_index]
        forest = rf.classes_[forest_probs.argmax(axis=1)]
        if mode == 'current':
            lstm = np.where(lstm_probs.ravel() > .5, LONG, SHORT)
            forest = np.where(forest == 1, LONG, SHORT)
        else:
            lstm = lstm_probs.argmax(axis=1)
        predictions = np.where(lstm == forest, lstm, HOLD)
        output['models'][mode] = {name: np.bincount(values, minlength=3).tolist()
                                  for name, values in (('lstm', lstm), ('forest', forest))}
        print(mode, 'individual class counts [hold, long, short]', output['models'][mode], flush=True)
        score_signals(output, mode, periods[2], predictions, prices, funding)
        if mode == 'large-balanced':
            X = np.concatenate([part[0] for part in validation_period])
            X = scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)
            lstm_val = lstm_model.predict(X, verbose=0, batch_size=256)
            forest_val = rf.predict_proba(rf_scaler.transform(X.reshape(len(X), -1)))
            output['confidence'] = select_confidence_thresholds(
                validation_prices, funding, validation_period, lstm_val, forest_val)
            thresholds = output['confidence']['thresholds']
            print('Validation-selected confidence thresholds [LSTM, RF]', thresholds, flush=True)
            filtered = confidence_signals(lstm_probs, forest_probs, thresholds)
            score_signals(output, FILTERED, periods[2], filtered, prices, funding)
            atr_val_pct = np.concatenate(validation_atr)
            atr_test_pct = np.concatenate(test_atr)
            unfiltered_val = confidence_signals(lstm_val, forest_val, (0., 0.))
            output['atr'] = {}
            for case, val_predictions, test_predictions in (
                    (ATR_FILTERED, unfiltered_val, predictions),
                    (COMBINED, confidence_signals(lstm_val, forest_val, thresholds), filtered)):
                selection = select_minimum_threshold(
                    validation_prices, funding, validation_period, val_predictions, atr_val_pct, ATR_PCT_GRID)
                minimum = selection.pop('threshold')
                selection['threshold_pct'] = minimum
                output['atr'][case] = selection
                print(case, 'validation-selected minimum ATR (%)', minimum, flush=True)
                score_signals(output, case, periods[2], minimum_signals(test_predictions, atr_test_pct, minimum),
                              prices, funding)
            val_volume_ratio = np.concatenate(validation_volume)
            test_volume_ratio = np.concatenate(test_volume)
            output['volume'] = select_minimum_threshold(
                validation_prices, funding, validation_period, unfiltered_val,
                val_volume_ratio, VOLUME_RATIO_GRID)
            minimum = output['volume']['threshold']
            print('Validation-selected minimum volume ratio', minimum, flush=True)
            volume_filtered = minimum_signals(predictions, test_volume_ratio, minimum)
            score_signals(output, VOLUME_FILTERED, periods[2], volume_filtered, prices, funding)
            output['atr_volume'] = select_atr_volume_thresholds(
                validation_prices, funding, validation_period, unfiltered_val, atr_val_pct, val_volume_ratio,
                output['atr'][ATR_FILTERED]['threshold_pct'])
            atr_minimum, volume_minimum = output['atr_volume']['thresholds']
            print('Validation-selected minimums [ATR (%), volume ratio]', atr_minimum, volume_minimum, flush=True)
            atr_filtered = minimum_signals(predictions, atr_test_pct, atr_minimum)
            combined = minimum_signals(atr_filtered, test_volume_ratio, volume_minimum)
            score_signals(output, ATR_VOLUME_FILTERED, periods[2], combined, prices, funding)
    (cache / f'fold-{index}.json').write_text(json.dumps(output), encoding='utf-8')


def merge_folds(cache):
    parts = [json.loads((cache / f'fold-{i}.json').read_text()) for i in (1, 2, 3)]
    output = {'folds': []}
    for key in parts[0]['curves']:
        pieces, trades = [], []
        pnl = 0.
        for part in parts:
            curve = np.array(part['curves'][key])
            pieces.append(pnl + curve)
            trades.extend(part['trades'][key])
            pnl += curve[-1]
        output[key] = metrics(np.concatenate(pieces), trades)
        print(key, output[key], flush=True)
    base_cases = [mode for mode, _ in MODEL_VARIANTS] + [
        FILTERED, ATR_FILTERED, COMBINED, VOLUME_FILTERED, ATR_VOLUME_FILTERED]
    for part in parts:
        output['folds'].append({k: part[k] for k in (
            'date', 'n_signals', 'signals', 'models', 'balanced_alpha', 'confidence', 'atr', 'volume', 'atr_volume')} |
                               {key: metrics(np.array(part['curves'][key]), part['trades'][key])
                                for key in (f'{mode}-2' for mode in base_cases)})
    (cache / 'summary.json').write_text(json.dumps(output, indent=2), encoding='utf-8')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cache', type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--fold', type=int, choices=(1, 2, 3))
    mode.add_argument('--merge', action='store_true')
    args = cli.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    (args.cache / 'data').mkdir(exist_ok=True)
    if args.merge:
        merge_folds(args.cache)
    elif args.fold:
        run_fold(args.cache, args.fold)
    else:
        # Use fresh processes because TensorFlow configures its thread pool only once.
        import subprocess
        import sys
        for i in (1, 2, 3):
            subprocess.run([sys.executable, '-m', 'research.backtest_two_hour', str(args.cache), '--fold', str(i)], check=True)
        merge_folds(args.cache)
