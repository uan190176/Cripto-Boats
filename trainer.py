import asyncio
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from imblearn.over_sampling import SMOTE
import joblib
from keras_tuner import RandomSearch
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping

from data_utils import FEATURE_COLUMNS, TIME_STEPS, consecutive_candles, prepare_data
from fetcher import get_data_async
from model_loader import MODEL_DIR, LSTM_FILE, BUNDLE_FILE, READY_FILE
from models import LSTMHyperModel


def build_windows(frame):
    values = frame.to_numpy(dtype=np.float32)
    if len(values) <= TIME_STEPS:
        return np.empty((0, TIME_STEPS, len(FEATURE_COLUMNS)), dtype=np.float32), np.empty(0, dtype=np.int32)
    # Each sample includes one extra candle for its label, never as an input.
    windows = np.lib.stride_tricks.sliding_window_view(values, TIME_STEPS + 1, axis=0).swapaxes(1, 2)
    contiguous = np.lib.stride_tricks.sliding_window_view(consecutive_candles(frame.index), TIME_STEPS).all(axis=1)
    valid = contiguous & np.isfinite(windows).all(axis=(1, 2))
    windows = windows[valid]
    close = frame['close'].to_numpy(dtype=np.float64)
    labels = close[TIME_STEPS:] > close[TIME_STEPS - 1:-1]
    return windows[:, :-1], labels[valid].astype(np.int32)


def split_by_time(frames):
    timestamps = pd.DatetimeIndex(sorted(set().union(*(frame.index for frame in frames))))
    if len(timestamps) < 3:
        raise ValueError("Insufficient history for a chronological split")
    validation_start = timestamps[len(timestamps) * 3 // 5]
    test_start = timestamps[len(timestamps) * 4 // 5]
    train = [frame.loc[frame.index < validation_start] for frame in frames]
    validation = [frame.loc[(frame.index >= validation_start) & (frame.index < test_start)] for frame in frames]
    test = [frame.loc[frame.index >= test_start] for frame in frames]
    logging.info("Chronological split (UTC): validation starts %s, final test starts %s", validation_start, test_start)
    return train, validation, test


def prepare_training_data(frames):
    periods = split_by_time(frames)
    splits = []
    for name, period in zip(('train', 'validation', 'test'), periods):
        pairs = [build_windows(frame) for frame in period]
        X = np.concatenate([windows for windows, _ in pairs])
        y = np.concatenate([labels for _, labels in pairs])
        if np.unique(y).size != 2:
            raise ValueError(f"The {name} period needs consecutive history and examples of both classes")
        splits.append((X, y))
    rows = pd.concat(periods[0]).to_numpy(dtype=np.float32)
    scaler = StandardScaler().fit(rows[np.isfinite(rows).all(axis=1)])
    scaled = []
    for X, y in splits:
        X_scaled = scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)
        scaled.append((X_scaled, y))
    return scaled, scaler


def fit_lstm(train, validation, tuning_dir):
    X_train, y_train = train
    X_validation, y_validation = validation
    tuner = RandomSearch(LSTMHyperModel(), objective='val_accuracy', max_trials=7,
                         executions_per_trial=2, directory=str(tuning_dir),
                         project_name='trading_bot')
    tuner.search(X_train, y_train, epochs=10, validation_data=(X_validation, y_validation),
                 callbacks=[EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)],
                 verbose=0)
    return tuner.get_best_models(num_models=1)[0]


def fit_random_forest(train):
    X, y = train
    flat = X.reshape(len(X), -1)
    scaler = StandardScaler().fit(flat)
    scaled = scaler.transform(flat)
    minority_count = np.bincount(y, minlength=2).min()
    if minority_count >= 2:
        smote = SMOTE(random_state=42, k_neighbors=min(5, minority_count - 1))
        scaled, y = smote.fit_resample(scaled, y)
    else:
        logging.warning("Skipping SMOTE because the training minority class has fewer than two samples")
    model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    model.fit(scaled, y)
    return model, scaler


def log_test_metrics(name, labels, predictions):
    logging.info("%s final test (%d windows): accuracy=%.3f, balanced accuracy=%.3f",
                 name, len(labels), accuracy_score(labels, predictions),
                 balanced_accuracy_score(labels, predictions))


def fit_and_save_models(frames, runtime_dir):
    (train, validation, test), lstm_scaler = prepare_training_data(frames)
    logging.info("Training windows: %d train, %d validation, %d final test",
                 len(train[1]), len(validation[1]), len(test[1]))
    with TemporaryDirectory(prefix='.models-training-', dir=runtime_dir) as stage_path:
        stage = Path(stage_path)
        lstm = fit_lstm(train, validation, stage / 'tuning')
        rf, rf_scaler = fit_random_forest(train)
        X_test, y_test = test
        log_test_metrics('LSTM', y_test, (lstm.predict(X_test, verbose=0).ravel() > 0.5).astype(int))
        log_test_metrics('Random Forest', y_test, rf.predict(rf_scaler.transform(X_test.reshape(len(X_test), -1))))
        lstm.save(stage / LSTM_FILE)
        joblib.dump((lstm_scaler, rf, rf_scaler), stage / BUNDLE_FILE)
        (stage / READY_FILE).touch()
        destination = runtime_dir / MODEL_DIR
        destination.mkdir(exist_ok=True)
        # Loaders ignore incomplete model sets if publishing is interrupted.
        (destination / READY_FILE).unlink(missing_ok=True)
        for filename in (LSTM_FILE, BUNDLE_FILE, READY_FILE):
            os.replace(stage / filename, destination / filename)
    return lstm, lstm_scaler, rf, rf_scaler


async def train_models(exchange, symbols, runtime_dir=Path('.')):
    frames = []
    for symbol in symbols:
        candles = await get_data_async(exchange, symbol)
        if candles is not None:
            features = prepare_data(candles)
            if not features.empty:
                frames.append(features)
    if not frames:
        raise ValueError("No usable closed candles for model training")
    return await asyncio.to_thread(fit_and_save_models, frames, runtime_dir)
