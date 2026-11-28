import logging
from pathlib import Path

import joblib
from tensorflow.keras.models import load_model


MODEL_DIR = '.models-v3'
LSTM_FILE = 'lstm.keras'
BUNDLE_FILE = 'scalers-and-random-forest.joblib'
READY_FILE = 'ready'


def load_models(runtime_dir=Path('.')):
    directory = runtime_dir / MODEL_DIR
    if not (directory / READY_FILE).is_file():
        logging.info("No complete model set in %s; training is required", MODEL_DIR)
        return None
    try:
        lstm = load_model(directory / LSTM_FILE, compile=False)
        lstm_scaler, rf, rf_scaler = joblib.load(directory / BUNDLE_FILE)
        if any(component is None for component in (lstm, lstm_scaler, rf, rf_scaler)):
            raise ValueError("Incomplete model set")
        return lstm, lstm_scaler, rf, rf_scaler
    except Exception as e:
        logging.warning("Could not load model set from %s: %s", MODEL_DIR, e)
        return None
