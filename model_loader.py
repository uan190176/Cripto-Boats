import logging
from pathlib import Path
from tensorflow.keras.models import load_model
import joblib
from models import FocalLoss

def load_lstm_model_func(runtime_dir=Path('.')):
    model_path = runtime_dir / 'lstm_trading_model.h5'
    scaler_path = runtime_dir / 'lstm_scaler.pkl'
    if model_path.exists() and scaler_path.exists():
        try:
            model = load_model(model_path,
                               custom_objects={'FocalLoss': FocalLoss},
                               compile=False)
            scaler = joblib.load(scaler_path)
            return model, scaler
        except Exception as e:
            logging.error(f"Error loading LSTM model or scaler: {e}")
            return None, None
    logging.warning("LSTM model or scaler files not found.")
    return None, None

def load_random_forest_model_func(runtime_dir=Path('.')):
    model_path = runtime_dir / 'random_forest_model.pkl'
    scaler_path = runtime_dir / 'random_forest_scaler.pkl'
    if model_path.exists() and scaler_path.exists():
        try:
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            return model, scaler
        except Exception as e:
            logging.error(f"Error loading Random Forest model or scaler: {e}")
            return None, None
    logging.warning("Random Forest model or scaler files not found.")
    return None, None
