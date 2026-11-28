import logging
from enum import IntEnum
import numpy as np
from data_utils import TIME_STEPS, consecutive_candles, prepare_data


class Signal(IntEnum):
    SELL = 0
    BUY = 1
    HOLD = 2


def predict_signal_ensemble(df,
                            lstm_model,
                            lstm_scaler,
                            rf_model,
                            rf_scaler,
                            time_steps=TIME_STEPS):
    try:
        window = prepare_data(df).tail(time_steps)
        data = window.to_numpy(dtype=np.float32)
        if (len(data) < time_steps or not consecutive_candles(window.index).all()
                or not np.isfinite(data).all()):
            logging.warning("Prediction requires %s consecutive candles with valid features", time_steps)
            return None
        data_scaled = lstm_scaler.transform(data)
        X_input_lstm = np.expand_dims(data_scaled, axis=0)
        lstm_pred = lstm_model.predict(X_input_lstm, verbose=0)[0][0]
        lstm_signal = Signal.BUY if lstm_pred > 0.5 else Signal.SELL
        X_input_rf = data_scaled.reshape(1, -1)
        X_input_rf_scaled = rf_scaler.transform(X_input_rf)
        rf_signal = Signal(rf_model.predict(X_input_rf_scaled)[0])
        return lstm_signal if lstm_signal == rf_signal else Signal.HOLD
    except Exception as e:
        logging.error(f"Error in signal prediction: {e}")
        return None
