from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, Input
from tensorflow.keras.losses import BinaryFocalCrossentropy
from keras_tuner import HyperModel
from data_utils import FEATURE_COLUMNS, TIME_STEPS

def compile_lstm(model):
    model.compile(optimizer='adam',
                  loss=BinaryFocalCrossentropy(apply_class_balancing=True, alpha=0.25, gamma=2),
                  metrics=['accuracy'])
    return model

def create_lstm_model(input_shape):
    model = Sequential()
    model.add(Input(shape=input_shape))
    model.add(Bidirectional(LSTM(100, return_sequences=True)))
    model.add(Dropout(0.3))
    model.add(Bidirectional(LSTM(100, return_sequences=False)))
    model.add(Dropout(0.3))
    model.add(Dense(50, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    return compile_lstm(model)

class LSTMHyperModel(HyperModel):
    def build(self, hp):
        model = Sequential()
        model.add(Input(shape=(TIME_STEPS, len(FEATURE_COLUMNS))))
        model.add(
            Bidirectional(
                LSTM(units=hp.Int('units1', min_value=32, max_value=256, step=32),
                     return_sequences=True)))
        model.add(
            Dropout(
                rate=hp.Float('dropout1', min_value=0.1, max_value=0.5, step=0.1)))
        model.add(
            Bidirectional(
                LSTM(units=hp.Int('units2', min_value=32, max_value=256, step=32),
                     return_sequences=False)))
        model.add(
            Dropout(
                rate=hp.Float('dropout2', min_value=0.1, max_value=0.5, step=0.1)))
        model.add(
            Dense(units=hp.Int('dense_units', min_value=16, max_value=128,
                               step=16),
                  activation='relu'))
        model.add(Dense(1, activation='sigmoid'))
        return compile_lstm(model)
