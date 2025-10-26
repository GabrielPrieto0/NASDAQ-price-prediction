import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, BatchNormalization, Dropout, Dense

def focal_loss(alpha=0.25, gamma=2.0):
    """
    Binary focal loss:
      alpha: weighting factor for the rare class (e.g. down days)
      gamma: focusing parameter to down-weight easy examples
    """
    def loss_fn(y_true, y_pred):
        # clip to avoid log(0)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        # standard binary crossentropy
        bce = - (y_true * tf.math.log(y_pred) + (1 - y_true) * tf.math.log(1 - y_pred))
        # p_t: model's estimated probability of the true class
        p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        # focal modulation
        mod = tf.pow(1.0 - p_t, gamma)
        # alpha weighting
        alpha_weight = y_true * alpha + (1 - y_true) * (1 - alpha)
        return tf.reduce_mean(alpha_weight * mod * bce)
    return loss_fn

def build_lstm(input_shape):
    model = Sequential([
        Input(shape=input_shape),
        LSTM(128, return_sequences=True),
        BatchNormalization(), Dropout(0.2),
        LSTM(64),
        BatchNormalization(), Dropout(0.2),
        Dense(32, activation='relu'),
        Dropout(0.2),
        Dense(1, activation='sigmoid'),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss=focal_loss(alpha=0.25, gamma=2.0),
        metrics=['accuracy']
    )
    return model
