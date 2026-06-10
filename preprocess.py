import numpy as np

def build_sequence_features(rainfall):

    rainfall = np.array(rainfall)

    # SAME LOGIC AS TRAINING (approx reconstruction)
    rain_main = rainfall

    rain_lag1 = np.roll(rainfall, 1)
    rain_lag2 = np.roll(rainfall, 2)

    # stack → matches (12,3)
    X_seq = np.stack([rain_main, rain_lag1, rain_lag2], axis=-1)

    return X_seq