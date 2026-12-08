"""Production training for the qualifying predictor. Run after every qualifying weekend:

    python train_production.py

Trains on ALL seasons in the dataset (including the current one) and saves:
    models/hybrid_cb_laptime.cbm      CatBoost, lap time in seconds
    models/hybrid_nn.keras            embedding NN, pace in seconds per km
    models/hybrid_tracktemp.cbm       CatBoost, track temperature
    preprocessors/hybrid_nn_*.joblib  NN scalers
    models/hybrid_meta.json           feature lists and settings
"""
import json
import os

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from catboost import CatBoostRegressor, Pool
from joblib import dump
from sklearn.preprocessing import RobustScaler

from training_utils import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    prepare_dataset,
)

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset" / "QualiData_2026.csv"
MODEL_DIR = ROOT / "models"
PREPROC_DIR = ROOT / "preprocessors"
SEED = 42

# Settings chosen by the season-aware comparison.
CB_PARAMS = dict(depth=6, l2_leaf_reg=3.0, iterations=1000)
NN_PARAMS = dict(units=(128, 64), dropout=0.1, lr=1e-3, epochs=32)

TRACKTEMP_FEATURES = [
    "Year", "AirTemp", "Humidity", "Pressure", "Rainfall",
    "IsStreetCircuit", "IsHighHumidity", "CircuitId", "Event",
]
TRACKTEMP_CATEGORICAL = ["CircuitId", "Event"]

NN_SEEDS = (1, 2, 3, 4, 5)


def set_seed():
    os.environ["PYTHONHASHSEED"] = str(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)


def catboost(**params) -> CatBoostRegressor:
    return CatBoostRegressor(
        loss_function="MAE", learning_rate=0.03, random_seed=SEED,
        verbose=0, allow_writing_files=False, **params,
    )


def train_laptime_catboost(data):
    model = catboost(**CB_PARAMS)
    model.fit(Pool(data[FEATURES], data[TARGET], cat_features=CATEGORICAL_FEATURES))
    return model


def train_tracktemp(data):
    model = catboost(depth=6, iterations=1000)
    model.fit(Pool(data[TRACKTEMP_FEATURES], data["TrackTemp"], cat_features=TRACKTEMP_CATEGORICAL))
    return model


def nn_inputs(frame, x_scaler):
    x = {"numeric": tf.constant(
        x_scaler.transform(frame[NUMERIC_FEATURES].astype(float)).astype("float32")
    )}
    for column in CATEGORICAL_FEATURES:
        values = frame[column].astype(str).tolist()
        x[column] = tf.constant(values, dtype=tf.string, shape=(len(values), 1))
    return x


def build_nn(data):
    numeric = tf.keras.Input(shape=(len(NUMERIC_FEATURES),), name="numeric")
    inputs, parts = {"numeric": numeric}, [numeric]
    for column in CATEGORICAL_FEATURES:
        vocabulary = sorted(data[column].astype(str).unique())
        inp = tf.keras.Input(shape=(1,), dtype=tf.string, name=column)
        ids = tf.keras.layers.StringLookup(vocabulary=vocabulary, num_oov_indices=1)(inp)
        dim = int(min(16, max(2, round(1.6 * len(vocabulary) ** 0.56))))
        emb = tf.keras.layers.Embedding(len(vocabulary) + 1, dim)(ids)
        parts.append(tf.keras.layers.Flatten()(emb))
        inputs[column] = inp

    h = tf.keras.layers.Concatenate()(parts)
    for units in NN_PARAMS["units"]:
        h = tf.keras.layers.Dense(units, activation="relu")(h)
        h = tf.keras.layers.BatchNormalization()(h)
        h = tf.keras.layers.Dropout(NN_PARAMS["dropout"])(h)
    model = tf.keras.Model(inputs, tf.keras.layers.Dense(1)(h))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(NN_PARAMS["lr"]),
        loss=tf.keras.losses.Huber(delta=1.0),
    )
    return model


def train_nn(data):
    set_seed()
    pace = (data[TARGET] / data["CircuitLength"]).to_numpy(dtype=float).reshape(-1, 1)
    x_scaler = RobustScaler().fit(data[NUMERIC_FEATURES].astype(float))
    y_scaler = RobustScaler().fit(pace)
    model = build_nn(data)
    model.fit(
        nn_inputs(data, x_scaler),
        y_scaler.transform(pace).astype("float32"),
        epochs=NN_PARAMS["epochs"], batch_size=128, verbose=0,
    )
    return model, x_scaler, y_scaler


def load_dataset(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Cannot read {path}")


def main():
    data = prepare_dataset(load_dataset(DATASET))
    print(f"Training on {len(data)} laps, seasons {sorted(data.Year.unique())}")
    MODEL_DIR.mkdir(exist_ok=True)
    PREPROC_DIR.mkdir(exist_ok=True)

    train_laptime_catboost(data).save_model(MODEL_DIR / "hybrid_cb_laptime.cbm")
    print("CatBoost lap time: done")

    train_tracktemp(data).save_model(MODEL_DIR / "hybrid_tracktemp.cbm")
    print("CatBoost TrackTemp: done")

    for old in MODEL_DIR.glob("hybrid_nn*.keras"):
        old.unlink()

    nn_files = []
    x_scaler = y_scaler = None
    for i, seed in enumerate(NN_SEEDS):
        tf.keras.utils.set_random_seed(seed)
        model, xs, ys = train_nn(data)
        if x_scaler is None:
            x_scaler, y_scaler = xs, ys
        name = f"hybrid_nn_{i}.keras"
        model.save(MODEL_DIR / name)
        nn_files.append(name)
        print(f"Neural network {i + 1}/{len(NN_SEEDS)} (seed {seed}): done")
        tf.keras.backend.clear_session()

    dump(x_scaler, PREPROC_DIR / "hybrid_nn_x_scaler.joblib")
    dump(y_scaler, PREPROC_DIR / "hybrid_nn_y_scaler.joblib")

    meta = {
        "method": "session mean of NN ensemble + (CatBoost - session mean of CatBoost)",
        "nn_target": "seconds_per_km",
        "cb_target": "seconds",
        "features": FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "tracktemp_features": TRACKTEMP_FEATURES,
        "cb_params": CB_PARAMS,
        "nn_params": {**NN_PARAMS, "units": list(NN_PARAMS["units"])},
        "nn_models": nn_files,
        "nn_seeds": list(NN_SEEDS),
        "trained_seasons": sorted(map(int, data.Year.unique())),
        "laps": int(len(data)),
    }
    (MODEL_DIR / "hybrid_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Saved all production models")


if __name__ == "__main__":
    main()
