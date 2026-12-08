import argparse
import hashlib
import json
import os

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from pathlib import Path

import keras_tuner as kt
import numpy as np
import pandas as pd
import tensorflow as tf
from catboost import CatBoostRegressor, Pool
from category_encoders import CatBoostEncoder
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from training_utils import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    ONE_HOT_FEATURES,
    TARGET,
    TARGET_ENCODED_FEATURES,
    median_baseline,
    per_event_mae,
    prepare_dataset,
    ranking_metrics,
    regression_metrics,
    summarize_ranking,
    year_split,
)

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"
PREPROC_DIR = ROOT / "preprocessors"
TUNER_DIR = ROOT / "tuner_dir"
REPORT_DIR = ROOT / "reports"
SEED = 42

# Same feature sets as the deployed weather models, so predictor.py stays compatible.
WEATHER_SPECS = {
    "at": {
        "target": "AirTemp",
        "numeric": ["Year", "Humidity", "Pressure", "Rainfall", "IsStreetCircuit",
                    "IsHighHumidity", "TrackTemp"],
    },
    "tt": {
        "target": "TrackTemp",
        "numeric": ["Year", "AirTemp", "Humidity", "Pressure", "Rainfall",
                    "IsStreetCircuit", "IsHighHumidity"],
    },
    "pres": {
        "target": "Pressure",
        "numeric": ["Year", "Humidity", "Rainfall", "IsStreetCircuit",
                    "IsHighHumidity", "AirTemp", "TrackTemp"],
    },
}


def set_seed(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_single_file(file_path) -> pd.DataFrame:
    file_path = Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Файл не найден: {file_path}")
    for encoding in ("utf-8-sig", "utf-8", "cp1251", "latin1", "windows-1252"):
        for separator in (",", ";", "\t"):
            try:
                df = pd.read_csv(file_path, sep=separator, encoding=encoding)
            except (UnicodeDecodeError, pd.errors.ParserError):
                continue
            if not df.empty and TARGET in df.columns:
                return df
    raise RuntimeError(f"Не удалось прочитать файл {file_path}.")


def make_preprocessor(numeric, target_encoded, one_hot) -> ColumnTransformer:
    transformers = [("r_sc", RobustScaler(), numeric)]
    if target_encoded:
        transformers.append(
            ("cat_enc", CatBoostEncoder(sigma=0.1, a=5, random_state=SEED), target_encoded)
        )
    if one_hot:
        transformers.append(("oh_enc", OneHotEncoder(handle_unknown="ignore"), one_hot))
    return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0)


def huber_catboost(iterations: int = 1000) -> CatBoostRegressor:
    return CatBoostRegressor(
        loss_function="Huber:delta=1.0",
        depth=6,
        iterations=iterations,
        random_seed=SEED,
        verbose=0,
        allow_writing_files=False,
    )


class ProcessedCatBoost:
    """Preprocessor + target scaler + CatBoost, fitted strictly on given rows."""

    def __init__(self, numeric, target_encoded, one_hot, features):
        self.features = features
        self.preprocessor = make_preprocessor(numeric, target_encoded, one_hot)
        self.y_scaler = RobustScaler()
        self.model = huber_catboost()

    def fit(self, frame: pd.DataFrame, target: str):
        x = frame[self.features]
        y = frame[target].astype(float)
        self.preprocessor.fit(x, y)
        y_scaled = self.y_scaler.fit_transform(y.to_numpy().reshape(-1, 1)).ravel()
        self.model.fit(self.preprocessor.transform(x), y_scaled)
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self.preprocessor.transform(frame[self.features])

    def predict_scaled(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self.transform(frame)).reshape(-1, 1)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.y_scaler.inverse_transform(self.predict_scaled(frame)).ravel()


def laptime_bundle() -> ProcessedCatBoost:
    return ProcessedCatBoost(
        NUMERIC_FEATURES, TARGET_ENCODED_FEATURES, ONE_HOT_FEATURES, FEATURES
    )


def out_of_fold_predictions(frame: pd.DataFrame, n_splits: int = 5) -> np.ndarray:
    """OOF CatBoost predictions in seconds; preprocessing is refitted inside every fold."""
    groups = frame["EventGroup"]
    n_splits = min(n_splits, groups.nunique())
    oof = np.full(len(frame), np.nan)
    for fold, (train_idx, val_idx) in enumerate(
        GroupKFold(n_splits=n_splits).split(frame, groups=groups), start=1
    ):
        bundle = laptime_bundle().fit(frame.iloc[train_idx], TARGET)
        oof[val_idx] = bundle.predict(frame.iloc[val_idx])
        print(f"OOF fold {fold}/{n_splits} done")
    if np.isnan(oof).any():
        raise RuntimeError("OOF predictions are incomplete")
    return oof


def stack_inputs(bundle: ProcessedCatBoost, frame, cb_seconds) -> np.ndarray:
    stacked = bundle.y_scaler.transform(np.asarray(cb_seconds).reshape(-1, 1))
    return np.hstack([bundle.transform(frame), stacked]).astype("float32")


def scaled_target(bundle: ProcessedCatBoost, frame) -> np.ndarray:
    return bundle.y_scaler.transform(frame[[TARGET]].to_numpy(dtype=float)).astype("float32")


def model_builder_factory(input_dim: int, delta: float):
    def build(hp) -> tf.keras.Model:
        units1 = hp.Int("units1", 32, 512, step=32)
        units2 = hp.Int("units2", 16, 256, step=16)
        dropout = hp.Float("dropout", 0.15, 0.3, step=0.05)
        reg_type = hp.Choice("reg_type", ["l1", "l2", "l1l2"])
        reg_factor = hp.Float("reg_factor", 1e-4, 1e-3, sampling="log")
        learning_rate = hp.Choice("learning_rate", [3e-3, 1e-3, 5e-4])
        activation = hp.Choice("activation", ["leaky_relu", "relu", "swish"])
        use_bn = hp.Boolean("batch_norm")

        regularizer = {
            "l1": tf.keras.regularizers.L1(reg_factor),
            "l2": tf.keras.regularizers.L2(reg_factor),
            "l1l2": tf.keras.regularizers.L1L2(l1=reg_factor, l2=reg_factor),
        }[reg_type]

        def act():
            if activation == "leaky_relu":
                return tf.keras.layers.LeakyReLU()
            return tf.keras.layers.Activation(activation)

        model = tf.keras.Sequential([tf.keras.layers.Input(shape=(input_dim,))])
        model.add(tf.keras.layers.Dense(units1, kernel_regularizer=regularizer))
        model.add(act())
        if use_bn:
            model.add(tf.keras.layers.BatchNormalization())
        model.add(tf.keras.layers.Dropout(dropout))
        model.add(tf.keras.layers.Dense(units2, kernel_regularizer=regularizer))
        model.add(act())
        model.add(tf.keras.layers.Dense(1, activation="linear"))

        model.compile(
            optimizer=tf.keras.optimizers.Nadam(learning_rate=learning_rate),
            loss=tf.keras.losses.Huber(delta=delta),
            metrics=[
                tf.keras.metrics.MeanSquaredError(name="mse"),
                tf.keras.metrics.MeanAbsoluteError(name="mae"),
                tf.keras.metrics.R2Score(name="r2_score"),
            ],
        )
        return model

    return build


def callbacks():
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_mae", patience=15, min_delta=1e-4,
            restore_best_weights=True, verbose=0,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_mae", factor=0.3, patience=8, min_lr=1e-5, verbose=0,
        ),
    ]


def fit_native_catboost(train, val=None, iterations=3000):
    model = CatBoostRegressor(
        loss_function="MAE",
        eval_metric="MAE",
        iterations=iterations,
        learning_rate=0.03,
        depth=6,
        random_seed=SEED,
        verbose=500,
        allow_writing_files=False,
    )
    train_pool = Pool(train[FEATURES], train[TARGET], cat_features=CATEGORICAL_FEATURES)
    if val is None:
        model.fit(train_pool)
    else:
        val_pool = Pool(val[FEATURES], val[TARGET], cat_features=CATEGORICAL_FEATURES)
        model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=200, use_best_model=True)
    return model


def evaluate_predictions(frame, predictions: dict) -> tuple:
    scored = frame[["EventGroup", "Event", "Driver", "Team", "CircuitId", TARGET]].copy()
    summary, per_event = {}, []
    for name, values in predictions.items():
        column = f"pred_{name}"
        scored[column] = np.asarray(values, dtype=float).ravel()
        ranking = ranking_metrics(scored, column)
        summary[name] = {
            "laps": regression_metrics(scored[TARGET], scored[column]),
            "ranking": summarize_ranking(ranking),
        }
        per_event.append(per_event_mae(scored, column).assign(Model=name))
    return summary, scored, pd.concat(per_event, ignore_index=True)


def weather_bundle(name: str) -> ProcessedCatBoost:
    numeric = WEATHER_SPECS[name]["numeric"]
    features = numeric + ["CircuitId", "Event"]
    return ProcessedCatBoost(numeric, ["CircuitId"], ["Event"], features)


def train_weather_models(train, val, test) -> dict:
    report = {}
    for name, spec in WEATHER_SPECS.items():
        bundle = weather_bundle(name).fit(train, spec["target"])
        report[spec["target"]] = {
            "validation": regression_metrics(val[spec["target"]], bundle.predict(val)),
            "test": regression_metrics(test[spec["target"]], bundle.predict(test)),
        }
    return report


def predicted_tracktemp_test(train, test) -> pd.DataFrame:
    bundle = weather_bundle("tt").fit(train, "TrackTemp")
    chained = test.copy()
    chained["TrackTemp"] = bundle.predict(test)
    chained["TrackAirDiff"] = (chained["TrackTemp"] - chained["AirTemp"]).round(2)
    return chained


def save_production(full: pd.DataFrame, best_hp, best_epoch: int, native_iterations: int):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PREPROC_DIR.mkdir(parents=True, exist_ok=True)

    bundle = laptime_bundle().fit(full, TARGET)
    dump(bundle.preprocessor, PREPROC_DIR / "data_preprocessor.joblib")
    dump(bundle.y_scaler, PREPROC_DIR / "y_scaler.joblib")
    bundle.model.save_model(MODEL_DIR / "cat_boost_model.cbm")

    oof = out_of_fold_predictions(full)
    x_full = stack_inputs(bundle, full, oof)
    y_full = scaled_target(bundle, full)
    delta = 0.2 / float(bundle.y_scaler.scale_[0])

    set_seed()
    model = model_builder_factory(x_full.shape[1], delta)(best_hp)
    model.fit(x_full, y_full, epochs=best_epoch, batch_size=64, verbose=0)
    model.save(MODEL_DIR / "best_laptime_model.keras")

    # predictor.py теперь использует только модель TrackTemp.
    for name in ("tt",):
        spec = WEATHER_SPECS[name]
        weather = weather_bundle(name).fit(full, spec["target"])
        weather.model.save_model(MODEL_DIR / f"{name}_cat_boost_model.cbm")
        dump(weather.preprocessor, PREPROC_DIR / f"{name}_data_preprocessor.joblib")
        dump(weather.y_scaler, PREPROC_DIR / f"{name}_y_scaler.joblib")

    native = fit_native_catboost(full, iterations=native_iterations)
    native.save_model(MODEL_DIR / "native_cat_boost_model.cbm")
    print("Production artifacts saved")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(DATASET_DIR / "QualiData_2026_cleaned.csv"))
    parser.add_argument("--test-years", type=int, nargs="*")
    parser.add_argument("--val-years", type=int, nargs="*")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--final", action="store_true",
                        help="After evaluation, refit on all data and overwrite production artifacts")
    args = parser.parse_args()

    set_seed()
    dataset_path = Path(args.dataset)
    fingerprint = hashlib.sha1(dataset_path.read_bytes()).hexdigest()[:10]
    data = prepare_dataset(load_single_file(dataset_path))
    train, val, test = year_split(data, args.test_years, args.val_years)

    print(f"Train {sorted(train.Year.unique())}: {len(train)} laps")
    print(f"Val   {sorted(val.Year.unique())}: {len(val)} laps")
    print(f"Test  {sorted(test.Year.unique())}: {len(test)} laps")
    unseen = sorted(set(test.CircuitId) - set(train.CircuitId) - set(val.CircuitId))
    if unseen:
        print(f"Circuits unseen before test: {unseen}")

    # Base CatBoost (fit on train only) and honest OOF stack feature.
    bundle = laptime_bundle().fit(train, TARGET)
    oof_train = out_of_fold_predictions(train)
    cb_val, cb_test = bundle.predict(val), bundle.predict(test)

    x_train = stack_inputs(bundle, train, oof_train)
    x_val = stack_inputs(bundle, val, cb_val)
    x_test = stack_inputs(bundle, test, cb_test)
    y_train, y_val = scaled_target(bundle, train), scaled_target(bundle, val)
    delta = 0.2 / float(bundle.y_scaler.scale_[0])

    build = model_builder_factory(x_train.shape[1], delta)
    tuner = kt.BayesianOptimization(
        build,
        objective=kt.Objective("val_mae", direction="min"),
        max_trials=args.trials,
        executions_per_trial=1,
        seed=SEED,
        directory=TUNER_DIR,
        project_name=f"f1_laptime_{fingerprint}_val{val.Year.max()}_test{test.Year.max()}",
    )
    tuner.search(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs, batch_size=64, callbacks=callbacks(), verbose=1,
    )

    best_hp = tuner.get_best_hyperparameters(1)[0]
    set_seed()
    nn = build(best_hp)
    history = nn.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs, batch_size=64, callbacks=callbacks(), verbose=0,
    )
    best_epoch = int(np.argmin(history.history["val_mae"])) + 1

    native = fit_native_catboost(train, val)
    native_iterations = int(native.get_best_iteration() or 0) + 1

    def nn_predict(frame, cb_seconds):
        scaled = nn.predict(stack_inputs(bundle, frame, cb_seconds), verbose=0)
        return bundle.y_scaler.inverse_transform(scaled).ravel()

    predictions = {
        "neural_network": nn_predict(test, cb_test),
        "catboost_processed": cb_test,
        "catboost_native": native.predict(test[FEATURES]),
        "median_baseline": median_baseline(pd.concat([train, val]), test),
    }
    summary, scored, per_event = evaluate_predictions(test, predictions)

    chained = predicted_tracktemp_test(train, test)
    chained_cb = bundle.predict(chained)
    chain_summary, _, _ = evaluate_predictions(chained, {
        "neural_network": nn_predict(chained, chained_cb),
        "catboost_processed": chained_cb,
        "catboost_native": native.predict(chained[FEATURES]),
    })

    report = {
        "dataset": str(dataset_path),
        "dataset_sha1_prefix": fingerprint,
        "split": {
            "train_years": sorted(map(int, train.Year.unique())),
            "val_years": sorted(map(int, val.Year.unique())),
            "test_years": sorted(map(int, test.Year.unique())),
            "unseen_test_circuits": unseen,
        },
        "best_hyperparameters": best_hp.values,
        "best_epoch": best_epoch,
        "native_catboost_iterations": native_iterations,
        "test_actual_weather": summary,
        "test_predicted_tracktemp_other_weather_actual": chain_summary,
        "weather_models": train_weather_models(train, val, test),
        "notes": [
            "Ranking metrics use each driver's best kept lap per session phase, "
            "not the official classification.",
            "Chain evaluation still uses actual AirTemp/Humidity/Pressure, so it is optimistic.",
            "AirTemp and TrackTemp models use each other as inputs and cannot both be unknown.",
        ],
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "evaluation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    scored.to_csv(REPORT_DIR / "test_predictions.csv", index=False)
    per_event.to_csv(REPORT_DIR / "test_per_event_mae.csv", index=False)

    print(json.dumps(report["test_actual_weather"], indent=2, ensure_ascii=False))

    if args.final:
        save_production(data, best_hp, best_epoch, native_iterations)
    else:
        print("Production artifacts unchanged. Run with --final to refit on all data.")


if __name__ == "__main__":
    main()
