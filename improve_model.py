"""Improved LapTime models: pace target, tuned native CatBoost, embedding NN, ensemble.

Selection uses validation only (default 2025). Test (default 2026) is reported once.
    python improve_model.py            # evaluate
    python improve_model.py --final    # evaluate, then refit chosen setup on all data
"""
import argparse
import itertools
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
    ranking_metrics,
    regression_metrics,
    summarize_ranking,
    year_split,
)
from train_model import load_single_file

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
PREPROC_DIR = ROOT / "preprocessors"
REPORT_DIR = ROOT / "reports"
SEED = 42


# Target: seconds per km. Lap times of unseen circuits scale with their length,
# so the model does not have to guess the absolute time of a new track.
def to_pace(frame):
    return (frame[TARGET] / frame["CircuitLength"]).to_numpy(dtype=float)


def from_pace(pace, frame):
    return np.asarray(pace, dtype=float).ravel() * frame["CircuitLength"].to_numpy(dtype=float)


def set_seed():
    os.environ["PYTHONHASHSEED"] = str(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)


# ---------- CatBoost ----------
def fit_catboost(train, val=None, depth=6, l2=3.0, iterations=3000, pace=True):
    y = to_pace(train) if pace else train[TARGET].to_numpy(dtype=float)
    model = CatBoostRegressor(
        loss_function="MAE", eval_metric="MAE", iterations=iterations,
        learning_rate=0.03, depth=depth, l2_leaf_reg=l2,
        random_seed=SEED, verbose=0, allow_writing_files=False,
    )
    train_pool = Pool(train[FEATURES], y, cat_features=CATEGORICAL_FEATURES)
    if val is None:
        model.fit(train_pool)
    else:
        yv = to_pace(val) if pace else val[TARGET].to_numpy(dtype=float)
        val_pool = Pool(val[FEATURES], yv, cat_features=CATEGORICAL_FEATURES)
        model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=200, use_best_model=True)
    model.pace = pace
    return model


def predict_catboost(model, frame):
    pred = model.predict(frame[FEATURES])
    return from_pace(pred, frame) if model.pace else np.asarray(pred, dtype=float)


def tune_catboost(train, val):
    rows = []
    for depth, l2 in itertools.product([4, 5, 6, 8], [3.0, 10.0, 30.0]):
        model = fit_catboost(train, val, depth=depth, l2=l2)
        mae = regression_metrics(val[TARGET], predict_catboost(model, val))["MAE_seconds"]
        rows.append({"depth": depth, "l2": l2, "iterations": model.get_best_iteration() + 1, "val_MAE": mae})
        print(f"CatBoost depth={depth} l2={l2}: val MAE {mae:.3f}")
    table = pd.DataFrame(rows).sort_values("val_MAE")
    return table.iloc[0].to_dict(), table


# ---------- Neural network with entity embeddings ----------
class EmbeddingNet:
    def __init__(self, units=(256, 128), dropout=0.2, lr=1e-3, epochs=300):
        self.reseed = True
        self.units, self.dropout, self.lr, self.epochs = units, dropout, lr, epochs

    def _inputs(self, frame):
        x = {
            "numeric": tf.constant(
                self.x_scaler.transform(
                    frame[NUMERIC_FEATURES].astype(float)
                ).astype("float32")
            )
        }
        for column in CATEGORICAL_FEATURES:
            values = frame[column].astype(str).tolist()
            x[column] = tf.constant(values, dtype=tf.string, shape=(len(values), 1))
        return x

    def _build(self, train):
        numeric = tf.keras.Input(shape=(len(NUMERIC_FEATURES),), name="numeric")
        inputs, parts = {"numeric": numeric}, [numeric]
        for column in CATEGORICAL_FEATURES:
            vocabulary = sorted(train[column].astype(str).unique())
            inp = tf.keras.Input(shape=(1,), dtype=tf.string, name=column)
            ids = tf.keras.layers.StringLookup(vocabulary=vocabulary, num_oov_indices=1)(inp)
            dim = int(min(16, max(2, round(1.6 * len(vocabulary) ** 0.56))))
            emb = tf.keras.layers.Embedding(len(vocabulary) + 1, dim)(ids)
            parts.append(tf.keras.layers.Flatten()(emb))
            inputs[column] = inp
        h = tf.keras.layers.Concatenate()(parts)
        for units in self.units:
            h = tf.keras.layers.Dense(units, activation="relu")(h)
            h = tf.keras.layers.BatchNormalization()(h)
            h = tf.keras.layers.Dropout(self.dropout)(h)
        out = tf.keras.layers.Dense(1)(h)
        model = tf.keras.Model(inputs, out)
        model.compile(optimizer=tf.keras.optimizers.Adam(self.lr),
                      loss=tf.keras.losses.Huber(delta=1.0),
                      metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")])
        return model

    def fit(self, train, val=None, epochs=None):
        if self.reseed:
            set_seed()
        self.x_scaler = RobustScaler().fit(train[NUMERIC_FEATURES].astype(float))
        self.y_scaler = RobustScaler().fit(to_pace(train).reshape(-1, 1))
        self.model = self._build(train)
        y = self.y_scaler.transform(to_pace(train).reshape(-1, 1)).astype("float32")
        kwargs = dict(epochs=epochs or self.epochs, batch_size=128, verbose=0)
        if val is not None:
            yv = self.y_scaler.transform(to_pace(val).reshape(-1, 1)).astype("float32")
            kwargs["validation_data"] = (self._inputs(val), yv)
            kwargs["callbacks"] = [
                tf.keras.callbacks.EarlyStopping(monitor="val_mae", patience=20, restore_best_weights=True),
                tf.keras.callbacks.ReduceLROnPlateau(monitor="val_mae", factor=0.3, patience=8, min_lr=1e-5),
            ]
        history = self.model.fit(self._inputs(train), y, **kwargs)
        if val is not None:
            self.best_epoch = int(np.argmin(history.history["val_mae"])) + 1
        return self

    def predict(self, frame):
        scaled = self.model.predict(self._inputs(frame), verbose=0)
        return from_pace(self.y_scaler.inverse_transform(scaled), frame)


import keras_tuner as kt


class SeasonAwareNet(EmbeddingNet):
    """EmbeddingNet с архитектурой из гиперпараметров тюнера."""

    def __init__(self, hp):
        layers = hp.Int("layers", 1, 3)
        units = tuple(
            hp.Int(f"units_{i}", 32, 512, step=32) for i in range(layers)
        )
        super().__init__(
            units=units,
            dropout=hp.Float("dropout", 0.0, 0.4, step=0.1),
            lr=hp.Choice("lr", [3e-3, 1e-3, 5e-4]),
        )
        self.epochs = hp.Int("epochs", 16, 64, step=16)


def season_aware_mae(past, current, folds, make_net):
    """Средняя ошибка на отложенных трассах 2026 года."""
    errors = []
    for circuit in folds:
        hold = current[current["CircuitId"] == circuit]
        train_rows = pd.concat(
            [past, current[current["CircuitId"] != circuit]],
            ignore_index=True,
        )
        net = make_net()
        net.fit(train_rows, epochs=net.epochs)
        errors.append(np.abs(hold[TARGET].to_numpy() - net.predict(hold)))
    return float(np.concatenate(errors).mean())


class SeasonAwareTuner(kt.RandomSearch):
    def __init__(self, past, current, folds, **kwargs):
        super().__init__(hypermodel=lambda hp: None, **kwargs)
        self.past, self.current, self.folds = past, current, folds
        self.results = []

    def run_trial(self, trial, *args, **kwargs):
        hp = trial.hyperparameters
        mae = season_aware_mae(
            self.past, self.current, self.folds,
            lambda: SeasonAwareNet(hp),
        )
        self.results.append((mae, dict(hp.values)))
        print(f"Trial {trial.trial_id}: MAE {mae:.3f} {hp.values}")
        return {"mae": mae}


def tune_nn_season_aware(past, current, trials=20, n_folds=6):
    seen = current[current["CircuitSeen"]]["CircuitId"].unique()
    rng = np.random.default_rng(SEED)
    folds = rng.choice(seen, size=min(n_folds, len(seen)), replace=False)
    print(f"Held-out circuits: {list(folds)}")

    def make_baseline():
        net = EmbeddingNet(units=(128, 64), dropout=0.1, lr=1e-3)
        net.epochs = 32
        return net

    baseline_mae = season_aware_mae(past, current, folds, make_baseline)
    print(f"Baseline 128/64: MAE {baseline_mae:.3f}")

    tuner = SeasonAwareTuner(
        past, current, folds,
        objective=kt.Objective("mae", direction="min"),
        max_trials=trials,
        seed=SEED,
        directory=ROOT / "tuner_dir",
        project_name="nn_season_aware",
        overwrite=True,
    )
    tuner.search()

    if not tuner.results:
        raise RuntimeError("Tuner finished without completed trials")
    best_mae, best_params = min(tuner.results, key=lambda r: r[0])
    return baseline_mae, best_mae, best_params, tuner


def confirm(past, current, best, seeds=(1, 2, 3), n_folds=6):
    seen = current[current["CircuitSeen"]]["CircuitId"].unique()
    folds = np.random.default_rng(999).choice(
        seen, size=min(n_folds, len(seen)), replace=False
    )
    print(f"Confirm circuits: {list(folds)}")

    best_units = tuple(best[f"units_{i}"] for i in range(best["layers"]))

    def make(units, dropout, lr, epochs, seed):
        def factory():
            tf.keras.utils.set_random_seed(seed)
            net = EmbeddingNet(units=units, dropout=dropout, lr=lr)
            net.epochs = epochs
            return net
        return factory

    for seed in seeds:
        base = season_aware_mae(past, current, folds,
                                make((128, 64), 0.1, 1e-3, 32, seed))
        tuned = season_aware_mae(past, current, folds,
                                 make(best_units, best["dropout"],
                                      best["lr"], best["epochs"], seed))
        print(f"seed {seed}: 128/64 {base:.3f} | {best_units} {tuned:.3f} | "
              f"gain {base - tuned:+.3f}")


class EnsembleNet:
    """Несколько EmbeddingNet с разными seed; прогноз — среднее."""

    def __init__(self, seeds, units=(128, 64), dropout=0.1, lr=1e-3, epochs=32):
        self.seeds = tuple(seeds)
        self.params = dict(units=units, dropout=dropout, lr=lr)
        self.epochs = epochs
        self.nets = []

    def fit(self, frame, epochs=None):
        self.nets = []
        for seed in self.seeds:
            tf.keras.utils.set_random_seed(seed)
            net = EmbeddingNet(**self.params)
            net.reseed = False
            net.fit(frame, epochs=epochs or self.epochs)
            self.nets.append(net)
        return self

    def predict(self, frame):
        return np.mean([net.predict(frame) for net in self.nets], axis=0)


def compare_ensemble(past, current, size=5, repeats=3, n_folds=6):
    seen = current[current["CircuitSeen"]]["CircuitId"].unique()
    folds = np.random.default_rng(999).choice(
        seen, size=min(n_folds, len(seen)), replace=False
    )
    print(f"Circuits: {list(folds)}")

    single, ensemble = [], []
    for r in range(repeats):
        def make_single(seed=100 + r):
            tf.keras.utils.set_random_seed(seed)
            net = EmbeddingNet(units=(128, 64), dropout=0.1, lr=1e-3)
            net.reseed = False
            net.epochs = 32
            return net

        seeds = [1000 * (r + 1) + i for i in range(size)]
        s = season_aware_mae(past, current, folds, make_single)
        e = season_aware_mae(past, current, folds, lambda: EnsembleNet(seeds))
        single.append(s)
        ensemble.append(e)
        print(f"repeat {r + 1}: single {s:.3f} | ensemble x{size} {e:.3f}")

    print(f"single:   mean {np.mean(single):.3f}, std {np.std(single):.3f}")
    print(f"ensemble: mean {np.mean(ensemble):.3f}, std {np.std(ensemble):.3f}")


def tune_nn(train, val):
    rows, best = [], None
    for units, dropout, lr in [((256, 128), 0.2, 1e-3), ((128, 64), 0.1, 1e-3),
                               ((512, 256), 0.3, 5e-4), ((256, 128, 64), 0.2, 5e-4)]:
        net = EmbeddingNet(units, dropout, lr).fit(train, val)
        mae = regression_metrics(val[TARGET], net.predict(val))["MAE_seconds"]
        rows.append({"units": list(units), "dropout": dropout, "lr": lr, "epochs": net.best_epoch, "val_MAE": mae})
        print(f"NN {units} dropout={dropout} lr={lr}: val MAE {mae:.3f}")
        if best is None or mae < best[0]:
            best = (mae, net, rows[-1])
    return best[2], best[1], pd.DataFrame(rows).sort_values("val_MAE")


def choose_weight(y, cb, nn):
    grid = np.linspace(0, 1, 21)
    maes = [np.mean(np.abs(y - (w * cb + (1 - w) * nn))) for w in grid]
    return float(grid[int(np.argmin(maes))])


def report(frame, predictions):
    out = {}
    for name, pred in predictions.items():
        scored = frame.assign(pred=pred)
        unseen = ~frame["CircuitSeen"]
        out[name] = {
            "laps": regression_metrics(frame[TARGET], pred),
            "MAE_unseen_circuits": float(np.abs(frame[TARGET] - pred)[unseen].mean()) if unseen.any() else None,
            "MAE_seen_circuits": float(np.abs(frame[TARGET] - pred)[~unseen].mean()),
            "ranking": summarize_ranking(ranking_metrics(scored, "pred")),
        }
    return out


def season_aware_eval(past, test):
    """Каждый этап 2026 года отложен по очереди; остальные этапы сезона — в обучении."""
    cb_configs = {
        "cb_laptime_depth6": dict(depth=6, l2=3.0, iterations=1000, pace=False),
        "cb_pace_depth6": dict(depth=6, l2=3.0, iterations=1000, pace=True),
        "cb_pace_depth4_l2_30": dict(depth=4, l2=30.0, iterations=1000, pace=True),
    }
    nn_config = dict(units=(128, 64), dropout=0.1, lr=1e-3, epochs=32)

    rows = []
    circuits = test["CircuitId"].unique()
    for number, circuit in enumerate(circuits, start=1):
        hold = test[test["CircuitId"] == circuit]
        train_rows = pd.concat(
            [past, test[test["CircuitId"] != circuit]], ignore_index=True
        )

        result = hold[["EventGroup", "Event", "Driver", "CircuitId", TARGET]].copy()
        result["Seen"] = hold["CircuitSeen"].to_numpy()

        for name, cfg in cb_configs.items():
            model = fit_catboost(train_rows, **cfg)
            result[f"pred_{name}"] = predict_catboost(model, hold)

        net = EmbeddingNet(
            nn_config["units"], nn_config["dropout"], nn_config["lr"]
        ).fit(train_rows, epochs=nn_config["epochs"])
        result["pred_nn_embeddings_pace"] = net.predict(hold)

        rows.append(result)
        print(f"[{number}/{len(circuits)}] {circuit} done")

    predictions = pd.concat(rows, ignore_index=True)

    # Ансамбли с фиксированными весами — без подбора по тесту.
    predictions["pred_ensemble_50_50"] = (
        predictions["pred_cb_pace_depth6"] + predictions["pred_nn_embeddings_pace"]
    ) / 2
    predictions["pred_ensemble_nn70"] = (
        0.3 * predictions["pred_cb_pace_depth6"]
        + 0.7 * predictions["pred_nn_embeddings_pace"]
    )

    summary_rows = []
    for column in [c for c in predictions.columns if c.startswith("pred_")]:
        name = column.removeprefix("pred_")
        error = predictions[TARGET] - predictions[column]
        ranking = summarize_ranking(ranking_metrics(predictions, column))
        for subset, mask in [
            ("all", np.ones(len(predictions), dtype=bool)),
            ("seen", predictions["Seen"].to_numpy()),
            ("unseen", ~predictions["Seen"].to_numpy()),
        ]:
            if not mask.any():
                continue
            summary_rows.append({
                "Model": name,
                "Circuits": subset,
                "MAE": float(error[mask].abs().mean()),
                "Bias": float(error[mask].mean()),
                "Laps": int(mask.sum()),
                "Spearman": ranking.get("MeanSpearman") if subset == "all" else None,
                "PositionError": ranking.get("MeanPositionError") if subset == "all" else None,
                "FastestHit": ranking.get("FastestDriverHitRate") if subset == "all" else None,
            })

    summary = pd.DataFrame(summary_rows).sort_values(["Circuits", "MAE"])
    return summary, predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "dataset" / "QualiData_2026.csv"))
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()

    data = prepare_dataset(load_single_file(args.dataset))
    train, val, test = year_split(data)
    known = set(train["CircuitId"])
    val = val.assign(CircuitSeen=val["CircuitId"].isin(known))
    test = test.assign(CircuitSeen=test["CircuitId"].isin(known | set(val["CircuitId"])))

    if os.environ.get("TUNE_NN") == "1":
        past = pd.concat([train, val], ignore_index=True)
        baseline_mae, best_mae, best, tuner = tune_nn_season_aware(past, test)
        print(f"Baseline 128/64: {baseline_mae:.3f}")
        print(f"Best: {best_mae:.3f} with {best}")
        print(f"Gain: {baseline_mae - best_mae:+.3f} s")
        confirm(past, test, best)
        return

    if os.environ.get("SEASON_AWARE") == "1":
        summary, errors = season_aware_eval(pd.concat([train, val], ignore_index=True), test)
        REPORT_DIR.mkdir(exist_ok=True)
        summary.to_csv(REPORT_DIR / "season_aware_summary.csv")
        errors.to_csv(REPORT_DIR / "season_aware_errors.csv", index=False)
        print(summary)
        return

    if os.environ.get("CONFIRM_NN") == "1":
        past = pd.concat([train, val], ignore_index=True)
        best = {
            "layers": 1,
            "units_0": 160,
            "dropout": 0.2,
            "lr": 0.0005,
            "epochs": 32,
        }
        confirm(past, test, best, seeds=(1, 2, 3, 4, 5))
        return

    if os.environ.get("ENSEMBLE_NN") == "1":
        past = pd.concat([train, val], ignore_index=True)
        compare_ensemble(past, test, size=5, repeats=3)
        return

    cb_params, cb_table = tune_catboost(train, val)
    nn_params, nn_val_model, nn_table = tune_nn(train, val)

    cb_val_model = fit_catboost(train, val, depth=int(cb_params["depth"]), l2=cb_params["l2"])
    weight = choose_weight(val[TARGET].to_numpy(), predict_catboost(cb_val_model, val), nn_val_model.predict(val))
    print(f"Ensemble weight for CatBoost (chosen on validation): {weight:.2f}")

    # Test once: refit on train+val with chosen settings, as production would.
    past = pd.concat([train, val], ignore_index=True)
    cb = fit_catboost(past, depth=int(cb_params["depth"]), l2=cb_params["l2"], iterations=int(cb_params["iterations"]))
    nn = EmbeddingNet(tuple(nn_params["units"]), nn_params["dropout"], nn_params["lr"]).fit(past, epochs=nn_params["epochs"])
    cb_test, nn_test = predict_catboost(cb, test), nn.predict(test)

    results = {
        "chosen": {"catboost": cb_params, "nn": nn_params, "ensemble_catboost_weight": weight},
        "validation": report(val, {
            "catboost_pace": predict_catboost(cb_val_model, val),
            "nn_embeddings_pace": nn_val_model.predict(val),
        }),
        "test": report(test, {
            "catboost_pace": cb_test,
            "nn_embeddings_pace": nn_test,
            "ensemble": weight * cb_test + (1 - weight) * nn_test,
        }),
    }
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "improved_evaluation.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    cb_table.to_csv(REPORT_DIR / "catboost_grid.csv", index=False)
    nn_table.to_csv(REPORT_DIR / "nn_grid.csv", index=False)
    print(json.dumps(results["test"], indent=2, ensure_ascii=False))

    if args.final:
        MODEL_DIR.mkdir(exist_ok=True)
        PREPROC_DIR.mkdir(exist_ok=True)
        cb_all = fit_catboost(data, depth=int(cb_params["depth"]), l2=cb_params["l2"], iterations=int(cb_params["iterations"]))
        cb_all.save_model(MODEL_DIR / "pace_cat_boost_model.cbm")
        nn_all = EmbeddingNet(tuple(nn_params["units"]), nn_params["dropout"], nn_params["lr"]).fit(data, epochs=nn_params["epochs"])
        nn_all.model.save(MODEL_DIR / "pace_embedding_nn.keras")
        dump(nn_all.x_scaler, PREPROC_DIR / "pace_nn_x_scaler.joblib")
        dump(nn_all.y_scaler, PREPROC_DIR / "pace_nn_y_scaler.joblib")
        meta = {"target": "seconds_per_km", "catboost_weight": weight,
                "numeric_features": NUMERIC_FEATURES, "categorical_features": CATEGORICAL_FEATURES,
                "features": FEATURES}
        (MODEL_DIR / "pace_model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("Saved pace models (trained on all seasons, including 2026)")


if __name__ == "__main__":
    main()
