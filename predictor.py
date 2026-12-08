import numpy as np
from pathlib import Path
import pandas as pd
from joblib import load
import tensorflow as tf
from fastf1.ergast import Ergast
from typing import Optional, Tuple

from catboost import CatBoostRegressor
from firebase_admin import db

import os
import json
from types import SimpleNamespace

pd.set_option('display.max_rows', 500)
pd.set_option('display.max_columns', 500)
pd.set_option('display.width', 1000)


ROOT = Path(__file__).resolve().parent
PREPROC_DIR = ROOT / "preprocessors"
MODEL_DIR = ROOT / "models"
ERGAST_DIR = ROOT / "data"

pd.set_option('display.max_rows', 500)
pd.set_option('display.max_columns', 500)
pd.set_option('display.width', 1000)






def time_to_seconds(seconds):
    if pd.isna(seconds):
        return np.nan

    minutes = int(seconds // 60)
    remaining_seconds = seconds % 60

    return f"{minutes}:{remaining_seconds:06.3f}"


class ModelsCache:
    def __init__(self) -> None:
        self.meta = None
        self.nn_model = None
        self.nn_x_scaler = None
        self.nn_y_scaler = None
        self.cb_model = None
        self.tt_model = None
        self._loaded = False

    def load_all(self) -> None:
        if self._loaded:
            return

        self.meta = json.loads((MODEL_DIR / "hybrid_meta.json").read_text(encoding="utf-8"))
        self.nn_model = tf.keras.models.load_model(MODEL_DIR / "hybrid_nn.keras", compile=False)
        self.nn_x_scaler = load(PREPROC_DIR / "hybrid_nn_x_scaler.joblib")
        self.nn_y_scaler = load(PREPROC_DIR / "hybrid_nn_y_scaler.joblib")
        self.cb_model = CatBoostRegressor().load_model(MODEL_DIR / "hybrid_cb_laptime.cbm")
        self.tt_model = CatBoostRegressor().load_model(MODEL_DIR / "hybrid_tracktemp.cbm")

        self._loaded = True


models_cache = ModelsCache()


def predict_track_temp(
    year, air_temp, humidity, pressure, rainfall,
    is_street_circuit, is_high_humidity, circuit_id, event_name,
) -> float:
    """TrackTemp from the forecast inputs (CatBoost with native categories)."""
    frame = pd.DataFrame({
        "Year": [year],
        "AirTemp": [float(air_temp)],
        "Humidity": [float(humidity)],
        "Pressure": [float(pressure)],
        "Rainfall": [int(rainfall)],
        "IsStreetCircuit": [int(is_street_circuit)],
        "IsHighHumidity": [int(is_high_humidity)],
        "CircuitId": [str(circuit_id)],
        "Event": [str(event_name)],
    })[models_cache.meta["tracktemp_features"]]
    return round(float(models_cache.tt_model.predict(frame)[0]), 1)


def _model_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    meta = models_cache.meta
    x = frame[meta["features"]].copy()
    for column in ("Rainfall", "IsStreetCircuit", "IsHighHumidity"):
        x[column] = x[column].astype(int)
    for column in meta["numeric_features"]:
        x[column] = pd.to_numeric(x[column], errors="raise").astype(float)
    for column in meta["categorical_features"]:
        x[column] = x[column].astype(str)
    if x.isna().any().any():
        missing = x.columns[x.isna().any()].tolist()
        raise ValueError(f"Missing prediction inputs: {missing}")
    return x


def _nn_predict(x: pd.DataFrame) -> np.ndarray:
    meta = models_cache.meta
    inputs = {
        "numeric": tf.constant(
            models_cache.nn_x_scaler.transform(x[meta["numeric_features"]]).astype("float32")
        )
    }
    for column in meta["categorical_features"]:
        values = x[column].tolist()
        inputs[column] = tf.constant(values, dtype=tf.string, shape=(len(values), 1))
    scaled = models_cache.nn_model.predict(inputs, verbose=0)
    pace = models_cache.nn_y_scaler.inverse_transform(scaled).ravel()
    return pace * x["CircuitLength"].to_numpy(dtype=float)


def predict_lap_times(frame: pd.DataFrame) -> np.ndarray:
    """Hybrid: session level from the NN, driver differences from CatBoost.

    frame must contain all drivers of one qualifying phase.
    """
    x = _model_inputs(frame)
    nn = _nn_predict(x)
    cb = np.asarray(models_cache.cb_model.predict(x), dtype=float)
    return nn.mean() + (cb - cb.mean())


def apply_phase_weather(frame, event_name, track_temp, air_temp):
    frame = frame.copy()
    frame["Event"] = event_name
    frame["TrackTemp"] = track_temp
    frame["TrackAirDiff"] = round(track_temp - air_temp, 2)
    return frame



def get_prediction(
        year: int,
        air_temp: float,
        pressure: float,
        humidity: float,
        rainfall: int,
        event: str,
        gp_round: int,
        df: pd.DataFrame,
        circuit_corners: int,
        circuit_length: float,
        is_street_circuit: bool,
        circuit_id: str, ) -> pd.DataFrame:
    """
    Прогнозирует результаты квалификации (Q1, Q2, Q3).
    """
    ergast = Ergast(result_type="pandas", auto_cast=True)
    models_cache.load_all()

    current_season_quali = None
    if year > 2024:
        # current_season_quali = old_get_current_season_quali(ergast, year, gp_round)
        current_season_quali = get_current_season_quali(year, gp_round)

    driver = get_driver_standings(ergast, year, gp_round)
    constructor = get_constructor_standings(ergast, year, gp_round)

    # add_season_stats uses event.laps only to find a teammate when a driver has
    # no team in the standings; before the session we pass the roster instead.
    roster = SimpleNamespace(laps=df[["Driver", "Team"]].copy())

    df = add_season_stats(
        df,
        driver,
        constructor,
        gp_round,
        year,
        current_season_quali,
        roster,
        ergast,
    )

    first_event_name = event + "1"

    df["Year"] = year
    df["IsStreetCircuit"] = is_street_circuit
    df["F1Era"] = f1_era(year)
    df["CircuitCorners"] = circuit_corners
    df["CircuitLength"] = circuit_length
    df["Event"] = first_event_name
    df["CircuitId"] = circuit_id

    # Forecast weather is used for every phase; only TrackTemp is predicted.
    is_high_humidity = 1 if humidity > 70.0 else 0
    rainfall = int(rainfall)

    def phase_track_temp(event_name):
        return predict_track_temp(
            year, air_temp, humidity, pressure, rainfall,
            is_street_circuit, is_high_humidity, circuit_id, event_name,
        )

    df["AirTemp"] = air_temp
    df["Humidity"] = humidity
    df["Pressure"] = pressure
    df["Rainfall"] = rainfall
    df["IsHighHumidity"] = is_high_humidity

    df["DriverQualiPace"] = None
    df["DriverSeasons"] = None
    df["TeamPointsContribution"] = None
    df["CarEngine"] = None

    drivers_season_df = get_driver_seasons(season=year)
    engine_season_df = get_engine_seasons(season=year)

    for i, row in df.iterrows():
        driver_avg_quali = row["DriverAvgQualiPos"]
        team_avg_quali = row["TeamAvgQualiPos"]
        driver_code = row["Driver"]
        driver_points = row["DriverPoints"]
        team_points = row["TeamPoints"]
        team_name = row["Team"]

        if driver_avg_quali != 0.0:
            driver_quali_pace = round((team_avg_quali - driver_avg_quali), 2)
        else:
            driver_quali_pace = 0.0

        if team_points != 0.0:
            team_points_contribution = round((driver_points / team_points), 2)
        else:
            team_points_contribution = 0.5

        df.at[i, "TeamPointsContribution"] = team_points_contribution
        df.at[i, "DriverQualiPace"] = driver_quali_pace

        seasons_count = drivers_season_df[
            drivers_season_df["driverCode"] == driver_code
            ]["seasonsCount"].values

        car_engine = engine_season_df[
            engine_season_df["teamName"] == team_name
            ]["engine"].values

        if car_engine.size != 0:
            df.at[i, "CarEngine"] = car_engine.item()
        else:
            df.at[i, "CarEngine"] = None

        if seasons_count.size != 0:
            df.at[i, "DriverSeasons"] = seasons_count.item()
        else:
            k = year - 1
            while k > 2017:
                prev_drivers_season_df = get_driver_seasons(season=k)
                new_seasons_count = prev_drivers_season_df[
                    prev_drivers_season_df["driverCode"] == driver_code
                    ]["seasonsCount"].values
                if new_seasons_count.size != 0:
                    df.at[i, "DriverSeasons"] = new_seasons_count.item()
                    break
                k -= 1
                if k == 2017:
                    df.at[i, "DriverSeasons"] = 0.0

    q2_size = 16 if year == 2026 else 15
    q3_size = 10

    # Q1
    track_temp_q1 = phase_track_temp(first_event_name)
    df = apply_phase_weather(df, first_event_name, track_temp_q1, air_temp)
    df[first_event_name] = predict_lap_times(df)

    # Q2
    second_event_name = event + "2"
    track_temp_q2 = phase_track_temp(second_event_name)
    Q2_df = apply_phase_weather(
        df.sort_values(by=first_event_name).head(q2_size),
        second_event_name, track_temp_q2, air_temp,
    )
    Q2_df[second_event_name] = predict_lap_times(Q2_df)
    Q2_results = Q2_df.sort_values(by=second_event_name)[["Driver", second_event_name]]
    Q2_results = Q2_results.reset_index(drop=True)

    # Q3
    third_event_name = event + "3"
    track_temp_q3 = phase_track_temp(third_event_name)
    Q3_df = apply_phase_weather(
        Q2_df.sort_values(by=second_event_name).head(q3_size),
        third_event_name, track_temp_q3, air_temp,
    )
    Q3_df[third_event_name] = predict_lap_times(Q3_df)
    Q3_result = Q3_df.sort_values(by=third_event_name)[["Driver", third_event_name]]
    Q3_result = Q3_result.reset_index(drop=True)

    # Результаты
    df[second_event_name] = None
    df[third_event_name] = None

    for i, row in df.iterrows():
        driver_code = row["Driver"]
        Q2_time = Q2_results[Q2_results["Driver"] == driver_code][second_event_name].values
        Q3_time = Q3_result[Q3_result["Driver"] == driver_code][third_event_name].values

        Q2_time = Q2_time.item() if len(Q2_time) else np.nan
        Q3_time = Q3_time.item() if len(Q3_time) else np.nan

        df.at[i, second_event_name] = Q2_time
        df.at[i, third_event_name] = Q3_time

    Q3_group = df[df[third_event_name].notna()].sort_values(by=third_event_name)
    Q2_group = df[
        (df[third_event_name].isna()) & (df[second_event_name].notna())
        ].sort_values(by=second_event_name)
    Q1_group = df[
        (df[third_event_name].isna()) & (df[second_event_name].isna())
        ].sort_values(by=first_event_name)

    sorted_Q_df = pd.concat([Q3_group, Q2_group, Q1_group]).reset_index(drop=True)

    for col in [first_event_name, second_event_name, third_event_name]:
        sorted_Q_df[col] = sorted_Q_df[col].apply(time_to_seconds)

    Q_result = sorted_Q_df[
        ["Driver", "Team", first_event_name, second_event_name, third_event_name]
    ]

    return Q_result


def f1_era(season: int) -> str:
    if 2017 <= season <= 2021:
        return 'WideAero'
    elif 2022 <= season <= 2025:
        return 'GroundEffect'
    elif 2026 <= season:
        return 'ActiveAero'
    else:
        return 'GroundEffect'


def get_driver_seasons(season: int) -> pd.DataFrame:
    data_by_year = {
        2018: {
            "driverCode": [
                "ALO",
                "BOT",
                "ERI",
                "GAS",
                "GRO",
                "HAM",
                "HAR",
                "HUL",
                "LEC",
                "MAG",
                "OCO",
                "PER",
                "RAI",
                "RIC",
                "SAI",
                "SIR",
                "STR",
                "VAN",
                "VER",
                "VET",
            ],
            "seasonsCount": [
                16,
                5,
                4,
                1,
                7,
                11,
                1,
                7,
                0,
                3,
                2,
                7,
                15,
                7,
                3,
                0,
                1,
                1,
                3,
                11,
            ],
        },
        2019: {
            "driverCode": [
                "HAM",
                "BOT",
                "VER",
                "LEC",
                "VET",
                "SAI",
                "GAS",
                "ALB",
                "RIC",
                "PER",
                "NOR",
                "RAI",
                "KVY",
                "HUL",
                "STR",
                "MAG",
                "GIO",
                "GRO",
                "KUB",
                "RUS",
            ],
            "seasonsCount": [
                12,
                6,
                4,
                1,
                12,
                4,
                2,
                0,
                8,
                8,
                0,
                16,
                4,
                8,
                2,
                4,
                1,
                8,
                5,
                0,
            ],
        },
        2020: {
            "driverCode": [
                "HAM",
                "BOT",
                "VER",
                "PER",
                "RIC",
                "SAI",
                "ALB",
                "LEC",
                "NOR",
                "GAS",
                "STR",
                "OCO",
                "VET",
                "KVY",
                "HUL",
                "RAI",
                "GIO",
                "RUS",
                "GRO",
                "MAG",
                "LAT",
                "AIT",
                "FIT",
            ],
            "seasonsCount": [
                13,
                7,
                5,
                9,
                9,
                5,
                1,
                2,
                1,
                3,
                3,
                4,
                13,
                5,
                9,
                17,
                2,
                1,
                9,
                5,
                0,
                0,
                0,
            ],
        },
        2021: {
            "driverCode": [
                "VER",
                "HAM",
                "BOT",
                "PER",
                "SAI",
                "NOR",
                "LEC",
                "RIC",
                "GAS",
                "ALO",
                "OCO",
                "VET",
                "STR",
                "TSU",
                "RUS",
                "RAI",
                "LAT",
                "GIO",
                "MSC",
                "KUB",
                "MAZ",
            ],
            "seasonsCount": [
                6,
                14,
                8,
                10,
                6,
                2,
                3,
                10,
                4,
                17,
                5,
                14,
                4,
                0,
                2,
                18,
                1,
                3,
                0,
                7,
                0,
            ],
        },
        2022: {
            "driverCode": [
                "VER",
                "LEC",
                "PER",
                "RUS",
                "SAI",
                "HAM",
                "NOR",
                "OCO",
                "ALO",
                "BOT",
                "RIC",
                "VET",
                "MAG",
                "GAS",
                "STR",
                "MSC",
                "TSU",
                "ZHO",
                "ALB",
                "LAT",
                "DEV",
                "HUL",
            ],
            "seasonsCount": [
                7,
                4,
                11,
                3,
                7,
                15,
                3,
                6,
                18,
                9,
                11,
                15,
                7,
                5,
                5,
                1,
                1,
                0,
                2,
                2,
                0,
                10,
            ],
        },
        2023: {
            "driverCode": [
                "VER",
                "PER",
                "HAM",
                "ALO",
                "LEC",
                "NOR",
                "SAI",
                "RUS",
                "PIA",
                "STR",
                "GAS",
                "OCO",
                "ALB",
                "TSU",
                "BOT",
                "HUL",
                "RIC",
                "ZHO",
                "MAG",
                "LAW",
                "SAR",
                "DEV",
            ],
            "seasonsCount": [
                8,
                12,
                16,
                19,
                5,
                4,
                8,
                4,
                0,
                6,
                6,
                7,
                4,
                2,
                10,
                10,
                12,
                1,
                8,
                0,
                0,
                0,
            ],
        },
        2024: {
            "driverCode": [
                "VER",
                "NOR",
                "LEC",
                "PIA",
                "SAI",
                "RUS",
                "HAM",
                "PER",
                "ALO",
                "GAS",
                "HUL",
                "TSU",
                "STR",
                "OCO",
                "MAG",
                "ALB",
                "RIC",
                "BEA",
                "COL",
                "ZHO",
                "LAW",
                "BOT",
                "SAR",
                "DOO",
            ],
            "seasonsCount": [
                9,
                5,
                6,
                1,
                9,
                5,
                17,
                13,
                20,
                7,
                13,
                3,
                7,
                8,
                9,
                4,
                13,
                0,
                0,
                2,
                1,
                11,
                1,
                0,
            ],
        },
        2025: {
            "driverCode": [
                "PIA",
                "NOR",
                "VER",
                "RUS",
                "LEC",
                "ANT",
                "HAM",
                "ALB",
                "OCO",
                "STR",
                "HUL",
                "GAS",
                "BEA",
                "HAD",
                "SAI",
                "TSU",
                "ALO",
                "LAW",
                "DOO",
                "BOR",
            ],
            "seasonsCount": [
                2,
                6,
                10,
                6,
                7,
                5,
                18,
                6,
                9,
                8,
                12,
                8,
                1,
                1,
                10,
                4,
                21,
                1,
                0,
                0,
            ],
        },
        2026: {
            "driverCode": [
                "PIA",
                "NOR",
                "VER",
                "RUS",
                "LEC",
                "ANT",
                "HAM",
                "ALB",
                "OCO",
                "STR",
                "HUL",
                "GAS",
                "BEA",
                "HAD",
                "SAI",
                "ALO",
                "LAW",
                "BOR",
                "LIN",
                "BOT",
                "PER",
                "COL",
            ],
            "seasonsCount": [
                3,
                8,
                11,
                7,
                8,
                1,
                19,
                6,
                10,
                9,
                15,
                9,
                1,
                1,
                11,
                22,
                2,
                1,
                0,
                12,
                13,
                2,
            ],
        },
    }

    data = data_by_year.get(season, {"driverCode": [], "seasonsCount": []})
    return pd.DataFrame(data)


def get_engine_seasons(season: int) -> pd.DataFrame:
    """
    Возвращает DataFrame с двигателями команд по сезону.
    """
    data_by_year = {
        2018: {
            "teamName": [
                "Mercedes",
                "Ferrari",
                "Red Bull Racing",
                "Renault",
                "Haas F1 Team",
                "McLaren",
                "Force India",
                "Racing Point",
                "Toro Rosso",
                "Sauber",
                "Williams",
            ],
            "engine": [
                "Mercedes",
                "Ferrari",
                "Renault",
                "Renault",
                "Ferrari",
                "Renault",
                "Mercedes",
                "Mercedes",
                "Honda",
                "Ferrari",
                "Mercedes",
            ],
        },
        2019: {
            "teamName": [
                "Mercedes",
                "Ferrari",
                "Red Bull Racing",
                "Renault",
                "Haas F1 Team",
                "McLaren",
                "Racing Point",
                "Toro Rosso",
                "Alfa Romeo Racing",
                "Williams",
            ],
            "engine": [
                "Mercedes",
                "Ferrari",
                "Honda",
                "Renault",
                "Ferrari",
                "Renault",
                "Mercedes",
                "Honda",
                "Ferrari",
                "Mercedes",
            ],
        },
        2020: {
            "teamName": [
                "Mercedes",
                "Ferrari",
                "Red Bull Racing",
                "Renault",
                "Haas F1 Team",
                "McLaren",
                "Racing Point",
                "AlphaTauri",
                "Alfa Romeo Racing",
                "Williams",
            ],
            "engine": [
                "Mercedes",
                "Ferrari",
                "Honda",
                "Renault",
                "Ferrari",
                "Renault",
                "Mercedes",
                "Honda",
                "Ferrari",
                "Mercedes",
            ],
        },
        2021: {
            "teamName": [
                "Mercedes",
                "Ferrari",
                "Red Bull Racing",
                "Alpine",
                "Haas F1 Team",
                "McLaren",
                "Aston Martin",
                "AlphaTauri",
                "Alfa Romeo Racing",
                "Williams",
            ],
            "engine": [
                "Mercedes",
                "Ferrari",
                "Honda",
                "Renault",
                "Ferrari",
                "Mercedes",
                "Mercedes",
                "Honda",
                "Ferrari",
                "Mercedes",
            ],
        },
        2022: {
            "teamName": [
                "Mercedes",
                "Ferrari",
                "Red Bull Racing",
                "Alpine",
                "Haas F1 Team",
                "McLaren",
                "Aston Martin",
                "AlphaTauri",
                "Alfa Romeo",
                "Williams",
            ],
            "engine": [
                "Mercedes",
                "Ferrari",
                "Honda RBPT",
                "Renault",
                "Ferrari",
                "Mercedes",
                "Mercedes",
                "Honda RBPT",
                "Ferrari",
                "Mercedes",
            ],
        },
        2023: {
            "teamName": [
                "Mercedes",
                "Ferrari",
                "Red Bull Racing",
                "Alpine",
                "Haas F1 Team",
                "McLaren",
                "Aston Martin",
                "AlphaTauri",
                "Alfa Romeo",
                "Williams",
            ],
            "engine": [
                "Mercedes",
                "Ferrari",
                "Honda RBPT",
                "Renault",
                "Ferrari",
                "Mercedes",
                "Mercedes",
                "Honda RBPT",
                "Ferrari",
                "Mercedes",
            ],
        },
        2024: {
            "teamName": [
                "Mercedes",
                "Ferrari",
                "Red Bull Racing",
                "Alpine",
                "Haas F1 Team",
                "McLaren",
                "Aston Martin",
                "RB",
                "Kick Sauber",
                "Williams",
            ],
            "engine": [
                "Mercedes",
                "Ferrari",
                "Honda RBPT",
                "Renault",
                "Ferrari",
                "Mercedes",
                "Mercedes",
                "Honda RBPT",
                "Ferrari",
                "Mercedes",
            ],
        },
        2025: {
            "teamName": [
                "Mercedes",
                "Ferrari",
                "Red Bull Racing",
                "Alpine",
                "Haas F1 Team",
                "McLaren",
                "Aston Martin",
                "Racing Bulls",
                "Kick Sauber",
                "Williams",
            ],
            "engine": [
                "Mercedes",
                "Ferrari",
                "Honda RBPT",
                "Renault",
                "Ferrari",
                "Mercedes",
                "Mercedes",
                "Honda RBPT",
                "Ferrari",
                "Mercedes",
            ],
        },
        2026: {
            "teamName": [
                "Mercedes",
                "Ferrari",
                "Red Bull Racing",
                "Alpine",
                "Haas F1 Team",
                "McLaren",
                "Aston Martin",
                "Racing Bulls",
                "Audi",
                "Williams",
                "Cadillac",
            ],
            "engine": [
                "Mercedes",
                "Ferrari",
                "Ford RBPT",
                "Mercedes",
                "Ferrari",
                "Mercedes",
                "Honda",
                "Ford RBPT",
                "Audi",
                "Mercedes",
                "Ferrari",
            ],
        },
    }

    data = data_by_year.get(season, {"teamName": [], "engine": []})
    return pd.DataFrame(data)


def get_driver_standings(ergast: Ergast, season: int, race_round: int) -> pd.DataFrame:
    if race_round > 1:
        standings = ergast.get_driver_standings(season=season, round=race_round - 1)
    else:
        standings = ergast.get_driver_standings(season=season - 1)

    driver = standings.content[0]
    driver = driver[["driverCode", "points", "wins", "constructorIds", "driverId"]]
    driver.columns = ["Driver", "Points", "Wins", "TeamId", "DriverId"]

    for i, row in driver.iterrows():
        driver.at[i, "TeamId"] = row["TeamId"][-1]

    return driver


def get_constructor_standings(ergast: Ergast, season: int, race_round: int) -> pd.DataFrame:
    if race_round > 1:
        standings = ergast.get_constructor_standings(
            season=season, round=race_round - 1
        )
    else:
        standings = ergast.get_constructor_standings(season=season - 1)

    constructor = standings.content[0]
    constructor = constructor[["constructorId", "points", "wins"]]
    constructor.columns = ["Constructor", "Points", "Wins"]

    return constructor


def old_get_current_season_quali(ergast: Ergast, year: int, race_round: int) -> pd.DataFrame:
    new_round = race_round - 1
    quali_df = pd.DataFrame(columns=["driverCode", "constructorId", "position"])

    while new_round > 0:
        quali_res = ergast.get_qualifying_results(
            season=year, round=new_round, result_type="pandas"
        ).content[0]

        results = pd.DataFrame(columns=["driverCode", "constructorId", "position"])
        results["driverCode"] = quali_res["driverCode"]
        results["constructorId"] = quali_res["constructorId"]
        results["position"] = quali_res["position"]

        quali_df = pd.concat([quali_df, results])
        new_round -= 1

    quali_df = quali_df.reset_index(drop=True)
    return quali_df


def get_current_season_quali(year: int, race_round: int) -> pd.DataFrame:
    quali_df = pd.DataFrame(
        columns=["driverCode", "constructorId", "position"]
    )

    new_round = race_round - 1

    while new_round > 0:
        snapshot = (
            db.reference(f"qualifying/{year}/{new_round}/results")
            .get()
        )

        if snapshot:
            results = pd.DataFrame(
                [
                    {
                        "driverCode": driver.get("driverCode"),
                        "constructorId": driver.get("constructorId"),
                        "position": driver.get("position"),
                    }
                    for driver in snapshot.values()
                ],
                columns=["driverCode", "constructorId", "position"],
            )

            quali_df = pd.concat([quali_df, results], ignore_index=True)

        new_round -= 1

    return quali_df.reset_index(drop=True)


def add_season_stats(df: pd.DataFrame,
                     driver: pd.DataFrame,
                     constructor: pd.DataFrame,
                     race_round: int,
                     year: int,
                     current_season_qualis: Optional[pd.DataFrame],
                     event,
                     ergast: Ergast,
                     ) -> pd.DataFrame:

    drivers_df = load_single_file(ERGAST_DIR / "drivers.csv")
    qualifying_df = load_single_file(ERGAST_DIR / "qualifying.csv")
    races_df = load_single_file(ERGAST_DIR / "races.csv")
    constructors_df = load_single_file(ERGAST_DIR / "constructors.csv")

    prev_constructor_standings = get_constructor_standings(
        ergast,
        year,
        1,
    )

    df["DriverPoints"] = 0.0
    df["TeamPoints"] = 0.0
    df["DriverAvgQualiPos"] = 0.0
    df["TeamAvgQualiPos"] = 0.0

    for i, row in df.iterrows():
        driver_code = row["Driver"]
        team_name = row["Team"]

        driver_df = driver[driver["Driver"] == driver_code]
        driver_id = driver_df["DriverId"].astype(str).values
        driver_id_df = drivers_df[
            drivers_df["driverRef"].isin(driver_id)
        ]["driverId"].values

        if race_round == 1:
            current_season = ergast.get_driver_standings(
                season=year, round=race_round
            ).content[0]
            team_id = current_season[current_season["driverCode"] == driver_code][
                "constructorIds"
            ].values[0]
            team_id = np.stack(team_id, axis=0)
        else:
            team_id = driver[driver["Driver"] == driver_code]["TeamId"].values

        if team_id.size == 0:
            if (year == 2020) and (race_round == 4) and (driver_code == "HUL"):
                driver_team = "Racing Point"
            else:
                driver_team = df[df["Driver"] == driver_code]["Team"].values[0]

            event_laps = event.laps
            other_drivers = event_laps[event_laps["Team"] == driver_team]
            other_driver_code = other_drivers[
                other_drivers["Driver"] != driver_code
            ]["Driver"].values[0]

            team_id = driver[driver["Driver"] == other_driver_code]["TeamId"].values

            if team_id.size == 0 and team_name == "Red Bull Racing":
                team_id = np.array(["red_bull"])

        team_df = constructor[
            constructor["Constructor"].isin(team_id)
        ]

        prev_team_df = prev_constructor_standings[
            prev_constructor_standings["Constructor"].isin(team_id)
        ]

        if prev_team_df.size == 0:
            prev_team_id_val = prev_team_id(year, team_id[0])
            if prev_team_id_val is not None:
                prev_team_df = prev_constructor_standings[
                    prev_constructor_standings["Constructor"] == prev_team_id_val
                ]

        if team_df.size != 0:
            df.at[i, "TeamPoints"] = float(team_df["Points"].values[0])
        else:
            prev_team_id_val = prev_team_id(year, team_id[0])
            if prev_team_id_val is not None:
                team_df = constructor[constructor["Constructor"] == prev_team_id_val]
                df.at[i, "TeamPoints"] = float(team_df["Points"].values[0])
            else:
                df.at[i, "TeamPoints"] = 0.0

        if driver_df.size != 0:
            df.at[i, "DriverPoints"] = float(driver_df["Points"].values[0])
        else:
            df.at[i, "DriverPoints"] = 0.0

        driver_quali_sum = 0.0
        team_quali_sum = 0.0
        prev_season_driver_quali_sum = 0.0
        prev_season_team_quali_sum = 0.0

        new_round = race_round - 1
        race_count_driver = race_round - 1
        race_count_team = race_round - 1

        prev_season_race_count_driver = races_df.query(
            f"year == {year - 1}"
        )["raceId"].values.size
        prev_season_race_count_team = races_df.query(
            f"year == {year - 1}"
        )["raceId"].values.size

        if race_round == 1:
            race_count_driver = races_df.query(f"year == {year - 1}")[
                "raceId"
            ].values.size
            race_count_team = races_df.query(f"year == {year - 1}")[
                "raceId"
            ].values.size

        if year < 2025:
            if race_round == 1:
                constructor_id_df = constructors_df[
                    constructors_df["constructorRef"].isin(team_df["Constructor"])
                ]["constructorId"].values

                race_id = races_df.query(f"year == {year - 1}")["raceId"].values

                for k in range(race_id.size):
                    driver_grid_pos = qualifying_df.query(
                        f"raceId == {race_id[k]} & driverId == {driver_id_df}"
                    )["position"].values

                    team_grid_pos = qualifying_df.query(
                        f"raceId == {race_id[k]} & constructorId == {constructor_id_df}"
                    )["position"].values

                    if driver_grid_pos.size == 0:
                        pos_to_sum_driver = 0.0
                        race_count_driver -= 1
                    else:
                        pos_to_sum_driver = driver_grid_pos.astype(float).sum()

                    if team_grid_pos.size == 0:
                        pos_to_sum_team = 0.0
                        race_count_team -= 1
                    else:
                        pos_to_sum_team = team_grid_pos.astype(float).sum()

                    driver_quali_sum += pos_to_sum_driver
                    team_quali_sum += pos_to_sum_team

            else:
                while new_round > 0:
                    constructor_id_df = constructors_df[
                        constructors_df["constructorRef"].isin(team_df["Constructor"])
                    ]["constructorId"].values

                    race_id = races_df.query(
                        f"year == {year} & round == {new_round}"
                    )["raceId"].values

                    driver_grid_pos = qualifying_df.query(
                        f"raceId == {race_id} & driverId == {driver_id_df}"
                    )["position"].values

                    team_grid_pos = qualifying_df.query(
                        f"raceId == {race_id} & constructorId == {constructor_id_df}"
                    )["position"].values

                    if driver_grid_pos.size == 0:
                        pos_to_sum_driver = 0.0
                        race_count_driver -= 1
                    else:
                        pos_to_sum_driver = driver_grid_pos.astype(float).item()

                    if team_grid_pos.size == 0:
                        pos_to_sum_team = 0.0
                        race_count_team -= 1
                    else:
                        pos_to_sum_team = team_grid_pos.astype(float).sum()

                    driver_quali_sum += pos_to_sum_driver
                    team_quali_sum += pos_to_sum_team
                    new_round -= 1

        else:
            if race_round != 1:
                driver_qualis = current_season_qualis.query(
                    f'driverCode == "{driver_code}"'
                )["position"].values

                driver_quali_count = driver_qualis.size

                team_qualis = current_season_qualis.loc[
                    current_season_qualis["constructorId"].isin(team_id)
                ]["position"].values
                team_quali_count = team_qualis.size

                if driver_quali_count != 0:
                    df.at[i, "DriverAvgQualiPos"] = round(driver_qualis.mean(), 2)
                else:
                    df.at[i, "DriverAvgQualiPos"] = 0.0

                if team_quali_count != 0:
                    df.at[i, "TeamAvgQualiPos"] = round(team_qualis.mean(), 2)
                else:
                    df.at[i, "TeamAvgQualiPos"] = 0.0

        if year < 2025:
            if race_count_driver != 0:
                avg_grid_driver = driver_quali_sum / race_count_driver
                df.at[i, "DriverAvgQualiPos"] = round(avg_grid_driver, 2)
            else:
                df.at[i, "DriverAvgQualiPos"] = 0.0

            if race_count_team != 0:
                avg_grid_team = team_quali_sum / (race_count_team * 2)
                df.at[i, "TeamAvgQualiPos"] = round(avg_grid_team, 2)
            else:
                df.at[i, "TeamAvgQualiPos"] = 0.0

        constructor_id_df = constructors_df[
            constructors_df["constructorRef"].isin(prev_team_df["Constructor"])
        ]["constructorId"].values
        prev_season_races_id = races_df.query(f"year == {year - 1}")["raceId"].values

        for k in range(prev_season_races_id.size):
            prev_season_driver_grid_pos = qualifying_df.query(
                f"raceId == {prev_season_races_id[k]} & driverId == {driver_id_df}"
            )["position"].values

            prev_season_team_grid_pos = qualifying_df.query(
                f"raceId == {prev_season_races_id[k]} & constructorId == {constructor_id_df}"
            )["position"].values

            if prev_season_driver_grid_pos.size == 0:
                prev_season_grid = 0.0
                prev_season_race_count_driver -= 1
            else:
                prev_season_grid = prev_season_driver_grid_pos.astype(float).sum()

            if prev_season_team_grid_pos.size == 0:
                prev_season_team_grid = 0.0
                prev_season_race_count_team -= 1
            else:
                prev_season_team_grid = prev_season_team_grid_pos.astype(float).sum()

            prev_season_driver_quali_sum += prev_season_grid
            prev_season_team_quali_sum += prev_season_team_grid

        if prev_season_race_count_driver != 0:
            prev_season_avg_grid_driver = (
                prev_season_driver_quali_sum / prev_season_race_count_driver
            )
            if (race_round == 1) and (year > 2024):
                df.at[i, "DriverAvgQualiPos"] = round(prev_season_avg_grid_driver, 2)
            elif (race_round == 1) and (year > 2024):
                df.at[i, "DriverAvgQualiPos"] = 0.0

        if prev_season_race_count_team != 0:
            prev_season_avg_grid_team = (
                prev_season_team_quali_sum / (prev_season_race_count_team * 2)
            )
            if (race_round == 1) and (year > 2024):
                df.at[i, "TeamAvgQualiPos"] = round(prev_season_avg_grid_team, 2)
            elif (race_round == 1) and (year > 2024):
                df.at[i, "TeamAvgQualiPos"] = 0.0

    return df


def load_single_file(file_path: str) -> pd.DataFrame:
    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(f"Файл не найден: {file_path}")

    encodings = ("utf-8-sig", "utf-8", "cp1251", "latin1", "windows-1252")
    separators = (",", ";", "\t")

    errors = []

    for encoding in encodings:
        for separator in separators:
            try:
                df = pd.read_csv(
                    file_path,
                    sep=separator,
                    encoding=encoding,
                    engine="python",
                    skipinitialspace=True,
                    quotechar='"',
                    on_bad_lines="warn",
                )

                if not df.empty:
                    return df

            except (UnicodeDecodeError, pd.errors.ParserError) as error:
                errors.append(f"encoding={encoding}, sep={separator!r}: {error}")
                continue

    raise RuntimeError(
        f"Не удалось прочитать файл {file_path}."
    )


def prev_team_id(season: int, team_id: str) -> Optional[str]:
    mapping = {
        (2019, "racing_point"): "force_india",
        (2020, "alphatauri"): "toro_rosso",
        (2021, "alpine"): "renault",
        (2021, "aston_martin"): "racing_point",
        (2024, "rb"): "alphatauri",
        (2024, "sauber"): "alfa",
        (2026, "audi"): "sauber",
    }
    return mapping.get((season, team_id))


def get_circuits_len() -> pd.DataFrame:
    data = {
        'Circuit': [
            'albert_park', 'shanghai', 'suzuka', 'bahrain', 'jeddah', 'miami', 'imola', 'monaco', 'catalunya',
            'villeneuve', 'red_bull_ring', 'silverstone', 'spa', 'hungaroring', 'zandvoort', 'monza', 'baku',
            'marina_bay', 'americas', 'rodriguez', 'interlagos', 'vegas', 'losail', 'yas_marina', 'madring', 'sepang'],
        'LapLength_km': [5.278, 5.451, 5.807, 5.412, 6.174, 5.412, 4.909, 3.337, 4.657, 4.361, 4.318, 5.891, 7.004,
                         4.381, 4.259, 5.793, 6.003, 4.94, 5.513, 4.304, 4.309, 6.201, 5.419, 5.281, 5.474, 5.543]
    }
    df = pd.DataFrame(data)
    return df


if __name__ == "__main__":
    year = 2026
    air_temp = 27.0
    pressure = 1018
    humidity = 35.0
    rainfall = 0
    circuit_id = "madring"

    drivers_data = {
        "Driver": [
            "PIA", "NOR", "VER", "RUS", "LEC", "ANT", "HAM", "ALB", "OCO", "STR",
            "HUL", "GAS", "BEA", "LAW", "SAI", "ALO", "TSU", "BOR", "LIN", "BOT",
            "PER", "COL",
        ]
    }

    teams_data = {
        "Team": [
            "McLaren", "McLaren", "Red Bull Racing", "Mercedes", "Ferrari", "Mercedes",
            "Ferrari", "Williams", "Haas F1 Team", "Aston Martin", "Audi", "Alpine",
            "Haas F1 Team", "Red Bull Racing", "Williams", "Aston Martin", "Racing Bulls",
            "Audi", "Racing Bulls", "Cadillac", "Cadillac", "Alpine",
        ]
    }

    df_driver = pd.DataFrame(drivers_data)
    df_teams = pd.DataFrame(teams_data)
    df = pd.concat([df_driver, df_teams], axis=1)

    print(df)
    print(
        get_prediction(
            year,
            air_temp,
            pressure,
            humidity,
            rainfall,
            "Q",
            14,
            df,
            22,
            5.416,
            True,
            circuit_id,
        )
    )
