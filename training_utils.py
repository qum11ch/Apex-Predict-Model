import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)

TARGET = "LapTime"

FEATURES = [
    "Driver", "Team", "Year", "AirTemp", "Humidity", "Pressure", "Rainfall",
    "TrackTemp", "DriverPoints", "TeamPoints", "DriverAvgQualiPos",
    "TeamAvgQualiPos", "IsStreetCircuit", "F1Era", "CircuitCorners",
    "TrackAirDiff", "IsHighHumidity", "DriverQualiPace", "DriverSeasons",
    "CircuitLength", "TeamPointsContribution", "CarEngine", "Event", "CircuitId",
]

NUMERIC_FEATURES = [
    "Rainfall", "IsStreetCircuit", "IsHighHumidity", "Year", "AirTemp",
    "Humidity", "Pressure", "TrackTemp", "DriverPoints", "TeamPoints",
    "DriverAvgQualiPos", "TeamAvgQualiPos", "CircuitCorners", "TrackAirDiff",
    "DriverQualiPace", "DriverSeasons", "CircuitLength", "TeamPointsContribution",
]

TARGET_ENCODED_FEATURES = ["Driver", "Team", "CircuitId"]
ONE_HOT_FEATURES = ["F1Era", "CarEngine", "Event"]
CATEGORICAL_FEATURES = TARGET_ENCODED_FEATURES + ONE_HOT_FEATURES
BOOLEAN_FEATURES = ["Rainfall", "IsStreetCircuit", "IsHighHumidity"]
VALID_EVENTS = {"Q1", "Q2", "Q3", "SQ1", "SQ2", "SQ3"}

_BOOL_MAP = {
    "true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0,
}


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(FEATURES + [TARGET]) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    result = df.drop_duplicates().copy()
    removed = len(df) - len(result)
    if removed:
        print(f"Removed exact duplicate rows: {removed}")

    nulls = result[FEATURES + [TARGET]].isna().sum()
    nulls = nulls[nulls > 0]
    if not nulls.empty:
        raise ValueError(f"Missing values: {nulls.to_dict()}")

    for column in BOOLEAN_FEATURES:
        normalized = result[column].astype(str).str.strip().str.lower()
        if not normalized.isin(_BOOL_MAP).all():
            raise ValueError(f"Invalid boolean values in {column}")
        result[column] = normalized.map(_BOOL_MAP).astype(int)

    for column in CATEGORICAL_FEATURES:
        result[column] = result[column].astype(str).str.strip()

    unexpected = set(result["Event"]) - VALID_EVENTS
    if unexpected:
        raise ValueError(f"Unexpected Event values: {sorted(unexpected)}")

    if (result[TARGET] <= 0).any():
        raise ValueError("LapTime must be positive")

    result["Year"] = result["Year"].astype(int)
    result["EventGroup"] = result["Year"].astype(str) + "_" + result["CircuitId"]
    result["SessionType"] = np.where(
        result["Event"].str.startswith("SQ"), "SQ", "Q"
    )
    return result.reset_index(drop=True)


def year_split(df, test_years=None, val_years=None):
    years = sorted(df["Year"].unique().tolist())
    if len(years) < 3:
        raise ValueError("Need at least three seasons for train/val/test")

    test_years = sorted(test_years or [years[-1]])
    val_years = sorted(val_years or [years[-2]])

    if set(test_years) & set(val_years):
        raise ValueError("Validation and test years overlap")
    if max(val_years) >= min(test_years):
        raise ValueError("Validation years must precede test years")

    test = df[df["Year"].isin(test_years)]
    val = df[df["Year"].isin(val_years)]
    train = df[df["Year"] < min(val_years)]

    if train.empty or val.empty or test.empty:
        raise ValueError("One split is empty")

    groups = [set(part["EventGroup"]) for part in (train, val, test)]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise RuntimeError("Event leakage between splits")

    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    return {
        "MAE_seconds": float(mean_absolute_error(y_true, y_pred)),
        "RMSE_seconds": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": float(mean_absolute_percentage_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def ranking_metrics(frame: pd.DataFrame, prediction_column: str) -> pd.DataFrame:
    rows = []
    for (event_group, event), group in frame.groupby(["EventGroup", "Event"]):
        best = group.groupby("Driver").agg(
            actual=(TARGET, "min"),
            predicted=(prediction_column, "min"),
        )
        if len(best) < 3:
            continue

        actual_rank = best["actual"].rank(method="min")
        predicted_rank = best["predicted"].rank(method="min")
        top_k = min(3, len(best))
        actual_top = set(best["actual"].nsmallest(top_k).index)
        predicted_top = set(best["predicted"].nsmallest(top_k).index)

        rows.append({
            "EventGroup": event_group,
            "Event": event,
            "Drivers": len(best),
            "Spearman": (
                float(spearmanr(best["actual"], best["predicted"])[0])
                if best["actual"].nunique() > 1 and best["predicted"].nunique() > 1
                else np.nan
            ),
            "MeanPositionError": float((actual_rank - predicted_rank).abs().mean()),
            "FastestDriverHit": bool(best["actual"].idxmin() == best["predicted"].idxmin()),
            "Top3Overlap": len(actual_top & predicted_top) / top_k,
            "BestLapMAE": float((best["actual"] - best["predicted"]).abs().mean()),
        })
    return pd.DataFrame(rows)


def summarize_ranking(ranking: pd.DataFrame) -> dict:
    if ranking.empty:
        return {}
    return {
        "Sessions": int(len(ranking)),
        "MeanSpearman": float(ranking["Spearman"].mean(skipna=True)),
        "SessionsWithoutSpearman": int(ranking["Spearman"].isna().sum()),
        "MeanPositionError": float(ranking["MeanPositionError"].mean()),
        "FastestDriverHitRate": float(ranking["FastestDriverHit"].mean()),
        "MeanTop3Overlap": float(ranking["Top3Overlap"].mean()),
        "BestLapMAE_seconds": float(ranking["BestLapMAE"].mean()),
    }


def per_event_mae(frame: pd.DataFrame, prediction_column: str) -> pd.DataFrame:
    errors = (frame[TARGET] - frame[prediction_column]).abs()
    return (
        frame.assign(AbsError=errors)
        .groupby(["EventGroup", "Event"], as_index=False)
        .agg(Rows=("AbsError", "size"), MAE_seconds=("AbsError", "mean"))
    )


def median_baseline(train: pd.DataFrame, target: pd.DataFrame) -> np.ndarray:
    by_phase = train.groupby(["CircuitId", "Event"])[TARGET].median()
    by_circuit = train.groupby("CircuitId")[TARGET].median()
    fallback = float(train[TARGET].median())
    keys = list(zip(target["CircuitId"], target["Event"]))
    values = [
        by_phase.get(key, by_circuit.get(key[0], fallback)) for key in keys
    ]
    return np.asarray(values, dtype=float)
