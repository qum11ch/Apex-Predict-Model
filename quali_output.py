import pandas as pd

OUTPUT_COLUMNS = ['Driver', 'Team', 'LapTime', 'Year', 'AirTemp', 'Humidity', 'Pressure', 'Rainfall', 'TrackTemp', 'DriverPoints', 'TeamPoints', 'DriverAvgQualiPos', 'TeamAvgQualiPos', 'IsStreetCircuit', 'F1Era', 'CircuitCorners', 'TrackAirDiff', 'IsHighHumidity', 'DriverQualiPace', 'DriverSeasons', 'CircuitLength', 'TeamPointsContribution', 'Event', 'CircuitId', 'CarEngine']
BOOLEAN_COLUMNS = ['Rainfall', 'IsStreetCircuit', 'IsHighHumidity']
INTEGER_COLUMNS = ['Year', 'CircuitCorners', 'DriverSeasons']
FLOAT_COLUMNS = ['LapTime', 'AirTemp', 'Humidity', 'Pressure', 'TrackTemp', 'DriverPoints', 'TeamPoints', 'DriverAvgQualiPos', 'TeamAvgQualiPos', 'TrackAirDiff', 'DriverQualiPace', 'CircuitLength', 'TeamPointsContribution']
STRING_COLUMNS = ['Driver', 'Team', 'F1Era', 'Event', 'CircuitId', 'CarEngine']


def format_quali_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [name for name in OUTPUT_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing output columns: {missing}")
    result = frame.loc[:, OUTPUT_COLUMNS].copy()
    null_columns = result.columns[result.isna().any()].tolist()
    if null_columns:
        raise ValueError(
            f"Missing values in columns: {null_columns}. "
            "Fix source mappings rather than silently replacing values with zero."
        )
    for column in BOOLEAN_COLUMNS:
        normalized = result[column].astype(str).str.strip().str.lower()
        mapping = {"true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False}
        if not normalized.isin(mapping).all():
            raise ValueError(f"Invalid boolean values in {column}")
        result[column] = normalized.map(mapping).astype(bool)
    for column in INTEGER_COLUMNS:
        values = pd.to_numeric(result[column], errors="raise")
        if ((values % 1) != 0).any():
            raise ValueError(f"Non-integer values in {column}")
        result[column] = values.astype("int64")
    for column in FLOAT_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="raise").astype("float64")
    for column in STRING_COLUMNS:
        result[column] = result[column].astype(str)
        if result[column].str.strip().eq("").any():
            raise ValueError(f"Empty strings in {column}")
    if not result["Event"].isin(["Q1", "Q2", "Q3", "SQ1", "SQ2", "SQ3"]).all():
        raise ValueError("Unexpected qualifying phase in Event")
    return result


def quali_csv(frame: pd.DataFrame) -> str:
    return format_quali_dataframe(frame).to_csv(index=False, lineterminator="\n")


def quali_json(frame: pd.DataFrame) -> str:
    return format_quali_dataframe(frame).to_json(
        orient="records", force_ascii=False, double_precision=10
    )
