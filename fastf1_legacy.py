"""Season-wide FastF1 collector for 2018-2022 (use parser.py / OpenF1 for 2023+).

Usage:
    python fastf1_legacy.py 2018-2022
    python fastf1_legacy.py 2019 2021
"""
import sys

import fastf1
import numpy as np
import pandas as pd
from fastf1.ergast import Ergast

from parser import (
    DATASET_DIR,
    ROOT,
    add_season_stats,
    f1_era,
    get_circuits_len,
    get_constructor_standings,
    get_driver_seasons,
    get_driver_standings,
    get_engine_seasons,
    is_street_circuit,
)

CACHE_DIR = ROOT / "fastf1_cache"
QUALI_SESSIONS = {"Qualifying": "Q", "Sprint Qualifying": "SQ", "Sprint Shootout": "SQ"}
COMPOUNDS_2018 = ["HYPERSOFT", "ULTRASOFT", "SUPERSOFT", "SOFT"]
COMPOUNDS = ["SOFT", "MEDIUM"]
WEATHER = ["AirTemp", "Humidity", "Pressure", "Rainfall", "TrackTemp"]
COLUMNS = [
    "Driver", "Team", "LapTime", "Year", "AirTemp", "Humidity", "Pressure", "Rainfall",
    "TrackTemp", "DriverPoints", "TeamPoints", "DriverAvgQualiPos", "TeamAvgQualiPos",
    "IsStreetCircuit", "F1Era", "CircuitCorners", "TrackAirDiff", "IsHighHumidity",
    "DriverQualiPace", "DriverSeasons", "CircuitLength", "TeamPointsContribution",
    "Event", "CircuitId", "CarEngine", "Source",
]


def _driver_seasons(year, code):
    for season in range(year, 2017, -1):
        table = get_driver_seasons(season)
        values = table.loc[table["driverCode"] == code, "seasonsCount"].values
        if values.size:
            return int(values[0])
    return 0


def _phase_laps(session, prefix, year):
    """Quick laps (<=107% of the best) with weather matched lap by lap."""
    laps = session.laps.pick_compounds(COMPOUNDS_2018 if year == 2018 else COMPOUNDS)
    laps = laps.pick_quicklaps()
    if laps.empty:
        return []
    parts = []
    for number, phase in enumerate(laps.split_qualifying_sessions(), start=1):
        if phase is None or phase.empty:
            continue
        # weather is taken from the SAME filtered laps, so rows stay aligned
        weather = phase.get_weather_data().reset_index(drop=True)
        part = pd.DataFrame(phase).reset_index(drop=True)
        for column in WEATHER:
            part[column] = weather[column].to_numpy()
        part["Event"] = f"{prefix}{number}"
        parts.append(part)
    return parts


def _parse_round(ergast, year, gp_round, event_row):
    race = ergast.get_race_schedule(season=year, round=gp_round)
    circuit_id = str(race["circuitId"].iloc[0])
    lengths = get_circuits_len()
    length = lengths.loc[lengths["Circuit"] == circuit_id, "LapLength_km"]
    if len(length) != 1:
        raise ValueError(f"Missing circuit length: {circuit_id}")

    standings = get_driver_standings(ergast, year, gp_round)
    constructors = get_constructor_standings(ergast, year, gp_round)
    engines = get_engine_seasons(year).set_index("teamName")["engine"]

    frames = []
    for number in range(1, 6):
        name = event_row.get(f"Session{number}")
        if name not in QUALI_SESSIONS:
            continue
        session = fastf1.get_session(year, gp_round, name)
        session.load(laps=True, weather=True, telemetry=False)

        parts = _phase_laps(session, QUALI_SESSIONS[name], year)
        if not parts:
            continue
        data = pd.concat(parts, ignore_index=True)
        data = data[(data["Deleted"] == False) & (data["TrackStatus"] == "1")]
        data = data.dropna(subset=["Driver", "Team", "LapTime"] + WEATHER)
        data = data.reset_index(drop=True)
        if data.empty:
            continue

        data = add_season_stats(
            data, standings, constructors, gp_round, year, None, session, ergast
        )
        corners = session.get_circuit_info()
        if corners is None or corners.corners.empty:
            raise ValueError("No circuit info; cannot invent CircuitCorners")

        data["LapTime"] = data["LapTime"].dt.total_seconds()
        data["Year"] = year
        data["CircuitId"] = circuit_id
        data["IsStreetCircuit"] = is_street_circuit(circuit_id)
        data["F1Era"] = f1_era(year)
        data["CircuitCorners"] = int(corners.corners["Number"].max())
        data["CircuitLength"] = float(length.iloc[0])
        data["TrackAirDiff"] = (data["TrackTemp"] - data["AirTemp"]).round(2)
        data["IsHighHumidity"] = data["Humidity"] > 70.0
        data["DriverQualiPace"] = (data["TeamAvgQualiPos"] - data["DriverAvgQualiPos"]).round(2)
        data.loc[data["DriverAvgQualiPos"] == 0, "DriverQualiPace"] = 0.0
        data["TeamPointsContribution"] = (
            data["DriverPoints"] / data["TeamPoints"].replace(0, np.nan)
        ).round(2).fillna(0.5)
        data["DriverSeasons"] = data["Driver"].map(
            {code: _driver_seasons(year, code) for code in data["Driver"].unique()}
        )
        data["CarEngine"] = data["Team"].map(engines)
        if data["CarEngine"].isna().any():
            missing = sorted(data.loc[data["CarEngine"].isna(), "Team"].unique())
            raise ValueError(f"No engine for teams {missing} in {year}")
        data["Source"] = "FastF1"
        frames.append(data[COLUMNS])
        print(f"      {name}: {len(data)} laps")
    if not frames:
        raise ValueError("no qualifying laps")
    return pd.concat(frames, ignore_index=True)


def collect_fastf1_years(years, skip_errors=True, save=True):
    CACHE_DIR.mkdir(exist_ok=True)
    fastf1.Cache.enable_cache(str(CACHE_DIR))
    ergast = Ergast(result_type="pandas", auto_cast=True)
    parts, failed = [], []
    for year in years:
        year_parts = []
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        for _, event_row in schedule.iterrows():
            gp_round = int(event_row["RoundNumber"])
            label = f"{year} round {gp_round} {event_row['EventName']}"
            try:
                frame = _parse_round(ergast, year, gp_round, event_row)
            except Exception as error:
                if not skip_errors:
                    raise
                failed.append((label, str(error)))
                print(f"FAIL {label}: {error}")
                continue
            year_parts.append(frame)
            print(f"OK   {label}: {len(frame)} laps")
        if year_parts:
            parts.extend(year_parts)
            if save:
                DATASET_DIR.mkdir(exist_ok=True)
                pd.concat(year_parts, ignore_index=True).to_csv(
                    DATASET_DIR / f"QualiData_{year}_raw.csv", index=False
                )
    print(f"\nDone: {len(parts)} weekends, {len(failed)} failed")
    for label, reason in failed:
        print(f"  {label}: {reason}")
    if not parts:
        raise ValueError("No data collected")
    return pd.concat(parts, ignore_index=True)


def _parse_years(args):
    years = []
    for arg in args:
        if "-" in arg:
            start, end = (int(x) for x in arg.split("-"))
            years.extend(range(start, end + 1))
        else:
            years.append(int(arg))
    return years


if __name__ == "__main__":
    selected = _parse_years(sys.argv[1:]) or [2018, 2019, 2020, 2021, 2022]
    result = collect_fastf1_years(selected)
    out = DATASET_DIR / f"QualiData_{min(selected)}_{max(selected)}_raw.csv"
    result.to_csv(out, index=False)
    print(f"Saved {len(result)} laps to {out}")
