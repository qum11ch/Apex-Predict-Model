from typing import Optional
from pathlib import Path
from types import SimpleNamespace
from bisect import bisect_right

import logging
import re
import time
import numpy as np
import pandas as pd
import requests
from fastf1.ergast import Ergast
from quali_output import quali_csv, quali_json

from season_tables import get_driver_seasons, get_engine_seasons

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
ERGAST_DIR = ROOT / "ergast"

BASE_URL = "https://api.openf1.org/v1"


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


def get_current_season_quali(ergast: Ergast, year: int, race_round: int) -> pd.DataFrame:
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

        team_df = constructor[constructor["Constructor"].isin(team_id)]
        prev_constructor_standings = get_constructor_standings(ergast, year, 1)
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


def f1_era(season: int) -> str:
    if 2017 <= season <= 2021:
        return 'WideAero'
    elif 2022 <= season <= 2025:
        return 'GroundEffect'
    elif 2026 <= season:
        return 'ActiveAero'
    else:
        return 'GroundEffect'


def is_street_circuit(circuitId: str) -> bool:
    street_circuits = {
        "albert_park",
        "baku",
        "monaco",
        "villeneuve",
        "jeddah",
        "vegas",
        "miami",
        "marina_bay",
        "madring",
    }
    return circuitId in street_circuits


def get_circuit_corners(circuit_id: str) -> int:
    corners_by_circuit = {
        "albert_park": 14,
        "americas": 20,
        "bahrain": 15,
        "baku": 20,
        "catalunya": 14,
        "hockenheimring": 16,
        "hungaroring": 14,
        "imola": 19,
        "interlagos": 15,
        "istanbul": 14,
        "jeddah": 27,
        "losail": 16,
        "madring": 22,
        "magny_cours": 17,
        "marina_bay": 19,
        "miami": 19,
        "monaco": 19,
        "monza": 11,
        "mugello": 15,
        "nurburgring": 15,
        "portimao": 15,
        "red_bull_ring": 10,
        "ricard": 15,
        "rodriguez": 17,
        "sakhir": 11,
        "sepang": 15,
        "shanghai": 16,
        "silverstone": 18,
        "sochi": 18,
        "spa": 19,
        "suzuka": 18,
        "vegas": 17,
        "villeneuve": 14,
        "yas_marina": 16,
        "zandvoort": 14
    }

    if circuit_id not in corners_by_circuit:
        raise ValueError(
            f"Не указано количество поворотов для {circuit_id!r}"
        )

    return corners_by_circuit[circuit_id]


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


class OpenF1Client:
    def __init__(self):
        self.http = requests.Session()
        self.cache = {}

    def rows(self, endpoint, **params):
        key = (endpoint, tuple(sorted(params.items())))
        if key in self.cache:
            return self.cache[key]
        for attempt in range(4):
            response = self.http.get(
                f"{BASE_URL}/{endpoint}", params=params, timeout=(10, 90)
            )
            logging.info("OpenF1 %s %s HTTP %s", endpoint, params, response.status_code)
            if response.status_code >= 400:
                logging.error(
                    "OpenF1 error: status=%s url=%s body=%s",
                    response.status_code,
                    response.url,
                    response.text[:2000],
                )

            response.raise_for_status()
            if (
                    response.status_code in (429, 500, 502, 503, 504)
                    and attempt < 3
            ):
                retry_after = response.headers.get("Retry-After")

                delay = None

                if retry_after:
                    try:
                        # Retry-After может содержать количество секунд.
                        delay = max(0.0, float(retry_after))
                    except ValueError:
                        # Либо HTTP-дату.
                        try:
                            from email.utils import parsedate_to_datetime
                            from datetime import datetime, timezone

                            retry_at = parsedate_to_datetime(retry_after)

                            if retry_at.tzinfo is None:
                                retry_at = retry_at.replace(tzinfo=timezone.utc)

                            delay = max(
                                0.0,
                                (
                                        retry_at
                                        - datetime.now(timezone.utc)
                                ).total_seconds(),
                            )
                        except (TypeError, ValueError, OverflowError):
                            pass

                if delay is None:
                    if response.status_code == 429:
                        delay = 60 * (attempt + 1)
                    else:
                        delay = 2 ** (attempt + 1)

                logging.warning(
                    "OpenF1 retry: endpoint=%s status=%s "
                    "attempt=%s wait_seconds=%.1f body=%s",
                    endpoint,
                    response.status_code,
                    attempt + 1,
                    delay,
                    response.text[:500],
                )

                time.sleep(delay)
                continue
            response.raise_for_status()
            rows = response.json()
            if not isinstance(rows, list):
                raise RuntimeError(f"OpenF1 {endpoint}: expected a JSON array")
            self.cache[key] = rows
            time.sleep(3.0)
            return rows
        raise RuntimeError(f"OpenF1 {endpoint}: retries exhausted")


def _timestamp(value):
    return pd.to_datetime(value, utc=True, errors="raise")


def _meeting(meetings, gp):
    fields = ("location", "country_name", "circuit_short_name", "meeting_name", "meeting_official_name")
    needle = gp.strip().casefold()
    candidates = [m for m in meetings if not m.get("is_cancelled", False)]
    exact = [m for m in candidates if any(str(m.get(f, "")).casefold() == needle for f in fields)]
    matches = exact or [m for m in candidates if any(needle in str(m.get(f, "")).casefold() for f in fields)]
    if len(matches) != 1:
        raise ValueError(f"Cannot resolve GP {gp!r}; matches={[m.get('meeting_name') for m in matches]}")
    return matches[0]


def _race_for_meeting(schedule, meeting):
    dates = pd.to_datetime(schedule["raceDate"], utc=True).dt.normalize()
    start = _timestamp(meeting["date_start"]).normalize()
    candidates = schedule[(dates >= start) & (dates <= start + pd.Timedelta(days=7))]
    if len(candidates) != 1:
        raise ValueError(f"Cannot map meeting to Jolpica calendar: {meeting['meeting_name']}")
    return candidates.iloc[0]


def _corners(client, meeting):
    url = meeting.get("circuit_info_url")
    if not url or not url.startswith("https://api.multiviewer.app/api/v1/circuits/"):
        raise ValueError("Missing/unsupported circuit_info_url; cannot invent CircuitCorners")
    response = client.http.get(url, timeout=(10, 60))
    response.raise_for_status()
    corners = response.json().get("corners", [])
    numbers = [int(c["number"]) for c in corners if c.get("number") is not None]
    if not numbers:
        raise ValueError("Circuit metadata has no corner numbers")
    return max(numbers)


def _phase_timeline(messages):
    events = []
    for msg in messages:
        phase = msg.get("qualifying_phase")
        if str(phase) in {"1", "2", "3"}:
            events.append((_timestamp(msg["date"]), int(phase)))
    return sorted(events, key=lambda item: item[0])


def _deleted_times(messages):
    states = {}
    for msg in sorted(messages, key=lambda m: m["date"]):
        text = str(msg.get("message", "")).upper()
        if "LAP TIME" not in text or not any(word in text for word in ("DELETED", "REINSTATED")):
            continue
        car = msg.get("driver_number")
        if car is None:
            match = re.search(r"CAR\s+(\d+)", text)
            car = int(match.group(1)) if match else None
        match = re.search(r"LAP TIME\s+(\d+):(\d{2}\.\d+)", text)
        if car is None or match is None:
            raise ValueError(f"Cannot safely interpret lap deletion: {text}")
        duration_ms = round((60 * int(match.group(1)) + float(match.group(2))) * 1000)
        states[(int(car), duration_ms)] = "REINSTATED" not in text
    return {key for key, deleted in states.items() if deleted}


def _flag_intervals(messages, session):
    # Conservative approximation; this is not FastF1 TrackStatus reconstruction.
    active = {}
    intervals = []
    for msg in sorted(messages, key=lambda m: m["date"]):
        scope = msg.get("scope")
        flag = str(msg.get("flag") or "").upper()
        if scope not in {"Track", "Sector"}:
            continue
        key = (scope, msg.get("sector") if scope == "Sector" else None)
        date = _timestamp(msg["date"])
        if flag in {"YELLOW", "DOUBLE YELLOW", "RED"}:
            active.setdefault(key, date)
        elif flag in {"GREEN", "CLEAR"}:
            if scope == "Track":
                for start in active.values():
                    intervals.append((start, date))
                active.clear()
            elif key in active:
                intervals.append((active.pop(key), date))
    end = _timestamp(session["date_end"]) + pd.Timedelta(hours=2)
    intervals.extend((start, end) for start in active.values())
    return intervals


def _session_frame(client, session):
    key = session["session_key"]
    payload = {name: client.rows(name, session_key=key) for name in
               ("laps", "drivers", "stints", "weather", "race_control")}
    if not payload["laps"] or not payload["weather"] or not payload["stints"]:
        raise ValueError(f"Session {key}: missing laps/weather/stints")
    drivers = {int(d["driver_number"]): d for d in payload["drivers"]}

    debug_drivers = {"PIA", "BEA", "STR"}

    for code in sorted(debug_drivers):
        entries = [
            driver
            for driver in drivers.values()
            if driver.get("name_acronym") == code
        ]

        numbers = {
            int(driver["driver_number"])
            for driver in entries
        }

        raw_laps = [
            lap
            for lap in payload["laps"]
            if int(lap["driver_number"]) in numbers
        ]

        logging.warning(
            "QUALI_RAW session=%s driver=%s "
            "in_roster=%s numbers=%s raw_laps=%s",
            key,
            code,
            bool(entries),
            sorted(numbers),
            len(raw_laps),
        )

    all_drivers = pd.DataFrame([
        {"Driver": d.get("name_acronym"), "Team": d.get("team_name")}
        for d in drivers.values()
    ])
    phases = _phase_timeline(payload["race_control"])
    if not phases:
        raise ValueError(f"Session {key}: no qualifying_phase data; refusing to guess Q1/Q2/Q3")
    phase_dates = [item[0] for item in phases]
    deleted = _deleted_times(payload["race_control"])
    flags = _flag_intervals(payload["race_control"], session)
    weather = sorted(payload["weather"], key=lambda w: w["date"])
    weather_dates = [_timestamp(w["date"]) for w in weather]
    stints = payload["stints"]
    prefix = "Q" if session["session_name"] == "Qualifying" else "SQ"
    rows = []
    unknown_phase = 0
    for lap in payload["laps"]:

        number = int(lap["driver_number"])
        driver_info = drivers.get(number, {})
        debug_code = driver_info.get("name_acronym")
        debug_lap_number = lap.get("lap_number")

        duration = lap.get("lap_duration")

        if duration is None or duration <= 0 or not lap.get("date_start"):
            if debug_code in debug_drivers:
                logging.warning(
                    "QUALI_DROP session=%s driver=%s lap=%s "
                    "reason=missing_time_or_start duration=%s date_start=%s",
                    key,
                    debug_code,
                    debug_lap_number,
                    duration,
                    lap.get("date_start"),
                )

            continue

        number = int(lap["driver_number"])
        lap_number = int(lap["lap_number"])
        start = _timestamp(lap["date_start"])
        end = start + pd.Timedelta(seconds=float(duration))
        phase_index = bisect_right(phase_dates, start) - 1

        if phase_index < 0:
            unknown_phase += 1

            if debug_code in debug_drivers:
                logging.warning(
                    "QUALI_DROP session=%s driver=%s lap=%s "
                    "reason=unknown_phase start=%s",
                    key,
                    debug_code,
                    debug_lap_number,
                    start.isoformat(),
                )

            continue

        driver = drivers.get(number)
        if not driver or not driver.get("name_acronym") or not driver.get("team_name"):
            raise ValueError(f"Missing driver identity: {key}/{number}")
        matching = [st for st in stints if int(st["driver_number"]) == number
                    and st.get("lap_start") is not None and st.get("lap_end") is not None
                    and int(st["lap_start"]) <= lap_number <= int(st["lap_end"])]
        if len(matching) != 1:
            raise ValueError(f"Ambiguous/missing tyre stint: {key}/{number}/{lap_number}")
        compound = str(matching[0].get("compound", "")).upper()

        if compound not in {"SOFT", "MEDIUM"}:
            if debug_code in debug_drivers:
                logging.warning(
                    "QUALI_DROP session=%s driver=%s lap=%s "
                    "reason=compound compound=%s",
                    key,
                    debug_code,
                    debug_lap_number,
                    compound,
                )

            continue

        wi = bisect_right(weather_dates, start) - 1
        if wi < 0 or start - weather_dates[wi] > pd.Timedelta(minutes=3):
            raise ValueError(f"No recent weather observation: {key}/{number}/{lap_number}")
        w = weather[wi]

        pit_out = lap.get("is_pit_out_lap") is True

        deleted_lap = (
                          number,
                          round(float(duration) * 1000),
                      ) in deleted

        flag_hits = [
            (a.isoformat(), b.isoformat())
            for a, b in flags
            if a < end and b > start
        ]

        pit_sector = 2064 in (
                lap.get("segments_sector_3") or []
        )

        quality_reasons = []

        if pit_out:
            quality_reasons.append("pit_out")

        if deleted_lap:
            quality_reasons.append("deleted_lap")

        if flag_hits:
            quality_reasons.append("flag_overlap")

        if pit_sector:
            quality_reasons.append("pit_sector")

        row = {
            "Driver": driver["name_acronym"], "Team": driver["team_name"],
            "LapTime": float(duration), "AirTemp": w.get("air_temperature"),
            "Humidity": w.get("humidity"), "Pressure": w.get("pressure"),
            "Rainfall": bool(w["rainfall"]) if w.get("rainfall") is not None else None,
            "TrackTemp": w.get("track_temperature"),
            "Event": f"{prefix}{phases[phase_index][1]}",
            "SessionKey": key, "LapNumber": lap_number,
            "LapStart": start.isoformat(), "Compound": compound,
            "Source": "OpenF1", "QualityMode": "race_control_approximation_v1",
            "_excluded": bool(quality_reasons),
        }

        if debug_code in debug_drivers:
            logging.warning(
                "QUALI_CANDIDATE session=%s driver=%s lap=%s "
                "phase=%s duration=%.3f compound=%s "
                "start=%s end=%s quality_reasons=%s flag_hits=%s",
                key,
                debug_code,
                debug_lap_number,
                row["Event"],
                float(duration),
                compound,
                start.isoformat(),
                end.isoformat(),
                quality_reasons,
                flag_hits,
            )

        rows.append(row)
    if unknown_phase:
        logging.warning("Session %s: excluded %s laps before first known phase", key, unknown_phase)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(f"No usable timed laps in session {key}")
    # Same order as original: tyre selection, session-wide quick-lap threshold, quality filter.
    threshold = frame["LapTime"].min() * 1.07

    for _, item in frame[
        frame["Driver"].isin(debug_drivers)
    ].iterrows():
        reasons = []

        if item["LapTime"] >= threshold:
            reasons.append("not_quick")

        if item["_excluded"]:
            reasons.append("quality_filter")

        logging.warning(
            "QUALI_DECISION session=%s driver=%s lap=%s "
            "phase=%s duration=%.3f threshold=%.3f "
            "decision=%s reasons=%s",
            key,
            item["Driver"],
            item["LapNumber"],
            item["Event"],
            item["LapTime"],
            threshold,
            "DROP" if reasons else "KEEP",
            reasons,
        )

    frame = frame[
        (frame["LapTime"] < threshold)
        & ~frame["_excluded"]
        ].drop(columns="_excluded")

    if frame.empty:
        raise ValueError(f"No laps survive quality filtering in session {key}")
    required = ["AirTemp", "Humidity", "Pressure", "Rainfall", "TrackTemp"]
    if frame[required].isna().any().any():
        raise ValueError(f"Session {key}: incomplete weather fields")
    return frame.reset_index(drop=True), all_drivers


def _season_meeting_names(year):
    """Names of all finished, non-cancelled race weekends of the season."""
    client = OpenF1Client()
    try:
        meetings = client.rows("meetings", year=year)
    finally:
        client.http.close()
    now = pd.Timestamp.now(tz="UTC")
    names = [
        m["meeting_name"] for m in sorted(meetings, key=lambda m: m["date_start"])
        if not m.get("is_cancelled", False)
           and "testing" not in str(m.get("meeting_name", "")).lower()
           and _timestamp(m["date_end"]) < now
    ]
    if not names:
        raise ValueError(f"No finished race weekends found for {year}")
    return names


def add_quali_data(year=2026, gp_list=None, include_existing=False):
    if isinstance(year, bool) or not isinstance(year, int) or year < 2023:
        raise ValueError("year must be an integer >= 2023")
    if not isinstance(include_existing, bool):
        raise ValueError("include_existing must be boolean")
    gp_list = _season_meeting_names(year) if gp_list is None else gp_list
    if not isinstance(gp_list, list) or not gp_list or any(not isinstance(gp, str) or not gp.strip() for gp in gp_list):
        raise ValueError("gp_list must be a nonempty list of names")
    client = OpenF1Client()
    try:
        meetings = client.rows("meetings", year=year)
        ergast = Ergast(result_type="pandas", auto_cast=True)
        schedule = ergast.get_race_schedule(season=year)
        outputs = []
        if include_existing:
            outputs.append(load_single_file(DATASET_DIR / f"QualiData_{year}_cleaned.csv"))
        for gp in dict.fromkeys(gp.strip() for gp in gp_list):
            meeting = _meeting(meetings, gp)
            race = _race_for_meeting(schedule, meeting)
            race_round = int(race["round"])
            circuit_id = str(race["circuitId"])
            lengths = get_circuits_len()
            values = lengths.loc[lengths["Circuit"] == circuit_id, "LapLength_km"]
            if len(values) != 1:
                raise ValueError(f"Missing circuit length: {circuit_id}")
            corners = get_circuit_corners(circuit_id)
            sessions = client.rows("sessions", meeting_key=meeting["meeting_key"])
            selected = sorted([ss for ss in sessions if ss.get("session_name") in
                               {"Qualifying", "Sprint Qualifying", "Sprint Shootout"}
                               and not ss.get("is_cancelled", False)], key=lambda ss: ss["date_start"])
            if not any(ss["session_name"] == "Qualifying" for ss in selected):
                raise ValueError(f"No main qualifying session for {gp}")
            standings = get_driver_standings(ergast, year, race_round)
            constructors = get_constructor_standings(ergast, year, race_round)
            current_qualis = get_current_season_quali(ergast, year, race_round) if year > 2024 else None
            for session in selected:
                if _timestamp(session["date_end"]) > pd.Timestamp.now(tz="UTC"):
                    raise ValueError(f"Session not finished: {gp}/{session['session_name']}")
                frame, roster = _session_frame(client, session)
                frame = add_season_stats(frame, standings, constructors, race_round, year,
                                         current_qualis, SimpleNamespace(laps=roster), ergast)
                frame["CircuitId"] = circuit_id
                frame["Year"] = year
                frame["IsStreetCircuit"] = is_street_circuit(circuit_id)
                frame["F1Era"] = f1_era(year)
                frame["CircuitCorners"] = corners
                frame["CircuitLength"] = float(values.iloc[0])
                frame["TrackAirDiff"] = (frame["TrackTemp"] - frame["AirTemp"]).round(2)
                frame["IsHighHumidity"] = frame["Humidity"] > 70.0
                frame["DriverQualiPace"] = (frame["TeamAvgQualiPos"] - frame["DriverAvgQualiPos"]).round(2)
                frame.loc[frame["DriverAvgQualiPos"] == 0, "DriverQualiPace"] = 0.0
                frame["TeamPointsContribution"] = (
                            frame["DriverPoints"] / frame["TeamPoints"].replace(0, np.nan)).round(2).fillna(0.5)

                seasons_df = get_driver_seasons(year).copy()

                seasons_df["driverCode"] = (
                    seasons_df["driverCode"]
                    .astype("string")
                    .str.strip()
                    .str.upper()
                )

                driver_codes = (
                    frame["Driver"]
                    .astype("string")
                    .str.strip()
                    .str.upper()
                )

                if seasons_df["driverCode"].duplicated().any():
                    duplicates = seasons_df.loc[
                        seasons_df["driverCode"].duplicated(keep=False),
                        "driverCode",
                    ].tolist()

                    raise ValueError(
                        f"Повторяющиеся коды в справочнике DriverSeasons: {duplicates}"
                    )

                seasons_map = seasons_df.set_index("driverCode")["seasonsCount"]

                frame["DriverSeasons"] = driver_codes.map(seasons_map)

                missing_mask = frame["DriverSeasons"].isna()

                if missing_mask.any():
                    missing_rows = (
                        frame.loc[missing_mask, ["Driver", "Team"]]
                        .drop_duplicates()
                        .to_dict(orient="records")
                    )

                    raise ValueError(
                        f"Не найден DriverSeasons для year={year}. "
                        f"Пилоты: {missing_rows}. "
                        f"Коды в справочнике: {seasons_df['driverCode'].tolist()}"
                    )

                frame["DriverSeasons"] = (
                    pd.to_numeric(frame["DriverSeasons"], errors="raise")
                    .astype("int64")
                )

                frame["CarEngine"] = frame["Team"].map(get_engine_seasons(year).set_index("teamName")["engine"])
                outputs.append(frame)
        if not outputs:
            raise ValueError("No data collected")
        return pd.concat(outputs, ignore_index=True)
    finally:
        client.http.close()


def collect_years(years, skip_errors=True, save=True):
    """Parse every finished race weekend of the given seasons (OpenF1, 2023+)."""
    if isinstance(years, int):
        years = [years]
    parts, failed = [], []
    for year in years:
        for name in _season_meeting_names(year):
            try:
                frame = add_quali_data(year=year, gp_list=[name])
            except Exception as error:
                if not skip_errors:
                    raise
                failed.append((year, name, str(error)))
                print(f"FAIL {year} {name}: {error}")
                continue
            parts.append(frame)
            print(f"OK   {year} {name}: {len(frame)} laps")
        year_parts = [p for p in parts if (p["Year"] == year).all()]
        if save and year_parts:
            DATASET_DIR.mkdir(exist_ok=True)
            pd.concat(year_parts, ignore_index=True).to_csv(
                DATASET_DIR / f"QualiData_{year}_raw.csv", index=False)
    print(f"\nDone: {len(parts)} weekends, {len(failed)} failed")
    for year, name, reason in failed:
        print(f"  {year} {name}: {reason}")
    if not parts:
        raise ValueError("No data collected")
    return pd.concat(parts, ignore_index=True)


def parse_quali_json(year=2026, gp_list=None, include_existing=False):
    frame = add_quali_data(year, gp_list, include_existing)
    return frame.to_json(orient="records", force_ascii=False, date_format="iso", double_precision=10)


# def dataset_main(years=None):
#     import sys
#     if years is None:
#         years = [int(a) for a in sys.argv[1:]] or [2026]
#     return collect_years(years)


def _parse_years(args):
    years = []
    for arg in args:
        if "-" in arg:
            start, end = (int(x) for x in arg.split("-"))
            years.extend(range(start, end + 1))
        else:
            years.append(int(arg))
    return years


def dataset_main(years=None):
    import sys
    if years is None:
        years = _parse_years(sys.argv[1:]) or [2026]
    frame = collect_years(years)
    out = DATASET_DIR / f"QualiData_{min(years)}_{max(years)}_raw.csv"
    frame.to_csv(out, index=False)
    print(f"Saved {len(frame)} laps to {out}")
    return frame


if __name__ == "__main__":
    dataset_main()


def parse_quali_csv(
        year=2026,
        gp_list=None,
        include_existing=False,
):
    result_df = add_quali_data(
        year=year,
        gp_list=gp_list,
        include_existing=include_existing,
    )

    return quali_csv(result_df)


def parse_quali_json(
        year=2026,
        gp_list=None,
        include_existing=False,
):
    result_df = add_quali_data(
        year=year,
        gp_list=gp_list,
        include_existing=include_existing,
    )

    return quali_json(result_df)
