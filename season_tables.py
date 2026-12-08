import pandas as pd

DRIVER_SEASONS = {
    2018: {
        "ALO": 16, "BOT": 5, "ERI": 4,
        "GAS": 1, "GRO": 7, "HAM": 11,
        "HAR": 1, "HUL": 7, "LEC": 0,
        "MAG": 3, "OCO": 2, "PER": 7,
        "RAI": 15, "RIC": 7, "SAI": 3,
        "SIR": 0, "STR": 1, "VAN": 1,
        "VER": 3, "VET": 11,
    },
    2019: {
        "HAM": 12, "BOT": 6, "VER": 4,
        "LEC": 1, "VET": 12, "SAI": 4,
        "GAS": 2, "ALB": 0, "RIC": 8,
        "PER": 8, "NOR": 0, "RAI": 16,
        "KVY": 4, "HUL": 8, "STR": 2,
        "MAG": 4, "GIO": 1, "GRO": 8,
        "KUB": 5, "RUS": 0,
    },
    2020: {
        "HAM": 13, "BOT": 7, "VER": 5,
        "PER": 9, "RIC": 9, "SAI": 5,
        "ALB": 1, "LEC": 2, "NOR": 1,
        "GAS": 3, "STR": 3, "OCO": 3,
        "VET": 13, "KVY": 5, "HUL": 9,
        "RAI": 17, "GIO": 2, "RUS": 1,
        "GRO": 9, "MAG": 5, "LAT": 0,
        "AIT": 0, "FIT": 0,
    },
    2021: {
        "VER": 6, "HAM": 14, "BOT": 8,
        "PER": 10, "SAI": 6, "NOR": 2,
        "LEC": 3, "RIC": 10, "GAS": 4,
        "ALO": 17, "OCO": 4, "VET": 14,
        "STR": 4, "TSU": 0, "RUS": 2,
        "RAI": 18, "LAT": 1, "GIO": 3,
        "MSC": 0, "KUB": 6, "MAZ": 0,
    },
    2022: {
        "VER": 7, "LEC": 4, "PER": 11,
        "RUS": 3, "SAI": 7, "HAM": 15,
        "NOR": 3, "OCO": 5, "ALO": 18,
        "BOT": 9, "RIC": 11, "VET": 15,
        "MAG": 7, "GAS": 5, "STR": 5,
        "MSC": 1, "TSU": 1, "ZHO": 0,
        "ALB": 2, "LAT": 2, "DEV": 0,
        "HUL": 10,
    },
    2023: {
        "VER": 8, "PER": 12, "HAM": 16,
        "ALO": 19, "LEC": 5, "NOR": 4,
        "SAI": 8, "RUS": 4, "PIA": 0,
        "STR": 6, "GAS": 6, "OCO": 6,
        "ALB": 3, "TSU": 2, "BOT": 10,
        "HUL": 11, "RIC": 12, "ZHO": 1,
        "MAG": 8, "LAW": 0, "SAR": 0,
        "DEV": 1,
    },
    2024: {
        "VER": 9, "NOR": 5, "LEC": 6,
        "PIA": 1, "SAI": 9, "RUS": 5,
        "HAM": 17, "PER": 13, "ALO": 20,
        "GAS": 7, "HUL": 12, "TSU": 3,
        "STR": 7, "OCO": 7, "MAG": 9,
        "ALB": 4, "RIC": 13, "BEA": 0,
        "COL": 0, "ZHO": 2, "LAW": 1,
        "BOT": 11, "SAR": 1, "DOO": 0,
    },
    2025: {
        "PIA": 2, "NOR": 6, "VER": 10,
        "RUS": 6, "LEC": 7, "ANT": 0,
        "HAM": 18, "ALB": 5, "OCO": 8,
        "STR": 8, "HUL": 13, "GAS": 8,
        "BEA": 1, "HAD": 0, "SAI": 10,
        "TSU": 4, "ALO": 21, "LAW": 2,
        "DOO": 0, "BOR": 0, "COL": 1,
    },
    2026: {
        "PIA": 3, "NOR": 7, "VER": 11,
        "RUS": 7, "LEC": 8, "ANT": 1,
        "HAM": 19, "ALB": 6, "OCO": 9,
        "STR": 9, "HUL": 14, "GAS": 9,
        "BEA": 2, "HAD": 1, "SAI": 11,
        "ALO": 22, "LAW": 3, "BOR": 1,
        "LIN": 0, "BOT": 12, "PER": 14,
        "COL": 2, "TSU": 5,
    },
}

ENGINES = {
    2018: {
        "Mercedes": 'Mercedes', "Ferrari": 'Ferrari', "Red Bull Racing": 'Renault',
        "Renault": 'Renault', "Haas F1 Team": 'Ferrari', "McLaren": 'Renault',
        "Force India": 'Mercedes', "Racing Point": 'Mercedes', "Toro Rosso": 'Honda',
        "Sauber": 'Ferrari', "Williams": 'Mercedes',
    },
    2019: {
        "Mercedes": 'Mercedes', "Ferrari": 'Ferrari', "Red Bull Racing": 'Honda',
        "Renault": 'Renault', "Haas F1 Team": 'Ferrari', "McLaren": 'Renault',
        "Racing Point": 'Mercedes', "Toro Rosso": 'Honda', "Alfa Romeo Racing": 'Ferrari',
        "Williams": 'Mercedes',
    },
    2020: {
        "Mercedes": 'Mercedes', "Ferrari": 'Ferrari', "Red Bull Racing": 'Honda',
        "Renault": 'Renault', "Haas F1 Team": 'Ferrari', "McLaren": 'Renault',
        "Racing Point": 'Mercedes', "AlphaTauri": 'Honda', "Alfa Romeo Racing": 'Ferrari',
        "Williams": 'Mercedes',
    },
    2021: {
        "Mercedes": 'Mercedes', "Ferrari": 'Ferrari', "Red Bull Racing": 'Honda',
        "Alpine": 'Renault', "Haas F1 Team": 'Ferrari', "McLaren": 'Mercedes',
        "Aston Martin": 'Mercedes', "AlphaTauri": 'Honda', "Alfa Romeo Racing": 'Ferrari',
        "Williams": 'Mercedes',
    },
    2022: {
        "Mercedes": 'Mercedes', "Ferrari": 'Ferrari', "Red Bull Racing": 'Honda RBPT',
        "Alpine": 'Renault', "Haas F1 Team": 'Ferrari', "McLaren": 'Mercedes',
        "Aston Martin": 'Mercedes', "AlphaTauri": 'Honda RBPT', "Alfa Romeo": 'Ferrari',
        "Williams": 'Mercedes',
    },
    2023: {
        "Mercedes": 'Mercedes', "Ferrari": 'Ferrari', "Red Bull Racing": 'Honda RBPT',
        "Alpine": 'Renault', "Haas F1 Team": 'Ferrari', "McLaren": 'Mercedes',
        "Aston Martin": 'Mercedes', "AlphaTauri": 'Honda RBPT', "Alfa Romeo": 'Ferrari',
        "Williams": 'Mercedes',
    },
    2024: {
        "Mercedes": 'Mercedes', "Ferrari": 'Ferrari', "Red Bull Racing": 'Honda RBPT',
        "Alpine": 'Renault', "Haas F1 Team": 'Ferrari', "McLaren": 'Mercedes',
        "Aston Martin": 'Mercedes', "RB": 'Honda RBPT', "Kick Sauber": 'Ferrari',
        "Williams": 'Mercedes',
    },
    2025: {
        "Mercedes": 'Mercedes', "Ferrari": 'Ferrari', "Red Bull Racing": 'Honda RBPT',
        "Alpine": 'Renault', "Haas F1 Team": 'Ferrari', "McLaren": 'Mercedes',
        "Aston Martin": 'Mercedes', "Racing Bulls": 'Honda RBPT', "Kick Sauber": 'Ferrari',
        "Williams": 'Mercedes',
    },
    2026: {
        "Mercedes": 'Mercedes', "Ferrari": 'Ferrari', "Red Bull Racing": 'Ford RBPT',
        "Alpine": 'Mercedes', "Haas F1 Team": 'Ferrari', "McLaren": 'Mercedes',
        "Aston Martin": 'Honda', "Racing Bulls": 'Ford RBPT', "Audi": 'Audi',
        "Williams": 'Mercedes', "Cadillac": 'Ferrari',
    },
}


def get_driver_seasons(season: int) -> pd.DataFrame:
    table = DRIVER_SEASONS.get(season, {})
    return pd.DataFrame({"driverCode": list(table), "seasonsCount": list(table.values())})


def get_engine_seasons(season: int) -> pd.DataFrame:
    table = ENGINES.get(season, {})
    return pd.DataFrame({"teamName": list(table), "engine": list(table.values())})


def check_driver_seasons():
    """Print drivers whose count does not grow by 1 between consecutive seasons."""
    for year in sorted(DRIVER_SEASONS)[:-1]:
        for code, count in DRIVER_SEASONS[year].items():
            nxt = DRIVER_SEASONS.get(year + 1, {}).get(code)
            if nxt is not None and nxt - count != 1:
                print(f"{code}: {year}={count} -> {year + 1}={nxt}")


if __name__ == "__main__":
    check_driver_seasons()