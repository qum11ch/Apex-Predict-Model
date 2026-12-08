import pandas as pd

old = pd.read_csv("dataset/QualiData_2026_cleaned.csv")
new = pd.read_csv("dataset/QualiData_2023_2026.csv")
cols = list(old.columns)

new_keys = set(zip(new.Year, new.CircuitId))
in_new = pd.Series(list(zip(old.Year, old.CircuitId)), index=old.index).isin(new_keys)

merged = pd.concat(
    [old[old.Year < 2023], old[(old.Year >= 2023) & ~in_new], new[cols]],
    ignore_index=True,
).sort_values("Year", kind="stable").reset_index(drop=True)

merged.to_csv("dataset/QualiData_merged.csv", index=False)