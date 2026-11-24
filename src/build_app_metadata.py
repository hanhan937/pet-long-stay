"""
Build app/app_metadata.json for the Streamlit app.

The app must not read the raw or processed CSVs (they are not in git), so this
script turns the cleaned data into one small JSON file that holds everything the
app shows. It contains only counts and summary statistics, never individual records.

  - dropdown values for the Predict screen (common breeds and colors as suggestions -
    the app also accepts typed values; rare intake conditions are merged into "Other");
  - the age-unit conversion, checked against age_days in the cleaned data;
  - "similar past animals" statistics by animal type x age group x intake type x
    intake condition, with coarser fallbacks for small groups (at least 30 intakes,
    the same rule as the similar-animal statistics in models/similar_history.json);
  - Explore-screen statistics for every filter combination (animal type x age
    group x intake type): key facts, long-stay rate by group, and a
    length-of-stay histogram.

Rerun after any change to the cleaned data:
    uv run python src/prepare_pet_data.py
    uv run python src/build_app_metadata.py
"""

import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

CLEAN_PATH = os.path.join("data", "processed", "pets_long_stay_clean.csv")
OUT_PATH = os.path.join("app", "app_metadata.json")
DATA_STATUS = "final cleaned data (PR #2)"

LONG_STAY_DAYS = 30
MIN_GROUP_N = 20          # statistics are shown only for groups with at least this many intakes
SIMILAR_MIN_N = 30        # "similar past animals": same minimum as src/train_model.py uses

# Suggested values in the Predict dropdowns. Breed and color also accept typed text (the
# model takes any breed or color), so these lists only need the common values.
BREED_MIN_N = 200         # per animal type
COLOR_MIN_N = 200         # per animal type
CONDITION_MIN_N = 100     # rarer conditions are merged into "Other"
OTHER_CONDITION = "Other"

# Same conversion as age_to_days() in src/prepare_pet_data.py.
UNIT_DAYS = {"day": 1, "week": 7, "month": 30.44, "year": 365.25}

# Same age groups as src/grouped_baseline.py (negative ages and "0 years" excluded).
AGE_BINS = [-0.1, 60, 365.25, 7 * 365.25, np.inf]
AGE_LABELS = ["under 2 months", "2-12 months", "1-7 years", "7+ years"]

# Length-of-stay histogram: 5-day bins up to 120 days; longer stays are counted separately.
HIST_STEP, HIST_MAX = 5, 120
HIST_EDGES = list(range(0, HIST_MAX + HIST_STEP, HIST_STEP))

# "Still in the shelter" curve: share of intakes with los_days > d, for d = 0..SURV_MAX.
# Only intakes with an observed outcome are in the cleaned data, so this is the curve
# among animals that left (not a censoring-adjusted Kaplan-Meier estimate).
SURV_MAX = 120

ALL = "All"
GROUP_DIMS = {                       # Explore "long-stay rate by group" options
    "Intake type": "Intake Type",
    "Intake condition": "condition_simple",
    "Age group": "age_group",
    "Sex upon intake": "Sex upon Intake",
    "Intake month": "intake_month",
}


def age_to_days(text):
    if not isinstance(text, str):
        return np.nan
    parts = text.strip().split()
    if len(parts) != 2:
        return np.nan
    try:
        number = float(parts[0])
    except ValueError:
        return np.nan
    return number * UNIT_DAYS.get(parts[1].lower().rstrip("s"), np.nan)


def frequent(series, min_n):
    vc = series.value_counts()
    return [str(v) for v in vc[vc >= min_n].index]


def summary(g, min_n=MIN_GROUP_N):
    """Key facts for one group, or None if the group is too small."""
    n = len(g)
    if n < min_n:
        return None
    return {
        "n": int(n),
        "long_stay_rate": round(float(g["long_stay"].mean()), 4),
        "median_days": round(float(g["los_days"].median()), 1),
        "within_1_day": round(float((g["los_days"] < 1).mean()), 4),
    }


def histogram(g):
    counts, _ = np.histogram(g["los_days"].clip(upper=HIST_MAX + 1),
                             bins=HIST_EDGES + [np.inf])
    return {"counts": [int(c) for c in counts[:-1]], "over_max": int(counts[-1])}


def survival(g):
    """Share of intakes still in the shelter after d days, d = 0..SURV_MAX."""
    los = np.sort(g["los_days"].to_numpy())
    left_by = np.searchsorted(los, np.arange(SURV_MAX + 1), side="right")  # los <= d
    return [round(float(x), 4) for x in 1 - left_by / len(los)]


def rates_by_year(g):
    rows = []
    for year, sub in g.groupby("intake_year"):
        if len(sub) >= MIN_GROUP_N:
            rows.append({"year": int(year), "n": int(len(sub)),
                         "long_stay_rate": round(float(sub["long_stay"].mean()), 4)})
    return rows


def rates_by(g, col):
    rows = []
    for value, sub in g.groupby(col, observed=True):
        if len(sub) >= MIN_GROUP_N:
            rows.append({"value": str(value), "n": int(len(sub)),
                         "long_stay_rate": round(float(sub["long_stay"].mean()), 4)})
    return rows


def keyed(g, cols, min_n=SIMILAR_MIN_N):
    out = {}
    for key, sub in g.groupby(cols, observed=True):
        s = summary(sub, min_n)
        if s:
            s["survival"] = survival(sub)
            out["|".join(str(k) for k in (key if isinstance(key, tuple) else (key,)))] = s
    return out


# ----------------------------------------------------------------------
if not os.path.exists(CLEAN_PATH):
    sys.exit(f"{CLEAN_PATH} not found. Run src/prepare_pet_data.py first.")
df = pd.read_csv(CLEAN_PATH, parse_dates=["intake_time"])
print(f"Loaded {CLEAN_PATH}: {len(df):,} rows")

# Same rule as src/prepare_pet_data.py: negative ages and "0 years" are missing (NaN).
recomputed = df["Age upon Intake"].map(age_to_days)
recomputed = recomputed.where((recomputed >= 0) & (df["Age upon Intake"] != "0 years"))
mismatch = ~np.isclose(recomputed, df["age_days"], equal_nan=True)
if mismatch.any():
    sys.exit(f"Age conversion differs from age_days in {mismatch.sum():,} rows; "
             "update UNIT_DAYS to match src/prepare_pet_data.py.")
print("Age conversion matches age_days in the cleaned data.")

df["intake_year"] = df["intake_time"].dt.year
months_per_year = df.groupby("intake_year")["intake_month"].nunique()
partial_years = [int(y) for y, m in months_per_year.items() if m < 12]

# Rows with a missing age get no age group; they still count under "All" ages.
df["age_group"] = pd.cut(df["age_days"], AGE_BINS, labels=AGE_LABELS)
conditions = frequent(df["Intake Condition"], CONDITION_MIN_N)
df["condition_simple"] = df["Intake Condition"].where(
    df["Intake Condition"].isin(conditions), OTHER_CONDITION)

animal_types = frequent(df["Animal Type"], MIN_GROUP_N)
intake_types = frequent(df["Intake Type"], MIN_GROUP_N)
dropdowns = {
    "Animal Type": animal_types,
    "Sex upon Intake": frequent(df["Sex upon Intake"], MIN_GROUP_N),
    "Intake Type": intake_types,
    "Intake Condition": frequent(df["condition_simple"], 1),
    "Breed": {t: frequent(g["Breed"], BREED_MIN_N) for t, g in df.groupby("Animal Type")},
    "Color": {t: frequent(g["Color"], COLOR_MIN_N) for t, g in df.groupby("Animal Type")},
}

# "Sex upon intake = Unknown" note for the Predict screen: these animals are mostly
# transferred out within hours, so a low risk there does not mean a quick adoption.
unknown_sex = df[df["Sex upon Intake"] == "Unknown"]
notes = {"sex_unknown": {
    "n": int(len(unknown_sex)),
    "long_stay_rate": round(float(unknown_sex["long_stay"].mean()), 4),
    "within_1_day": round(float((unknown_sex["los_days"] < 1).mean()), 4),
    "transfer_share": round(float((unknown_sex["outcome_type"] == "Transfer").mean()), 4),
}}

# Similar past animals: most specific level first; the app falls back when a group is small.
similar = {
    "type|age|intake|condition": keyed(df, ["Animal Type", "age_group", "Intake Type",
                                            "condition_simple"]),
    "type|age|intake": keyed(df, ["Animal Type", "age_group", "Intake Type"]),
    "type|age": keyed(df, ["Animal Type", "age_group"]),
    "type": keyed(df, ["Animal Type"]),
}

# Explore: every combination of the three filters, "All" included.
explore = {}
for t in [ALL] + animal_types:
    for a in [ALL] + AGE_LABELS:
        for i in [ALL] + intake_types:
            g = df
            if t != ALL:
                g = g[g["Animal Type"] == t]
            if a != ALL:
                g = g[g["age_group"] == a]
            if i != ALL:
                g = g[g["Intake Type"] == i]
            s = summary(g)
            if s is None:
                continue
            s["histogram"] = histogram(g)
            s["survival"] = survival(g)
            s["by_year"] = rates_by_year(g)
            s["by_group"] = {label: rates_by(g, col) for label, col in GROUP_DIMS.items()}
            explore[f"{t}|{a}|{i}"] = s

# Seasonal heatmap: long-stay rate by intake month (columns) x age group (rows), for each
# animal type x intake type filter. The age-group filter does not apply here (rows are ages).
seasonal = {}
for t in [ALL] + animal_types:
    for i in [ALL] + intake_types:
        g = df
        if t != ALL:
            g = g[g["Animal Type"] == t]
        if i != ALL:
            g = g[g["Intake Type"] == i]
        rows = {"All ages": g}
        rows.update({a: g[g["age_group"] == a] for a in AGE_LABELS})
        seasonal[f"{t}|{i}"] = {label: rates_by(sub, "intake_month")
                                for label, sub in rows.items()}

# Consistency check: the survival curve at day 30 must equal the long-stay rate.
s_all = explore[f"{ALL}|{ALL}|{ALL}"]
assert abs(s_all["survival"][LONG_STAY_DAYS] - s_all["long_stay_rate"]) < 1e-3, \
    "survival curve and long_stay disagree"

meta = {
    "version": {
        "status": DATA_STATUS,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_rows": int(len(df)),
        "intake_from": str(df["intake_time"].min().date()),
        "intake_to": str(df["intake_time"].max().date()),
    },
    "settings": {
        "long_stay_days": LONG_STAY_DAYS,
        "min_group_n": MIN_GROUP_N,
        "similar_min_n": SIMILAR_MIN_N,
        "dropdowns": {"breed_min_n": BREED_MIN_N, "color_min_n": COLOR_MIN_N,
                                "condition_min_n": CONDITION_MIN_N},
        "hist_step_days": HIST_STEP,
        "hist_max_days": HIST_MAX,
        "survival_max_days": SURV_MAX,
        "partial_years": partial_years,
    },
    "age": {
        "unit_days": UNIT_DAYS,
        "group_bins_days": [b if np.isfinite(b) else None for b in AGE_BINS],
        "group_labels": AGE_LABELS,
    },
    "dropdowns": dropdowns,
    "similar": similar,
    "explore": explore,
    "seasonal": seasonal,
    "notes": notes,
}

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, separators=(",", ":"))
print(f"Saved {OUT_PATH} ({os.path.getsize(OUT_PATH) / 1024:.0f} KB), status: {DATA_STATUS}")
for col, v in dropdowns.items():
    sizes = {t: len(x) for t, x in v.items()} if isinstance(v, dict) else len(v)
    print(f"  dropdown {col}: {sizes}")
print("  similar groups:", {k: len(v) for k, v in similar.items()})
print(f"  explore filter combinations: {len(explore)}")
print("  sex unknown note:", notes["sex_unknown"])
print(f"  seasonal heatmaps: {len(seasonal)}; partial years: {partial_years}")
