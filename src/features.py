"""
Model features shared by training (src/train_model.py) and prediction (src/predict.py).

Everything here is computed from one intake record plus the crowding counts, so the
app and the training code always build features the same way.
"""

import numpy as np
import pandas as pd

from src.prepare_pet_data import age_to_days

CATEGORICAL = ["Animal Type", "Sex upon Intake", "Intake Type", "Intake Condition",
               "breed_primary", "color_primary"]
NUMERIC = ["age_days", "intake_month", "breed_is_mix", "color_is_multi"]
CROWDING = ["shelter_count", "shelter_count_same", "intakes_prev_7d"]
MODEL_INPUTS = CATEGORICAL + NUMERIC + CROWDING


def _primary(text, strip_mix):
    if not isinstance(text, str) or not text.strip():
        return np.nan
    first = text.split("/")[0].strip()
    if strip_mix and first.endswith(" Mix"):
        first = first[:-4].strip()
    return first


def _primary_color(text):
    first = _primary(text, strip_mix=False)
    if not isinstance(first, str):
        return np.nan
    return first.split()[0]   # "Brown Tabby" -> "Brown"; pattern is lost on purpose


def build_features(df):
    """Return a frame with exactly MODEL_INPUTS (crowding columns may be NaN).

    Expects the cleaned-data column names: Animal Type, Sex upon Intake, Intake Type,
    Intake Condition, Breed, Color, age_days, intake_month, and optional crowding columns.
    """
    out = pd.DataFrame(index=df.index)
    for col in ["Animal Type", "Sex upon Intake", "Intake Type", "Intake Condition"]:
        out[col] = df[col].astype("string")
    breed = df["Breed"].astype("string")
    color = df["Color"].astype("string")
    out["breed_primary"] = breed.map(lambda b: _primary(b, strip_mix=True)).astype("string")
    out["color_primary"] = color.map(_primary_color).astype("string")
    out["age_days"] = pd.to_numeric(df["age_days"], errors="coerce")   # NaN = unknown age
    out["intake_month"] = pd.to_numeric(df["intake_month"], errors="coerce")
    out["breed_is_mix"] = (breed.str.contains(" Mix", regex=False)
                           | breed.str.contains("/", regex=False)).astype(float)
    out["color_is_multi"] = color.str.contains("/", regex=False).astype(float)
    for col in CROWDING:
        out[col] = pd.to_numeric(df[col], errors="coerce") if col in df else np.nan
    return out[MODEL_INPUTS]


def parse_age(value):
    """Accept '3 weeks' style text or a number of days. Returns days or NaN."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value) if value >= 0 else np.nan
    text = str(value).strip()
    if text == "0 years":         # same rule as prepare_pet_data.py: unreliable entry
        return np.nan
    try:
        number = float(text)
        return number if number >= 0 else np.nan
    except ValueError:
        days = age_to_days(text)
        return days if days >= 0 else np.nan
