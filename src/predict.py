"""
Prediction interface for the Streamlit app (single animal and weekly batch).

    from src.predict import load_model, predict_one, predict_batch, explain_one

    bundle = load_model()                              # cached; load once per app session
    result = predict_one({"Animal Type": "Cat", "Age upon Intake": "3 weeks", ...}, bundle)
    ranked = predict_batch(uploaded_dataframe, bundle) # sorted, highest risk first

Field names, allowed values and error handling are documented in docs/model_interface.md.
The app does not need to know anything about the model internals.
"""

import json
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.features import CROWDING, build_features, parse_age  # noqa: E402

MODEL_PATH = ROOT / "models" / "long_stay_model.joblib"
HISTORY_PATH = ROOT / "models" / "similar_history.json"
REFERENCE_PATH = ROOT / "models" / "explain_reference.json"   # src/explain_reference.py

# Accepted spellings for each input. The first name is the canonical one; the
# Austin open-data export names are accepted so a raw export can be uploaded as is.
ALIASES = {
    "Animal ID": ["Animal ID", "animal_id", "id"],
    "Animal Type": ["Animal Type", "animal_type"],
    "Sex upon Intake": ["Sex upon Intake", "sex_upon_intake", "sex"],
    "Age upon Intake": ["Age upon Intake", "age_upon_intake", "age"],
    "age_days": ["age_days"],
    "Breed": ["Breed", "breed"],
    "Color": ["Color", "color"],
    "Intake Type": ["Intake Type", "intake_type"],
    "Intake Condition": ["Intake Condition", "intake_condition"],
    "intake_time": ["intake_time", "DateTime", "intake_datetime", "intake_date"],
    "intake_month": ["intake_month", "month"],
    "shelter_count": ["shelter_count"],
    "shelter_count_same": ["shelter_count_same"],
    "intakes_prev_7d": ["intakes_prev_7d"],
}
REQUIRED = ["Animal Type", "Sex upon Intake", "Breed", "Color", "Intake Type",
            "Intake Condition"]
ANIMAL_TYPES = {"cat": "Cat", "dog": "Dog"}
MONTHS = {m.lower(): i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], start=1)}
OUTPUT_COLUMNS = ["rank", "Animal ID", "long_stay_probability", "risk_level",
                  "crowding_filled", "warnings", "error"]


@lru_cache(maxsize=2)
def load_model(path=MODEL_PATH):
    bundle = joblib.load(path)
    bundle["similar_history"] = json.loads(Path(HISTORY_PATH).read_text())
    ref = Path(REFERENCE_PATH)
    bundle["explain_reference"] = (json.loads(ref.read_text())["species"]
                                   if ref.exists() else None)
    return bundle


def _rename(df):
    mapping, seen = {}, set()
    for canon, names in ALIASES.items():
        for name in names:
            if name in df.columns and canon not in seen:
                mapping[name] = canon
                seen.add(canon)
                break
    return df.rename(columns=mapping)


def _month(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).strip().lower()
    if text in MONTHS:
        return MONTHS[text]
    try:
        m = int(float(text))
        return m if 1 <= m <= 12 else np.nan
    except ValueError:
        return np.nan


def prepare(records, bundle):
    """Validate and normalise input rows. Returns (clean frame, warnings, errors)."""
    df = _rename(records.copy()).reset_index(drop=True)
    missing = [c for c in REQUIRED if c not in df.columns]
    if "Age upon Intake" not in df.columns and "age_days" not in df.columns:
        missing.append("Age upon Intake (or age_days)")
    if "intake_time" not in df.columns and "intake_month" not in df.columns:
        missing.append("intake_time (or intake_month)")
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    warnings = [[] for _ in range(len(df))]
    errors = [None] * len(df)
    if "Animal ID" not in df.columns:
        df["Animal ID"] = [f"row {i + 1}" for i in range(len(df))]
    df["Animal ID"] = df["Animal ID"].astype("string").fillna(
        pd.Series([f"row {i + 1}" for i in range(len(df))], dtype="string"))

    kind = df["Animal Type"].astype("string").str.strip().str.lower().map(ANIMAL_TYPES)
    df["Animal Type"] = kind
    for i in np.where(kind.isna())[0]:
        errors[i] = "Animal Type must be Cat or Dog"

    age_source = df["age_days"] if "age_days" in df.columns else df["Age upon Intake"]
    df["age_days"] = [parse_age(v) for v in age_source]
    for i in np.where(pd.isna(df["age_days"]))[0]:
        warnings[i].append("age unknown or unreadable; scored as unknown age")

    month = pd.Series(np.nan, index=df.index)
    if "intake_time" in df.columns:
        times = pd.to_datetime(df["intake_time"].astype("string"), errors="coerce",
                               format="mixed")
        month = times.dt.month.astype(float)
    if "intake_month" in df.columns:   # used where no readable date was given
        month = month.fillna(df["intake_month"].map(_month).astype(float))
    df["intake_month"] = month
    for i in np.where(df["intake_month"].isna())[0]:
        errors[i] = errors[i] or "intake date/month missing or unreadable"

    for col in ["Sex upon Intake", "Intake Type", "Intake Condition", "Breed", "Color"]:
        df[col] = df[col].astype("string").str.strip()
    df["Sex upon Intake"] = df["Sex upon Intake"].fillna("Unknown")
    for i in np.where(df["Intake Type"].isna() | df["Intake Condition"].isna())[0]:
        errors[i] = errors[i] or "Intake Type and Intake Condition are required"

    filled = np.zeros(len(df), dtype=bool)
    filled_cols = [[] for _ in range(len(df))]
    fill = bundle["crowding_fill_by_month"]
    for col in CROWDING:
        values = pd.to_numeric(df[col], errors="coerce") if col in df.columns \
            else pd.Series(np.nan, index=df.index)
        values = values.where(values >= 0)
        gap = values.isna() & df["intake_month"].notna()
        values[gap] = df.loc[gap, "intake_month"].map(lambda m: fill[col][int(m)])
        df[col] = values
        filled |= gap.to_numpy()
        for i in np.where(gap)[0]:
            filled_cols[i].append(col)
    for i in np.where(filled)[0]:
        warnings[i].append(f"{', '.join(filled_cols[i])} not given; used the historical "
                           "median for the intake month")
    return df, warnings, errors, filled


def _level(p, bundle):
    if p >= bundle["threshold_high"]:
        return "High"
    if p >= bundle["threshold_flag"]:
        return "Medium"
    return "Low"


def predict_batch(records, bundle=None):
    """Score many intakes and rank them, highest probability first.

    records: pandas DataFrame (e.g. an uploaded CSV). Bad rows do not stop the batch:
    they get an `error`, no probability, and are listed after the scored rows.
    Raises ValueError only when a required column is missing from the whole upload.
    """
    bundle = bundle or load_model()
    if len(records) == 0:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    df, warnings, errors, filled = prepare(records, bundle)
    ok = np.array([e is None for e in errors])
    prob = np.full(len(df), np.nan)
    if ok.any():
        X = build_features(df.loc[ok])
        prob[ok] = bundle["pipeline"].predict_proba(X)[:, 1]
    out = pd.DataFrame({
        "Animal ID": df["Animal ID"],
        "long_stay_probability": np.round(prob, 4),
        "risk_level": [None if np.isnan(p) else _level(p, bundle) for p in prob],
        "crowding_filled": filled,
        "warnings": ["; ".join(w) for w in warnings],
        "error": errors,
    })
    out = out.sort_values("long_stay_probability", ascending=False, na_position="last",
                          kind="stable").reset_index(drop=True)
    out.insert(0, "rank", np.where(out["long_stay_probability"].notna(),
                                   np.arange(1, len(out) + 1), np.nan))
    out["rank"] = out["rank"].astype("Int64")
    return out[OUTPUT_COLUMNS]


def predict_one(record, bundle=None):
    """Score one animal given as a dict. Returns a dict (see docs/model_interface.md)."""
    bundle = bundle or load_model()
    row = predict_batch(pd.DataFrame([record]), bundle).iloc[0]
    result = {k: (None if pd.isna(row[k]) else row[k]) for k in
              ["long_stay_probability", "risk_level", "warnings", "error"]}
    if result["long_stay_probability"] is not None:
        result["long_stay_probability"] = float(result["long_stay_probability"])
    result["crowding_filled"] = bool(row["crowding_filled"])
    if result["error"] is None:
        result["similar_animals"] = similar_animals(record, bundle)
    return result


def explain_one(record, bundle=None, top=3):
    """Inputs that raise this animal's risk most. Each input is swapped for a
    reference and the change in probability is measured:
    - sex, intake type, condition, age and crowding: one typical value
      (neutered male, stray, Normal, 2 years, usual crowding for the month);
    - breed and colour: the average over the common breeds / colours of the same
      species, weighted by frequency (models/explain_reference.json);
    - intake month: the average over all twelve months.
    Model-agnostic and approximate: it explains the model, not the causes of long
    stays, and inputs interact."""
    bundle = bundle or load_model()
    df, _, errors, _ = prepare(pd.DataFrame([record]), bundle)
    if errors[0]:
        raise ValueError(errors[0])
    X = build_features(df)
    model = bundle["pipeline"]
    row = X.iloc[0]
    month = int(df["intake_month"].iloc[0])
    species_ref = (bundle.get("explain_reference") or {}).get(row["Animal Type"])

    # factor name -> (shown value, [(changes, weight), ...])
    factors = {}
    single = [("sex / neuter status", "Sex upon Intake", "Neutered Male"),
              ("intake type", "Intake Type", "Stray"),
              ("intake condition", "Intake Condition", "Normal"),
              ("age", "age_days", 730.5),
              ("shelter crowding", "shelter_count",
               bundle["crowding_fill_by_month"]["shelter_count"][month])]
    for name, col, value in single:
        if row[col] != value:
            factors[name] = (record_value(df, col), [({col: value}, 1.0)])
    if species_ref:
        for name, source in [("breed", "Breed"), ("color", "Color")]:
            refs = species_ref[name]
            changes = [({k: v for k, v in r.items() if k != "weight"}, r["weight"])
                       for r in refs]
            factors[name] = (record_value(df, source), changes)
    factors["intake month"] = (month, [({"intake_month": float(m)}, 1 / 12)
                                       for m in range(1, 13)])

    # Score every alternative in one call.
    alts, owners = [X], [None]
    for name, (_, changes) in factors.items():
        for change, weight in changes:
            alt = X.copy()
            for col, value in change.items():
                alt[col] = value
            alts.append(alt)
            owners.append((name, weight))
    probs = model.predict_proba(pd.concat(alts, ignore_index=True))[:, 1]
    p0 = probs[0]
    reference = {name: 0.0 for name in factors}
    for (name, weight), p in zip(owners[1:], probs[1:]):
        reference[name] += weight * p

    effects = [{"input": name, "value": factors[name][0],
                "raises_probability_by": round(float(p0 - reference[name]), 4)}
               for name in factors]
    effects.sort(key=lambda e: -e["raises_probability_by"])
    return [e for e in effects if e["raises_probability_by"] >= 0.005][:top]


def record_value(df, col):
    v = df[col].iloc[0]
    return None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)


def similar_animals(record, bundle=None):
    """Median stay and long-stay share of past animals in the most specific group
    (species, age group, intake type, intake condition) with at least 30 animals."""
    bundle = bundle or load_model()
    hist = bundle["similar_history"]
    df, _, _, _ = prepare(pd.DataFrame([record]), bundle)
    age = df["age_days"].iloc[0]
    if pd.isna(age):
        group = "unknown"
    else:
        group = hist["age_groups"][int(np.searchsorted(
            [60, 365.25, 7 * 365.25], age, side="left"))]
    values = [df["Animal Type"].iloc[0], group, df["Intake Type"].iloc[0],
              df["Intake Condition"].iloc[0]]
    for level in range(len(values), 0, -1):
        key = " | ".join(map(str, values[:level]))
        if key in hist["groups"]:
            return {"group": dict(zip(hist["keys"][:level], values[:level])),
                    **hist["groups"][key]}
    return None
