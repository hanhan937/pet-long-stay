"""Checks for the crowding counts and the app-facing prediction interface."""

import numpy as np
import pandas as pd
import pytest

from src.crowding import count_present
from src.predict import MODEL_PATH, OUTPUT_COLUMNS

needs_model = pytest.mark.skipif(not MODEL_PATH.exists(),
                                 reason="run src/train_model.py first")

KITTEN = {"Animal ID": "A1", "Animal Type": "Cat", "Age upon Intake": "3 weeks",
          "Sex upon Intake": "Intact Male", "Breed": "Domestic Shorthair Mix",
          "Color": "Orange Tabby", "Intake Type": "Stray", "Intake Condition": "Sick",
          "intake_time": "2024-09-04 10:00"}
ADULT_DOG = {"Animal ID": "A2", "Animal Type": "Dog", "Age upon Intake": "2 years",
             "Sex upon Intake": "Neutered Male", "Breed": "Labrador Retriever Mix",
             "Color": "Black/White", "Intake Type": "Public Assist",
             "Intake Condition": "Normal", "intake_time": "2024-09-04 11:00",
             "shelter_count": 900, "shelter_count_same": 500, "intakes_prev_7d": 300}


def test_count_present_uses_only_stays_open_at_t():
    t = pd.to_datetime(["2020-01-01 10:00", "2020-01-02 00:00", "2020-01-03 00:00"])
    intakes = pd.to_datetime(["2020-01-01 08:00", "2020-01-01 09:00", "2020-01-02 00:00"])
    leaves = pd.to_datetime(["2020-01-01 12:00", "2020-01-02 00:00", "2020-01-02 00:00"])
    # 10:00 -> both earlier stays open; midnight 2nd -> both closed (leave == t counts
    # as gone; the zero-length stay at t is not counted); 3rd -> nothing open.
    assert list(count_present(t, intakes, leaves)) == [2, 0, 0]


@needs_model
def test_single_prediction_returns_probability_level_and_history():
    from src.predict import predict_one
    result = predict_one(KITTEN)
    assert result["error"] is None
    assert 0 <= result["long_stay_probability"] <= 1
    assert result["risk_level"] in {"Low", "Medium", "High"}
    assert result["crowding_filled"] is True          # no crowding given
    assert result["similar_animals"]["n"] >= 30


@needs_model
def test_batch_is_ranked_and_keeps_bad_rows():
    from src.predict import predict_batch
    bird = {**ADULT_DOG, "Animal ID": "A3", "Animal Type": "Bird"}
    no_month = {**ADULT_DOG, "Animal ID": "A4", "intake_time": "not a date"}
    unknown_age_new_breed = {**ADULT_DOG, "Animal ID": "A5", "Age upon Intake": "0 years",
                             "Breed": "Never Seen Before Breed"}
    out = predict_batch(pd.DataFrame([ADULT_DOG, bird, KITTEN, no_month,
                                      unknown_age_new_breed, KITTEN]))
    assert list(out.columns) == OUTPUT_COLUMNS
    scored = out[out["error"].isna()]
    assert len(scored) == 4                           # repeated animal scored twice
    assert scored["long_stay_probability"].is_monotonic_decreasing
    assert list(scored["rank"]) == [1, 2, 3, 4]
    assert set(out.loc[out["error"].notna(), "Animal ID"]) == {"A3", "A4"}
    assert out["rank"].iloc[-2:].isna().all()          # errors listed last, no rank
    a5 = out[out["Animal ID"] == "A5"].iloc[0]
    assert "age unknown" in a5["warnings"]


@needs_model
def test_raw_austin_export_columns_are_accepted():
    from src.predict import predict_batch
    raw = pd.DataFrame([{"Animal ID": "A9", "Name": "x", "DateTime": "05/01/2024 08:00:00 AM",
                         "Found Location": "Austin", "Intake Type": "Owner Surrender",
                         "Intake Condition": "Normal", "Animal Type": "Dog",
                         "Sex upon Intake": "Spayed Female", "Age upon Intake": "8 years",
                         "Breed": "Pit Bull", "Color": "Brown"}])
    out = predict_batch(raw)
    assert out["error"].isna().all() and out["long_stay_probability"].notna().all()


@needs_model
def test_empty_and_malformed_uploads():
    from src.predict import predict_batch
    assert predict_batch(pd.DataFrame()).empty
    with pytest.raises(ValueError, match="Missing required columns"):
        predict_batch(pd.DataFrame([{"Animal Type": "Cat"}]))


@needs_model
def test_given_crowding_changes_nothing_but_the_flag_and_score():
    from src.predict import predict_one
    without = predict_one({k: v for k, v in ADULT_DOG.items()
                           if k not in ("shelter_count", "shelter_count_same",
                                        "intakes_prev_7d")})
    given = predict_one(ADULT_DOG)
    assert without["crowding_filled"] and not given["crowding_filled"]
    assert np.isfinite(given["long_stay_probability"])


@needs_model
def test_explain_one_lists_positive_drivers():
    from src.predict import explain_one
    drivers = explain_one(KITTEN)
    assert all(d["raises_probability_by"] > 0 for d in drivers)
    assert len(drivers) <= 3


@needs_model
def test_explain_one_includes_breed():
    """Breed is the second most important input, so a high-risk breed must show up."""
    from src.predict import explain_one
    dog = {**ADULT_DOG, "Breed": "Pit Bull Mix", "Sex upon Intake": "Intact Male"}
    drivers = {d["input"]: d for d in explain_one(dog)}
    assert "breed" in drivers and drivers["breed"]["value"] == "Pit Bull Mix"
