"""Small examples exercising the production visit matcher and time split."""

import pandas as pd
import pytest

from src.prepare_pet_data import assign_time_split, match_visits, parse_dt


def matched_visits(intake_times, outcome_times):
    intake = pd.DataFrame({
        "Animal ID": ["A"] * len(intake_times),
        "Animal Type": ["Dog"] * len(intake_times),
        "intake_time": parse_dt(pd.Series(intake_times)),
    })
    outcome = pd.DataFrame({
        "Animal ID": ["A"] * len(outcome_times),
        "Animal Type": ["Dog"] * len(outcome_times),
        "Outcome Type": ["Adoption"] * len(outcome_times),
        "outcome_time": parse_dt(pd.Series(outcome_times)),
    })
    result = match_visits(intake, outcome, pd.Timestamp("2026-01-01"))
    valid = result[result["valid_match"]].sort_values("intake_time")
    assert not valid.duplicated(["Animal ID", "outcome_time"]).any()
    return valid


@pytest.mark.parametrize("outcome_time", [
    "2020-01-01T00:00:00-05:00",
    "2020-01-01T00:00:00",
])
def test_same_day_date_only_outcome(outcome_time):
    result = matched_visits(["2020-01-01 12:00"], [outcome_time])

    assert len(result) == 1
    assert result.iloc[0]["outcome_time"] == pd.Timestamp("2020-01-01")
    assert bool(result.iloc[0]["outcome_date_only"])


def test_date_only_outcome_on_earlier_date_does_not_match():
    result = matched_visits(["2020-01-02 12:00"], ["2020-01-01 00:00"])

    assert result.empty


def test_shared_minute_outcome_closes_earlier_visit_and_rematches_later_visit():
    result = matched_visits(
        ["2020-01-01 12:00", "2020-01-02 12:00"],
        ["2020-01-02 12:00", "2020-01-03 13:00"],
    )

    assert result["outcome_time"].tolist() == [
        pd.Timestamp("2020-01-02 12:00"), pd.Timestamp("2020-01-03 13:00"),
    ]


def test_intervening_intake_without_outcome_rejects_earlier_visit():
    result = matched_visits(
        ["2020-01-01 12:00", "2020-01-02 12:00"], ["2020-01-03 13:00"],
    )

    assert result["intake_time"].tolist() == [pd.Timestamp("2020-01-02 12:00")]
    assert result.iloc[0]["outcome_time"] == pd.Timestamp("2020-01-03 13:00")


@pytest.mark.parametrize("outcomes, expected", [
    (["2020-01-03 12:00", "2020-01-02 12:00"], "2020-01-02 12:00"),
    (["2020-01-02 12:00", "2020-01-01 00:00"], "2020-01-01 00:00"),
])
def test_earliest_eligible_candidate_wins_regardless_of_input_order(outcomes, expected):
    result = matched_visits(["2020-01-01 12:00"], outcomes)

    assert len(result) == 1
    assert result.iloc[0]["outcome_time"] == pd.Timestamp(expected)


def test_date_only_outcome_is_not_reused_by_two_same_day_intakes():
    result = matched_visits(
        ["2020-01-01 08:00", "2020-01-01 16:00"],
        ["2020-01-01 00:00", "2020-01-01 18:00"],
    )

    assert result["outcome_time"].tolist() == [
        pd.Timestamp("2020-01-01 00:00"), pd.Timestamp("2020-01-01 18:00"),
    ]


def test_time_split_excludes_test_visits_of_training_animals():
    frame = pd.DataFrame({
        "Animal ID": ["repeat", "repeat", "repeat", "early", "last_train",
                      "test_2023", "test_2024", "excluded_2025"],
        "intake_time": pd.to_datetime([
            "2020-01-01", "2023-01-01", "2024-01-01", "2013-10-01",
            "2022-12-31", "2023-01-01", "2024-12-31", "2025-01-01",
        ]),
    })

    split_time, excluded = assign_time_split(frame)

    assert split_time.tolist() == ["train", "none", "none", "train", "train",
                                   "test", "test", "none"]
    assert excluded == 2
    train_animals = set(frame.loc[split_time.eq("train"), "Animal ID"])
    test_animals = set(frame.loc[split_time.eq("test"), "Animal ID"])
    assert not train_animals & test_animals
