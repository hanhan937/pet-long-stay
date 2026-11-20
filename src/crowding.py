"""
Shelter crowding at the moment of intake (instructor's feature suggestion).

For every cat/dog intake we count, using only what the shelter knew at that moment:
  shelter_count        cats + dogs already in the shelter (intake before t, not yet left at t)
  shelter_count_same   the same count for the animal's own species
  intakes_prev_7d      cats + dogs taken in during the 7 days before t

"Already in the shelter" uses the same visit matching as prepare_pet_data.py.
Whether an animal had left by time t is known at time t, so this does not use
future information about the animal being scored.

Known limitations (also in docs/model_results.md):
  * The data starts on 2013-10-01. Animals already in the shelter on that day are
    missing, so counts in the first weeks are too low (left truncation). Rows before
    BURN_IN_END get crowding_burn_in = 1.
  * Visits without a valid outcome match have no known leave time. They count as
    present until their next intake, the end of the data, or 365 days after intake,
    whichever comes first. Most are 2024-2025 intakes still in the shelter at export.
  * "In the shelter" means still in the shelter's system, which includes foster care.
  * Only cats and dogs are counted. Other species are not in the cleaned data.

Run from the repo root after prepare_pet_data.py:
    uv run python src/crowding.py
Writes data/processed/crowding_features.csv (git-ignored), keyed by Animal ID + intake_time.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.prepare_pet_data import find_csv, match_visits, parse_dt  # noqa: E402

CROWDING_PATH = ROOT / "data" / "processed" / "crowding_features.csv"
CROWDING_COLUMNS = ["shelter_count", "shelter_count_same", "intakes_prev_7d"]
DATA_START = pd.Timestamp("2013-10-01")
BURN_IN_END = DATA_START + pd.Timedelta(days=90)
UNMATCHED_MAX_DAYS = 365


def load_visits():
    """Clean and match intakes exactly like prepare_pet_data.py (steps 1-3)."""
    cwd = os.getcwd()
    os.chdir(ROOT)   # find_csv uses repo-relative paths
    try:
        intake = pd.read_csv(find_csv("intake"), low_memory=False)
        outcome = pd.read_csv(find_csv("outcome"), low_memory=False)
    finally:
        os.chdir(cwd)
    intake.columns = intake.columns.str.strip()
    outcome.columns = outcome.columns.str.strip()
    intake["intake_time"] = parse_dt(intake["DateTime"])
    outcome["outcome_time"] = parse_dt(outcome["DateTime"])
    intake = intake.dropna(subset=["intake_time"])
    outcome = outcome.dropna(subset=["outcome_time"])
    intake = intake[intake["Animal Type"].isin(["Dog", "Cat"])].copy()
    intake = intake.drop_duplicates(subset=["Animal ID", "intake_time"])
    outcome = outcome.drop_duplicates(subset=["Animal ID", "outcome_time"])
    data_end = max(intake["intake_time"].max(), outcome["outcome_time"].max())
    # Cutoff only limits which visits get a label; presence needs every visit.
    return match_visits(intake, outcome, cutoff=data_end)


def count_present(query_times, intake_times, leave_times):
    """Number of stays with intake < t and leave > t, for each query time t.

    leave_times must belong to the same stays as intake_times. Because a stay
    always leaves at or after it starts, stays that started at or after t can only
    have left by t when intake == leave == t, which we correct for explicitly.
    """
    q = np.asarray(query_times, dtype="datetime64[ns]")
    ins = np.sort(np.asarray(intake_times, dtype="datetime64[ns]"))
    outs = np.sort(np.asarray(leave_times, dtype="datetime64[ns]"))
    started = np.searchsorted(ins, q, side="left")
    left = np.searchsorted(outs, q, side="right")
    zero_length = pd.Series(1, index=pd.DatetimeIndex(leave_times)[
        np.asarray(intake_times, dtype="datetime64[ns]")
        == np.asarray(leave_times, dtype="datetime64[ns]")]).groupby(level=0).sum()
    correction = pd.Series(q).map(zero_length).fillna(0).to_numpy()
    return (started - left + correction).astype(int)


def stay_end_times(visits, data_end):
    """When each visit stopped counting as present.

    Matched visits leave at their outcome. A visit whose next outcome comes after
    the animal's next intake left by that next intake at the latest. A visit with
    no outcome at all is treated as still present until the data ends, its next
    intake, or UNMATCHED_MAX_DAYS after intake, whichever is first (most of these
    are 2024-2025 intakes that were probably still in the shelter at export time).
    """
    cap = visits["intake_time"] + pd.Timedelta(days=UNMATCHED_MAX_DAYS)
    end = pd.concat([cap, visits["next_intake_time"].fillna(data_end),
                     pd.Series(data_end, index=visits.index)], axis=1).min(axis=1)
    return visits["outcome_time"].where(visits["valid_match"], end)


def crowding_features(visits, data_end=None):
    """Return one row per visit with the crowding columns."""
    if data_end is None:
        data_end = max(visits["intake_time"].max(), visits["outcome_time"].max())
    visits = visits.assign(leave_time=stay_end_times(visits, data_end))
    known = visits.rename(columns={"outcome_time": "_o", "leave_time": "outcome_time"})
    out = visits[["Animal ID", "Animal Type", "intake_time"]].copy()
    t = out["intake_time"]
    out["shelter_count"] = count_present(t, known["intake_time"], known["outcome_time"])
    out["shelter_count_same"] = 0
    for species in ["Cat", "Dog"]:
        rows = out["Animal Type"].eq(species)
        mine = known[known["Animal Type"].eq(species)]
        out.loc[rows, "shelter_count_same"] = count_present(
            t[rows], mine["intake_time"], mine["outcome_time"])
    all_in = np.sort(visits["intake_time"].to_numpy(dtype="datetime64[ns]"))
    q = t.to_numpy(dtype="datetime64[ns]")
    out["intakes_prev_7d"] = (np.searchsorted(all_in, q, side="left")
                              - np.searchsorted(all_in, q - np.timedelta64(7, "D"), side="left"))
    out["crowding_burn_in"] = (t < BURN_IN_END).astype(int)
    assert (out[CROWDING_COLUMNS] >= 0).all().all(), "Negative crowding count."
    return out.drop(columns=["Animal Type"])


def main():
    visits = load_visits()
    feats = crowding_features(visits)
    print(f"Visits without a known leave time (capped presence): "
          f"{int((~visits['valid_match']).sum()):,}")
    CROWDING_PATH.parent.mkdir(parents=True, exist_ok=True)
    feats.to_csv(CROWDING_PATH, index=False)
    print(f"Visits: {len(feats):,}")
    print(feats[CROWDING_COLUMNS].describe().round(1).to_string())
    print(f"Burn-in rows (before {BURN_IN_END.date()}): {feats['crowding_burn_in'].sum():,}")
    print(f"Saved {CROWDING_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
