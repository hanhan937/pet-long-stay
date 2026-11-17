"""
CS 6983 project proposal - data reality check for the pet long-stay project.

What this script does:
  1. Loads the Austin Animal Center intake and outcome CSVs.
  2. Keeps cats and dogs, removes duplicate records.
  3. Matches each intake to the first outcome after it (same Animal ID),
     and rejects the match if the animal came back in before that outcome.
  4. Creates the label long_stay = 1 if the stay is longer than 30 days.
  5. Prints the numbers the proposal needs and saves a target plot.
  6. Splits train/test and scores a majority-class baseline.

Put the two downloaded CSVs in data/raw/ and run from the repo root:
    uv run python src/prepare_pet_data.py
Outputs:
    figures/target_distribution.png
    data/processed/pets_long_stay_clean.csv
"""

import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold

LONG_STAY_DAYS = 30      # label threshold (the team can change it)
RANDOM_STATE = 42        # makes the split and the random row reproducible
N_SPLITS = 5             # one fold of 5 = about 20% test

FEATURE_COLUMNS = ["Animal Type", "age_days", "Sex upon Intake", "Breed", "Color",
                   "Intake Type", "Intake Condition", "intake_month"]
# age_days is NaN for negative ages and "0 years" (1,168 rows in this snapshot).
# "0 years" has a much higher long-stay rate than other young animals. Models
# must preserve missing-age information with a missing indicator or an unknown
# age group; they must not simply impute the median.
# outcome_time, outcome_type, outcome_date_only, los_days, long_stay, split, split_time,
# and Animal ID must never be used as model inputs.

# Paths are relative to the repo root (run the script from there).
RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
FIGURES_DIR = "figures"
PLOT_PATH = os.path.join(FIGURES_DIR, "target_distribution.png")
CLEAN_PATH = os.path.join(PROCESSED_DIR, "pets_long_stay_clean.csv")


def header(title):
    print("\n" + "=" * 70 + "\n" + title + "\n" + "=" * 70)


def find_csv(keyword):
    files = [f for f in glob.glob(os.path.join(RAW_DIR, "*.csv"))
             if keyword.lower() in os.path.basename(f).lower()]
    if len(files) != 1:
        sys.exit(f"Expected exactly one CSV with '{keyword}' in its name in {RAW_DIR}/, "
                 f"found: {files}")
    return files[0]


# Some outcome timestamps end with a UTC offset (e.g. "-05:00") while most have none.
# Mixing the two makes pandas drop the naive ones, so we strip any trailing offset
# and treat every timestamp as Austin local time (naive datetime).
UTC_OFFSET_RE = r"(?:Z|[+-]\d{2}:\d{2})$"
MAX_UNPARSEABLE_SHARE = 0.01


def count_utc_offsets(series):
    return int(series.astype("string").str.strip().str.contains(
        UTC_OFFSET_RE, regex=True, na=False).sum())


def parse_dt(series):
    text = series.astype("string").str.strip().str.replace(UTC_OFFSET_RE, "", regex=True)
    try:
        return pd.to_datetime(text, format="mixed", errors="coerce")
    except (TypeError, ValueError):
        return pd.to_datetime(text, errors="coerce")


UNIT_DAYS = {"day": 1, "week": 7, "month": 30.44, "year": 365.25}


def age_to_days(text):
    """'2 years' -> 730.5, '3 weeks' -> 21. Returns NaN if it cannot parse."""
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


def calendar_day_matches(matched, out_small):
    """Match midnight outcomes by calendar day, with chronological ownership."""
    animals = set(out_small.loc[out_small["outcome_date_only"], "Animal ID"])
    outcomes_by_animal = {}
    for outcome_idx, animal, timestamp, date_only in (
            out_small[out_small["Animal ID"].isin(animals)]
            .sort_values("outcome_time")
            [["Animal ID", "outcome_time", "outcome_date_only"]].itertuples(name=None)):
        outcomes_by_animal.setdefault(animal, []).append((outcome_idx, timestamp, date_only))

    assignments = {}
    used = set()
    visits = matched[matched["Animal ID"].isin(animals)].sort_values(
        ["Animal ID", "intake_time"])
    for visit_idx, animal, intake_time, next_intake_time in (
            visits[["Animal ID", "intake_time", "next_intake_time"]].itertuples(name=None)):
        assignments[visit_idx] = np.nan
        for outcome_idx, outcome_time, date_only in outcomes_by_animal.get(animal, []):
            if outcome_idx in used:
                continue
            after_intake = outcome_time >= intake_time or (
                date_only and outcome_time.date() >= intake_time.date())
            if not after_intake:
                continue
            # Retain the first candidate even if it follows re-entry, for diagnostics.
            assignments[visit_idx] = outcome_idx
            if pd.isna(next_intake_time) or outcome_time <= next_intake_time:
                # The earlier visit owns a boundary outcome; later visits skip it.
                used.add(outcome_idx)
            break

    candidates = out_small.reindex(list(assignments.values())).copy()
    candidates.index = list(assignments)
    return candidates


def match_visits(intake, outcome, cutoff):
    """Return visit candidates with final valid_match flags using the existing policy.

    Inputs contain parsed intake_time/outcome_time and have already been cleaned
    and deduplicated. The cutoff controls eligibility for shared-outcome handling.
    Importing this module does not read data or write pipeline outputs.
    """
    outcome = outcome.copy()
    # Step 1: select the first forward candidate and check the next intake boundary.
    intake = intake.sort_values(["Animal ID", "intake_time"])
    intake["next_intake_time"] = intake.groupby("Animal ID")["intake_time"].shift(-1)

    # Every matched outcome at exactly 00:00:00 is flagged, including "-05:00"
    # date-only records and other midnight records: 3,613 matched flags, not 3,584.
    outcome["outcome_date_only"] = outcome["outcome_time"].eq(outcome["outcome_time"].dt.normalize())
    out_small = outcome[["Animal ID", "outcome_time", "Outcome Type", "Animal Type",
                         "outcome_date_only"]].rename(
        columns={"Outcome Type": "outcome_type", "Animal Type": "outcome_animal_type"})
    matched = pd.merge_asof(
        intake.sort_values("intake_time"),
        out_small.sort_values("outcome_time"),
        left_on="intake_time", right_on="outcome_time",
        by="Animal ID", direction="forward")

    has_outcome = matched["outcome_time"].notna()
    before_next = matched["next_intake_time"].isna() | (
        matched["outcome_time"] <= matched["next_intake_time"])
    matched["valid_match"] = has_outcome & before_next

    eligible = matched["intake_time"] <= cutoff
    df = matched[eligible & matched["valid_match"]].copy()
    # Step 2: re-match later visits that share a boundary outcome.
    # Tie rule: if one outcome is shared by two intakes (its time equals the next intake time),
    # the outcome closes the EARLIER stay. Re-match the later intake to the first outcome
    # strictly after its intake time, as long as it is before that animal's next intake.
    order = df.sort_values(["Animal ID", "intake_time"])
    later_idx = order.index[order.duplicated(subset=["Animal ID", "outcome_time"], keep="first")]
    out_cols = [c for c in out_small.columns if c != "Animal ID"]

    later = df.loc[later_idx].drop(columns=out_cols).reset_index()
    rematched = pd.merge_asof(
        later.sort_values("intake_time"),
        out_small.sort_values("outcome_time"),
        left_on="intake_time", right_on="outcome_time",
        by="Animal ID", direction="forward", allow_exact_matches=False,
    ).set_index("index")

    ok = rematched["outcome_time"].notna() & (
        rematched["next_intake_time"].isna()
        | (rematched["outcome_time"] <= rematched["next_intake_time"]))
    print(f"Later intakes sharing an outcome: {len(later_idx):,}; "
          f"re-matched: {ok.sum():,}; dropped: {(~ok).sum():,}")

    keep_idx = rematched.index[ok]
    df.loc[keep_idx, out_cols] = rematched.loc[keep_idx, out_cols]
    df = df.drop(index=rematched.index[~ok])
    assert not df.duplicated(subset=["Animal ID", "outcome_time"]).any(), \
        "An outcome was assigned to more than one intake after re-matching."

    # Step 3: apply same-day date-only matching after the shared-outcome re-match.
    # Keep the existing shared-outcome fix for precise timestamps, then apply the
    # calendar-day policy to every visit of animals with date-only outcomes.
    matched.loc[rematched.index, out_cols] = rematched[out_cols]
    calendar_matches = calendar_day_matches(matched, out_small)
    for col in out_cols:
        matched.loc[calendar_matches.index, col] = calendar_matches[col].to_numpy()

    has_outcome = matched["outcome_time"].notna()
    before_next = matched["next_intake_time"].isna() | (
        matched["outcome_time"] <= matched["next_intake_time"])
    matched["valid_match"] = has_outcome & before_next
    # This is the final matching result; only valid, eligible visits are labeled.
    df = matched[eligible & matched["valid_match"]].copy()
    df["outcome_date_only"] = df["outcome_date_only"].astype(bool)
    reused = df.duplicated(subset=["Animal ID", "outcome_time"]).sum()
    assert reused == 0, "An outcome was assigned to more than one intake."
    assert (df["outcome_animal_type"].isin(["Cat", "Dog"])
            & df["outcome_animal_type"].eq(df["Animal Type"])).all(), \
        "A matched outcome has an invalid or inconsistent species."
    return matched


def assign_time_split(df):
    """Assign intake-year splits, keeping training animals out of the test set."""
    years = df["intake_time"].dt.year
    split_time = pd.Series("none", index=df.index, name="split_time")
    split_time.loc[years.between(2013, 2022)] = "train"
    split_time.loc[years.isin([2023, 2024])] = "test"
    train_animals = set(df.loc[split_time.eq("train"), "Animal ID"])
    overlapping_test = split_time.eq("test") & df["Animal ID"].isin(train_animals)
    split_time.loc[overlapping_test] = "none"
    test_animals = set(df.loc[split_time.eq("test"), "Animal ID"])
    assert not train_animals & test_animals, \
        "An Animal ID appears in both time-based train and test."
    return split_time, int(overlapping_test.sum())


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ----------------------------------------------------------------------
    header("1. LOAD")
    intake_file, outcome_file = find_csv("intake"), find_csv("outcome")
    intake = pd.read_csv(intake_file, low_memory=False)
    outcome = pd.read_csv(outcome_file, low_memory=False)

    intake.columns = intake.columns.str.strip()
    outcome.columns = outcome.columns.str.strip()
    print(f"Intake file : {intake_file}  -> {len(intake):,} rows")
    print(f"Outcome file: {outcome_file} -> {len(outcome):,} rows")
    print("Intake columns :", list(intake.columns))
    print("Outcome columns:", list(outcome.columns))

    needed_in = ["Animal ID", "DateTime", "Animal Type", "Intake Type", "Intake Condition",
                 "Sex upon Intake", "Age upon Intake", "Breed", "Color"]
    needed_out = ["Animal ID", "DateTime", "Outcome Type", "Animal Type"]
    missing = [c for c in needed_in if c not in intake.columns] + \
              [c for c in needed_out if c not in outcome.columns]
    if missing:
        sys.exit(f"These expected columns were not found: {missing}. "
                 "Compare with the column lists above and edit the names in the script.")

    print("\nMissing values (share) in intake columns we use:")
    print(intake[needed_in].isna().mean().round(4).to_string())

    # ----------------------------------------------------------------------
    header("2. CLEAN: cats and dogs only, remove duplicates")
    print(f"Rows with a trailing UTC offset (stripped; treated as Austin local time): "
          f"intake {count_utc_offsets(intake['DateTime']):,}, "
          f"outcome {count_utc_offsets(outcome['DateTime']):,}")
    intake["intake_time"] = parse_dt(intake["DateTime"])
    outcome["outcome_time"] = parse_dt(outcome["DateTime"])
    print(f"Unparseable dates: intake {intake['intake_time'].isna().sum():,}, "
          f"outcome {outcome['outcome_time'].isna().sum():,}")
    for name, col in [("intake", intake["intake_time"]), ("outcome", outcome["outcome_time"])]:
        share = col.isna().mean()
        if share > MAX_UNPARSEABLE_SHARE:
            sys.exit(f"Stopping: {share:.2%} of {name} dates could not be parsed "
                     f"(limit {MAX_UNPARSEABLE_SHARE:.0%}). Check the DateTime format.")
    intake = intake.dropna(subset=["intake_time"])
    outcome = outcome.dropna(subset=["outcome_time"])

    print("\nAnimal types in intake data:")
    print(intake["Animal Type"].value_counts().to_string())
    intake = intake[intake["Animal Type"].isin(["Dog", "Cat"])].copy()

    n_before_in, n_before_out = len(intake), len(outcome)
    intake = intake.drop_duplicates(subset=["Animal ID", "intake_time"])
    outcome = outcome.drop_duplicates(subset=["Animal ID", "outcome_time"])
    print(f"\nCat/dog intakes after removing duplicates: {len(intake):,} "
          f"(removed {n_before_in - len(intake):,})")
    print(f"Outcomes after removing duplicates: {len(outcome):,} "
          f"(removed {n_before_out - len(outcome):,})")

    visits = intake.groupby("Animal ID").size()
    print(f"Unique cat/dog animals: {len(visits):,}")
    print(f"Animals with more than one intake: {(visits > 1).sum():,} "
          f"({(visits > 1).mean():.1%}); max intakes for one animal: {visits.max()}")

    # ----------------------------------------------------------------------
    header("3. MATCH each intake to its outcome")
    # Rule: first outcome at or after the intake, for the same Animal ID,
    # and it must happen before the animal's next intake.
    data_end = max(intake["intake_time"].max(), outcome["outcome_time"].max())
    cutoff = data_end - pd.Timedelta(days=LONG_STAY_DAYS)
    print(f"Data ends: {data_end}. Intakes after {cutoff.date()} are excluded, because "
          f"a {LONG_STAY_DAYS}-day stay could not be observed yet.")
    print(f"Eligible intakes: {(intake['intake_time'] <= cutoff).sum():,}")
    matched = match_visits(intake, outcome, cutoff)
    eligible = matched["intake_time"] <= cutoff
    has_outcome = matched["outcome_time"].notna()
    before_next = matched["next_intake_time"].isna() | (
        matched["outcome_time"] <= matched["next_intake_time"])
    df = matched[eligible & matched["valid_match"]].copy()
    df["outcome_date_only"] = df["outcome_date_only"].astype(bool)
    reused = df.duplicated(subset=["Animal ID", "outcome_time"]).sum()
    print(f"  matched to an outcome          : {len(df):,} ({len(df) / eligible.sum():.1%})")
    # The 664 intakes with no outcome after intake are excluded. They are
    # concentrated in 2024 (138) and 2025 (347), which may underrepresent
    # long stays in recent years.
    print(f"  no outcome after intake        : {(eligible & ~has_outcome).sum():,}")
    print(f"  next outcome is after re-entry : {(eligible & has_outcome & ~before_next).sum():,}")
    print(f"Reused outcomes: {reused:,}")

    unmatched = matched[eligible & ~matched["valid_match"]]
    if len(unmatched):
        print("\nUnmatched eligible intakes by year (check whether they cluster):")
        print(unmatched["intake_time"].dt.year.value_counts().sort_index().to_string())

    # ----------------------------------------------------------------------
    header("4. LABEL: long_stay")
    df["los_days"] = (df["outcome_time"] - df["intake_time"]).dt.total_seconds() / 86400
    same_day_date_only = df["outcome_date_only"] & (
        df["outcome_time"].dt.normalize() == df["intake_time"].dt.normalize())
    df.loc[same_day_date_only, "los_days"] = 0
    df["long_stay"] = (df["los_days"] > LONG_STAY_DAYS).astype(int)

    df["age_days"] = df["Age upon Intake"].map(age_to_days)
    negative_age = df["age_days"] < 0
    zero_years = df["Age upon Intake"].eq("0 years")
    df.loc[negative_age | zero_years, "age_days"] = np.nan
    print(f"Negative ages set to NaN: {negative_age.sum():,}")
    print(f'"0 years" ages set to NaN: {zero_years.sum():,}')
    missing_sex = df["Sex upon Intake"].isna()
    df["Sex upon Intake"] = df["Sex upon Intake"].fillna("Unknown")
    print(f"Missing Sex upon Intake values replaced with Unknown: {missing_sex.sum():,}")
    wildlife_intake = df["Intake Type"].eq("Wildlife")
    df.loc[wildlife_intake, "Intake Type"] = "Other"
    print(f"Intake Type values recoded from Wildlife to Other: {wildlife_intake.sum():,}")
    df["intake_month"] = df["intake_time"].dt.month

    print(f"Final labeled rows: {len(df):,}")
    counts = df["long_stay"].value_counts().sort_index()
    print(f"long_stay = 0 (<= {LONG_STAY_DAYS} days): {counts.get(0, 0):,} "
          f"({counts.get(0, 0) / len(df):.1%})")
    print(f"long_stay = 1 (>  {LONG_STAY_DAYS} days): {counts.get(1, 0):,} "
          f"({counts.get(1, 0) / len(df):.1%})")

    plt.figure(figsize=(6, 4))
    bars = plt.bar([f"<= {LONG_STAY_DAYS} days (0)", f"> {LONG_STAY_DAYS} days (1)"],
                   [counts.get(0, 0), counts.get(1, 0)], color=["#7aa6c2", "#d98c5f"])
    for bar in bars:
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{int(bar.get_height()):,}\n({bar.get_height() / len(df):.1%})",
                 ha="center", va="bottom")
    plt.title("Distribution of long_stay (cats and dogs, Austin Animal Center)")
    plt.ylabel("Number of intakes")
    plt.margins(y=0.15)
    plt.tight_layout()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    plt.savefig(PLOT_PATH, dpi=200)
    print(f"Saved plot: {PLOT_PATH}")

    # ----------------------------------------------------------------------
    header("5. POSSIBLE SURPRISES (pick the one your team finds most interesting)")
    print("Length of stay in days:")
    print(df["los_days"].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.99]).round(1).to_string())
    print(f"Share leaving within 1 day: {(df['los_days'] < 1).mean():.1%}")
    print(f"Missing age_days after cleaning: {df['age_days'].isna().sum():,}; "
          f"negative ages remaining: {(df['age_days'] < 0).sum():,}")
    print(f"Distinct breeds: {df['Breed'].nunique():,}; distinct colors: {df['Color'].nunique():,}")
    for col in ["Animal Type", "Intake Type", "Intake Condition", "outcome_type"]:
        print(f"\nlong_stay rate by {col} (rate, count):")
        table = df.groupby(col)["long_stay"].agg(["mean", "size"])
        print(table.sort_values("size", ascending=False).head(10).round(3).to_string())
    print("\nNote: outcome_type is only known AFTER the stay. It is useful for "
          "understanding the data but must NOT be used as a model input.")

    # ----------------------------------------------------------------------
    header("6. ONE ROW, EXPLAINED (random row)")
    show = ["Animal ID", "Animal Type", "Breed", "Color", "Sex upon Intake",
            "Age upon Intake", "Intake Type", "Intake Condition", "intake_time",
            "outcome_time", "outcome_type", "los_days", "long_stay"]
    print(df[show].sample(1, random_state=RANDOM_STATE).T.to_string())

    # ----------------------------------------------------------------------
    header("7. TRAIN/TEST SPLIT GROUPED BY ANIMAL ID AND BASELINE")
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(sgkf.split(df, df["long_stay"], groups=df["Animal ID"]))
    df["split"] = "train"
    df.iloc[test_idx, df.columns.get_loc("split")] = "test"
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    shared = set(train["Animal ID"]) & set(test["Animal ID"])
    assert not shared, "An Animal ID appears in both train and test."
    print(f"Animals in both sets: {len(shared):,}; "
          f"test rows from those animals: {test['Animal ID'].isin(shared).sum():,}")
    majority = int(train["long_stay"].mode()[0])
    pred = np.full(len(test), majority)
    y = test["long_stay"]
    print(f"Train rows: {len(train):,}; test rows: {len(test):,}")
    print(f"Majority class in training set: {majority}")
    print(f"Baseline accuracy          : {accuracy_score(y, pred):.3f}")
    print(f"Baseline balanced accuracy : {balanced_accuracy_score(y, pred):.3f}")
    print(f"Baseline recall (long_stay): {recall_score(y, pred, zero_division=0):.3f}")
    print(f"Baseline F1 (long_stay)    : {f1_score(y, pred, zero_division=0):.3f}")

    # ----------------------------------------------------------------------
    header("8. TIME-BASED SPLIT AND BASELINE")
    df["split_time"], excluded_test_rows = assign_time_split(df)
    for split_value in ["train", "test", "none"]:
        part = df[df["split_time"] == split_value]
        print(f"split_time = {split_value}: {len(part):,} rows; "
              f"long-stay rate: {part['long_stay'].mean():.1%}")
    print(f"Time-based test rows set to none because of Animal ID overlap: "
          f"{excluded_test_rows:,}")
    time_train = df[df["split_time"] == "train"]
    time_test = df[df["split_time"] == "test"]
    time_shared = set(time_train["Animal ID"]) & set(time_test["Animal ID"])
    print(f"Animals in both time-based sets: {len(time_shared):,}")
    assert len(time_train) and len(time_test), \
        "The time-based split must contain both train and test rows."
    time_majority = int(time_train["long_stay"].mode()[0])
    time_pred = np.full(len(time_test), time_majority)
    time_y = time_test["long_stay"]
    print(f"Time-based majority class in training set: {time_majority}")
    print(f"Time-based baseline accuracy          : "
          f"{accuracy_score(time_y, time_pred):.3f}")
    print(f"Time-based baseline balanced accuracy : "
          f"{balanced_accuracy_score(time_y, time_pred):.3f}")

    # ----------------------------------------------------------------------
    keep = ["Animal ID", "Animal Type", "Breed", "Color", "Sex upon Intake",
            "Age upon Intake", "age_days", "Intake Type", "Intake Condition",
            "intake_time", "intake_month", "outcome_time", "outcome_type",
            "outcome_date_only", "los_days", "long_stay", "split", "split_time"]
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df[keep].to_csv(CLEAN_PATH, index=False)
    print(f"\nSaved cleaned data for the team: {CLEAN_PATH}")


if __name__ == "__main__":
    main()
