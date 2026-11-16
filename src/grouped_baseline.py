"""
CS 6983 project proposal - grouped train/test split and the numbers for Section 4.

What this script does:
  1. Loads the cleaned data written by prepare_pet_data.py.
  2. Reads the saved grouped split and checks that animals never span both sets.
  3. Scores the majority-class baseline on that saved split.
  4. Prints the long_stay rates by age group, intake condition and intake type
     that Section 4 uses as reasons for its predictions.

Run prepare_pet_data.py first, then from the repo root:
    uv run python src/grouped_baseline.py
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, recall_score)

CLEAN_PATH = os.path.join("data", "processed", "pets_long_stay_clean.csv")


def header(title):
    print("\n" + "=" * 70 + "\n" + title + "\n" + "=" * 70)


def score_baseline(train, test):
    majority = int(train["long_stay"].mode()[0])
    pred = np.full(len(test), majority)
    y = test["long_stay"]
    print(f"Train rows: {len(train):,}; test rows: {len(test):,}")
    print(f"Majority class in training set: {majority}")
    print(f"Baseline accuracy          : {accuracy_score(y, pred):.3f}")
    print(f"Baseline balanced accuracy : {balanced_accuracy_score(y, pred):.3f}")
    print(f"Baseline recall (long_stay): {recall_score(y, pred, zero_division=0):.3f}")
    print(f"Baseline F1 (long_stay)    : {f1_score(y, pred, zero_division=0):.3f}")


def id_overlap(train, test):
    shared = set(train["Animal ID"]) & set(test["Animal ID"])
    assert not shared, "An Animal ID appears in both train and test."
    print(f"Animals in both sets: {len(shared):,}; "
          f"test rows from those animals: {test['Animal ID'].isin(shared).sum():,}")


if not os.path.exists(CLEAN_PATH):
    sys.exit(f"{CLEAN_PATH} not found. Run src/prepare_pet_data.py first.")
df = pd.read_csv(CLEAN_PATH)
print(f"Loaded {CLEAN_PATH}: {len(df):,} rows")

# ----------------------------------------------------------------------
header("1. SAVED SPLIT GROUPED BY ANIMAL ID AND BASELINE")
if "split" not in df.columns:
    sys.exit("The split column is missing. Run src/prepare_pet_data.py first.")
assert df["split"].isin(["train", "test"]).all(), "Invalid or missing split assignment."
train, test = df[df["split"] == "train"], df[df["split"] == "test"]
assert len(train) and len(test), "The saved split must contain both train and test rows."
id_overlap(train, test)
score_baseline(train, test)

# ----------------------------------------------------------------------
header("2. LONG-STAY RATES USED IN SECTION 4")
# Invalid and coarse ages were set to NaN during preparation.
ages = df.dropna(subset=["age_days"])
age_group = pd.cut(ages["age_days"], [-0.1, 60, 365.25, 7 * 365.25, np.inf],
                   labels=["under 2 months", "2-12 months", "1-7 years", "7+ years"])
print("long_stay rate by age group (rate, count):")
print(ages.groupby(age_group, observed=True)["long_stay"].agg(["mean", "size"]).round(3).to_string())
for col in ["Intake Condition", "Intake Type"]:
    print(f"\nlong_stay rate by {col} (rate, count):")
    table = df.groupby(col)["long_stay"].agg(["mean", "size"])
    print(table.sort_values("size", ascending=False).head(6).round(3).to_string())
