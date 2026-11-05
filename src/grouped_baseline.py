"""
CS 6983 project proposal - grouped train/test split and the numbers for Section 4.

What this script does:
  1. Loads the cleaned data written by prepare_pet_data.py.
  2. Shows how many animals appear in both sets under the row-level split.
  3. Splits 80/20 grouped by Animal ID, so repeat visits of one animal stay
     in the same set, and scores the majority-class baseline on it.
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
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5             # one fold of 5 = about 20% test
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
    print(f"Animals in both sets: {len(shared):,}; "
          f"test rows from those animals: {test['Animal ID'].isin(shared).sum():,}")


if not os.path.exists(CLEAN_PATH):
    sys.exit(f"{CLEAN_PATH} not found. Run src/prepare_pet_data.py first.")
df = pd.read_csv(CLEAN_PATH)
print(f"Loaded {CLEAN_PATH}: {len(df):,} rows")

# ----------------------------------------------------------------------
header("1. ROW-LEVEL SPLIT (as in prepare_pet_data.py)")
train, test = train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE,
                               stratify=df["long_stay"])
id_overlap(train, test)

# ----------------------------------------------------------------------
header("2. SPLIT GROUPED BY ANIMAL ID AND BASELINE")
sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
train_idx, test_idx = next(sgkf.split(df, df["long_stay"], groups=df["Animal ID"]))
train, test = df.iloc[train_idx], df.iloc[test_idx]
id_overlap(train, test)
score_baseline(train, test)

# ----------------------------------------------------------------------
header("3. LONG-STAY RATES USED IN SECTION 4")
# Negative ages are data-entry errors and "0 years" only means under one year,
# so both are left out of the age groups.
ages = df[(df["age_days"] >= 0) & (df["Age upon Intake"] != "0 years")]
age_group = pd.cut(ages["age_days"], [-0.1, 60, 365.25, 7 * 365.25, np.inf],
                   labels=["under 2 months", "2-12 months", "1-7 years", "7+ years"])
print("long_stay rate by age group (rate, count):")
print(ages.groupby(age_group, observed=True)["long_stay"].agg(["mean", "size"]).round(3).to_string())
for col in ["Intake Condition", "Intake Type"]:
    print(f"\nlong_stay rate by {col} (rate, count):")
    table = df.groupby(col)["long_stay"].agg(["mean", "size"])
    print(table.sort_values("size", ascending=False).head(6).round(3).to_string())
