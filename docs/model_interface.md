# Model interface for the Streamlit app

Everything the app needs is in `src/predict.py`. The app never builds features or
touches the model directly.

```python
import pandas as pd
import streamlit as st
from src.predict import load_model, predict_one, predict_batch, explain_one, similar_animals

@st.cache_resource
def get_model():
    return load_model()            # reads models/long_stay_model.joblib once

bundle = get_model()
```

To regenerate the model: `uv run python src/prepare_pet_data.py`, then
`uv run python src/crowding.py`, then `uv run python src/train_model.py`.
The committed model was trained with the package versions pinned in `uv.lock`
(scikit-learn version is stored in the bundle as `sklearn_version`). Load it with the
same environment (`uv sync`).

## 1. Weekly batch: `predict_batch(df, bundle)`

Input: a DataFrame, for example from `pd.read_csv(uploaded_file)`. One row per intake.
Output: one row per input row, **sorted by risk, highest first**:

| column | meaning |
| --- | --- |
| `rank` | 1 = highest probability. Empty for rows with an error. |
| `Animal ID` | copied from the input; `row N` (1-based upload order) if missing |
| `long_stay_probability` | estimated probability that the stay is longer than 30 days (0-1) |
| `risk_level` | `Low` / `Medium` / `High` (cut-offs below) |
| `crowding_filled` | True if the crowding numbers were not given and a monthly median was used |
| `warnings` | text, `; `-separated. The row was still scored. |
| `error` | text if the row could not be scored; then probability, level and rank are empty |

Rows with errors are listed after all scored rows; the batch never fails because of one
bad row. It raises `ValueError("Missing required columns: [...]")` only when a required
column is absent from the whole file. An empty DataFrame returns an empty result with the
columns above. Repeated Animal IDs are scored separately (each row is one intake).

Suggested display: show the table, colour `risk_level`, show `warnings`/`error` text, and
offer `out.to_csv(index=False)` as a download.

## 2. One animal: `predict_one(record, bundle)`

`record` is a dict with the same fields. Returns

```python
{"long_stay_probability": 0.47, "risk_level": "Medium", "warnings": "...",
 "error": None, "crowding_filled": True,
 "similar_animals": {"group": {"Animal Type": "Cat", "age_group": "under 2 months",
                               "Intake Type": "Stray", "Intake Condition": "Sick"},
                     "n": 1234, "long_stay_rate": 0.31, "median_stay_days": 18.0}}
```

`similar_animals` is the most specific historical group (species, age group, intake type,
intake condition) with at least 30 past animals; it falls back to broader groups and is
`None` if even species alone has fewer than 30.

`explain_one(record, bundle)` returns up to 3 inputs that raise this animal's probability
the most, e.g. `[{"input": "age", "value": 21.0, "raises_probability_by": 0.12}, ...]`.
It swaps one input at a time for a reference and measures the change:
- sex, intake type, condition, age and crowding: a typical value (neutered male, stray,
  Normal, 2 years old, median crowding for the month);
- breed and colour: the average over the 30 most common breeds / 20 most common colours
  of the same species, weighted by frequency (`models/explain_reference.json`, built by
  `src/explain_reference.py`);
- intake month: the average over the twelve months.

Inputs that raise the probability by less than half a point are left out. Possible
`input` names: `age`, `breed`, `color`, `sex / neuter status`, `intake type`,
`intake condition`, `intake month`, `shelter crowding`. It describes the model, not
causes, and is approximate because inputs interact.

## 3. Input fields

Column names are matched exactly as listed (the Austin open-data export names work as is;
extra columns such as `Name` or `Found Location` are ignored).

| field (accepted names) | required | values |
| --- | --- | --- |
| `Animal Type` (`animal_type`) | yes | `Cat` or `Dog` (case-insensitive). Anything else is an error. |
| `Age upon Intake` (`age`) or `age_days` | yes (column) | `"3 weeks"`, `"2 years"`, `"5 months"`, `"10 days"`, or a number of days. Blank, negative, unreadable or `"0 years"` = unknown age: scored, with a warning (unknown age is a real signal, not an error). |
| `Sex upon Intake` (`sex`) | yes (column) | `Intact Male`, `Intact Female`, `Neutered Male`, `Spayed Female`, `Unknown`. Blank -> `Unknown`. |
| `Breed` | yes (column) | free text as in the shelter system, e.g. `Labrador Retriever Mix`, `Domestic Shorthair`. Unseen breeds are allowed. |
| `Color` | yes (column) | free text, e.g. `Black/White`, `Brown Tabby`. Unseen colours are allowed. |
| `Intake Type` | yes | `Stray`, `Owner Surrender`, `Public Assist`, `Abandoned`, `Euthanasia Request`, `Other`. Blank is an error; unseen values are scored as unknown. |
| `Intake Condition` | yes | `Normal`, `Injured`, `Sick`, `Nursing`, `Neonatal`, `Medical`, `Aged`, `Pregnant`, `Feral`, `Behavior`, `Other`, ... Blank is an error. |
| `intake_time` (`DateTime`, `intake_date`) or `intake_month` | yes (one of them) | a date/time, or month as `1`-`12` or `"May"`. Only the month is used. Unreadable -> error. |
| `shelter_count` | optional | cats + dogs in the shelter (including foster) when this animal arrived |
| `shelter_count_same` | optional | same count for this animal's species |
| `intakes_prev_7d` | optional | cats + dogs taken in during the 7 days before |

Crowding: if a crowding field is missing or invalid, the model uses the historical median
for that intake month and sets `crowding_filled = True`. For real use the shelter can read
these counts from its own system on the intake day. In the single-animal form they can be
optional number inputs.

## 4. Label, threshold and risk levels

- Label: `long_stay = 1` if the stay is longer than 30 days, from the cleaned data
  (`src/prepare_pet_data.py`); intakes without a valid outcome match are excluded.
- `risk_level`: `High` if probability >= `bundle["threshold_high"]`, `Medium` if
  >= `bundle["threshold_flag"]`, otherwise `Low`.
  - `threshold_flag` maximises balanced accuracy on out-of-fold predictions
    (3-fold CV grouped by Animal ID). This is the "flag for attention" cut-off used in the
    reported balanced accuracy, recall and precision.
  - `threshold_high` is the lowest score at which at least half of past animals scoring
    that high actually stayed over 30 days (out-of-fold).
  - Both come from training data only; actual values and how often each level occurred
    are in `docs/model_results.md`.
- Ranking: rows are ordered by `long_stay_probability`. The probability is from an
  unweighted model and was checked for calibration (see results); it is an estimate
  for the 2013-2025 Austin data and may be off if shelter operations change.

## 5. Not covered

- The model has not been checked on data after the snapshot (last intake 2025-04-04).
- No monitoring, retraining schedule or authentication; this is a course prototype.
- `explain_one` and `similar_animals` are descriptive aids, not causal explanations.
