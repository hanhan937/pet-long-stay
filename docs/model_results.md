# Model results (Zhenglong)

Reproduce: `uv sync`, then `uv run python src/prepare_pet_data.py`,
`uv run python src/crowding.py`, `uv run python src/train_model.py`.
Full log: `docs/model_results_output.txt`; every number below: `docs/model_results.json`.
Data: the cleaned 162,320 labeled intakes (32,850 long stays, 20.2%) from the current
`prepare_pet_data.py`, raw snapshot ending 2025-05. Unmatched intakes stay excluded.

## Setup

- **Splits**: the two saved columns. `split` = 80/20 grouped by Animal ID (129,856 /
  32,464). `split_time` = intakes 2013-2022 train (138,258, 18.8% long) vs 2023-2024 test
  (21,036, 30.2% long), with test visits of animals seen in training removed.
- **Inputs**: only what is known at intake. `FEATURE_COLUMNS` plus three derived from
  them (primary breed without "Mix", primary colour word, mixed-breed and multi-colour
  flags) and three crowding counts (below). Age stays missing when unknown; the trees
  route missing values on their own, so unknown age keeps its own signal.
- **Model**: scikit-learn `HistGradientBoostingClassifier`, categories ordinal-encoded
  (categories seen fewer than 30 times are pooled), no class weights.
- **Selection**: 10 hyperparameter settings, 3-fold CV **grouped by Animal ID** on the
  grouped-split training rows only, scored by ROC AUC. Chosen: learning rate 0.05,
  127 leaves, min 20 samples per leaf, 400 iterations (CV AUC 0.814). The two largest
  tree sizes were both best; going from 63 to 127 leaves added only +0.006 CV AUC and
  nothing on the time split, so we stopped there.
- **Threshold**: chosen on out-of-fold training predictions to maximise balanced
  accuracy. The test set is scored once with that fixed threshold.
- **Baselines**: majority class; the team logistic regression Model B, retrained with
  the notebook's exact code (threshold 0.5 on class-balanced scores, as in the notebook);
  and a "staff rule" that flags every obvious case (defined below).

## Main comparison (test sets)

ROC AUC and PR AUC use predicted probabilities; PR AUC is scikit-learn
`average_precision_score`. Recall, precision and F1 are for the long-stay class.

**Grouped split** (test 32,464, 20.2% long)

| model | balanced acc. | recall | precision | F1 | ROC AUC | PR AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Majority class | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 | 0.202 |
| Staff rule (flag obvious) | 0.605 | 0.507 | 0.303 | 0.379 | 0.605 | 0.253 |
| LogReg Model B (team baseline) | 0.664 | 0.650 | 0.339 | 0.445 | 0.724 | 0.371 |
| Gradient boosting, no crowding | 0.717 | 0.764 | 0.370 | 0.498 | 0.790 | 0.505 |
| **Gradient boosting + crowding (final)** | **0.740** | 0.754 | **0.410** | **0.532** | **0.822** | **0.581** |

Final model confusion matrix (threshold 0.204): TN 18,780, FP 7,114, FN 1,617, TP 4,953.
ROC AUC gain over LogReg: +0.098, 95% interval [+0.093, +0.103] (300 bootstrap
resamples of test animals).

**Time split** (test 2023-2024, 21,036, 30.2% long)

| model | balanced acc. | recall | precision | F1 | ROC AUC | PR AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Majority class | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 | 0.302 |
| Staff rule (flag obvious) | 0.572 | 0.551 | 0.369 | 0.442 | 0.572 | 0.339 |
| LogReg Model B (team baseline) | 0.604 | 0.619 | 0.394 | 0.482 | 0.647 | 0.410 |
| Gradient boosting, no crowding | 0.644 | 0.665 | 0.433 | 0.525 | 0.701 | 0.481 |
| **Gradient boosting + crowding (final)** | **0.653** | **0.732** | 0.427 | **0.539** | **0.710** | 0.480 |

ROC AUC gain over LogReg: +0.063, 95% interval [+0.056, +0.070].

Confusion-matrix counts for every model are in `docs/model_results.json` (`tn/fp/fn/tp`).

![comparison](../figures/model_1_comparison.png)

## Non-obvious long stays (instructor feedback)

Defined in code **before** any test result was looked at
(`train_model.py`, `OBVIOUS_AGE_DAYS`): an intake is *obvious* if the animal is under
2 months old, its age is unknown, or its intake condition is anything but Normal.
*Non-obvious* = at least 2 months old, known age, Normal condition (66% of intakes).
The staff rule flags exactly the obvious cases, so its recall on non-obvious cases is 0
by construction.

| subgroup / split | model | balanced acc. | recall | precision | ROC AUC | PR AUC |
| --- | --- | --- | --- | --- | --- | --- |
| non-obvious, grouped (21,464; 15.1% long) | LogReg | 0.627 | 0.438 | 0.296 | 0.704 | 0.302 |
| | final | 0.699 | 0.601 | 0.346 | 0.786 | 0.398 |
| non-obvious, time (11,544; 24.7% long) | LogReg | 0.574 | 0.367 | 0.355 | 0.624 | 0.360 |
| | final | 0.638 | 0.588 | 0.383 | 0.696 | 0.424 |

The final model finds about 60% of the long stays that a "young / sick / unknown age"
rule would miss entirely, versus 37-44% for the logistic regression.
The proposal also promised a check on adopted animals only (outcome is used only to pick
the subgroup, never as an input): grouped ROC AUC 0.743 -> 0.828, time 0.691 -> 0.736
(see the JSON for all columns).

## Crowding feature (instructor suggestion)

`src/crowding.py` computes, at each intake time *t*: `shelter_count` (cats + dogs whose
stay started before *t* and had not ended by *t*), the same count for the animal's
species, and `intakes_prev_7d`. Whether an animal had left by *t* is known at *t*, so no
information about the scored animal's own future is used. Median 899 animals in the
system, with a strong season pattern (low each January). Long-stay rate rises from 16% in
the least crowded fifth of intakes to 22% in the most crowded.

Effect (ablation above): ROC AUC +0.032 on the grouped split, +0.009 on the time split;
on the time split PR AUC is unchanged. Crowding helps most within the same period and
much less when predicting a later period.

Limitations: counts in the first ~90 days (before 2013-12-30, 3,861 intakes) are too
low because animals already present on 2013-10-01 are not in the data; "in the system"
includes foster care; visits with no matched outcome count as present until their next
intake, the end of the data, or 365 days, whichever is first (a heuristic). At prediction
time the shelter must supply the counts; otherwise the app uses the historical monthly
median and says so.

## Probabilities, risk levels and calibration

The model is trained without class weights, so its scores can be read as probabilities
if they are calibrated. Out-of-fold expected calibration error (10 quantile bins) is
0.010 on training data and 0.011 on the grouped test set (mean predicted 0.200 vs
observed 0.202). **On the time split the model under-predicts**: mean predicted 0.254 vs
observed 0.302 (ECE 0.070), because the long-stay rate jumped from 18.8% to 30.2% after
2022. Rankings are still useful (AUC 0.71), but in a period like 2023-2024 the absolute
probabilities are too low.

![calibration](../figures/model_2_calibration.png)

Risk levels for the app (final model, thresholds from out-of-fold predictions on all
labeled rows): **Medium** if probability >= 0.207 (the balanced-accuracy threshold),
**High** if >= 0.316 (the lowest score at which at least half of past animals scoring that
high stayed over 30 days). How they behaved on held-out data:

| level | grouped test: n, long-stay rate | time test: n, long-stay rate |
| --- | --- | --- |
| High | 7,671, 50.4% | 7,074, 49.0% |
| Medium | 4,396, 24.7% | 3,831, 31.0% |
| Low | 20,397, 7.9% | 10,131, 16.9% |

(The per-split tables used thresholds fitted on that split's training rows.)

## Deployed model

`models/long_stay_model.joblib`, version 1.0.0: same configuration refitted on all
162,320 labeled rows (intakes 2013-10-01 to 2025-04-04). Its out-of-fold scores on those
rows: balanced accuracy 0.738, ROC AUC 0.818. App interface: `docs/model_interface.md`.

## Caveats and what is not covered

- The time split is a retrospective check. Training rows from late 2022 have outcomes
  that were only known in early 2023, so it is not a strict "as of 2023-01-01" simulation.
- Only intakes with a matched outcome are labeled (696 eligible intakes excluded, mostly
  2024-2025); recent long stays may be under-represented.
- Hyperparameters were tuned on the grouped split's training rows and reused for the
  time split (refitted on time-split training rows; thresholds from time-split training
  rows only).
- No test on data after the 2025 snapshot; no fairness analysis by breed group.
