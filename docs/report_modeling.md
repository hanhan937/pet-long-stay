# Report draft: modeling and evaluation (Zhenglong)

Draft text for the final report's modeling and evaluation sections. Edit freely to fit the
page limit. Every number comes from `docs/model_results.json` (main results) or
`docs/model_checks.json` (extra checks); scripts: `src/train_model.py`, `src/model_checks.py`.

---

## Method

**Task.** For each cat or dog intake we predict whether the stay will exceed 30 days
(`long_stay`, 20.2% of 162,320 labeled intakes). Our user ranks a weekly list of new
arrivals to decide who gets scarce promotion slots and foster homes, so a calibrated risk
score and a good ranking matter more than an exact number of days. Regression on the number
of days was rejected because stays are extremely skewed. Survival analysis would handle
animals whose outcome is not yet known, and we list it as future work (see Limitations).

**Inputs.** We use only information available at intake: species, age, sex and
spay/neuter status, intake type, intake condition, intake month, breed and colour. From
these we derive the primary breed (without "Mix") and the primary colour word, and we
add mixed-breed and multi-colour flags. Categories seen fewer than 30 times in training
are pooled. Unknown age stays missing rather than imputed, because unknown age is itself
informative (unknown age is often a stray with no history). Following the instructor's suggestion, we add three
crowding counts at the moment of intake:
- cats and dogs in the system,
- animals of the same species in the system,
- intakes in the previous 7 days.

The counts use only stays that started before the intake and had not ended by then.

**Evaluation design.** We use two held-out test sets:
- a split grouped by Animal ID (80/20), so that repeat visits of one animal are never in
  both sets;
- a chronological split: trained on 2013–2022 and tested on 2023–2024, to test robustness
  to the post-pandemic change (the long-stay rate rose from 18.8% to 30.2%).

All tuning and threshold choices use 3-fold cross-validation grouped by Animal ID, on
training rows only. Each test set is scored once.

**Metrics.** Balanced accuracy is the primary metric (proposal). We also report long-stay
recall and precision, ROC AUC (ranking quality, which is what the user sees), PR AUC
(more sensitive when positives are rare), and calibration (expected calibration error,
ECE).

**Baselines.**
- The majority class.
- A "staff rule" that flags every obvious case: under 2 months old, unknown age, or a
  non-Normal intake condition. This is what staff can already do without a model.
- The team's logistic regression (Model B), retrained with the notebook's exact code.

**Model choice.** We chose gradient-boosted trees (scikit-learn
`HistGradientBoostingClassifier`) because they match the problem:
- moderate-size tabular data;
- many categorical inputs, including a high-cardinality breed;
- informative missing values;
- interactions, such as age effects that differ by species and season.

Boosted trees handle categories and missing values natively and learn interactions
without hand-built terms. Trained without class weights, they also give probabilities
that can be shown to users. The alternatives were set aside for these reasons:
- Linear models need these interactions built by hand.
- Bagged forests usually trail boosting on such data and give less reliable probabilities.
- Neural networks rarely help on tabular data of this size and are harder to explain.

We test this choice directly below: same inputs for logistic regression, and a check on
whether combining models would help.

**Tuning.** Ten settings of learning rate, tree size and minimum leaf size, selected by
grouped CV ROC AUC on the grouped-split training rows. The chosen setting is learning rate
0.05, 127 leaves, minimum leaf size 20, 400 iterations, with CV AUC 0.814 (fold SD about
0.002). It lies at the edge of the grid, but growing from 63 to 127 leaves added only
0.006 CV AUC and nothing on the chronological split, so we stopped there.

**Class imbalance and thresholds.** Instead of class weights or resampling, which distort
predicted probabilities, we train on the natural class balance and move the decision
threshold. The threshold that maximises balanced accuracy on out-of-fold training
predictions is 0.204 on the grouped split. For the app, the final model (refit on all
rows) uses three risk levels:
- **Medium** from 0.207, the balanced-accuracy threshold;
- **High** from 0.316, the lowest score at which at least half of past animals scoring
  that high stayed over 30 days;
- **Low** below 0.207.

---

## Results

**Main comparison (test sets).**

| split | model | balanced acc. | recall | precision | ROC AUC | PR AUC |
| --- | --- | --- | --- | --- | --- | --- |
| grouped | staff rule | 0.605 | 0.507 | 0.303 | 0.605 | 0.253 |
| grouped | team LogReg (Model B) | 0.664 | 0.650 | 0.339 | 0.724 | 0.371 |
| grouped | **final model** | **0.740** | 0.754 | **0.410** | **0.822** | **0.581** |
| time | staff rule | 0.572 | 0.551 | 0.369 | 0.572 | 0.339 |
| time | team LogReg (Model B) | 0.604 | 0.619 | 0.394 | 0.647 | 0.410 |
| time | **final model** | **0.653** | **0.732** | **0.427** | **0.710** | **0.480** |

The ROC AUC gain over the team model is +0.098 on the grouped split (95% interval
[+0.093, +0.103]) and +0.063 on the time split ([+0.056, +0.070]). Both intervals come from
300 bootstrap resamples of test animals.

**Is the gain from the model or from the new inputs?** We refit logistic regression on
exactly the final model's inputs, with splines for age and crowding and the same threshold
rule (Figure 5).
- On the grouped split, the new inputs lift logistic regression only from 0.724 to 0.729
  ROC AUC, and crowding brings it to 0.740.
- With the same inputs, boosting reaches 0.790 without crowding and 0.822 with it.
- Boosting beats same-input logistic regression by +0.082 on the grouped split
  ([+0.077, +0.085]) and by +0.055 on the time split ([+0.048, +0.061]).

Most of the gain therefore comes from the model's ability to learn interactions, not from
the new inputs.

**Would combining models help?** Combining (voting or stacking) helps when models make
different mistakes. On out-of-fold training predictions, the errors of the two models are
highly correlated (r = 0.93). A simple average scores lower than boosting alone (CV ROC AUC
0.800 vs 0.814), so we did not combine models. Boosting is itself an ensemble of 400
trees.

**Non-obvious long stays (instructor feedback).** The subgroup was defined in code before
any test result was seen: at least 2 months old, known age, Normal condition (66% of
intakes). By construction, the staff rule catches none of them.

To compare fairly, every model gets the same budget: it flags the same share of animals
as the final model does on training data (about 36% on the grouped split, close to the
staff rule's 34%). At that budget, the share of non-obvious long stays caught is
(Figure 6):

| model | non-obvious long stays caught (grouped test) |
| --- | --- |
| staff rule | 0% |
| team LogReg | 41% |
| LogReg with the same inputs | 47% |
| **final model** | **60%** |

On the time split, the ROC AUC within this subgroup is 0.624 for the team model, 0.668
for same-input logistic regression, and 0.696 for the final model.

**Crowding.** Long stays rise from 16% in the least crowded fifth of intakes to 22% in the
most crowded fifth. Adding crowding raises the final model's ROC AUC by 0.032 on the
grouped split and by 0.009 on the time split. Shuffling the three counts lowers test AUC
by 0.061 (Figure 3). The average effect of crowding alone is small and slightly U-shaped
(Figure 4), so most of its value comes through interactions, for example with season.
The low-count end falls mostly in 2013–2015 and 2020–2022, so it partly reflects those
periods.

**What the model relies on.** Permutation importance on the grouped test set (Figure 3)
ranks the inputs as follows:
1. age (AUC drop 0.161)
2. breed (0.124)
3. crowding (0.061)
4. sex / spay-neuter status (0.043)
5. intake type (0.024)
6. intake condition (0.019)
7. month (0.016)
8. colour (0.012)
9. species (0.002); species adds little once breed is known.

The age curve (Figure 4) matches shelter practice:
- newborns (one week) are high risk (0.38), because they must grow before adoption;
- risk is lowest at 2–3 months (0.08), the prime adoption age;
- risk rises again for adults (about 0.20).

**Calibration.**
- On the grouped split, probabilities match outcomes: mean predicted 0.200 vs observed
  0.202, ECE 0.011 (Figure 2).
- On the time split the model under-predicts: mean predicted 0.254 vs observed 0.302, ECE
  0.070, because the base rate rose after 2022. Rankings remain useful (AUC 0.710), but
  absolute probabilities in such a period are too low.

**Risk levels on held-out data.**
- Grouped split: High 50% long stays, Medium 25%, Low 8%.
- Time split: High 49%, Medium 31%, Low 17%.

**Groups (grouped test set, fixed threshold).**
- **Calibration within groups is good.** Mean predicted risk matches the observed rate
  within 0.04 in every species, age and breed group with at least 200 test animals.
- **Error rates are not equal.** Pit-bull-type dogs have a higher true long-stay rate
  (29% vs 14% for other dogs), so the model flags them far more often. Their recall is
  0.88, but 57% of the pit-bull-type dogs that left within 30 days are also flagged (14%
  for other dogs). Conversely, recall is low for Chihuahuas (0.31), a breed with few long
  stays.
- **What this means here.** A flag in this app means extra help (promotion, foster), not
  a penalty, so over-flagging a group sends it more help. Still, it would be harmful if
  staff read "high risk" as "less adoptable". The app should present the flag as "needs
  extra help".

---

## Limitations

- **Distribution shift.** Probabilities are too low after the 2023 rise in long stays.
  Periodic recalibration on recent intakes, or retraining, would be needed in use.
- **The chronological split is retrospective.** Some late-2022 training outcomes were
  only known in 2023.
- **Unlabeled intakes are excluded.** 696 eligible intakes had no matched outcome, mostly
  in 2024–2025. A survival model would use them as censored observations instead of
  dropping them.
- **Crowding is an approximation.**
  - Counts in the first ~90 days are too low, because animals present before October 2013
    are missing.
  - Foster care counts as "in the system".
  - Unmatched visits count as present until their next intake, the end of the data, or
    365 days, whichever comes first.
  - In use, the shelter must supply the counts; otherwise the app falls back to monthly
    medians and says so.
- **Unequal error rates across breed groups**, as described above.
- **The best tree size is at the edge of the grid.** Further gains looked marginal.
- **No validation on data after the 2025 snapshot.**

## Figures

| file | content |
| --- | --- |
| `figures/model_1_comparison.png` | main comparison, both splits |
| `figures/model_2_calibration.png` | calibration curves |
| `figures/model_3_importance.png` | permutation importance |
| `figures/model_4_dependence.png` | partial dependence for age and crowding |
| `figures/model_5_model_vs_features.png` | gain from inputs vs gain from the model |
| `figures/model_6_non_obvious.png` | non-obvious long stays caught at the same budget |
