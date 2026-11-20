"""
Model development and evaluation for the pet long-stay project.

What it does (run from the repo root after prepare_pet_data.py and crowding.py):
    uv run python src/train_model.py

  1. Reproduces the baselines on both saved splits: majority class and the team's
     logistic regression Model B (notebooks/02_logreg_baseline.ipynb, same code).
  2. Tunes a histogram gradient-boosted tree model with 3-fold cross-validation
     grouped by Animal ID, inside the training rows only.
  3. Picks the decision threshold and the risk-level cut-offs from out-of-fold
     predictions on the training rows only. The test rows are scored once at the end.
  4. Reports both splits, an ablation without the crowding features, the
     "non-obvious" subgroup the instructor asked for, and calibration.
  5. Refits the chosen configuration on every labeled row and saves the model
     that src/predict.py serves to the Streamlit app.

Outputs:
  models/long_stay_model.joblib      fitted pipeline + thresholds + metadata
  models/similar_history.json        aggregate stats for "how similar animals fared"
  docs/model_results.json            every number in docs/model_results.md
  docs/model_results_output.txt      this script's printed log (written by tee)
  figures/model_1_comparison.png, figures/model_2_calibration.png
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.crowding import CROWDING_PATH  # noqa: E402
from src.features import CATEGORICAL, CROWDING, MODEL_INPUTS, NUMERIC, build_features  # noqa: E402
from src.prepare_pet_data import CLEAN_PATH, FEATURE_COLUMNS, RANDOM_STATE  # noqa: E402

MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "long_stay_model.joblib"
HISTORY_PATH = MODEL_DIR / "similar_history.json"
RESULTS_PATH = ROOT / "docs" / "model_results.json"
FIG_DIR = ROOT / "figures"
CV_FOLDS = 3
MODEL_VERSION = "1.0.0"

# Hyperparameter grid for the tree model. Chosen by grouped CV on training rows only.
GRID = [dict(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=leaf, max_iter=it)
        for lr, it in [(0.05, 400), (0.1, 200)]
        for leaves in [15, 63]
        for leaf in [20, 200]]
# The first run picked the largest tree size, so larger trees were added to check
# the optimum is not at the edge of the grid.
GRID += [dict(learning_rate=0.05, max_leaf_nodes=127, min_samples_leaf=leaf, max_iter=400)
         for leaf in [20, 50]]

# Subgroups are defined here, before looking at any test result.
# "Obvious" = cases staff would already flag at intake without a model:
# very young (< 2 months), any non-Normal intake condition, or unknown age.
OBVIOUS_AGE_DAYS = 60
AGE_LABELS = ["under 2 months", "2-12 months", "1-7 years", "7+ years"]


# ---------------------------------------------------------------------------
# Data
def load_data():
    df = pd.read_csv(ROOT / CLEAN_PATH, parse_dates=["intake_time", "outcome_time"])
    crowd = pd.read_csv(CROWDING_PATH, parse_dates=["intake_time"])
    df = df.merge(crowd, on=["Animal ID", "intake_time"], how="left", validate="one_to_one")
    assert df[CROWDING].notna().all().all(), "Run src/crowding.py first (missing rows)."
    return df


def obvious_mask(df):
    return (df["age_days"].isna() | (df["age_days"] < OBVIOUS_AGE_DAYS)
            | df["Intake Condition"].ne("Normal"))


# ---------------------------------------------------------------------------
# Models
def logreg_model_b():
    """The team baseline, copied from notebooks/02_logreg_baseline.ipynb (Model B)."""
    numeric = ["log_age"]
    high = ["Breed", "Color"]
    cats = [c for c in FEATURE_COLUMNS if c not in ["age_days"] + high] + \
        ["type_x_age", "type_x_month"]
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cats),
        ("high", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200), high),
    ])
    return Pipeline([("pre", pre),
                     ("clf", LogisticRegression(class_weight="balanced", max_iter=3000))])


def logreg_features(data):
    out = data.copy()
    out["log_age"] = np.log1p(out["age_days"])
    out["age_group"] = pd.cut(out["age_days"], [-0.1, 60, 365.25, 7 * 365.25, np.inf],
                              labels=AGE_LABELS).astype("string").fillna("unknown")
    out["intake_month"] = out["intake_month"].astype(str)
    out["type_x_age"] = out["Animal Type"] + " | " + out["age_group"]
    out["type_x_month"] = out["Animal Type"] + " | " + out["intake_month"]
    return out


def tree_model(params, use_crowding=True):
    numeric = NUMERIC + (CROWDING if use_crowding else [])
    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                               encoded_missing_value=np.nan, min_frequency=30,
                               max_categories=200), CATEGORICAL),
        ("num", "passthrough", numeric),
    ])
    clf = HistGradientBoostingClassifier(
        categorical_features=list(range(len(CATEGORICAL))), early_stopping=False,
        l2_regularization=1.0, random_state=RANDOM_STATE, **params)
    return Pipeline([("pre", pre), ("clf", clf)])


def grouped_folds(data, n=CV_FOLDS):
    sgkf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=RANDOM_STATE)
    return list(sgkf.split(data, data["long_stay"], groups=data["Animal ID"]))


def oof_predict(make, X, y, folds):
    oof = np.full(len(y), np.nan)
    for tr, va in folds:
        oof[va] = make().fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[va])[:, 1]
    return oof


# ---------------------------------------------------------------------------
# Thresholds and metrics
def best_ba_threshold(y, prob):
    """Threshold that maximises balanced accuracy (chosen on training OOF only)."""
    grid = np.unique(np.quantile(prob, np.linspace(0.01, 0.99, 197)))
    ba = [balanced_accuracy_score(y, prob >= t) for t in grid]
    return float(grid[int(np.argmax(ba))])


def high_risk_threshold(y, prob, target_precision=0.5):
    """Lowest score at which at least half of the animals scoring that high stayed long."""
    order = np.argsort(-prob)
    hits = np.cumsum(np.asarray(y)[order])
    precision = hits / np.arange(1, len(order) + 1)
    ok = np.where(precision >= target_precision)[0]
    if not len(ok):
        return None
    return float(prob[order][ok.max()])


def expected_calibration_error(y, prob, bins=10):
    edges = np.quantile(prob, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, prob, side="right") - 1, 0, bins - 1)
    y = np.asarray(y)
    err = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(y[m].mean() - prob[m].mean())
    return float(err)


def scores(y, prob, threshold):
    y = np.asarray(y)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    two_classes = len(np.unique(y)) == 2
    return {
        "n": int(len(y)), "positives": int(y.sum()), "prevalence": float(y.mean()),
        "threshold": float(threshold),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred) if two_classes else np.nan,
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, prob) if two_classes else np.nan,
        "pr_auc_average_precision": average_precision_score(y, prob) if two_classes else np.nan,
        "flagged_share": float(pred.mean()),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def paired_bootstrap_auc_diff(y, p_new, p_old, groups, reps=300, seed=RANDOM_STATE):
    """95% interval for AUC(new) - AUC(old), resampling animals (not rows)."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(groups)
    rows_of = pd.Series(np.arange(len(codes))).groupby(codes).apply(np.array).to_numpy()
    y = np.asarray(y)
    diffs = []
    for _ in range(reps):
        pick = np.concatenate(rows_of[rng.integers(0, len(uniq), len(uniq))])
        if y[pick].min() == y[pick].max():
            continue
        diffs.append(roc_auc_score(y[pick], p_new[pick]) - roc_auc_score(y[pick], p_old[pick]))
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def fmt(row):
    return (f"BA {row['balanced_accuracy']:.3f}  recall {row['recall']:.3f}  "
            f"precision {row['precision']:.3f}  F1 {row['f1']:.3f}  "
            f"ROC AUC {row['roc_auc']:.3f}  PR AUC {row['pr_auc_average_precision']:.3f}  "
            f"(n={row['n']:,}, long={row['prevalence']:.1%}, thr={row['threshold']:.3f})")


# ---------------------------------------------------------------------------
def tune(train):
    X, y = build_features(train), train["long_stay"]
    folds = grouped_folds(train)
    results = []
    for params in GRID:
        aucs = []
        for tr, va in folds:
            m = tree_model(params).fit(X.iloc[tr], y.iloc[tr])
            aucs.append(roc_auc_score(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1]))
        results.append({**params, "cv_roc_auc": float(np.mean(aucs)),
                        "cv_roc_auc_sd": float(np.std(aucs))})
        print(f"  {params} -> CV ROC AUC {np.mean(aucs):.4f} (sd {np.std(aucs):.4f})")
    best = max(results, key=lambda r: r["cv_roc_auc"])
    params = {k: best[k] for k in GRID[0]}
    print(f"Chosen: {params}")
    return params, results


def evaluate_split(df, split_col, params):
    train, test = df[df[split_col] == "train"], df[df[split_col] == "test"]
    assert not set(train["Animal ID"]) & set(test["Animal ID"])
    y_tr, y_te = train["long_stay"], test["long_stay"]
    folds = grouped_folds(train)
    X_tr, X_te = build_features(train), build_features(test)
    out = {"train_rows": len(train), "test_rows": len(test),
           "train_prevalence": float(y_tr.mean()), "test_prevalence": float(y_te.mean())}
    rows, probs = {}, {}

    maj = float(y_tr.mode()[0])
    rows["Majority class"] = scores(y_te, np.full(len(y_te), maj), 0.5)

    lr = logreg_model_b().fit(logreg_features(train), y_tr)
    probs["LogReg Model B (team baseline)"] = lr.predict_proba(logreg_features(test))[:, 1]
    rows["LogReg Model B (team baseline)"] = scores(
        y_te, probs["LogReg Model B (team baseline)"], 0.5)

    rule = obvious_mask(test).astype(float).to_numpy()
    rows["Staff rule (flag obvious cases)"] = scores(y_te, rule, 0.5)

    thresholds = {}
    for name, crowd in [("Gradient boosting, no crowding", False),
                        ("Gradient boosting + crowding", True)]:
        oof = oof_predict(lambda c=crowd: tree_model(params, c), X_tr, y_tr, folds)
        thr = best_ba_threshold(y_tr, oof)
        model = tree_model(params, crowd).fit(X_tr, y_tr)
        probs[name] = model.predict_proba(X_te)[:, 1]
        rows[name] = scores(y_te, probs[name], thr)
        thresholds[name] = {"flag": thr, "high": high_risk_threshold(y_tr, oof),
                            "oof_ece": expected_calibration_error(y_tr, oof),
                            "oof_brier": float(brier_score_loss(y_tr, oof))}
    final = "Gradient boosting + crowding"
    base = "LogReg Model B (team baseline)"
    p = probs[final]
    out["calibration_test"] = {
        "mean_predicted": float(p.mean()), "observed_rate": float(y_te.mean()),
        "ece": expected_calibration_error(y_te, p),
        "brier": float(brier_score_loss(y_te, p))}
    out["auc_diff_vs_logreg_95ci"] = paired_bootstrap_auc_diff(
        y_te, p, probs[base], test["Animal ID"])

    sub = {}
    obvious = obvious_mask(test).to_numpy()
    adopted = test["outcome_type"].eq("Adoption").to_numpy()
    for label, mask in [("non_obvious", ~obvious), ("obvious", obvious),
                        ("adopted_only (analysis only)", adopted)]:
        sub[label] = {
            name: scores(y_te[mask], probs[name][mask],
                         thresholds[name]["flag"] if name in thresholds else 0.5)
            for name in [base, "Gradient boosting, no crowding", final]}
    out.update(models=rows, thresholds=thresholds, subgroups=sub)
    out["_probs"] = probs
    out["_y"] = y_te.to_numpy()
    return out


def risk_level_check(y, prob, flag, high):
    level = np.where(prob >= high, "High", np.where(prob >= flag, "Medium", "Low"))
    tab = pd.DataFrame({"level": level, "y": y}).groupby("level")["y"].agg(["size", "mean"])
    return {k: {"n": int(v["size"]), "long_stay_rate": float(v["mean"])}
            for k, v in tab.iterrows()}


def fit_final(df, params):
    """Refit on all labeled rows. Thresholds come from grouped OOF on the same rows."""
    X, y = build_features(df), df["long_stay"]
    oof = oof_predict(lambda: tree_model(params), X, y, grouped_folds(df))
    flag, high = best_ba_threshold(y, oof), high_risk_threshold(y, oof)
    model = tree_model(params).fit(X, y)
    month = df["intake_time"].dt.month
    fill = {col: {int(m): float(v) for m, v in df.groupby(month)[col].median().items()}
            for col in CROWDING}
    bundle = {
        "pipeline": model, "model_inputs": MODEL_INPUTS, "version": MODEL_VERSION,
        "threshold_flag": flag, "threshold_high": high,
        "crowding_fill_by_month": fill,
        "trained_on": {"rows": int(len(df)), "positives": int(y.sum()),
                       "first_intake": str(df["intake_time"].min()),
                       "last_intake": str(df["intake_time"].max()),
                       "clean_data": str(CLEAN_PATH)},
        "params": params, "sklearn_version": sklearn.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label": "long_stay = 1 if the stay is longer than 30 days",
    }
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    return bundle, oof


def similar_history(df):
    """Median stay and long-stay share for groups of past animals (n >= 30 only)."""
    data = df.assign(age_group=pd.cut(df["age_days"], [-0.1, 60, 365.25, 7 * 365.25, np.inf],
                                      labels=AGE_LABELS).astype("string").fillna("unknown"))
    keys = ["Animal Type", "age_group", "Intake Type", "Intake Condition"]
    out = {}
    for level in range(len(keys), 0, -1):
        cols = keys[:level]
        g = data.groupby(cols, observed=True).agg(
            n=("long_stay", "size"), long_stay_rate=("long_stay", "mean"),
            median_stay_days=("los_days", "median"))
        g = g[g["n"] >= 30]
        for idx, row in g.iterrows():
            idx = idx if isinstance(idx, tuple) else (idx,)
            out[" | ".join(map(str, idx))] = {
                "n": int(row["n"]), "long_stay_rate": round(float(row["long_stay_rate"]), 4),
                "median_stay_days": round(float(row["median_stay_days"]), 1)}
    HISTORY_PATH.write_text(json.dumps({"keys": keys, "age_groups": AGE_LABELS,
                                        "groups": out}, indent=1))
    return len(out)


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["Majority class", "LogReg Model B (team baseline)",
             "Gradient boosting, no crowding", "Gradient boosting + crowding"]
    colors = ["#c3c2b7", "#9ec5f0", "#6f9fd8", "#2a78d6"]
    metrics = ["balanced_accuracy", "recall", "f1", "roc_auc", "pr_auc_average_precision"]
    labels = ["balanced acc.", "recall", "F1", "ROC AUC", "PR AUC"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, split in zip(axes, ["grouped", "time"]):
        x = np.arange(len(metrics))
        for i, (name, color) in enumerate(zip(names, colors)):
            vals = [results[split]["models"][name][m] for m in metrics]
            ax.bar(x + (i - 1.5) * 0.2, vals, width=0.19, color=color, label=name)
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 1)
        ax.set_title(f"{split} split test set")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_1_comparison.png", dpi=200)

    fig, ax = plt.subplots(figsize=(5, 5))
    for split, color in [("grouped", "#2a78d6"), ("time", "#d98c5f")]:
        p = results[split]["_probs"]["Gradient boosting + crowding"]
        y = results[split]["_y"]
        edges = np.quantile(p, np.linspace(0, 1, 11))
        idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, 9)
        ax.plot([p[idx == b].mean() for b in range(10)], [y[idx == b].mean() for b in range(10)],
                "o-", color=color, label=f"{split} test")
    ax.plot([0, 1], [0, 1], "--", color="#a3a29c")
    ax.set_xlabel("Mean predicted probability (decile)")
    ax.set_ylabel("Observed long-stay rate")
    ax.set_title("Calibration, final model")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_2_calibration.png", dpi=200)


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else round(float(obj), 4)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def main():
    df = load_data()
    print(f"Rows: {len(df):,}; long-stay rate {df['long_stay'].mean():.1%}")
    print(f"Obvious cases (age < {OBVIOUS_AGE_DAYS} days, unknown age, or non-Normal "
          f"condition): {obvious_mask(df).mean():.1%} of rows")

    print("\n== Tuning on grouped-split training rows (3-fold CV grouped by Animal ID)")
    params, grid_results = tune(df[df["split"] == "train"])

    results = {"grid": grid_results, "params": params}
    for split, col in [("grouped", "split"), ("time", "split_time")]:
        print(f"\n== {split} split ({col})")
        res = evaluate_split(df, col, params)
        results[split] = res
        print(f"train {res['train_rows']:,} ({res['train_prevalence']:.1%} long), "
              f"test {res['test_rows']:,} ({res['test_prevalence']:.1%} long)")
        for name, row in res["models"].items():
            print(f"  {name:34s} {fmt(row)}")
        print(f"  AUC gain vs LogReg, 95% CI (animal bootstrap): "
              f"{res['auc_diff_vs_logreg_95ci']}")
        print(f"  thresholds (from training OOF): {res['thresholds']}")
        print(f"  calibration on test: {res['calibration_test']}")
        for label, models in res["subgroups"].items():
            print(f"  subgroup {label}:")
            for name, row in models.items():
                print(f"    {name:34s} {fmt(row)}")
        th = res["thresholds"]["Gradient boosting + crowding"]
        if th["high"] is not None:
            res["risk_levels_test"] = risk_level_check(
                res["_y"], res["_probs"]["Gradient boosting + crowding"],
                th["flag"], th["high"])
            print(f"  risk levels on test: {res['risk_levels_test']}")

    print("\n== Final model on all labeled rows")
    bundle, oof = fit_final(df, params)
    print(f"flag threshold {bundle['threshold_flag']:.3f}, high threshold "
          f"{bundle['threshold_high']}; OOF ECE {expected_calibration_error(df['long_stay'], oof):.4f}")
    results["final_model"] = {k: bundle[k] for k in
                              ["version", "threshold_flag", "threshold_high", "trained_on",
                               "params", "sklearn_version", "created_utc"]}
    results["final_model"]["oof_scores"] = scores(df["long_stay"], oof, bundle["threshold_flag"])
    results["final_model"]["oof_risk_levels"] = risk_level_check(
        df["long_stay"].to_numpy(), oof, bundle["threshold_flag"], bundle["threshold_high"])
    print(f"OOF risk levels: {results['final_model']['oof_risk_levels']}")
    print(f"Similar-history groups saved: {similar_history(df)}")
    plot(results)
    RESULTS_PATH.write_text(json.dumps(to_jsonable(results), indent=1))
    print(f"Saved {MODEL_PATH.relative_to(ROOT)}, {RESULTS_PATH.relative_to(ROOT)}, figures")


if __name__ == "__main__":
    main()
