"""
Extra checks on the chosen model (run after train_model.py):
    uv run python src/model_checks.py

The model family (gradient boosting) and its settings are already fixed by
train_model.py. This script does not pick a new model. It answers four questions:

  1. Model or features? Does the gain over the team logistic regression come from the
     new features or from the model? Logistic regression is refitted with exactly the
     same inputs as the final model, with the same threshold rule (out-of-fold, training
     rows only), and compared on both test sets.
  2. Would combining models help? The correlation between the out-of-fold predictions
     (and errors) of the best logistic regression and the tree model, on training rows.
     Combining (voting/stacking) only helps when models make different mistakes.
  3. What did the model learn? Permutation importance (drop in ROC AUC when one input
     is shuffled) and partial dependence for age and crowding, grouped split.
  4. Is it fair across groups? Recall, false positive rate, precision and calibration
     by species, age group and breed group, at the model's flag threshold.
     Breed groups are fixed before looking at results: per species, the five most
     common primary breeds in the training rows, everything else "other"; plus a
     pit-bull-type flag (a known adoption-bias concern for shelters).

Outputs: docs/model_checks.json, docs/model_checks_output.txt (via shell redirect),
figures/model_3_importance.png, figures/model_4_dependence.png,
figures/model_5_model_vs_features.png
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import partial_dependence
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import CATEGORICAL, CROWDING, build_features  # noqa: E402
from src.prepare_pet_data import RANDOM_STATE  # noqa: E402
from src.train_model import (AGE_LABELS, FIG_DIR, RESULTS_PATH, best_ba_threshold,  # noqa: E402
                             expected_calibration_error, grouped_folds, load_data,
                             logreg_features, logreg_model_b, obvious_mask, oof_predict,
                             paired_bootstrap_auc_diff, scores, tree_model)

OUT_PATH = ROOT / "docs" / "model_checks.json"
PIT_BULL_WORDS = ("Pit Bull", "Staffordshire")


# ---------------------------------------------------------------------------
def logreg_same_inputs(use_crowding=True):
    """Logistic regression given the same inputs as the final tree model.

    Linear models cannot route missing values or bend curves on their own, so it gets
    the usual help: log age with a missing-age indicator, splines on age and crowding,
    one-hot categories (rare ones pooled, same cut-off of 30 as the trees), month as a
    category. No class weights, so its scores are probabilities like the tree model's.
    """
    cats = CATEGORICAL + ["month_cat"]
    flags = ["breed_is_mix", "color_is_multi"]
    parts = [
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30), cats),
        ("age", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("spline", SplineTransformer(n_knots=6, degree=3))]), ["log_age"]),
        ("flags", "passthrough", flags),
    ]
    if use_crowding:
        parts.append(("crowd", Pipeline([("scale", StandardScaler()),
                                         ("spline", SplineTransformer(n_knots=5, degree=3))]),
                      CROWDING))
    return Pipeline([("pre", ColumnTransformer(parts)),
                     ("clf", LogisticRegression(C=1.0, max_iter=3000))])


def lr_inputs(X):
    out = X.copy()
    out["log_age"] = np.log1p(out["age_days"])
    out["month_cat"] = out["intake_month"].astype("Int64").astype("string")
    for col in CATEGORICAL + ["month_cat"]:   # one-hot needs plain strings, no pd.NA
        out[col] = out[col].astype(object).where(out[col].notna(), "missing")
    return out


def fit_scored(make, X_tr, y_tr, X_te, folds):
    """OOF on training rows -> threshold; fit on all training rows -> test scores."""
    oof = oof_predict(make, X_tr, y_tr, folds)
    thr = best_ba_threshold(y_tr, oof)
    prob = make().fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    return oof, thr, prob


# ---------------------------------------------------------------------------
def model_vs_features(df, params):
    """Question 1 + 2, both splits."""
    out = {}
    keep = {}
    for split, col in [("grouped", "split"), ("time", "split_time")]:
        train, test = df[df[col] == "train"], df[df[col] == "test"]
        y_tr, y_te = train["long_stay"], test["long_stay"]
        folds = grouped_folds(train)
        X_tr, X_te = build_features(train), build_features(test)
        L_tr, L_te = lr_inputs(X_tr), lr_inputs(X_te)
        rows, probs, oofs = {}, {}, {}

        base = logreg_model_b().fit(logreg_features(train), y_tr)
        probs["LogReg Model B (team baseline)"] = base.predict_proba(logreg_features(test))[:, 1]
        oofs["LogReg Model B (team baseline)"] = oof_predict(
            logreg_model_b, logreg_features(train), y_tr, folds)
        rows["LogReg Model B (team baseline)"] = scores(
            y_te, probs["LogReg Model B (team baseline)"], 0.5)

        specs = [
            ("LogReg, same inputs, no crowding", lambda: logreg_same_inputs(False), L_tr, L_te),
            ("LogReg, same inputs + crowding", lambda: logreg_same_inputs(True), L_tr, L_te),
            ("Gradient boosting, no crowding", lambda: tree_model(params, False), X_tr, X_te),
            ("Gradient boosting + crowding (final)", lambda: tree_model(params, True), X_tr, X_te),
        ]
        for name, make, A_tr, A_te in specs:
            print(f"  [{split}] fitting {name}", flush=True)
            oof, thr, prob = fit_scored(make, A_tr, y_tr, A_te, folds)
            oofs[name], probs[name] = oof, prob
            rows[name] = scores(y_te, prob, thr)
            rows[name]["cv_oof_roc_auc"] = float(roc_auc_score(y_tr, oof))
            rows[name]["test_ece"] = expected_calibration_error(y_te.to_numpy(), prob)

        lr_name, gb_name = "LogReg, same inputs + crowding", "Gradient boosting + crowding (final)"
        non_obvious = ~obvious_mask(test).to_numpy()
        own = {name: rows[name]["threshold"] for name in rows}
        own["LogReg Model B (team baseline)"] = 0.5   # as in the notebook
        sub = {name: scores(y_te[non_obvious], probs[name][non_obvious], own[name])
               for name in rows}
        # Recall depends on how many animals a threshold flags. For a fair comparison,
        # give every model the same budget: flag the same share of animals as the final
        # model does on training OOF; each model's cut-off comes from its own training OOF.
        budget = float((oofs[gb_name] >= own[gb_name]).mean())
        equal = {}
        for name in rows:
            cut = float(np.quantile(oofs[name], 1 - budget))
            equal[name] = {"threshold": cut,
                           "all": scores(y_te, probs[name], cut),
                           "non_obvious": scores(y_te[non_obvious], probs[name][non_obvious], cut)}
        res = {
            "models": rows,
            "non_obvious": sub,
            "equal_budget_share_from_training": budget,
            "equal_budget": equal,
            "auc_diff_tree_vs_same_input_logreg_95ci": paired_bootstrap_auc_diff(
                y_te, probs[gb_name], probs[lr_name], test["Animal ID"]),
        }
        if split == "grouped":
            # Question 2: diversity check on training OOF only (no test rows used).
            y = y_tr.to_numpy()
            a, b = oofs[lr_name], oofs[gb_name]
            avg = (a + b) / 2
            res["combine_check_training_oof"] = {
                "prediction_correlation_pearson": float(np.corrcoef(a, b)[0, 1]),
                "prediction_correlation_spearman": float(
                    pd.Series(a).corr(pd.Series(b), method="spearman")),
                "error_correlation": float(np.corrcoef(y - a, y - b)[0, 1]),
                "oof_auc_logreg": float(roc_auc_score(y, a)),
                "oof_auc_tree": float(roc_auc_score(y, b)),
                "oof_auc_simple_average": float(roc_auc_score(y, avg)),
            }
            keep = {"train": train, "test": test, "X_tr": X_tr, "X_te": X_te,
                    "y_te": y_te, "thr": rows[gb_name]["threshold"], "prob": probs[gb_name]}
        out[split] = res
        for name, r in rows.items():
            print(f"    {name:40s} BA {r['balanced_accuracy']:.3f}  recall {r['recall']:.3f}  "
                  f"ROC AUC {r['roc_auc']:.3f}  PR AUC {r['pr_auc_average_precision']:.3f}"
                  + (f"  CV {r['cv_oof_roc_auc']:.3f}" if 'cv_oof_roc_auc' in r else ""))
        print("    non-obvious (own threshold): " + "; ".join(
            f"{k.split(' (')[0]} recall {v['recall']:.3f} prec {v['precision']:.3f} "
            f"AUC {v['roc_auc']:.3f} PR {v['pr_auc_average_precision']:.3f}"
            for k, v in sub.items()))
        print(f"    equal budget: flag {budget:.1%} of animals (share from training OOF)")
        for k, v in equal.items():
            print(f"      {k:40s} all: recall {v['all']['recall']:.3f} prec "
                  f"{v['all']['precision']:.3f} flagged {v['all']['flagged_share']:.3f} | "
                  f"non-obvious: recall {v['non_obvious']['recall']:.3f} prec "
                  f"{v['non_obvious']['precision']:.3f}")
        print(f"    tree vs same-input LogReg AUC diff 95% CI: "
              f"{res['auc_diff_tree_vs_same_input_logreg_95ci']}")
        if "combine_check_training_oof" in res:
            print(f"    combine check: {res['combine_check_training_oof']}")
    return out, keep


# ---------------------------------------------------------------------------
GROUPS = {   # input columns shuffled together count as one input
    "age": ["age_days"],
    "intake type": ["Intake Type"],
    "intake condition": ["Intake Condition"],
    "species": ["Animal Type"],
    "sex / spay-neuter": ["Sex upon Intake"],
    "breed (primary + mix flag)": ["breed_primary", "breed_is_mix"],
    "colour (primary + multi flag)": ["color_primary", "color_is_multi"],
    "intake month": ["intake_month"],
    "crowding (3 counts)": CROWDING,
}


def importance(model, X, y, repeats=5):
    rng = np.random.default_rng(RANDOM_STATE)
    base = roc_auc_score(y, model.predict_proba(X)[:, 1])
    out = {}
    for name, cols in GROUPS.items():
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            idx = rng.permutation(len(X))
            for c in cols:   # shuffle the group's columns together (same row order)
                Xp[c] = X[c].to_numpy()[idx]
            drops.append(base - roc_auc_score(y, model.predict_proba(Xp)[:, 1]))
        out[name] = {"auc_drop_mean": float(np.mean(drops)), "auc_drop_sd": float(np.std(drops))}
        print(f"    {name:32s} AUC drop {np.mean(drops):.4f} (sd {np.std(drops):.4f})")
    return base, out


def dependence(model, X):
    sample = X.sample(min(len(X), 8000), random_state=RANDOM_STATE)
    sample = sample.astype({c: float for c in ["age_days", "shelter_count"]})
    out = {}
    for col, grid in [("age_days", np.array([7, 30, 60, 90, 180, 365, 730, 1095, 1825, 2920, 4380])),
                      ("shelter_count", np.quantile(X["shelter_count"], np.linspace(0.02, 0.98, 13)))]:
        pd_res = partial_dependence(model, sample, [col], custom_values={col: grid},
                                    kind="average", response_method="predict_proba")
        out[col] = {"grid": [float(v) for v in pd_res["grid_values"][0]],
                    "mean_probability": [float(v) for v in pd_res["average"][0]]}
    return out


# ---------------------------------------------------------------------------
def breed_group(df, top):
    feats = build_features(df)
    primary = feats["breed_primary"].fillna("unknown")
    group = np.where([p in top.get(t, []) for p, t in zip(primary, df["Animal Type"])],
                     primary, "other")
    return pd.Series([f"{t}: {g}" for t, g in zip(df["Animal Type"], group)], index=df.index)


def fairness(train, test, prob, thr):
    feats_tr = build_features(train)
    top = {t: feats_tr.loc[train["Animal Type"].eq(t), "breed_primary"].value_counts()
              .head(5).index.tolist() for t in ["Dog", "Cat"]}
    age_group = pd.cut(test["age_days"], [-0.1, 60, 365.25, 7 * 365.25, np.inf],
                       labels=AGE_LABELS).astype("string").fillna("unknown")
    pit = build_features(test)["breed_primary"].fillna("").str.contains("|".join(PIT_BULL_WORDS))
    pit_label = np.where(test["Animal Type"].eq("Dog"),
                         np.where(pit, "Dog: pit-bull type", "Dog: not pit-bull type"), "Cat")
    y = test["long_stay"].to_numpy()
    pred = prob >= thr
    out = {"top_breeds_from_training": top}
    for label, groups in [("species", test["Animal Type"]), ("age_group", age_group),
                          ("breed_group", breed_group(test, top)),
                          ("pit_bull_type", pd.Series(pit_label, index=test.index))]:
        rows = {}
        for g in sorted(groups.unique()):
            m = (groups == g).to_numpy()
            if m.sum() < 200:
                continue
            yy, pp, pr = y[m], pred[m], prob[m]
            pos, neg = yy == 1, yy == 0
            rows[g] = {
                "n": int(m.sum()), "long_stay_rate": float(yy.mean()),
                "mean_predicted": float(pr.mean()),
                "flagged_share": float(pp.mean()),
                "recall": float(pp[pos].mean()) if pos.any() else None,
                "false_positive_rate": float(pp[neg].mean()) if neg.any() else None,
                "precision": float(yy[pp].mean()) if pp.any() else None,
                "roc_auc": float(roc_auc_score(yy, pr)) if pos.any() and neg.any() else None,
            }
        out[label] = rows
        print(f"  by {label}:")
        for g, r in rows.items():
            print(f"    {g:34s} n {r['n']:6,}  long {r['long_stay_rate']:.3f}  "
                  f"pred {r['mean_predicted']:.3f}  recall {r['recall']:.3f}  "
                  f"FPR {r['false_positive_rate']:.3f}  prec {r['precision']:.3f}  "
                  f"AUC {r['roc_auc'] if r['roc_auc'] is None else round(r['roc_auc'], 3)}")
    return out


# ---------------------------------------------------------------------------
def plots(checks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    imp = checks["importance"]["groups"]
    names = sorted(imp, key=lambda k: imp[k]["auc_drop_mean"])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(names, [imp[n]["auc_drop_mean"] for n in names],
            xerr=[imp[n]["auc_drop_sd"] for n in names], color="#2a78d6")
    ax.set_xlabel("Drop in ROC AUC when the input is shuffled (grouped test set)")
    ax.set_title("What the model relies on")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_3_importance.png", dpi=200)

    dep = checks["dependence"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    a = dep["age_days"]
    axes[0].plot(np.array(a["grid"]) / 365.25, a["mean_probability"], "o-", color="#2a78d6")
    axes[0].set_xscale("log")
    axes[0].set_xticks([7 / 365.25, 30 / 365.25, 0.25, 0.5, 1, 2, 5, 12],
                       ["1 wk", "1 mo", "3 mo", "6 mo", "1 y", "2 y", "5 y", "12 y"])
    axes[0].set_xlabel("Age at intake")
    axes[0].set_ylabel("Average predicted long-stay probability")
    s = dep["shelter_count"]
    axes[1].plot(s["grid"], s["mean_probability"], "o-", color="#d98c5f")
    axes[1].set_xlabel("Cats and dogs in the shelter system at intake")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("How predicted risk changes with age and crowding (others held as observed)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_4_dependence.png", dpi=200)

    order = ["LogReg Model B (team baseline)", "LogReg, same inputs, no crowding",
             "LogReg, same inputs + crowding", "Gradient boosting, no crowding",
             "Gradient boosting + crowding (final)"]
    short = ["Team LogReg\n(original inputs)", "LogReg\nnew inputs", "LogReg\nnew + crowding",
             "Boosting\nnew inputs", "Boosting\nnew + crowding"]
    colors = ["#c3c2b7", "#9ec5f0", "#6f9fd8", "#e8b08f", "#d9733f"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, split in zip(axes, ["grouped", "time"]):
        vals = [checks["model_vs_features"][split]["models"][n]["roc_auc"] for n in order]
        bars = ax.bar(range(len(order)), vals, color=colors)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", fontsize=8)
        ax.set_xticks(range(len(order)), short, fontsize=8)
        ax.set_ylim(0.6, 0.85)
        ax.set_title(f"{split} split test set")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("ROC AUC")
    fig.suptitle("Gain from new inputs vs gain from the model")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_5_model_vs_features.png", dpi=200)

    eq = checks["model_vs_features"]["grouped"]["equal_budget"]
    names = ["LogReg Model B (team baseline)", "LogReg, same inputs + crowding",
             "Gradient boosting + crowding (final)"]
    labels = ["Staff rule\n(young / sick /\nunknown age)", "Team LogReg",
              "LogReg\nnew + crowding", "Final model\n(boosting)"]
    vals = [0.0] + [eq[n]["non_obvious"]["recall"] for n in names]
    share = checks["model_vs_features"]["grouped"]["equal_budget_share_from_training"]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(range(4), vals, color=["#c3c2b7", "#9ec5f0", "#6f9fd8", "#d9733f"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.0%}", ha="center")
    ax.set_xticks(range(4), labels, fontsize=9)
    ax.set_ylim(0, 0.75)
    ax.set_ylabel("Share of non-obvious long stays caught")
    ax.set_title(f"Non-obvious long stays caught, same budget\n"
                 f"(each model flags ~{share:.0%} of animals; grouped test set)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_6_non_obvious.png", dpi=200)


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else round(float(obj), 4)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def main():
    if "--plots-only" in sys.argv:
        plots(json.loads(OUT_PATH.read_text()))
        return
    df = load_data()
    params = json.loads(RESULTS_PATH.read_text())["params"]
    print(f"Tree settings from train_model.py: {params}")

    print("\n== 1-2. Model or features? Would combining help?")
    mvf, keep = model_vs_features(df, params)

    print("\n== 3. What the model learned (grouped split, final configuration)")
    model = tree_model(params).fit(keep["X_tr"], keep["train"]["long_stay"])
    base, imp = importance(model, keep["X_te"], keep["y_te"].to_numpy())
    dep = dependence(model, keep["X_te"])
    print(f"    age dependence: {dep['age_days']}")
    print(f"    crowding dependence: {dep['shelter_count']}")

    print("\n== 4. Groups (grouped test set, threshold from training OOF)")
    fair = fairness(keep["train"], keep["test"], keep["prob"], keep["thr"])

    checks = {"params": params, "model_vs_features": mvf,
              "importance": {"base_test_auc": base, "groups": imp},
              "dependence": dep, "fairness_grouped_test": fair}
    plots(checks)
    OUT_PATH.write_text(json.dumps(to_jsonable(checks), indent=1))
    print(f"\nSaved {OUT_PATH.relative_to(ROOT)} and figures model_3..5")


if __name__ == "__main__":
    main()
