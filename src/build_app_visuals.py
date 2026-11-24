"""
Build the data behind the app's animated visuals (files in app/static/, committed so
the app runs on a fresh clone):

- herd.bin + herd.json: one entry per past intake (162k), used by the "every past
  animal" field on the Predict screen. Each entry is 3 bytes: the model score, whether
  the stay was longer than 30 days, species, age group, intake type and condition.
  No IDs, names, dates or free text, so no animal can be looked up.
  The score is OUT-OF-FOLD: 3-fold cross-validation grouped by Animal ID with the final
  model's settings, so every dot is scored by a model that never saw that animal.
- river.json: intakes per week by length of stay, for the Explore screen's 12-year view.

Run after the data script and src/crowding.py (takes about a minute):
    uv run python src/build_app_visuals.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import MODEL_INPUTS, build_features  # noqa: E402
from src.train_model import (MODEL_PATH, grouped_folds, load_data,  # noqa: E402
                             oof_predict, tree_model)

OUT_DIR = ROOT / "app" / "static"
META_PATH = ROOT / "app" / "app_metadata.json"
STAY_BANDS = [(0, 7, "Under a week"), (7, 30, "1 to 4 weeks"),
              (30, 90, "1 to 3 months"), (90, None, "Over 3 months")]


def main():
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    bundle = joblib.load(MODEL_PATH)
    df = load_data()
    X = build_features(df)[MODEL_INPUTS]
    y = df["long_stay"].astype(int)
    print(f"{len(df):,} intakes; out-of-fold scores with {bundle['params']} ...")
    oof = oof_predict(lambda: tree_model(bundle["params"]), X, y, grouped_folds(df))

    # Same groups as app/app_metadata.json (src/build_app_metadata.py).
    bins = [b if b is not None else np.inf for b in meta["age"]["group_bins_days"]]
    labels = meta["age"]["group_labels"]
    age = pd.cut(df["age_days"], bins, labels=labels)
    age_idx = age.cat.codes.to_numpy()                       # -1 = unknown age
    age_idx = np.where(age_idx < 0, len(labels), age_idx)
    intakes = meta["dropdowns"]["Intake Type"]
    conditions = meta["dropdowns"]["Intake Condition"]
    intake_idx = df["Intake Type"].map({v: i for i, v in enumerate(intakes)}).fillna(
        len(intakes)).astype(int).to_numpy()
    cond = df["Intake Condition"].where(df["Intake Condition"].isin(conditions), "Other")
    cond_idx = cond.map({v: i for i, v in enumerate(conditions)}).astype(int).to_numpy()
    assert len(intakes) < 15 and len(conditions) < 16 and len(labels) < 7

    score = np.clip(np.round(oof * 255), 0, 255).astype(np.uint8)
    flags = (y.to_numpy() | ((df["Animal Type"] == "Dog").to_numpy() << 1)
             | (age_idx << 2)).astype(np.uint8)
    kinds = (intake_idx | (cond_idx << 4)).astype(np.uint8)
    order = np.random.default_rng(0).permutation(len(df))   # no row order to recover
    packed = np.stack([score, flags, kinds], axis=1)[order]
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "herd.bin").write_bytes(packed.tobytes())
    herd = {
        "n": int(len(df)), "bytes_per_animal": 3,
        "layout": "byte0 = round(score * 255); byte1 bit0 = stayed > 30 days, bit1 = dog, "
                  "bits2-4 = age group; byte2 low 4 bits = intake type, high 4 = condition",
        "age_groups": labels + ["unknown"], "intake_types": intakes + ["other"],
        "conditions": conditions,
        "score": "out-of-fold, 3-fold CV grouped by Animal ID, final model settings",
        "oof_auc": round(float(_auc(y.to_numpy(), oof)), 4),
    }
    (OUT_DIR / "herd.json").write_text(json.dumps(herd, indent=1), encoding="utf-8")

    # River: weekly intakes by length of stay, complete weeks of complete years only.
    first, last = pd.Timestamp("2013-10-07"), pd.Timestamp("2024-12-30")
    t = df["intake_time"]
    keep = (t >= first) & (t < last)
    week = ((t[keep] - first).dt.days // 7).astype(int)
    los = df.loc[keep, "los_days"]
    river = {"start": str(first.date()), "weeks": int(week.max()) + 1,
             "bands": [b[2] for b in STAY_BANDS], "series": {}}
    species = df.loc[keep, "Animal Type"]
    for name, mask in [("All", np.ones(keep.sum(), bool)), ("Dog", species.eq("Dog")),
                       ("Cat", species.eq("Cat"))]:
        rows = []
        for lo, hi, _ in STAY_BANDS:
            in_band = (los >= lo) & ((los < hi) if hi is not None else True)
            counts = np.bincount(week[mask & in_band], minlength=river["weeks"])
            rows.append(counts.astype(int).tolist())
        river["series"][name] = rows
    (OUT_DIR / "river.json").write_text(json.dumps(river), encoding="utf-8")
    print(f"wrote app/static/herd.bin ({packed.nbytes / 1e6:.2f} MB), herd.json, river.json; "
          f"out-of-fold AUC {herd['oof_auc']}")


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p)


if __name__ == "__main__":
    main()
