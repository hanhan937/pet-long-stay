"""
Build models/explain_reference.json: the reference breeds and colours that
src/predict.py explain_one compares an animal with.

Breed and colour have no single "typical" value (the most common dog breed is
also one of the riskiest), so explain_one compares with the average over the
common values of the same species, weighted by how often they occur. This file
holds those values and weights; it has counts only, no individual records.

Run after the data script:
    uv run python src/explain_reference.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import build_features  # noqa: E402

DATA_PATH = ROOT / "data" / "processed" / "pets_long_stay_clean.csv"
OUT_PATH = ROOT / "models" / "explain_reference.json"
TOP_BREEDS = 30     # covers 73% of dogs and nearly all cats
TOP_COLORS = 20     # covers over 95% of each species


def top_values(frame, columns, top):
    counts = frame.groupby(columns, dropna=True).size().sort_values(ascending=False)
    counts = counts.head(top)
    weights = counts / counts.sum()
    return [{**dict(zip(columns, key)), "weight": round(float(w), 5)}
            for key, w in weights.items()]


def main():
    df = pd.read_csv(DATA_PATH, low_memory=False)
    X = build_features(df)
    out = {"source_rows": len(df), "species": {}}
    for species in ["Dog", "Cat"]:
        rows = X[X["Animal Type"] == species]
        out["species"][species] = {
            "breed": top_values(rows, ["breed_primary", "breed_is_mix"], TOP_BREEDS),
            "color": top_values(rows, ["color_primary", "color_is_multi"], TOP_COLORS),
        }
    OUT_PATH.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
