# cs6983-pet-long-stay
Predicting long shelter stays for cats and dogs at the Austin Animal Center (CS 6983 Practical AI group project).
Zhenlong li marked.

## Goal

Predict whether a cat or dog entering the Austin Animal Center will stay **longer than 30 days**
(binary classification, target column `long_stay`). The final deliverable is a Streamlit app.

## Team

| Member | Role |
| --- | --- |
| Yunsheng Guo | Streamlit app and integration |
| Yiwen Hu | Data cleaning and record matching |
| Hanhan Guo | Exploratory analysis, visualization, baseline |
| Zhenglong Li | Modeling |

## Data

Both datasets are public on the City of Austin Open Data portal:

- **Intakes**: <https://data.austintexas.gov/Health-and-Community-Services/Austin-Animal-Center-Intakes-10-01-2013-to-05-05-2/wter-evkm/about_data>
- **Outcomes**: <https://data.austintexas.gov/Health-and-Community-Services/Austin-Animal-Center-Outcomes-10-01-2013-to-05-05-/9t4d-g238/about_data>

To download them:

1. Open each link and click **Export**, then choose **CSV**.
2. Put both files in `data/raw/` (create the folder if it does not exist). Keep the default
   file names. The script finds the files by the words `Intake` and `Outcome` in their names,
   so there must be exactly one of each.

The data files are **not tracked in git** (`data/raw/`, `data/processed/` and `*.csv` are in
`.gitignore`). Each teammate downloads the data themselves.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run this from the repo root:

```bash
uv sync
```

This creates `.venv/` from the course's pinned `pyproject.toml` and `uv.lock` (Python 3.13).

## Run the data script

From the repo root:

```bash
uv run python src/prepare_pet_data.py
```

It matches each intake to its outcome, creates the `long_stay` label, prints summary numbers,
splits train/test and scores a majority-class baseline. It writes:

- `figures/target_distribution.png`: plot of the label distribution
- `data/processed/pets_long_stay_clean.csv`: cleaned, labeled data (not committed)

The output of the latest run is saved in `docs/data_check_output.txt`.

## Grouped split and Section 4 numbers

After the data script, run:

```bash
uv run python src/grouped_baseline.py
```

It splits 80/20 grouped by Animal ID (so repeat visits of one animal never land in both sets),
scores the majority-class baseline on that split, and prints the long-stay rates by age group,
intake condition and intake type used in proposal Section 4. The output of the latest run is
saved in `docs/grouped_baseline_output.txt`.

## Run the app

```bash
uv run streamlit run app/app.py
```

The app is currently a placeholder. It has the input form but no model yet.

## Folder structure

```
.
├── app/                 Streamlit app (app.py)
├── data/
│   ├── raw/             downloaded CSVs (git-ignored)
│   └── processed/       cleaned data produced by the script (git-ignored)
├── docs/                proposal, notes, script output
├── figures/             plots for the proposal and report
├── notebooks/           exploratory notebooks
├── src/                 Python scripts (prepare_pet_data.py, grouped_baseline.py)
├── pyproject.toml       project dependencies (from the course environment)
└── uv.lock              pinned versions
```

## Contributing without the command line

If you don't use git on the command line, you can still add figures and documents through the
GitHub website. Open the folder you want (for example `figures/` or `docs/`), click
**Add file → Upload files**, drag your files in, write a short commit message and click
**Commit changes**. Please don't upload data CSV files.
