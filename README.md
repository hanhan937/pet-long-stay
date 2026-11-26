# cs6983-pet-long-stay
Predicting long shelter stays for cats and dogs at the Austin Animal Center (CS 6983 Practical AI group project).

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

## Model

After the data script:

```bash
uv run python src/crowding.py      # shelter crowding at each intake
uv run python src/train_model.py   # tune, evaluate both splits, save the model
uv run python src/model_checks.py  # model vs features, combining, importance, groups
```

The trained model is committed in `models/` so the app can use it without retraining.
Results and limitations: `docs/model_results.md`; report-ready draft of the modeling
sections: `docs/report_modeling.md`. How the app calls the model (single
animal and weekly batch ranking, input fields, risk levels, error handling):
`docs/model_interface.md`. Tests: `uv run pytest -q`.

## Run the app

```bash
uv run streamlit run app/app.py
```

Streamlit's file watcher is turned off in `.streamlit/config.toml` (it made every page
open ~4.6 s slower), so after editing the code, stop the app (Ctrl+C) and start it again.

Three screens. Predict and Explore started from the proposal Section 5 sketch; the Weekly
list and the animated views were added later.

- **Predict**: the intake form (a "kennel card") on the left, topped by a cartoon cat or dog
  (three.js) that takes its species, coat colour and age from the form and its expression
  from the risk level; an optional name is only used for display. On the right: a 3D field
  of every past animal (three.js, one paw print per intake, one ridge per age group, placed
  by its model score; the animal being scored appears as a coral beam and similar past
  animals are highlighted), the risk dial (risk %, Low/Medium/High worded as "Likely to move on" /
  "Worth watching" / "Needs extra help now"), what pushes the score up, and similar past
  animals (same type, age group, intake type and condition: median stay and share staying
  more than 30 days), plus a "how long similar animals stayed" curve.
- **Weekly list** (added after the sketch, for the weekly ranking use case): upload a CSV of
  intakes, one row per animal (column names as in `docs/model_interface.md`; an Austin Animal
  Center intake export works as is), or try the built-in sample of made-up rows. The model
  ranks them by long-stay risk (`predict_batch`), the top N get promotion / foster slots and
  are shown as name-tag cards (a drawing in the animal's colours, and the name if the file
  has an optional `Name` column) with the reasons behind each score (`explain_one`), rows that
  cannot be scored are listed with the reason, and the ranking can be downloaded as CSV. Up
  to 5,000 rows per file.
- **Explore**: a streamgraph of every week of intakes from 2013 to 2024 (d3), split by how
  long the animals stayed; filters for animal type, age group and intake type; key facts; long-stay rate
  by group; length-of-stay histogram with the 30-day threshold; a "still in the shelter after
  X days" curve; a seasonal heatmap (intake month x age group); and the long-stay rate by intake
  year (incomplete years left out).

The "still in the shelter" curves only include animals that have left, because intakes without
an outcome are not in the cleaned data. So they are not censoring-adjusted (Kaplan-Meier)
estimates.

**Look.** Warm and friendly: cream paper, plum ink, periwinkle as the main colour, mint /
honey / coral for the three risk levels, Fredoka for headings and Nunito for text. Colours
and fonts are set in `.streamlit/config.toml` (light theme only, because the animated views
use the same colours); page styles are in `app/theme.css`. Each page title has a pile of
floating pet toys next to it (`playroom.html`, decoration only). While the app is running, a
puppy runs along a progress bar at the top; the 3D field shows its real download progress as
paw prints, and its walk-in animation plays once per visit. The animated
views are HTML templates in `app/components/` (three.js and d3 load from the jsDelivr CDN,
so they need internet access, and the 3D field needs WebGL, i.e. hardware acceleration
turned on in the browser). Without these, the two panels show a short message saying
why, the kennel card shows a flat drawing instead of the 3D pet, and the rest of the app
works as usual. Their data is in `app/static/`, served by Streamlit's
static file serving and committed: `herd.bin` holds three bytes per past intake (score,
outcome, species, age group, intake type, condition) with no IDs, names or dates. Each past
animal's score is out-of-fold (3-fold cross-validation grouped by Animal ID), so it comes
from a model that never saw that animal. Rebuild after retraining:

```bash
uv run python src/build_app_visuals.py
```

**Model.** The risk %, the Low/Medium/High level and the top factors come from the trained
model in `models/` through `src/predict.py` (`predict_one` and `explain_one`, see
`docs/model_interface.md`). The shelter-crowding inputs are optional; when they are left
empty the model uses the typical value for the intake month, and the app says so. When sex
is "Unknown", the app adds a note: most of these animals are transferred out within hours,
so a low risk there does not mean a quick adoption.

"Similar past animals" and the Explore screen are historical statistics from
`app/app_metadata.json`, which is committed, so the app runs on a fresh clone without the
data. The file holds only counts and summary statistics, no individual records. Rebuild it
whenever the cleaned data changes:

```bash
uv run python src/build_app_metadata.py
```

The breed and color dropdowns list the common values and also accept typed text (the model
takes any breed or color). Rare intake conditions are grouped as "Other". "Similar past
animals" uses groups of at least 30 intakes, the same rule as the model's
`models/similar_history.json`. Intakes with a missing age (negative ages and "0 years") have
no age group, so they appear only under "All" ages in Explore.

## Folder structure

```
.
├── app/                 Streamlit app (app.py, app_visuals.py, theme.css), its data file
│                        (app_metadata.json), animated views (components/) and their data (static/)
├── data/
│   ├── raw/             downloaded CSVs (git-ignored)
│   └── processed/       cleaned data produced by the script (git-ignored)
├── docs/                model notes, interface, script output
├── figures/             plots for the proposal and report
├── notebooks/           exploratory notebooks
├── models/              trained model + similar-animal statistics (from train_model.py)
├── src/                 data, crowding, features, training and prediction scripts,
│                        app metadata (build_app_metadata.py, build_app_visuals.py)
├── pyproject.toml       project dependencies (from the course environment)
└── uv.lock              pinned versions
```

## Contributing without the command line

If you don't use git on the command line, you can still add figures and documents through the
GitHub website. Open the folder you want (for example `figures/` or `docs/`), click
**Add file → Upload files**, drag your files in, write a short commit message and click
**Commit changes**. Please don't upload data CSV files.
