---
title: Paris 2024 Olympics Dashboard & ML Predictor
emoji: 🏅
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
python_version: "3.13"
---

# Paris 2024 Olympic Summer Games — Analytics Dashboard & ML Medal Predictor

Gradio application that explores the Paris 2024 Olympic Summer Games dataset
([Kaggle: piterfm/paris-2024-olympic-summer-games](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games),
licence CC-BY-NC-SA-4.0) and predicts whether an athlete will win at least one
medal, with full MLOps tracking on Weights & Biases (W&B).

The project has two parts in one app:

- **Part A — Analytical dashboard:** descriptive analytics in four tabs
  (KPIs, geography, athlete profiles, schedule and venues).
- **Part B — ML / AI medal predictor & W&B MLOps:** a leakage-free
  classification model, calibrated probabilities, explainable predictions, a
  W&B hyperparameter sweep, W&B dataset/model artifacts and Model Registry
  link, and live inference monitoring with drift checks, latency and user
  feedback.

## Deliverables & Links

| Deliverable | Link |
|---|---|
| GitHub repository | <https://github.com/idtouil/SEDS-2026-Team-Project> |
| W&B project | <https://wandb.ai/aymenmedelci-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-ml> |
| Live Gradio app | Hugging Face Space `YOUR_HF_USERNAME/YOUR_SPACE_NAME` — see **Deployment** below |
| Video demo | Walkthrough of the analytics tabs, the ML tab and the W&B dashboard |

## Project structure

```
SEDS-2026-Team-Project/
├── .github/workflows/sync-to-hub.yml # mirrors main to the Hugging Face Space
├── SEDS_2026_Team_Project.ipynb      # professor's original specification (unchanged)
├── app.py                            # Gradio interface + callbacks (5 tabs)
├── requirements.txt                  # pinned dependencies
├── README.md
├── .gitignore
├── data/
│   ├── raw/                          # Kaggle dataset files + results/ (unchanged raw data)
│   └── reference/                    # documented reference tables (not from Kaggle)
│       ├── noc_reference.csv         # NOC -> continent + ISO-3 code (206 NOCs)
│       ├── venue_coordinates.csv     # 35 venues -> lat/lon (OpenStreetMap / Wikipedia)
│       └── venue_name_map.csv        # venue names in schedules.csv -> names in venues.csv
├── models/
│   ├── best_model.joblib             # trained + calibrated pipeline and metadata
│   └── model_metadata.json           # metrics, comparison, baseline, drift reference
├── sweeps/
│   └── rf_sweep.yaml                 # W&B hyperparameter sweep configuration
├── scripts/
│   └── sweep_agent.py                # W&B sweep agent entry point
├── src/
│   ├── config.py                     # paths, constants, palette
│   ├── ui/
│   │   └── theme.py                  # shared CSS, theme, header/footer, section headers
│   ├── data/
│   │   ├── loading.py                # CSV readers (raw + reference)
│   │   └── preprocessing.py          # cleaning, derived columns, shared filters, cached bundle
│   ├── analytics/
│   │   ├── overview.py               # Tab 1: KPIs, donut, Top 10 standings
│   │   ├── geography.py              # Tab 2: choropleth, hierarchy, grouped comparisons
│   │   ├── athletes.py               # Tab 3: search, profile card, age/gender charts
│   │   └── schedule.py               # Tab 4: Gantt timeline, venue map, event details
│   ├── ml/
│   │   ├── features.py               # leakage-free features, context lookups, baseline
│   │   ├── calibration.py            # out-of-fold isotonic probability calibration
│   │   ├── train.py                  # CV comparison, calibration, W&B logging, sweep trial
│   │   ├── predict.py                # real-time inference and local explanation
│   │   ├── monitoring.py             # W&B live logging, JSONL log, drift detection
│   │   └── ui.py                     # Gradio UI for the ML / AI tab
│   └── utils/
│       └── helpers.py                # figure styling, empty states
└── tests/
    ├── conftest.py
    ├── test_data.py                  # data loading, cleaning, filters
    ├── test_analytics.py             # all tabs, filter combinations, app build
    └── test_ml.py                    # features, calibration, inference, drift, monitoring
```

## Dataset

Download the Kaggle dataset into `data/raw/` so that `athletes.csv`,
`medals.csv`, `medallists.csv`, `events.csv`, `schedules.csv`, `venues.csv`,
`nocs.csv` and `medals_total.csv` are directly inside `data/raw/`.
The current `data/raw/` also contains the optional files from the same
dataset (`results/`, `coaches.csv`, `teams.csv`, ...) which are not used.

With the Kaggle CLI:

```bash
kaggle datasets download -d piterfm/paris-2024-olympic-summer-games -p data/raw --unzip
```

## Environment

Python 3.13 was used. A dedicated virtual environment lives in `.venv/`
(ignored by git).

Create it and install the pinned dependencies:

```bash
# Windows (PowerShell / cmd)
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# Git Bash / Linux / macOS
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt   # Windows Git Bash
# source .venv/bin/activate && pip install -r requirements.txt  # Linux / macOS
```

Activate the environment:

```bash
.venv\Scripts\activate          # Windows PowerShell / cmd
source .venv/Scripts/activate   # Windows Git Bash
source .venv/bin/activate       # Linux / macOS
```

Dependencies (all pinned in `requirements.txt`):

| Package | Version | Why |
|---|---|---|
| pandas | 2.3.3 | data loading, cleaning, aggregation |
| numpy | 2.6.0 | numeric helpers |
| gradio | 5.50.0 | required web interface |
| plotly | 7.3.0 | interactive charts, choropleth, Gantt, scatter map |
| pytest | 9.2.0 | automated tests |
| scikit-learn | 1.10.0 | ML preprocessing, models, metrics, calibration |
| joblib | 1.6.0 | saving / loading the trained model |
| wandb | 0.32.0 | experiment tracking, sweeps, artifacts, registry, monitoring |
| pyyaml | 6.0.5 | reading the W&B sweep YAML file |

No database, Docker, Node.js or Streamlit is used.
`country_converter` was used once during development to generate
`data/reference/noc_reference.csv`; it is **not** a runtime dependency and was
uninstalled from `.venv`.

## Run the application

```bash
.venv\Scripts\python.exe app.py
```

Then open <http://127.0.0.1:7860> in a browser.

## Run the tests

```bash
.venv\Scripts\python.exe -m pytest -q
```

## Dashboard tabs

A shared filter bar (Country/NOC multiselect, Sport multiselect, Medal type
checkboxes, Clear filters button) drives tabs 1–4.

1. **Overview & KPIs** — Total Athletes, Countries, Sports, Medals, Events;
   medal distribution donut; Top 10 medal standings (stacked bar).
2. **Global & Continental Analysis** — world choropleth map of medals
   (ISO-3 locations), Continent → Country → Sport sunburst hierarchy,
   grouped continent comparison, two-country sport-by-sport comparison,
   hierarchy data table.
3. **Athlete Performance & Profiles** — searchable athlete dropdown with
   profile card (name, NOC, country, gender, age, height, weight, coach,
   disciplines, events, medals), age violin/box plot by gender, gender donut,
   gender split by sport.
4. **Competition Arena & Schedule** — Gantt timeline per discipline
   (event start/end/duration/venue/sessions), phase-level schedule table for a
   selected event, Paris venue map (OSM tiles, marker size = sessions, colour
   = events) with a toggle for Teahupo'o (Tahiti).
5. **ML / AI — Medal Predictor** — interactive form for pre-competition
   athlete attributes, calibrated medal probability with decision threshold,
   feature-impact explanation chart, model comparison table, live monitoring
   summary and user feedback.

Filter scope: country and sport filters apply to athletes and medals; medal
type applies to medals and KPIs that count medals; the schedule tab only uses
the sport filter (sessions are not linked to countries or to a single medal
type). "Events" KPI uses the official event list and the sport filter only.

The dashboard shows only short captions. All data sources, coordinate sources,
data-quality decisions and ML details are kept in this README.

## Dataset findings and data-quality decisions

| File | Rows | Notes |
|---|---|---|
| `athletes.csv` | 11,113 | 206 NOCs, 45 sports, no duplicate IDs, unique `code`; 10 duplicated names (different athletes, kept distinguishable by NOC + id) |
| `medals.csv` | 1,044 | one row per awarded medal (country × event × medal type); 329 gold = 329 medal events; 92 medal-winning NOCs; 56 events have 4 medals (tied bronze) |
| `medallists.csv` | 2,315 | athlete-level medallists; `is_medallist=False` for 47 rows (e.g. alternates) — not shown as medals in profiles |
| `events.csv` | 329 | official event list, 45 sports |
| `schedules.csv` | 3,895 (3,887 after 8 exact duplicates removed) | session phases; 2 ceremony rows have no event/venue/dates |
| `venues.csv` | 35 | **no coordinates** in the dataset; 1 venue missing dates |
| `nocs.csv` | 224 | 206 current NOCs + historical codes; no continent column |
| `medals_total.csv` | 92 | official country medal table (not used for charts; used for verification) |

Missing-data policy:

- **Height / weight**: raw `athletes.csv` uses `0` for "not recorded"
  (6,032 zero-height and 10,792 zero-weight athletes). Zeros become `NaN`;
  heights are available for 5,078 athletes and weights for 316. The profile
  card shows "Not recorded". Nothing is imputed.
- **Coach**: 2,891 athletes (26%) have no coach value → card shows
  "Not available". Free text is shown as-is (HTML `<br>` replaced by `; `).
- **Athlete photo**: the dataset contains no photo URL → the card shows an
  initials avatar and says that no photo is available.
- **Age**: `birth_date` is complete for all 11,113 athletes in `athletes.csv`;
  age is computed at the Games start date (2024-07-26). Rows without age are
  excluded only from the age chart.
- **Medals**: missing medal is never converted into a medal type. Team events
  are one medal per country (`medals.csv` has one row per team and event).
  `medals_total.csv` and `medals.csv` agree for 91/92 countries; for
  Indonesia `medals.csv` lists one bronze in badminton women's singles that
  the official table does not count (official 2 medals, calculated 3). The
  dashboard counts from `medals.csv` so that filters work, and documents this.
- **Continents / ISO-3 codes**: derived from NOC codes with
  `country_converter` (IOC → continent / ISO-3) and stored in
  `data/reference/noc_reference.csv`. AIN and the Refugee Team (EOR) have no
  continent/ISO-3: they are kept as "Not applicable" and are explicitly listed
  as not shown on the world map (not silently assigned to a continent).
- **Venue coordinates**: not in the dataset. `data/reference/venue_coordinates.csv`
  contains one point per venue with its source (OpenStreetMap Nominatim for 31
  venues, Wikipedia/Wikidata coordinates for Bordeaux Stadium, Champ de Mars
  Arena, Le Bourget climbing venue and the Saint-Quentin BMX stadium) and the
  exact query/geocoded name used. `venue_name_map.csv` maps the different venue
  names used in `schedules.csv` (e.g. "La Concorde 1..4", "South Paris Arena
  1/4/6", "BMX Stadium") to the 35 names in `venues.csv`.
- **Venue dates**: `Vaires-sur-Marne Nautical Stadium` has no dates in
  `venues.csv`; its dates are derived from the min/max sessions of that venue
  in `schedules.csv` and the row is flagged `dates_derived_from_schedule`.
- **Schedule dates**: converted from ISO timestamps with offset to naive
  Paris local time. No date is invented.
- **Schedules vs events**: `schedules.csv` has 331 distinct discipline+event
  pairs because Artistic Gymnastics is scheduled as "Men"/"Women" instead of
  the apparatus events used in `events.csv` (329 events). The timeline shows
  the schedule as published; the Events KPI uses `events.csv`.
- **Hôtel de Ville** is listed in `venues.csv` but has no sessions in
  `schedules.csv`; it appears on the map with 0 sessions unless a sport filter
  hides it.

## Known limitations

- No athlete photos exist in the dataset (initials placeholder used).
- Height/weight are mostly unrecorded; distributions of these are not shown.
- The Gantt timeline is per discipline (all 288 events at once would be
  unreadable); use the sport filter + discipline dropdown.
- World map tiles are not needed for the choropleth, but the venue map uses
  OpenStreetMap raster tiles, so it needs internet access in the browser.
- Teahupo'o (Tahiti) is far from France; the map hides it by default.
- `country_converter` mapping for NOC codes was generated once; the resulting
  static reference CSV is committed so runtime is reproducible offline.
- The ML model predicts medal *outcome*, not medal count or colour. It uses
  only pre-competition inputs and does not include historical results.

## Attribution

Data source: Kaggle "Paris 2024 Olympic Summer Games" by piterfm
(CC-BY-NC-SA-4.0). Venue coordinates: OpenStreetMap contributors (ODbL) and
Wikipedia/Wikidata. This project is coursework for SEDS 2026.

---

## Part B — ML / AI Medal Predictor & W&B MLOps

Part B adds the 5th Gradio tab (**ML / AI — Medal Predictor**) and the
`src/ml/`, `models/`, `sweeps/` and `scripts/` folders. The Part A analytical
modules in `src/analytics/` and `src/data/` are unchanged.

### Task & model

- **Target:** binary `won_medal` (1 if the athlete appears in `medallists.csv`
  with `is_medallist == True`, else 0). 11,113 athletes, 18.1% positive rate.
- **Features (pre-event only, no result leakage):** `age`, `height_cm`
  (optional, with a `height_recorded` flag), `n_disciplines`, `n_events`,
  `delegation_size`, `country_sport_size`, `has_coach`, `gender`,
  `discipline_primary`, `continent`. `weight_kg` is excluded because it is
  missing for ~97% of athletes.
- **Evaluation:** 80/20 stratified hold-out split + 5-fold stratified CV on
  the training split. The decision threshold is selected on out-of-fold
  predictions by F1, never on the test set.
- **Model selection:** six candidate runs across three families
  (LogisticRegression, RandomForest, HistGradientBoosting). The winner is
  `rf-depth16-n300` (RandomForest, balanced class weights, 300 trees, max
  depth 16, min samples leaf 3).
- **Probability calibration:** class weights make raw RandomForest scores
  skewed, so the balanced scores are not real probabilities. An isotonic
  mapping is fitted on the out-of-fold training scores and wraps the winning
  pipeline. The test set is not used for calibration. The UI labels the output
  as **calibrated** probability, and the threshold is re-selected on the
  calibrated out-of-fold scores.

### Results

Final calibrated model (threshold = 0.32):

| Metric | 5-fold CV | Hold-out test |
|---|---:|---:|
| ROC-AUC | 0.8608 | 0.8516 |
| PR-AUC | 0.6770 | 0.6773 |
| F1 | 0.6317 | 0.6433 |
| Precision | 0.6889 | 0.7029 |
| Recall | 0.5832 | 0.5931 |
| Brier score | 0.0908 | 0.0899 |

Candidate comparison (calibrated winner row; other rows use raw scores):

| Run | Family | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test F1 |
|---|---|---:|---:|---:|---:|
| `rf-depth16-n300` (winner, calibrated) | RandomForest | 0.8608 | 0.6770 | 0.8516 | 0.6433 |
| `hgb-lr0.03-depth8` | HistGradientBoosting | 0.8474 | 0.6452 | 0.8387 | 0.6184 |
| `hgb-lr0.05-depth6` | HistGradientBoosting | 0.8425 | 0.6360 | 0.8393 | 0.6054 |
| `rf-depth10-n250` | RandomForest | 0.8104 | 0.5656 | 0.8051 | 0.5151 |
| `logreg-baseline-C1.0` | LogisticRegression | 0.7260 | 0.3545 | 0.7294 | 0.4380 |
| `logreg-C0.3` | LogisticRegression | 0.7259 | 0.3527 | 0.7282 | 0.4376 |

Training log-loss curve for the winner (logged to W&B as
`learning_curve/*`): validation log loss decreases from 0.5263 (1,481
athletes) to 0.4745 (5,926 athletes).

### W&B MLOps features

Everything is logged to the shared W&B project when `WANDB_API_KEY` is set
(or `WANDB_MODE=online`). Without a key, runs are stored locally in
`wandb/offline-run-*` (ignored by git) and can be synced with `wandb sync`.

1. **Experiment tracking:** each candidate run logs its hyperparameters,
   features, dataset sizes and CV/test metrics (`cv/*`, `test/*`). The final
   run logs `final/*` metrics and the learning-curve log loss.
2. **Hyperparameter sweep:** `sweeps/rf_sweep.yaml` defines a Bayesian sweep
   over RandomForest `n_estimators`, `max_depth`, `min_samples_leaf`,
   `max_features` and `class_weight`, maximizing `cv/roc_auc`.
   `scripts/sweep_agent.py` runs the sweep trials through the same
   `evaluate_rf_params()` logic as training.
3. **Dataset & model artifacts in the Model Registry:**
   - `paris2024-athletes-dataset` (type `dataset`, aliases `latest`, `v1`)
     stores the leakage-free training table as a versioned CSV artifact.
   - `paris2024-medal-predictor` (type `model`, aliases `latest`,
     `production`) stores `best_model.joblib` and `model_metadata.json`, and
     is linked to the W&B Model Registry (`wandb-registry-model/paris2024-medal-predictor`).
4. **Live inference monitoring:** every prediction made in the Gradio tab is
   appended to `models/inference_log.jsonl` (ignored by git) and, when W&B is
   online, sent to W&B: `inference/probability`, `inference/latency_ms`,
   `inference/sport`, `inference/continent`, `monitoring/avg_latency_ms`,
   `monitoring/positive_rate`, `monitoring/drift_psi`,
   `monitoring/sport_tvd`, `monitoring/continent_tvd`,
   `monitoring/gender_tvd` and `feedback/*`.
5. **Prediction drift detection:** the training script stores a reference
   distribution (test probability sample, categorical frequencies, numeric
   means) in `models/model_metadata.json`. The monitoring module compares the
   last 200 live predictions with this reference using PSI for the probability
   score and total variation distance for sport, continent and gender. The ML
   tab shows the drift status (`Collecting data`, `Stable`, `Watch`,
   `Shift detected`).
6. **User feedback:** rating + optional comment linked to the last prediction,
   stored locally and sent to W&B as `feedback/positive` and `feedback/count`.

### Retrain, sweep and sync to W&B

```bash
# Train locally (uses W&B offline mode if WANDB_API_KEY is not set)
.venv\Scripts\python.exe -m src.ml.train

# Create the sweep once on W&B (online), then run an agent
.venv\Scripts\wandb.exe sweep sweeps/rf_sweep.yaml
.venv\Scripts\python.exe scripts/sweep_agent.py <sweep_id> 10

# Sync local offline W&B runs to your cloud project once logged in
.venv\Scripts\wandb.exe login
.venv\Scripts\wandb.exe sync --yes
```

### Team collaboration — how every member connects to W&B

Each team member must use **their own personal W&B account** (never share a
password or API key), and **every member logs to the same shared W&B project**:

- **Shared W&B entity (team):** `aymenmedelci-cole-sup-rieure-en-informatique-sidi-bel-abbes`
- **Shared W&B project:** `paris-2024-olympics-ml`
- **Project URL:** <https://wandb.ai/aymenmedelci-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-ml>

Step-by-step for each teammate after cloning the repo:

1. **Create your own W&B account** (free) and ask the team owner to invite
   your email to the W&B team above (*Team Settings → Members → Invite*).
2. **Create `.venv` and install dependencies:**
   ```cmd
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. **Log in to W&B with your own account:**
   ```cmd
   .venv\Scripts\wandb.exe login
   ```
4. **Point your local environment to the shared project** (before running
   training or the live app):
   - Windows **cmd**:
     ```cmd
     set WANDB_ENTITY=aymenmedelci-cole-sup-rieure-en-informatique-sidi-bel-abbes
     set WANDB_PROJECT=paris-2024-olympics-ml
     set WANDB_MODE=online
     ```
   - Windows **PowerShell**:
     ```powershell
     $env:WANDB_ENTITY="aymenmedelci-cole-sup-rieure-en-informatique-sidi-bel-abbes"
     $env:WANDB_PROJECT="paris-2024-olympics-ml"
     $env:WANDB_MODE="online"
     ```
5. **Run the tests, then start the app:**
   ```cmd
   .venv\Scripts\python.exe -m pytest -q
   .venv\Scripts\python.exe app.py
   ```
   Open <http://127.0.0.1:7860> and go to the **ML / AI — Medal Predictor** tab.
   If you skip step 3/4, the app still works and logs locally to
   `models/inference_log.jsonl`.

### Deployment (Hugging Face Spaces)

The public app runs as a **Hugging Face Space** (Gradio SDK). The Space uses
**Option A**: the trained model and metadata are committed to the repository.

- `models/best_model.joblib` (~24 MB) contains the fitted pipeline, the
  isotonic calibrator and the metadata bundle. `models/model_metadata.json`
  holds the metrics, baseline and drift reference.
- The Space loads the model from `models/` with `joblib`. It does not need
  W&B or any API key to start or to make predictions. W&B stays as experiment
  tracking and optional live monitoring.
- All paths are relative to the project root (`src/config.py`), so the app
  runs from any folder or host.
- `README.md` starts with the Hugging Face Space metadata (`sdk: gradio`,
  `app_file: app.py`, `python_version: "3.13"`, `sdk_version: 5.50.0`).
- On Spaces, `SPACE_ID` is set automatically, so `app.py` listens on
  `0.0.0.0:7860`. Locally it still listens on `127.0.0.1:7860`.
- GitHub accepts files up to 100 MB, so the 24 MB model file is stored
  directly in git. The sync action uploads it to the Space with the `hf` CLI.

The GitHub Actions workflow `.github/workflows/sync-to-hub.yml` mirrors
`main` to the Space on each push using the official `huggingface/hub-sync`
action. To enable it:

1. Create a public Space with the **Gradio** SDK on Hugging Face (for example
   `paris-2024-olympics`).
2. Replace `YOUR_HF_USERNAME/YOUR_SPACE_NAME` in
   `.github/workflows/sync-to-hub.yml` and in the deliverables table above.
3. Create a Hugging Face access token with **write** access to the Space
   (*Settings → Access Tokens*).
4. Add the token as a GitHub repository secret named `HF_TOKEN`
   (*Settings → Secrets and variables → Actions*).
5. Push to `main`, or run **Actions → Sync to Hugging Face Spaces → Run
   workflow**.
6. Optional: add these secrets in the Space (*Settings → Variables and
   secrets*) to send live inference monitoring to the shared W&B project:
   `WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_PROJECT` and
   `WANDB_MODE=online`. Without them the app still works and logs locally.

`app.py` reads these optional environment variables for any host:

| Variable | Default | Purpose |
|---|---|---|
| `GRADIO_SERVER_NAME` | `0.0.0.0` when `SPACE_ID` is set, else `127.0.0.1` | Listening address |
| `PORT` / `GRADIO_SERVER_PORT` | `7860` | Listening port |
| `GRADIO_SHARE` | `false` | Set `true` for a temporary `*.gradio.live` link |
| `WANDB_API_KEY` | *(unset)* | Secret key for live W&B cloud logging |
| `WANDB_ENTITY` | *(unset)* | Shared team entity name |
| `WANDB_PROJECT` | `paris-2024-olympics-ml` | Shared W&B project name |
| `WANDB_MODE` | `offline` (or `online` if key set) | `online`, `offline`, or `disabled` |

As an alternative host, a Render Web Service works with build command
`pip install -r requirements.txt`, start command `python app.py`, and
`GRADIO_SERVER_NAME=0.0.0.0`.
