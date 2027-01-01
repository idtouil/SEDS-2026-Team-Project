# Paris 2024 Olympic Summer Games — Analytics Dashboard

Gradio application that explores the Paris 2024 Olympic Summer Games dataset
([Kaggle: piterfm/paris-2024-olympic-summer-games](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games),
licence CC-BY-NC-SA-4.0).

This repository holds the team project. The current code is **Part A**
(descriptive analytics and the Gradio interface). The "ML / AI" tab with the
machine-learning model and W&B tracking (Part B) is added by another team
member in the same app; the code is organised so that this tab can be added to
`app.py` without changing the analytical modules.

## Project structure

```
project/
├── SEDS_2026_Team_Project.ipynb      # professor's original specification (unchanged)
├── app.py                            # Gradio interface + callbacks (4 analytical tabs)
├── requirements.txt                  # pinned dependencies
├── README.md
├── .gitignore
├── data/
│   ├── raw/                          # Kaggle dataset files + results/ (unchanged raw data)
│   └── reference/                    # documented reference tables (not from Kaggle)
│       ├── noc_reference.csv         # NOC -> continent + ISO-3 code (206 NOCs)
│       ├── venue_coordinates.csv     # 35 venues -> lat/lon (OpenStreetMap / Wikipedia)
│       └── venue_name_map.csv        # venue names in schedules.csv -> names in venues.csv
├── src/
│   ├── config.py                     # paths, constants, palette
│   ├── data/
│   │   ├── loading.py                # CSV readers (raw + reference)
│   │   └── preprocessing.py          # cleaning, derived columns, shared filters, cached bundle
│   ├── analytics/
│   │   ├── overview.py               # Tab 1: KPIs, donut, Top 10 standings
│   │   ├── geography.py              # Tab 2: choropleth, hierarchy, grouped comparisons
│   │   ├── athletes.py               # Tab 3: search, profile card, age/gender charts
│   │   └── schedule.py               # Tab 4: Gantt timeline, venue map, event details
│   └── utils/
│       └── helpers.py                # figure styling, empty states
└── tests/
    ├── conftest.py
    ├── test_data.py                  # data loading, cleaning, filters
    └── test_analytics.py             # all tabs, filter combinations, app build
```

## Dataset

Download the Kaggle dataset into `data/raw/` so that `athletes.csv`,
`medals.csv`, `medallists.csv`, `events.csv`, `schedules.csv`, `venues.csv`,
`nocs.csv` and `medals_total.csv` are directly inside `data/raw/`.
The current `data/raw/` also contains the optional files from the same
dataset (`results/`, `coaches.csv`, `teams.csv`, ...) which are not used by
Part A.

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

No database, Docker, Node.js, Streamlit, W&B or ML library is used in Part A.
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
checkboxes, Clear filters button) drives all tabs.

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

Filter scope: country and sport filters apply to athletes and medals; medal
type applies to medals and KPIs that count medals; the schedule tab only uses
the sport filter (sessions are not linked to countries or to a single medal
type). "Events" KPI uses the official event list and the sport filter only.

The dashboard shows only short captions (for example, the venue count under
the venue map and the note for countries not drawn on the world map). All data
sources, coordinate sources and data-quality decisions are kept in this README.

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

## Attribution

Data source: Kaggle "Paris 2024 Olympic Summer Games" by piterfm
(CC-BY-NC-SA-4.0). Venue coordinates: OpenStreetMap contributors (ODbL) and
Wikipedia/Wikidata. This project is coursework for SEDS 2026.

## Part B — ML / AI Medal Predictor & W&B MLOps

Part B adds a 5th Gradio tab (**ML / AI — Medal Predictor**) without modifying
the Part A analytical modules (`src/analytics/`).

### Structure added for Part B

```
models/
├── best_model.joblib          # trained scikit-learn pipeline + metadata
└── model_metadata.json        # CV/test metrics, comparison table, baseline profile
src/ml/
├── features.py                # leakage-free features built on get_data()
├── train.py                   # 5-fold CV comparison + W&B tracking/artifacts
├── predict.py                 # real-time inference, confidence band, local explanation
├── monitoring.py              # optional W&B live logging + local JSONL fallback
└── ui.py                      # Gradio UI for the ML / AI tab
tests/
└── test_ml.py                 # automated tests for features, inference & monitoring
```

### Task & Model Results

- **Target:** binary `won_medal` (1 if `athlete_id` appears in `medallists.csv`
  with `is_medallist == True`, else 0; 11,113 athletes, 18.1% positive rate).
- **Features (pre-event only, no result leakage):** `age`, `height_cm`
  (optional with `height_recorded` flag), `n_disciplines`, `n_events`,
  `delegation_size`, `country_sport_size`, `has_coach`, `gender`,
  `discipline_primary`, `continent`. `weight_kg` is excluded because it is
  missing for ~97% of athletes.
- **Validation:** 80/20 stratified hold-out split + 5-fold stratified CV.

| Run | Family | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test F1 |
|---|---|---:|---:|---:|---:|
| `rf-depth16-n300` (winner) | RandomForest | 0.8583 | 0.6864 | 0.8538 | 0.6393 |
| `hgb-lr0.03-depth8` | HistGradientBoosting | 0.8474 | 0.6452 | 0.8387 | 0.6184 |
| `hgb-lr0.05-depth6` | HistGradientBoosting | 0.8425 | 0.6360 | 0.8393 | 0.6054 |
| `rf-depth10-n250` | RandomForest | 0.8104 | 0.5656 | 0.8051 | 0.5151 |
| `logreg-baseline-C1.0` | LogisticRegression | 0.7260 | 0.3545 | 0.7294 | 0.4380 |
| `logreg-C0.3` | LogisticRegression | 0.7259 | 0.3527 | 0.7282 | 0.4376 |

### Retrain & Sync to Weights & Biases (W&B)

```bash
# Train locally (uses W&B offline mode if WANDB_API_KEY is not set)
.venv\Scripts\python.exe -m src.ml.train

# Sync local offline W&B runs to your cloud project once logged in:
.venv\Scripts\wandb.exe login
.venv\Scripts\wandb.exe sync --yes
```

### Team Collaboration — How Every Member Connects to W&B

Each team member must use **their own personal W&B account** (never share a
password or API key), and **every member logs to the same shared W&B project**:

- **Shared W&B Entity (Team):** `aymenmedelci-cole-sup-rieure-en-informatique-sidi-bel-abbes`
- **Shared W&B Project:** `paris-2024-olympics-ml`
- **Project URL:** <https://forge.coreweave.com/wandb/aymenmedelci-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-ml>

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
   If you skip step 3/4, the app still works cleanly and logs locally to
   `models/inference_log.jsonl`.

### Deployment (Render or shareable Gradio link)

`app.py` reads these optional environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `GRADIO_SERVER_NAME` | `127.0.0.1` | Use `0.0.0.0` on cloud hosts like Render |
| `PORT` / `GRADIO_SERVER_PORT` | `7860` | Listening port (set automatically by Render) |
| `GRADIO_SHARE` | `false` | Set `true` for a temporary `*.gradio.live` link |
| `WANDB_API_KEY` | *(unset)* | Secret key for live W&B cloud logging |
| `WANDB_ENTITY` | *(unset)* | Shared team entity name |
| `WANDB_PROJECT` | `paris-2024-olympics-ml` | Shared W&B project name |
| `WANDB_MODE` | `offline` (or `online` if key set) | `online`, `offline`, or `disabled` |
| `WANDB_BASE_URL` | *(default host)* | Set `https://api.forge.coreweave.com` if using CoreWeave W&B |

On **Render** (free Web Service):
- **Build command:** `pip install -r requirements.txt`
- **Start command:** `python app.py`
- Set `GRADIO_SERVER_NAME=0.0.0.0` plus the W&B environment variables above.
