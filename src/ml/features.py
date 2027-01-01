"""Leakage-free feature engineering for Paris 2024 athlete medal prediction.

Target
------
``won_medal`` (int: 0 or 1): 1 if the athlete appears in ``medallists.csv``
with ``is_medallist == True``. Alternates/non-medallists marked ``False`` are
treated as 0.

Design principles
-----------------
* Reuses ``src.data.preprocessing.get_data()`` so Part A and Part B share the
  exact same cleaning rules (height=0 -> NaN, age at GAMES_START, etc.).
* Uses only pre-event attributes (no medal counts, rankings, or result fields)
  to prevent target leakage.
* ``weight_kg`` is excluded by default because it is missing for ~97% of
  athletes in the Kaggle dataset. ``height_cm`` is kept with an explicit
  ``height_recorded`` indicator because ~46% of athletes have a valid value.
"""
from __future__ import annotations

import pandas as pd

NUMERIC_FEATURES = [
    "age",
    "height_cm",
    "height_recorded",
    "n_disciplines",
    "n_events",
    "delegation_size",
    "country_sport_size",
    "has_coach",
]

CATEGORICAL_FEATURES = [
    "gender",
    "discipline_primary",
    "continent",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_LABELS = {
    "age": "Age",
    "height_cm": "Height (cm)",
    "height_recorded": "Height recorded",
    "n_disciplines": "Disciplines entered",
    "n_events": "Events entered",
    "delegation_size": "Country delegation size",
    "country_sport_size": "Country athletes in sport",
    "has_coach": "Coach listed",
    "gender": "Gender",
    "discipline_primary": "Primary sport",
    "continent": "Continent",
}


def compute_context_lookups(data: dict[str, pd.DataFrame]) -> dict:
    """Precompute NOC/sport sizes and continent lookup from the athlete register."""
    athletes = data["athletes"].copy()
    nocs = data["nocs"].copy()

    delegation_sizes = (
        athletes.groupby("country_code")["athlete_id"].nunique().to_dict()
    )
    country_sport_sizes = (
        athletes.groupby(["country_code", "discipline_primary"])["athlete_id"]
        .nunique()
        .to_dict()
    )
    continent_map = (
        nocs.drop_duplicates("country_code")
        .set_index("country_code")["continent"]
        .fillna("Not applicable")
        .to_dict()
    )
    return {
        "delegation_sizes": {str(k): int(v) for k, v in delegation_sizes.items()},
        "country_sport_sizes": {
            f"{k[0]}||{k[1]}": int(v) for k, v in country_sport_sizes.items() if k[1] is not None
        },
        "continent_map": {str(k): str(v) for k, v in continent_map.items()},
    }


def build_training_table(
    data: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Build the leakage-free feature matrix ``X``, target ``y``, and metadata."""
    athletes = data["athletes"].copy()
    medallists = data["medallists"].copy()
    nocs = data["nocs"][["country_code", "continent"]].drop_duplicates("country_code")

    true_medallists = set(
        medallists.loc[medallists["is_medallist"], "athlete_id"].astype(str)
    )

    df = athletes.merge(nocs, on="country_code", how="left")
    df["continent"] = df["continent"].fillna("Not applicable").astype(str)
    df["discipline_primary"] = df["discipline_primary"].fillna("Unknown").astype(str)
    df["gender"] = df["gender"].fillna("Unknown").astype(str)

    df["height_recorded"] = df["height_cm"].notna().astype(int)
    df["n_disciplines"] = df["disciplines"].map(lambda d: max(len(d), 1) if isinstance(d, list) else 1)
    df["n_events"] = df["events"].map(lambda e: max(len(e), 1) if isinstance(e, list) else 1)
    df["has_coach"] = df["coach"].notna().astype(int)

    df["delegation_size"] = df.groupby("country_code")["athlete_id"].transform("nunique")
    df["country_sport_size"] = df.groupby(["country_code", "discipline_primary"])[
        "athlete_id"
    ].transform("nunique")

    y = df["athlete_id"].astype(str).isin(true_medallists).astype(int)
    y.name = "won_medal"

    X = df[ALL_FEATURES].copy()
    meta = df[["athlete_id", "name", "country_code", "country_long"]].copy()
    return X, y, meta


def build_single_feature_row(
    *,
    age: float,
    gender: str,
    discipline_primary: str,
    continent: str,
    height_cm: float | None,
    n_disciplines: int,
    n_events: int,
    delegation_size: int,
    country_sport_size: int,
    has_coach: bool,
) -> pd.DataFrame:
    """Build a 1-row DataFrame matching ``ALL_FEATURES`` for live inference."""
    valid_height = float(height_cm) if height_cm is not None and height_cm > 0 else float("nan")
    row = {
        "age": float(age),
        "height_cm": valid_height,
        "height_recorded": int(height_cm is not None and height_cm > 0),
        "n_disciplines": int(n_disciplines),
        "n_events": int(n_events),
        "delegation_size": int(delegation_size),
        "country_sport_size": int(country_sport_size),
        "has_coach": int(bool(has_coach)),
        "gender": str(gender),
        "discipline_primary": str(discipline_primary),
        "continent": str(continent) if continent else "Not applicable",
    }
    return pd.DataFrame([row], columns=ALL_FEATURES)


def baseline_profile(X: pd.DataFrame) -> dict:
    """Compute reference baseline values (median / mode) for local explanations."""
    baseline: dict = {}
    for col in NUMERIC_FEATURES:
        median = X[col].median()
        baseline[col] = float(median) if pd.notna(median) else 0.0
    for col in CATEGORICAL_FEATURES:
        modes = X[col].mode(dropna=True)
        baseline[col] = str(modes.iloc[0]) if not modes.empty else "Unknown"
    return baseline
