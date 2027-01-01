"""Cleaning, harmonisation and filtering of the Paris 2024 dataset.

Design rules
------------
* Raw files are never modified; every transformation is reproducible here.
* Missing values are kept as missing (``NaN``) instead of being invented.
* The Kaggle ``athletes.csv`` uses ``0`` for height/weight when the value was
  not recorded. These zeros are converted to ``NaN`` (see CLEANING_NOTES).
* One row of ``medals.csv`` = one awarded medal for a country in an event
  (team sports are represented once per country). The same key
  (discipline, event, medal_type, country_code) is de-duplicated to be safe.
* ``medals_total.csv`` is the official country medal table. It agrees with
  ``medals.csv`` for 91 of 92 countries. The exception is Indonesia (INA):
  ``medals.csv`` lists a bronze in badminton women's singles that the official
  table does not count (official INA total 2, calculated 3). We count medals
  from ``medals.csv`` because it supports country/sport/medal-type filters,
  and document this single discrepancy.
* All datetimes are converted to naive Paris local time (Europe/Paris).
"""
from __future__ import annotations

import ast
from functools import lru_cache

import pandas as pd

from src.config import GAMES_START, MEDAL_RANK, MEDAL_TYPES
from src.data.loading import read_raw_csv, read_reference_csv


# ---------------------------------------------------------------------------
# Small parsing helpers
# ---------------------------------------------------------------------------
def parse_list_field(value) -> list[str]:
    """Parse list-like cells such as ``"['Wrestling']"`` into a Python list.

    A few cells are double-encoded (``"[Athletics]"``) or plain strings; these
    are handled without inventing or dropping values.
    """
    if isinstance(value, list):
        return [str(v).strip() for v in value]
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1].strip()
        return [text] if text else []
    if isinstance(parsed, str):
        return parse_list_field(parsed)
    if isinstance(parsed, (list, tuple)):
        out: list[str] = []
        for item in parsed:
            out.extend(parse_list_field(item))
        return out
    return [str(parsed).strip()]


def _to_paris_local(series: pd.Series) -> pd.Series:
    """Convert ISO timestamps (with timezone or 'Z') to naive Europe/Paris time."""
    parsed = pd.to_datetime(series, utc=True, errors="coerce")
    if parsed.notna().any():
        parsed = parsed.dt.tz_convert("Europe/Paris").dt.tz_localize(None)
    return parsed


# ---------------------------------------------------------------------------
# Table-level cleaning functions
# ---------------------------------------------------------------------------
def clean_nocs(nocs_raw: pd.DataFrame, noc_reference: pd.DataFrame) -> pd.DataFrame:
    """NOC lookup enriched with continent and ISO-3 code."""
    df = nocs_raw.rename(columns={"code": "country_code"}).copy()
    df["country_code"] = df["country_code"].astype(str)
    ref = noc_reference.rename(columns={"code": "country_code"})
    df = df.merge(ref[["country_code", "continent", "iso3"]], on="country_code", how="left")
    return df[["country_code", "country", "country_long", "note", "continent", "iso3"]]


def clean_athletes(athletes_raw: pd.DataFrame) -> pd.DataFrame:
    """Clean the athlete register and derive age at the start of the Games."""
    df = athletes_raw
    out = pd.DataFrame(index=df.index)

    out["athlete_id"] = df["code"].astype(str)
    out["name"] = df["name"].astype("string").str.strip()
    out["name_short"] = df["name_short"].astype("string").str.strip()
    out["gender"] = df["gender"].astype("string").str.strip()
    out["function"] = df["function"].astype("string").str.strip()
    out["current"] = df["current"].astype(bool)
    out["country_code"] = df["country_code"].astype(str)
    out["country_long"] = df["country_long"].astype("string").str.strip()

    # 0 is the dataset sentinel for "not recorded" (all real heights are
    # 140-222 cm and weights are plausible only when > 0).
    height = pd.to_numeric(df["height"], errors="coerce")
    weight = pd.to_numeric(df["weight"], errors="coerce")
    out["height_cm"] = height.where(height > 0)
    out["weight_kg"] = weight.where(weight > 0)

    out["disciplines"] = df["disciplines"].map(parse_list_field)
    out["events"] = df["events"].map(parse_list_field)
    out["discipline_primary"] = out["disciplines"].map(lambda d: d[0] if d else None)

    birth = pd.to_datetime(df["birth_date"], errors="coerce")
    out["birth_date"] = birth
    out["age"] = ((GAMES_START - birth).dt.days / 365.25).round(1)

    coach = (
        df["coach"]
        .astype("string")
        .str.replace(r"<br\s*/?>", "; ", regex=True)
        .str.strip()
    )
    out["coach"] = coach.replace({"": pd.NA, "nan": pd.NA})
    return out.reset_index(drop=True)


def clean_medals(medals_raw: pd.DataFrame, noc_reference: pd.DataFrame) -> pd.DataFrame:
    """One row per awarded medal (country x event x medal type), enriched with continent."""
    df = medals_raw.copy()
    df["medal_type"] = df["medal_type"].astype(str).str.strip()
    df = df[df["medal_type"].isin(MEDAL_TYPES)].copy()
    df["country_code"] = df["country_code"].astype(str)

    ref = noc_reference.rename(columns={"code": "country_code"})
    df = df.merge(ref[["country_code", "continent", "iso3"]], on="country_code", how="left")

    before = len(df)
    df = df.drop_duplicates(
        subset=["discipline", "event", "medal_type", "country_code"]
    ).reset_index(drop=True)
    df.attrs["duplicates_removed"] = before - len(df)

    df["medal_date"] = pd.to_datetime(df["medal_date"], errors="coerce")
    df["medal_rank"] = df["medal_type"].map(MEDAL_RANK)
    return df


def clean_medallists(medallists_raw: pd.DataFrame) -> pd.DataFrame:
    """Athlete-level medallist records (used for athlete profile cards)."""
    cols = [
        "code_athlete", "name", "gender", "country_code", "medal_type",
        "discipline", "event", "is_medallist",
    ]
    df = medallists_raw[cols].copy()
    df["athlete_id"] = df["code_athlete"].astype(str)
    df["is_medallist"] = df["is_medallist"].astype(bool)
    return df.drop(columns=["code_athlete"]).reset_index(drop=True)


def clean_events(events_raw: pd.DataFrame) -> pd.DataFrame:
    """Official list of medal events (one row per sport x event)."""
    df = events_raw[["event", "sport", "sport_code", "tag"]].drop_duplicates().copy()
    df["event_key"] = df["sport"] + " — " + df["event"]
    return df.reset_index(drop=True)


def clean_schedules(schedules_raw: pd.DataFrame, venue_map: pd.DataFrame) -> pd.DataFrame:
    """Session schedule with local Paris timestamps and canonical venue names."""
    df = schedules_raw.drop_duplicates().copy()
    df["start_date"] = _to_paris_local(df["start_date"])
    df["end_date"] = _to_paris_local(df["end_date"])
    df["duration_hours"] = (
        (df["end_date"] - df["start_date"]).dt.total_seconds() / 3600
    ).round(2)
    df["day"] = pd.to_datetime(df["day"], errors="coerce")

    mapping = dict(zip(venue_map["schedule_venue"], venue_map["venue"]))
    df["venue_canonical"] = df["venue"].map(mapping)

    df["event_key"] = df["discipline"].astype("string") + " — " + df["event"].astype("string")
    return df.reset_index(drop=True)


def clean_venues(
    venues_raw: pd.DataFrame,
    venue_coords: pd.DataFrame,
    schedules: pd.DataFrame,
) -> pd.DataFrame:
    """Venues with coordinates (OSM/Wikipedia reference) and competition dates.

    The raw ``venues.csv`` has no coordinates and one venue
    (Vaires-sur-Marne Nautical Stadium) has no dates. Coordinates come from the
    documented reference file. Missing venue dates are filled with the min/max
    dates of that venue in the schedule table (same Kaggle dataset) and the
    row is flagged with ``dates_derived_from_schedule=True``.
    """
    df = venues_raw.copy()
    df["sports"] = df["sports"].map(parse_list_field)
    df["date_start"] = _to_paris_local(df["date_start"])
    df["date_end"] = _to_paris_local(df["date_end"])

    coords = venue_coords[["venue", "lat", "lon", "source"]]
    df = df.merge(coords, on="venue", how="left")

    valid = schedules.dropna(subset=["venue_canonical", "start_date", "end_date"])
    derived = valid.groupby("venue_canonical").agg(
        derived_start=("start_date", "min"), derived_end=("end_date", "max")
    )
    mask = df["date_start"].isna() | df["date_end"].isna()
    df["dates_derived_from_schedule"] = mask
    if mask.any():
        df.loc[mask, "date_start"] = df.loc[mask, "venue"].map(derived["derived_start"])
        df.loc[mask, "date_end"] = df.loc[mask, "venue"].map(derived["derived_end"])

    df["is_tahiti"] = df["tag"].astype("string").str.contains("tahiti", case=False, na=False)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Cached data bundle
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_data() -> dict[str, pd.DataFrame]:
    """Load and clean every table once. Returns a dict of DataFrames."""
    noc_reference = read_reference_csv("noc_reference.csv")
    venue_name_map = read_reference_csv("venue_name_map.csv")
    venue_coordinates = read_reference_csv("venue_coordinates.csv")

    schedules = clean_schedules(read_raw_csv("schedules.csv"), venue_name_map)
    return {
        "nocs": clean_nocs(read_raw_csv("nocs.csv"), noc_reference),
        "athletes": clean_athletes(read_raw_csv("athletes.csv")),
        "medals": clean_medals(read_raw_csv("medals.csv"), noc_reference),
        "medallists": clean_medallists(read_raw_csv("medallists.csv")),
        "events": clean_events(read_raw_csv("events.csv")),
        "schedules": schedules,
        "venues": clean_venues(read_raw_csv("venues.csv"), venue_coordinates, schedules),
        "noc_reference": noc_reference,
    }


# ---------------------------------------------------------------------------
# Shared filters (used by every tab)
# ---------------------------------------------------------------------------
def filter_athletes(
    athletes: pd.DataFrame,
    countries: list[str] | None = None,
    sports: list[str] | None = None,
) -> pd.DataFrame:
    """Filter athletes by NOC codes and/or disciplines. Empty selection = no filter."""
    df = athletes
    if countries:
        df = df[df["country_code"].isin(countries)]
    if sports:
        wanted = set(sports)
        df = df[df["disciplines"].map(lambda d: bool(wanted.intersection(d)))]
    return df.copy()


def filter_medals(
    medals: pd.DataFrame,
    countries: list[str] | None = None,
    sports: list[str] | None = None,
    medal_types: list[str] | None = None,
) -> pd.DataFrame:
    """Filter awarded medals.

    ``countries``/``sports``: empty or None = all.
    ``medal_types``: None = all; an empty list = no medal type selected,
    which returns an empty frame (the user explicitly unticked all boxes).
    """
    df = medals
    if countries:
        df = df[df["country_code"].isin(countries)]
    if sports:
        df = df[df["discipline"].isin(sports)]
    if medal_types is not None:
        df = df[df["medal_type"].isin(list(medal_types))]
    return df.copy()


def filter_events(events: pd.DataFrame, sports: list[str] | None = None) -> pd.DataFrame:
    """Filter the official event list by sport (events have no country)."""
    if sports:
        return events[events["sport"].isin(sports)].copy()
    return events.copy()


def filter_schedules(schedules: pd.DataFrame, sports: list[str] | None = None) -> pd.DataFrame:
    """Filter schedule sessions by discipline (sessions have no country)."""
    if sports:
        return schedules[schedules["discipline"].isin(sports)].copy()
    return schedules.copy()
