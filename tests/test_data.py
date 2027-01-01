"""Tests for the data loading and preprocessing layer."""
import numpy as np
import pandas as pd

from src.data.preprocessing import (
    filter_athletes,
    filter_events,
    filter_medals,
    filter_schedules,
    parse_list_field,
)


# ---------------------------------------------------------------------------
# Parsing helper
# ---------------------------------------------------------------------------
def test_parse_list_field_handles_all_observed_formats():
    assert parse_list_field("['Wrestling']") == ["Wrestling"]
    assert parse_list_field("['Artistic Swimming', 'Diving']") == ["Artistic Swimming", "Diving"]
    assert parse_list_field("[Athletics]") == ["Athletics"]  # single-bracket cell in raw data
    assert parse_list_field("Judo") == ["Judo"]
    assert parse_list_field(np.nan) == []
    assert parse_list_field("") == []
    assert parse_list_field(["A", "B"]) == ["A", "B"]


# ---------------------------------------------------------------------------
# Loaded tables
# ---------------------------------------------------------------------------
def test_table_shapes(data):
    assert len(data["athletes"]) == 11113
    assert len(data["medals"]) == 1044
    assert len(data["medallists"]) == 2315
    assert len(data["events"]) == 329
    assert len(data["schedules"]) == 3887  # 3895 raw rows - 8 exact duplicates
    assert len(data["venues"]) == 35
    assert len(data["nocs"]) == 224


def test_athletes_structure(data):
    athletes = data["athletes"]
    assert athletes["athlete_id"].is_unique
    assert len(athletes) == 11113
    assert set(athletes["gender"].dropna()) == {"Male", "Female"}
    # birth_date is complete in athletes.csv, so age can be computed for everyone.
    assert athletes["birth_date"].notna().all()
    assert athletes["age"].notna().all()
    assert athletes["age"].between(10, 70).all()
    # Example: Artur Aleksanyan, born 1991-10-21 -> 32.8 years on 2024-07-26.
    row = athletes[athletes["athlete_id"] == "1532872"].iloc[0]
    assert row["name"] == "ALEKSANYAN Artur"
    assert abs(float(row["age"]) - 32.8) < 0.2
    assert row["disciplines"] == ["Wrestling"]


def test_height_weight_zero_sentinel_becomes_missing(data):
    athletes = data["athletes"]
    # 0 is the dataset's "not recorded" marker: it must not appear as a measurement.
    assert (athletes["height_cm"] == 0).sum() == 0
    assert (athletes["weight_kg"] == 0).sum() == 0
    assert int(athletes["height_cm"].notna().sum()) == 5078
    assert int(athletes["weight_kg"].notna().sum()) == 316
    assert athletes["height_cm"].min() >= 140
    assert athletes["height_cm"].max() <= 230


def test_coach_missing_is_preserved(data):
    athletes = data["athletes"]
    assert int(athletes["coach"].isna().sum()) == 2891
    coaches = athletes["coach"].dropna().astype(str)
    assert not coaches.str.contains("<br").any()
    assert not (coaches.str.strip().str.lower() == "nan").any()


def test_athlete_disciplines_match_event_sports(data):
    athlete_sports = set(data["athletes"]["discipline_primary"].dropna())
    event_sports = set(data["events"]["sport"])
    assert athlete_sports == event_sports
    assert len(event_sports) == 45
    # list fields are clean (no bracket artefacts)
    assert not any("[" in s for s in athlete_sports)


def test_medals_are_one_row_per_awarded_medal(data):
    medals = data["medals"]
    assert not medals.duplicated(subset=["discipline", "event", "medal_type", "country_code"]).any()
    assert medals["medal_type"].value_counts().to_dict() == {
        "Gold Medal": 329,
        "Silver Medal": 330,
        "Bronze Medal": 385,
    }
    # 329 gold medals = 329 medal events
    gold_events = medals[medals["medal_type"] == "Gold Medal"][["discipline", "event"]].drop_duplicates()
    assert len(gold_events) == 329
    # 92 medal-winning NOCs
    assert medals["country_code"].nunique() == 92
    # AIN and the Refugee Team have no continent / ISO-3 code (kept, not invented)
    no_iso = medals[medals["iso3"].isna()]["country_code"].unique()
    assert set(no_iso) == {"AIN", "EOR"}
    assert set(medals[medals["iso3"].isna()]["continent"]) == {"Not applicable"}


def test_medal_table_matches_official_totals_except_documented_ina_bronze(data):
    official = pd.read_csv("data/raw/medals_total.csv")
    counts = (
        data["medals"]
        .groupby(["country_code", "medal_type"]).size().unstack(fill_value=0)
        .reindex(columns=["Gold Medal", "Silver Medal", "Bronze Medal"], fill_value=0)
    )
    merged = official.set_index("country_code")[["Gold Medal", "Silver Medal", "Bronze Medal"]].join(
        counts, rsuffix="_calc", how="outer"
    ).fillna(0)
    mismatches = merged[
        (merged["Gold Medal"] != merged["Gold Medal_calc"])
        | (merged["Silver Medal"] != merged["Silver Medal_calc"])
        | (merged["Bronze Medal"] != merged["Bronze Medal_calc"])
    ]
    # Only Indonesia differs: medals.csv lists a bronze (badminton, women's singles)
    # that the official medals_total.csv does not count (official total 2, calc 3).
    assert list(mismatches.index) == ["INA"]
    assert mismatches.loc["INA", "Gold Medal"] == 2
    assert mismatches.loc["INA", "Bronze Medal"] == 0
    assert mismatches.loc["INA", "Bronze Medal_calc"] == 1


def test_medallists(data):
    medallists = data["medallists"]
    assert int(medallists["is_medallist"].sum()) == 2268
    assert int((~medallists["is_medallist"]).sum()) == 47
    assert medallists["athlete_id"].nunique() > 2000


def test_events(data):
    events = data["events"]
    assert events["event_key"].is_unique
    assert events["sport"].nunique() == 45


def test_schedules(data):
    schedules = data["schedules"]
    # Paris local time, stored as naive timestamps
    assert schedules["start_date"].dt.tz is None
    assert schedules["start_date"].min() == pd.Timestamp("2024-07-24 15:00:00")
    assert schedules["start_date"].max() <= pd.Timestamp("2024-08-11 23:59:59")
    assert (schedules["duration_hours"].dropna() >= 0).all()
    # every venue name used in schedules resolves to a venue from venues.csv
    assert schedules.loc[schedules["venue"].notna(), "venue_canonical"].notna().all()
    # exactly the two ceremonies have no event / venue
    missing_event = schedules[schedules["event"].isna()]
    assert len(missing_event) == 2
    assert set(missing_event["discipline"]) == {"Opening Ceremony", "Closing Ceremony"}
    # no ceremony gets a duration (end date missing)
    assert missing_event["end_date"].isna().all()


def test_venues(data):
    venues = data["venues"]
    assert len(venues) == 35
    assert venues["lat"].notna().all() and venues["lon"].notna().all()
    assert venues["lat"].between(-90, 90).all()
    assert int(venues["is_tahiti"].sum()) == 1
    # Vaires-sur-Marne has no dates in venues.csv: derived from schedules and flagged
    vaires = venues[venues["venue"] == "Vaires-sur-Marne Nautical Stadium"].iloc[0]
    assert bool(vaires["dates_derived_from_schedule"]) is True
    assert pd.notna(vaires["date_start"]) and pd.notna(vaires["date_end"])
    assert int(venues["dates_derived_from_schedule"].sum()) == 1


def test_noc_reference(data):
    ref = data["noc_reference"]
    assert len(ref) == 206
    assert ref["continent"].notna().all()
    assert set(ref["continent"]) == {"Africa", "Asia", "Europe", "America", "Oceania", "Not applicable"}
    # NOC codes that differ from ISO-3 are mapped explicitly
    mapping = ref.set_index("code")["iso3"].to_dict()
    assert mapping["TPE"] == "TWN"
    assert mapping["NED"] == "NLD"
    assert mapping["GER"] == "DEU"
    assert mapping["GBR"] == "GBR"
    assert pd.isna(mapping["AIN"])


# ---------------------------------------------------------------------------
# Shared filters
# ---------------------------------------------------------------------------
def test_filter_athletes(data):
    athletes = data["athletes"]
    assert len(filter_athletes(athletes)) == len(athletes)
    assert len(filter_athletes(athletes, countries=[])) == len(athletes)
    fra = filter_athletes(athletes, countries=["FRA"])
    assert set(fra["country_code"]) == {"FRA"}
    assert len(fra) > 0
    athletics = filter_athletes(athletes, sports=["Athletics"])
    assert athletics["disciplines"].map(lambda d: "Athletics" in d).all()
    combined = filter_athletes(athletes, countries=["FRA"], sports=["Athletics"])
    assert len(combined) <= len(fra) and len(combined) <= len(athletics)
    assert set(combined["country_code"]) <= {"FRA"}
    assert combined["disciplines"].map(lambda d: "Athletics" in d).all()


def test_filter_medals(data):
    medals = data["medals"]
    assert len(filter_medals(medals)) == 1044
    assert len(filter_medals(medals, countries=[], sports=[], medal_types=None)) == 1044
    # explicit empty medal-type list means "no medal type selected"
    assert filter_medals(medals, medal_types=[]).empty
    gold = filter_medals(medals, medal_types=["Gold Medal"])
    assert set(gold["medal_type"]) == {"Gold Medal"} and len(gold) == 329
    fra_swim = filter_medals(medals, countries=["FRA"], sports=["Swimming"])
    assert set(fra_swim["country_code"]) == {"FRA"}
    assert set(fra_swim["discipline"]) == {"Swimming"}
    both = filter_medals(medals, countries=["FRA"], sports=["Swimming"], medal_types=["Gold Medal"])
    assert len(both) <= len(fra_swim)
    assert len(both) == len(gold[(gold["country_code"] == "FRA") & (gold["discipline"] == "Swimming")])


def test_filter_events_and_schedules(data):
    events = data["events"]
    assert len(filter_events(events)) == 329
    assert len(filter_events(events, sports=["Athletics"])) == 48
    assert filter_events(events, sports=["Athletics"])["sport"].eq("Athletics").all()
    schedules = data["schedules"]
    assert len(filter_schedules(schedules)) == len(schedules)
    swim = filter_schedules(schedules, sports=["Swimming"])
    assert swim["discipline"].eq("Swimming").all() and len(swim) > 0
    assert filter_schedules(schedules, sports=["Not A Sport"]).empty
