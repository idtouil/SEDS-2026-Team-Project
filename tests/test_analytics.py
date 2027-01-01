"""Tests for the analytical functions behind the four dashboard tabs."""
import pandas as pd
import pytest

from src.analytics import athletes as athletes_analytics
from src.analytics import geography, overview
from src.analytics import schedule as schedule_analytics
from src.data.preprocessing import filter_athletes, filter_events, filter_medals


def _empty_annotation(fig) -> bool:
    """True when a figure is the dashboard's empty-state placeholder (no traces, one message)."""
    return len(fig.data) == 0 and len(fig.layout.annotations) >= 1


# ---------------------------------------------------------------------------
# Tab 1 — Overview & KPIs
# ---------------------------------------------------------------------------
def test_kpis_unfiltered(data):
    kpis = overview.compute_kpis(data)
    assert kpis == {"athletes": 11113, "countries": 206, "sports": 45, "medals": 1044, "events": 329}


def test_kpis_with_filters(data):
    kpis = overview.compute_kpis(data, countries=["FRA"], sports=["Athletics"], medal_types=["Gold Medal"])
    expected_athletes = len(filter_athletes(data["athletes"], ["FRA"], ["Athletics"]))
    expected_medals = len(filter_medals(data["medals"], ["FRA"], ["Athletics"], ["Gold Medal"]))
    expected_events = len(filter_events(data["events"], ["Athletics"]))
    assert kpis["athletes"] == expected_athletes
    assert kpis["countries"] == 1
    assert kpis["sports"] == 1
    assert kpis["medals"] == expected_medals
    assert kpis["events"] == expected_events


def test_kpis_empty_medal_selection(data):
    kpis = overview.compute_kpis(data, medal_types=[])
    assert kpis["medals"] == 0
    assert kpis["athletes"] == 11113  # athlete filters untouched
    assert kpis["events"] == 329


def test_kpis_impossible_combination_is_zero(data):
    # No Afghan athlete competes in Surfing.
    kpis = overview.compute_kpis(data, countries=["AFG"], sports=["Surfing"])
    assert kpis["athletes"] == 0
    assert kpis["medals"] == 0
    assert kpis["events"] > 0  # event list only depends on the sport filter


def test_kpi_cards_html():
    cards = overview.kpi_cards_html({"athletes": 11113, "countries": 206, "sports": 45, "medals": 1044, "events": 329})
    for label, text in [("Total Athletes", "11,113"), ("Countries", "206"), ("Sports", "45"), ("Medals", "1,044"), ("Events", "329")]:
        assert label in cards and text in cards


def test_medal_distribution_and_donut(data):
    dist = overview.medal_distribution(data["medals"])
    assert dist.set_index("medal_type")["medals"].to_dict() == {
        "Gold Medal": 329, "Silver Medal": 330, "Bronze Medal": 385,
    }
    fig = overview.donut_figure(data["medals"])
    assert fig.data[0].type == "pie"
    assert fig.data[0].hole == 0.58
    assert list(fig.data[0].values) == [329, 330, 385]


def test_top_standings(data):
    table = overview.top_medal_standings(data["medals"])
    assert len(table) == 10
    assert list(table.columns) == ["Rank", "country_code", "country_long", "Gold Medal", "Silver Medal", "Bronze Medal", "Total"]
    assert table.iloc[0]["country_code"] == "USA"
    assert int(table.iloc[0]["Total"]) == 126
    assert table.iloc[1]["country_code"] == "CHN"
    # sorted by gold, then silver, then bronze
    gold = table["Gold Medal"].tolist()
    assert gold == sorted(gold, reverse=True)
    assert table["Total"].equals(table[["Gold Medal", "Silver Medal", "Bronze Medal"]].sum(axis=1))
    assert table["Rank"].tolist() == list(range(1, 11))


def test_top_standings_figure(data):
    fig = overview.top_standings_figure(data["medals"])
    assert len(fig.data) == 3  # gold, silver, bronze stacked bars
    assert {trace.name for trace in fig.data} == {"Gold", "Silver", "Bronze"}
    assert len(fig.data[0].y) == 10


def test_overview_empty_results_return_empty_states(data):
    empty_medals = filter_medals(data["medals"], medal_types=[])
    assert _empty_annotation(overview.donut_figure(empty_medals))
    assert _empty_annotation(overview.top_standings_figure(empty_medals))
    assert overview.top_medal_standings(empty_medals).empty


# ---------------------------------------------------------------------------
# Tab 2 — Geography
# ---------------------------------------------------------------------------
def test_medals_by_country(data):
    table = geography.medals_by_country(data["medals"])
    assert len(table) == 92
    assert int(table["Total"].sum()) == 1044
    usa = table[table["country_code"] == "USA"].iloc[0]
    assert int(usa["Total"]) == 126 and usa["iso3"] == "USA"
    unmapped = geography.unmapped_countries(table)
    assert set(unmapped["country_code"]) == {"AIN", "EOR"}


def test_choropleth(data):
    fig = geography.choropleth_figure(data["medals"])
    trace = fig.data[0]
    assert trace.type == "choropleth"
    assert "USA" in list(trace.locations) and "FRA" in list(trace.locations)
    assert "AIN" not in list(trace.locations)  # no ISO-3 -> not silently placed
    assert len(trace.locations) == 90  # 92 medal countries - AIN - EOR
    assert _empty_annotation(geography.choropleth_figure(filter_medals(data["medals"], medal_types=[])))


def test_continent_summary(data):
    summary = geography.continent_summary(data["medals"])
    assert set(summary["continent"]) == {"Europe", "Asia", "America", "Oceania", "Africa", "Not applicable"}
    assert int(summary["Total"].sum()) == 1044
    europe = summary[summary["continent"] == "Europe"].iloc[0]
    assert int(europe["Total"]) == 414


def test_hierarchy_table_and_sunburst(data):
    hier = geography.hierarchy_table(data["medals"])
    assert list(hier.columns) == [
        "continent", "country_long", "discipline", "Gold Medal", "Silver Medal", "Bronze Medal", "Total",
    ]
    assert int(hier["Total"].sum()) == 1044
    assert not hier.duplicated(subset=["continent", "country_long", "discipline"]).any()
    fig = geography.sunburst_figure(data["medals"])
    assert fig.data[0].type == "sunburst"
    assert len(fig.data[0].labels) > 50


def test_continent_grouped_figure(data):
    fig = geography.continent_grouped_figure(data["medals"])
    assert len(fig.data) == 3
    assert fig.layout.barmode == "group"
    assert set(fig.data[0].x) == {"Africa", "America", "Asia", "Europe", "Oceania", "Not applicable"}


def test_country_comparison(data):
    fig = geography.compare_countries_figure(data["medals"], "FRA", "USA")
    assert fig.layout.barmode == "group"
    assert len(fig.data) == 6  # 2 countries x 3 medal types
    table = geography.country_sport_comparison(data["medals"], "FRA", "USA")
    assert set(table["country_code"]) == {"FRA", "USA"}
    assert table["discipline"].nunique() <= 10
    assert _empty_annotation(geography.compare_countries_figure(data["medals"], "FRA", "FRA"))
    assert _empty_annotation(geography.compare_countries_figure(filter_medals(data["medals"], sports=["Curling"]), "FRA", "USA"))


# ---------------------------------------------------------------------------
# Tab 3 — Athletes
# ---------------------------------------------------------------------------
def test_athlete_profile_with_missing_measurements(data):
    profile = athletes_analytics.athlete_profile(data, "1532872")
    assert profile is not None
    assert profile["name"] == "ALEKSANYAN Artur"
    assert profile["country_code"] == "ARM"
    assert profile["height_cm"] is None and profile["weight_kg"] is None  # 0 in raw data -> missing
    assert profile["coach"].startswith("Gevorg Aleksanyan")
    assert profile["disciplines"] == ["Wrestling"]
    assert profile["image_url"] is None
    assert len(profile["medals"]) == 1 and profile["medals"][0]["medal_type"] == "Silver Medal"
    html = athletes_analytics.profile_card_html(profile)
    assert "ALEKSANYAN Artur" in html and "Not recorded" in html and "Gevorg Aleksanyan" in html


def test_athlete_profile_with_measurements(data):
    profile = athletes_analytics.athlete_profile(data, "1539950")
    assert profile["name"] == "McNULTY Harry"
    assert profile["height_cm"] == 185.0 and profile["weight_kg"] == 98.0
    assert profile["coach"] == "National: James Topping (IRL)"
    assert profile["disciplines"] == ["Rugby Sevens"]
    assert profile["medals"] == []
    html = athletes_analytics.profile_card_html(profile)
    assert "185 cm" in html and "98 kg" in html


def test_athlete_profile_missing_coach_and_unknown_id(data):
    profile = athletes_analytics.athlete_profile(data, "1539951")
    assert profile["coach"] is None
    assert "Not available" in athletes_analytics.profile_card_html(profile)
    assert athletes_analytics.athlete_profile(data, "does-not-exist") is None
    assert "Select an athlete" in athletes_analytics.profile_card_html(None)


def test_athlete_search_and_choices(data):
    found = athletes_analytics.search_athletes(data["athletes"], "julien")
    assert found["name"].str.contains("JULIEN", case=False).any()
    assert athletes_analytics.search_athletes(data["athletes"], "").equals(data["athletes"])
    by_noc = athletes_analytics.search_athletes(data["athletes"], "1532872")
    assert len(by_noc) == 1 and by_noc.iloc[0]["name"] == "ALEKSANYAN Artur"
    # duplicate names stay distinguishable in the dropdown
    choices = athletes_analytics.athlete_choices(data["athletes"])
    assert len(choices) == len(data["athletes"])
    assert len({value for _, value in choices}) == len(choices)
    assert len({label for label, _ in choices}) == len(choices)


def test_age_and_gender_figures(data):
    athletes = data["athletes"]
    age_fig = athletes_analytics.age_distribution_figure(athletes)
    assert {trace.type for trace in age_fig.data} == {"violin"}
    assert sum(len(trace.y) for trace in age_fig.data) == len(athletes.dropna(subset=["age"]))
    gender_fig = athletes_analytics.gender_distribution_figure(athletes)
    assert gender_fig.data[0].type == "pie"
    assert sum(gender_fig.data[0].values) == len(athletes)
    split = athletes_analytics.gender_by_sport_figure(athletes, top=15)
    assert split.data and len(split.data[0].y) == 15
    assert _empty_annotation(athletes_analytics.gender_distribution_figure(athletes.iloc[0:0]))
    assert _empty_annotation(athletes_analytics.age_distribution_figure(athletes.iloc[0:0]))
    assert _empty_annotation(athletes_analytics.gender_by_sport_figure(athletes.iloc[0:0]))


def test_filtered_athletes_subset(data):
    fra = filter_athletes(data["athletes"], countries=["FRA"])
    fig = athletes_analytics.gender_distribution_figure(fra)
    assert sum(fig.data[0].values) == len(fra)


# ---------------------------------------------------------------------------
# Tab 4 — Schedule and venues
# ---------------------------------------------------------------------------
def test_event_schedule_aggregation(data):
    events = schedule_analytics.event_schedule(data["schedules"])
    # 329 official events + 2 extra Artistic Gymnastics rows in schedules.csv ("Men"/"Women")
    assert len(events) == 331
    assert not events["event"].isna().any()
    assert (events["duration_days"] >= 0).all()
    assert (events["n_sessions"] >= 1).all()
    assert not events["event"].isin(["Opening Ceremony", "Closing Ceremony"]).any()
    assert not events["venues"].str.contains("nan").any()
    athletics = schedule_analytics.event_schedule(data["schedules"], sports=["Athletics"])
    assert len(athletics) == 48
    assert athletics["discipline"].eq("Athletics").all()


def test_gantt_figure(data):
    fig = schedule_analytics.gantt_figure(data["schedules"], "Athletics")
    assert len(fig.data) >= 1
    assert sum(len(t.y) for t in fig.data) == 48
    assert all(t.orientation == "h" for t in fig.data)
    assert _empty_annotation(schedule_analytics.gantt_figure(data["schedules"], None))
    assert _empty_annotation(schedule_analytics.gantt_figure(data["schedules"], "Quidditch"))


def test_event_detail_table(data):
    choices = schedule_analytics.event_choices(data["schedules"])
    assert len(choices) == 331
    key = "Athletics — Men's 100m"
    detail = schedule_analytics.event_detail_table(data["schedules"], key)
    assert not detail.empty
    assert "Phase" in detail.columns and "Venue" in detail.columns
    assert detail["Venue"].notna().all()
    assert schedule_analytics.event_detail_table(data["schedules"], None).empty


def test_venue_map_data(data):
    without = schedule_analytics.venue_map_data(data["schedules"], data["venues"], include_tahiti=False)
    with_tahiti = schedule_analytics.venue_map_data(data["schedules"], data["venues"], include_tahiti=True)
    assert len(without) == 34 and len(with_tahiti) == 35
    assert not without["is_tahiti"].any()
    assert int(with_tahiti["is_tahiti"].sum()) == 1
    # sport filter hides venues without matching sessions
    football = schedule_analytics.venue_map_data(data["schedules"], data["venues"], sports=["Football"])
    assert (football["n_sessions"] > 0).all()
    assert len(football) < 34
    # Hôtel de Ville exists in venues.csv but has no sessions in schedules.csv
    assert int((without["n_sessions"] == 0).sum()) == 1
    assert without.loc[without["n_sessions"] == 0, "venue"].tolist() == ["Hôtel de Ville"]


def test_venue_map_figure(data):
    fig = schedule_analytics.venue_map_figure(data["schedules"], data["venues"])
    assert fig.data[0].type == "scattermap"
    assert len(fig.data[0].lat) == 34
    fig_tahiti = schedule_analytics.venue_map_figure(data["schedules"], data["venues"], include_tahiti=True)
    assert len(fig_tahiti.data[0].lat) == 35
    # only the surfing venue is hidden by default -> empty state when surfing is selected
    surfing = schedule_analytics.venue_map_figure(data["schedules"], data["venues"], sports=["Surfing"])
    assert _empty_annotation(surfing)
    surfing_tahiti = schedule_analytics.venue_map_figure(
        data["schedules"], data["venues"], sports=["Surfing"], include_tahiti=True
    )
    assert len(surfing_tahiti.data[0].lat) == 1
    note = schedule_analytics.venue_note(data["schedules"], data["venues"])
    assert "34" in note and "Tahiti" in note and "venue_coordinates" not in note


# ---------------------------------------------------------------------------
# End-to-end filter combinations and application import
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "countries,sports,medal_types",
    [
        (None, None, None),
        (["FRA", "USA"], None, None),
        (None, ["Swimming", "Athletics"], None),
        (None, None, ["Gold Medal"]),
        (["FRA", "USA"], ["Swimming", "Athletics"], ["Gold Medal", "Silver Medal"]),
        ([], [], []),
        (["AFG"], ["Surfing"], ["Bronze Medal"]),
    ],
)
def test_all_tabs_handle_filter_combinations(data, countries, sports, medal_types):
    medals = filter_medals(data["medals"], countries, sports, medal_types)
    athletes = filter_athletes(data["athletes"], countries, sports)
    kpis = overview.compute_kpis(data, countries, sports, medal_types)

    assert overview.donut_figure(medals) is not None
    assert overview.top_standings_figure(medals) is not None
    assert geography.choropleth_figure(medals) is not None
    assert geography.sunburst_figure(medals) is not None
    assert geography.continent_grouped_figure(medals) is not None
    assert geography.compare_countries_figure(medals, "FRA", "USA") is not None
    assert athletes_analytics.age_distribution_figure(athletes) is not None
    assert athletes_analytics.gender_distribution_figure(athletes) is not None
    assert athletes_analytics.gender_by_sport_figure(athletes) is not None
    assert schedule_analytics.gantt_figure(data["schedules"], "Athletics") is not None
    assert schedule_analytics.venue_map_figure(data["schedules"], data["venues"], sports) is not None

    # KPIs never raise and never go negative
    assert all(value >= 0 for value in kpis.values())
    if sports:
        assert kpis["events"] == len(filter_events(data["events"], sports))


def test_app_builds_without_error(data):
    import gradio as gr

    from app import build_app

    demo = build_app()
    assert isinstance(demo, gr.Blocks)
