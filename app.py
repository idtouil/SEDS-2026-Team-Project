"""Paris 2024 Olympic Games — Analytical & ML Dashboard (Parts A & B).

Run with:
    python app.py
Then open http://127.0.0.1:7860

Theme, CSS, and reusable layout fragments live in ``src/ui/theme.py``.
Data cleaning lives in ``src/data``, analytical logic in ``src/analytics``,
and the machine-learning pipeline + W&B monitoring in ``src/ml``.
"""
from __future__ import annotations

import html
import os

import gradio as gr

from src.analytics import athletes as athletes_analytics
from src.analytics import geography, overview
from src.analytics import schedule as schedule_analytics
from src.config import MEDAL_TYPES
from src.data.preprocessing import (
    filter_athletes,
    filter_medals,
    get_data,
)
from src.ml.ui import build_ml_tab
from src.ui.theme import (
    CSS,
    FOOTER_HTML,
    HEADER_HTML,
    build_theme,
    section_header_html,
)


def unmapped_note(medals) -> str:
    """Short note listing medal-winning countries that cannot be drawn on the map."""
    unmapped = geography.unmapped_countries(geography.medals_by_country(medals))
    if unmapped.empty:
        return ""
    names = ", ".join(
        f"{html.escape(str(r.country_long))} ({html.escape(str(r.country_code))})"
        for r in unmapped.itertuples(index=False)
    )
    return f'<div class="note-box note-subtle">Not drawn on the world map (no ISO-3 geometry): {names}.</div>'


def _filter_summary_html(countries, sports, medal_types) -> str:
    """Compact status line showing active global filters."""
    parts = []
    if countries:
        parts.append(f"{len(countries)} countr{'y' if len(countries) == 1 else 'ies'}")
    if sports:
        parts.append(f"{len(sports)} sport{'s' if len(sports) > 1 else ''}")
    if medal_types is not None and len(medal_types) < len(MEDAL_TYPES):
        parts.append(f"{len(medal_types)}/{len(MEDAL_TYPES)} medal types")
    if not parts:
        return '<span class="filter-hint">Showing full Paris 2024 dataset</span>'
    return f'<span class="filter-hint"><b>Active:</b> {" · ".join(parts)}</span>'


def build_app() -> gr.Blocks:
    """Build and return the Gradio Blocks application."""
    data = get_data()

    noc_choices = [
        (f"{row.country_long} ({row.country_code})", row.country_code)
        for row in data["nocs"]
        .sort_values("country_long")
        .drop_duplicates("country_code")
        .itertuples(index=False)
    ]
    sport_choices = sorted(data["events"]["sport"].dropna().unique().tolist())
    medal_country_choices = [
        (row.country_long, row.country_code)
        for row in geography.medals_by_country(data["medals"]).itertuples(index=False)
    ]
    discipline_choices = schedule_analytics.available_disciplines(data["schedules"])
    default_discipline = "Athletics" if "Athletics" in discipline_choices else discipline_choices[0]
    event_choice_list = schedule_analytics.event_choices(data["schedules"])
    default_event = event_choice_list[0][1] if event_choice_list else None
    default_athlete_id = data["athletes"].sort_values("name")["athlete_id"].iloc[0]

    theme = build_theme()

    with gr.Blocks(title="Paris 2024 — Olympic Analytics & ML Dashboard", theme=theme, css=CSS) as demo:
        gr.HTML(HEADER_HTML)

        # ------------------------------------------------------------------
        # Persistent global filters (shared across analytical tabs)
        # ------------------------------------------------------------------
        with gr.Group(elem_classes="filter-shell"):
            with gr.Row():
                gr.HTML(
                    '<div class="filter-header">'
                    '<span class="filter-title">Global Filters</span>'
                    "</div>"
                )
                filter_status = gr.HTML(_filter_summary_html([], [], MEDAL_TYPES))
            with gr.Row(elem_classes="filter-bar"):
                noc_filter = gr.Dropdown(
                    choices=noc_choices,
                    value=[],
                    multiselect=True,
                    label="Country / NOC",
                    info="Leave empty for all countries",
                    filterable=True,
                    scale=4,
                    min_width=220,
                )
                sport_filter = gr.Dropdown(
                    choices=sport_choices,
                    value=[],
                    multiselect=True,
                    label="Sport (discipline)",
                    info="Leave empty for all sports",
                    filterable=True,
                    scale=4,
                    min_width=220,
                )
                medal_filter = gr.CheckboxGroup(
                    choices=MEDAL_TYPES,
                    value=MEDAL_TYPES,
                    label="Medal type",
                    scale=3,
                    min_width=200,
                )
                reset_btn = gr.Button("Clear filters", variant="secondary", scale=1, min_width=130)
        filters = [noc_filter, sport_filter, medal_filter]

        with gr.Tabs():
            # ==============================================================
            # TAB 1 — Overview & KPIs
            # ==============================================================
            with gr.Tab("Overview & KPIs"):
                gr.HTML(
                    section_header_html(
                        "Key Indicators",
                        "Headline counts dynamically updated by the global filters above. Team medals count once per country and event.",
                    )
                )
                kpi_html = gr.HTML(overview.kpi_cards_html(overview.compute_kpis(data)))

                gr.HTML(
                    section_header_html(
                        "Medal Breakdown & Top Standings",
                        "Compare total gold, silver, and bronze distribution alongside the top 10 countries ranked by gold medals.",
                    )
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, min_width=320):
                        donut_plot = gr.Plot(overview.donut_figure(data["medals"]), show_label=False)
                    with gr.Column(scale=2, min_width=420):
                        top10_plot = gr.Plot(overview.top_standings_figure(data["medals"]), show_label=False)

            # ==============================================================
            # TAB 2 — Global & Continental Analysis
            # ==============================================================
            with gr.Tab("Global & Continental Analysis"):
                gr.HTML(
                    section_header_html(
                        "World Medal Distribution",
                        "Hover over any country to inspect its medal count; zoom or pan to focus on a region.",
                    )
                )
                choropleth_plot = gr.Plot(geography.choropleth_figure(data["medals"]), show_label=False)
                map_note = gr.HTML(unmapped_note(data["medals"]))

                gr.HTML(
                    section_header_html(
                        "Continental Hierarchy & Breakdown",
                        "Click segments in the sunburst chart to drill down from Continent → Country → Sport.",
                    )
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, min_width=360):
                        sunburst_plot = gr.Plot(geography.sunburst_figure(data["medals"]), show_label=False)
                    with gr.Column(scale=1, min_width=360):
                        continent_plot = gr.Plot(geography.continent_grouped_figure(data["medals"]), show_label=False)

                gr.HTML(
                    section_header_html(
                        "Head-to-Head Country Comparison",
                        "Select two countries to compare their medal counts across shared top sports.",
                    )
                )
                with gr.Row():
                    compare_a = gr.Dropdown(
                        choices=medal_country_choices, value="FRA", label="Country A", filterable=True, scale=1, min_width=200
                    )
                    compare_b = gr.Dropdown(
                        choices=medal_country_choices, value="USA", label="Country B", filterable=True, scale=1, min_width=200
                    )
                compare_plot = gr.Plot(geography.compare_countries_figure(data["medals"], "FRA", "USA"), show_label=False)

                with gr.Accordion("Hierarchy Data Table (Continent → Country → Sport)", open=False):
                    hierarchy_df = gr.Dataframe(
                        value=geography.hierarchy_table(data["medals"]),
                        label="Medal hierarchy",
                        interactive=False,
                        wrap=True,
                        max_height=340,
                    )

            # ==============================================================
            # TAB 3 — Athlete Performance & Profile Cards
            # ==============================================================
            with gr.Tab("Athlete Performance & Profiles"):
                gr.HTML(
                    section_header_html(
                        "Athlete Profile Card",
                        "Search by name, NOC code, or athlete ID. Unrecorded measurements are shown transparently without imputation.",
                    )
                )
                athlete_dd = gr.Dropdown(
                    choices=athletes_analytics.athlete_choices(data["athletes"]),
                    value=default_athlete_id,
                    label="Search athlete (name, country or ID)",
                    filterable=True,
                    interactive=True,
                )
                profile_html = gr.HTML(
                    athletes_analytics.profile_card_html(
                        athletes_analytics.athlete_profile(data, default_athlete_id)
                    )
                )

                gr.HTML(
                    section_header_html(
                        "Age & Gender Demographics",
                        "Age at the Games opening ceremony (26 July 2024) and gender representation across sports.",
                    )
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, min_width=340):
                        age_plot = gr.Plot(athletes_analytics.age_distribution_figure(data["athletes"]), show_label=False)
                    with gr.Column(scale=1, min_width=320):
                        gender_plot = gr.Plot(athletes_analytics.gender_distribution_figure(data["athletes"]), show_label=False)
                gender_sport_plot = gr.Plot(athletes_analytics.gender_by_sport_figure(data["athletes"]), show_label=False)

            # ==============================================================
            # TAB 4 — Competition Arena & Schedule
            # ==============================================================
            with gr.Tab("Competition Arena & Schedule"):
                gr.HTML(
                    section_header_html(
                        "Event Timeline (Gantt)",
                        "Select a discipline to inspect event windows across the Games. Only the Sport global filter applies to schedules.",
                    )
                )
                with gr.Row(elem_classes="filter-bar"):
                    timeline_dd = gr.Dropdown(
                        choices=discipline_choices,
                        value=default_discipline,
                        label="Discipline",
                        filterable=True,
                        scale=2,
                        min_width=240,
                    )
                    tahiti_cb = gr.Checkbox(
                        value=False,
                        label="Show Teahupo'o (Tahiti) on the venue map",
                        scale=1,
                        min_width=220,
                    )
                gantt_plot = gr.Plot(schedule_analytics.gantt_figure(data["schedules"], default_discipline), show_label=False)
                gr.HTML(
                    '<div class="note-box note-subtle">Country and medal-type filters do not apply to the competition schedule or venue map.</div>'
                )

                gr.HTML(
                    section_header_html(
                        "Competition Venues Map",
                        "Marker size indicates total sessions hosted; colour indicates distinct events.",
                    )
                )
                venue_plot = gr.Plot(schedule_analytics.venue_map_figure(data["schedules"], data["venues"]), show_label=False)
                venue_note = gr.HTML(schedule_analytics.venue_note(data["schedules"], data["venues"]))

                gr.HTML(
                    section_header_html(
                        "Session-Level Event Details",
                        "Pick an event to view every scheduled phase, local Paris time, and venue.",
                    )
                )
                event_dd = gr.Dropdown(
                    choices=event_choice_list,
                    value=default_event,
                    label="Event",
                    filterable=True,
                )
                detail_df = gr.Dataframe(
                    value=schedule_analytics.event_detail_table(data["schedules"], default_event),
                    label="Session schedule for the selected event",
                    interactive=False,
                    wrap=True,
                    max_height=320,
                )

            # ==============================================================
            # TAB 5 — ML / AI Medal Predictor (Part B)
            # ==============================================================
            with gr.Tab("ML / AI — Medal Predictor"):
                build_ml_tab(data)

        gr.HTML(FOOTER_HTML)

        # ------------------------------------------------------------------
        # Callbacks (unchanged business logic & filter semantics)
        # ------------------------------------------------------------------
        def update_overview(countries, sports, medal_types):
            medals = filter_medals(data["medals"], countries, sports, medal_types)
            kpis = overview.compute_kpis(data, countries, sports, medal_types)
            return (
                _filter_summary_html(countries, sports, medal_types),
                overview.kpi_cards_html(kpis),
                overview.donut_figure(medals),
                overview.top_standings_figure(medals),
            )

        def update_geography(countries, sports, medal_types, country_a, country_b):
            medals = filter_medals(data["medals"], countries, sports, medal_types)
            choropleth = geography.choropleth_figure(medals)
            note = unmapped_note(medals)
            return (
                choropleth,
                note,
                geography.sunburst_figure(medals),
                geography.continent_grouped_figure(medals),
                geography.compare_countries_figure(medals, country_a, country_b),
                geography.hierarchy_table(medals),
            )

        def update_compare(countries, sports, medal_types, country_a, country_b):
            medals = filter_medals(data["medals"], countries, sports, medal_types)
            return geography.compare_countries_figure(medals, country_a, country_b)

        def update_athletes(countries, sports):
            athletes = filter_athletes(data["athletes"], countries, sports)
            choices = athletes_analytics.athlete_choices(athletes)
            ages = athletes_analytics.age_distribution_figure(athletes)
            gender = athletes_analytics.gender_distribution_figure(athletes)
            gender_sport = athletes_analytics.gender_by_sport_figure(athletes)
            if not choices:
                empty_profile = '<div class="profile-empty">No athletes match the current filters. Try clearing or broadening Country / Sport.</div>'
                return gr.update(choices=[], value=None), empty_profile, ages, gender, gender_sport
            selected = choices[0][1]
            profile = athletes_analytics.athlete_profile(data, selected)
            return (
                gr.update(choices=choices, value=selected),
                athletes_analytics.profile_card_html(profile),
                ages,
                gender,
                gender_sport,
            )

        def select_athlete(athlete_id):
            return athletes_analytics.profile_card_html(
                athletes_analytics.athlete_profile(data, athlete_id)
            )

        def update_schedule(countries, sports, discipline, include_tahiti, event_key):
            disciplines = schedule_analytics.available_disciplines(data["schedules"], sports)
            if discipline not in disciplines:
                discipline = disciplines[0] if disciplines else None
            gantt = schedule_analytics.gantt_figure(data["schedules"], discipline)
            venue_fig = schedule_analytics.venue_map_figure(
                data["schedules"], data["venues"], sports, include_tahiti
            )
            note = schedule_analytics.venue_note(data["schedules"], data["venues"], sports, include_tahiti)
            ev_choices = schedule_analytics.event_choices(data["schedules"], sports)
            ev_ids = [c[1] for c in ev_choices]
            if event_key not in ev_ids:
                event_key = ev_ids[0] if ev_ids else None
            detail = schedule_analytics.event_detail_table(data["schedules"], event_key)
            return (
                gr.update(choices=disciplines, value=discipline),
                gantt,
                venue_fig,
                note,
                gr.update(choices=ev_choices, value=event_key),
                detail,
            )

        def update_gantt(sports, discipline):
            return schedule_analytics.gantt_figure(data["schedules"], discipline)

        def update_venue(sports, include_tahiti):
            return (
                schedule_analytics.venue_map_figure(data["schedules"], data["venues"], sports, include_tahiti),
                schedule_analytics.venue_note(data["schedules"], data["venues"], sports, include_tahiti),
            )

        def update_event_detail(event_key):
            return schedule_analytics.event_detail_table(data["schedules"], event_key)

        def clear_filters():
            return gr.update(value=[]), gr.update(value=[]), gr.update(value=MEDAL_TYPES)

        # Filter events -> every analytical tab
        overview_outputs = [filter_status, kpi_html, donut_plot, top10_plot]
        noc_filter.change(update_overview, filters, overview_outputs)
        sport_filter.change(update_overview, filters, overview_outputs)
        medal_filter.change(update_overview, filters, overview_outputs)

        geography_inputs = filters + [compare_a, compare_b]
        geography_outputs = [choropleth_plot, map_note, sunburst_plot, continent_plot, compare_plot, hierarchy_df]
        noc_filter.change(update_geography, geography_inputs, geography_outputs)
        sport_filter.change(update_geography, geography_inputs, geography_outputs)
        medal_filter.change(update_geography, geography_inputs, geography_outputs)
        compare_a.change(update_compare, geography_inputs, compare_plot)
        compare_b.change(update_compare, geography_inputs, compare_plot)

        athlete_outputs = [athlete_dd, profile_html, age_plot, gender_plot, gender_sport_plot]
        for ctrl in filters[:2]:
            ctrl.change(update_athletes, filters[:2], athlete_outputs)
        athlete_dd.change(select_athlete, athlete_dd, profile_html)

        schedule_outputs = [timeline_dd, gantt_plot, venue_plot, venue_note, event_dd, detail_df]
        schedule_inputs = [noc_filter, sport_filter, timeline_dd, tahiti_cb, event_dd]
        noc_filter.change(update_schedule, schedule_inputs, schedule_outputs)
        sport_filter.change(update_schedule, schedule_inputs, schedule_outputs)
        timeline_dd.change(update_gantt, [sport_filter, timeline_dd], gantt_plot)
        tahiti_cb.change(update_venue, [sport_filter, tahiti_cb], [venue_plot, venue_note])
        event_dd.change(update_event_detail, event_dd, detail_df)

        reset_btn.click(clear_filters, None, filters)

    return demo


if __name__ == "__main__":
    server_name = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    server_port = int(os.getenv("PORT", os.getenv("GRADIO_SERVER_PORT", "7860")))
    share = os.getenv("GRADIO_SHARE", "false").lower() in {"1", "true", "yes"}
    build_app().launch(
        server_name=server_name,
        server_port=server_port,
        share=share,
        show_error=True,
    )
