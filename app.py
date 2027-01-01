"""Paris 2024 Olympic Games — Analytical & Exploration Dashboard (Part A).

Run with:
    python app.py
Then open http://127.0.0.1:7860

The module only contains the Gradio interface. Data cleaning lives in
``src/data`` and analytical logic in ``src/analytics``. A future Part B
(machine-learning) tab can be added inside ``build_app`` without touching
the analytical code.
"""
from __future__ import annotations

import html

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

CSS = """
.gradio-container { max-width: 1440px !important; margin: 0 auto !important; }
.hero {
  background: linear-gradient(120deg, #0B1F3A 0%, #103A6B 55%, #0057B8 100%);
  color: #ffffff; border-radius: 16px; padding: 22px 28px; margin-bottom: 12px;
}
.hero-kicker { letter-spacing: .16em; text-transform: uppercase; font-size: 12px; color: #FFB81C; font-weight: 700; }
.hero h1 { margin: 6px 0 4px; font-size: 28px; font-weight: 800; }
.hero p { margin: 0; opacity: .88; font-size: 14px; max-width: 900px; line-height: 1.5; }
.kpi-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin: 8px 0 12px; }
.kpi-card {
  background: #ffffff; border: 1px solid #E5E7EB; border-left: 5px solid #0057B8;
  border-radius: 12px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(11,31,58,.06);
}
.kpi-label { font-size: 12px; text-transform: uppercase; letter-spacing: .08em; color: #6B7280; font-weight: 700; }
.kpi-value { font-size: 30px; font-weight: 800; color: #0B1F3A; line-height: 1.15; margin: 2px 0; }
.kpi-sub { font-size: 11.5px; color: #6B7280; line-height: 1.35; }
.kpi-blue { border-left-color: #0057B8; }
.kpi-green { border-left-color: #00A651; }
.kpi-purple { border-left-color: #7B4FA0; }
.kpi-gold { border-left-color: #FFB81C; }
.kpi-red { border-left-color: #EE334E; }
.note-box {
  font-size: 12.5px; color: #4B5563; background: #F8FAFC; border: 1px solid #E5E7EB;
  border-radius: 10px; padding: 10px 12px; line-height: 1.55;
}
.note-box b, .note-box strong { color: #1F2937; }
.footnote b { color: #374151; }
.profile-card {
  display: flex; gap: 22px; background: #ffffff; border: 1px solid #E5E7EB;
  border-radius: 16px; padding: 20px 22px; box-shadow: 0 2px 6px rgba(11,31,58,.06);
}
.pf-left { display: flex; flex-direction: column; align-items: center; gap: 8px; min-width: 130px; }
.pf-avatar {
  width: 96px; height: 96px; border-radius: 50%;
  background: linear-gradient(135deg, #0057B8, #0B1F3A); color: #ffffff;
  display: flex; align-items: center; justify-content: center;
  font-size: 32px; font-weight: 800; letter-spacing: .04em;
}
.pf-photo-note { font-size: 11px; color: #6B7280; text-align: center; max-width: 132px; line-height: 1.35; }
.pf-right { flex: 1; min-width: 0; }
.pf-name { font-size: 24px; font-weight: 800; color: #0B1F3A; line-height: 1.2; }
.pf-meta { color: #4B5563; font-size: 14px; margin: 6px 0 14px; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.noc-badge { background: #0B1F3A; color: #ffffff; font-weight: 700; padding: 2px 8px; border-radius: 6px; font-size: 12px; letter-spacing: .05em; }
.pf-dot { color: #CBD5E1; }
.pf-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px 20px; }
.pf-label { font-size: 11px; text-transform: uppercase; letter-spacing: .08em; color: #6B7280; font-weight: 700; margin-bottom: 2px; }
.pf-value { font-size: 14px; color: #111827; line-height: 1.45; }
.pf-missing { color: #9CA3AF; font-style: italic; }
.pf-section { margin-top: 12px; }
.pf-medals { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 4px; }
.medal-chip { border: 1px solid #CBD5E1; border-left-width: 4px; border-radius: 8px; padding: 3px 8px; font-size: 12px; background: #F9FAFB; color: #1F2937; }
.profile-empty { color: #6B7280; font-size: 14px; padding: 18px; border: 1px dashed #CBD5E1; border-radius: 12px; background: #F9FAFB; }
.footnote { font-size: 12px; color: #6B7280; line-height: 1.55; margin-top: 4px; }
"""

HEADER_HTML = """
<div class="hero">
  <div class="hero-kicker">Paris 2024 · Olympic Summer Games</div>
  <h1>Olympic Analytics Dashboard</h1>
  <p>Explore athletes, medals, countries and the competition schedule.</p>
</div>
"""

FOOTER_HTML = """
<div class="footnote">
  <b>Data:</b> Paris 2024 Olympic Summer Games dataset (Kaggle, piterfm) · CC-BY-NC-SA-4.0.
  Venue locations: OpenStreetMap contributors.
</div>
"""


def unmapped_note(medals) -> str:
    """Short note listing medal-winning countries that cannot be drawn on the map."""
    unmapped = geography.unmapped_countries(geography.medals_by_country(medals))
    if unmapped.empty:
        return ""
    names = ", ".join(
        f"{html.escape(str(r.country_long))} ({html.escape(str(r.country_code))})"
        for r in unmapped.itertuples(index=False)
    )
    return f'<div class="note-box">Not on the map: {names}.</div>'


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

    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.blue,
        neutral_hue=gr.themes.colors.slate,
        font=["Inter", "Segoe UI", "Helvetica", "Arial", "sans-serif"],
    )

    with gr.Blocks(title="Paris 2024 — Olympic Analytics Dashboard", theme=theme, css=CSS) as demo:
        gr.HTML(HEADER_HTML)

        # ------------------------------------------------------------------
        # Global filters
        # ------------------------------------------------------------------
        with gr.Row(elem_classes="filter-bar"):
            noc_filter = gr.Dropdown(
                choices=noc_choices,
                value=[],
                multiselect=True,
                label="Country / NOC",
                info="Empty = all countries",
                filterable=True,
                scale=4,
            )
            sport_filter = gr.Dropdown(
                choices=sport_choices,
                value=[],
                multiselect=True,
                label="Sport (discipline)",
                info="Empty = all sports",
                filterable=True,
                scale=4,
            )
            medal_filter = gr.CheckboxGroup(
                choices=MEDAL_TYPES,
                value=MEDAL_TYPES,
                label="Medal type",
                scale=3,
            )
            reset_btn = gr.Button("Clear filters", variant="secondary", scale=1)
        filters = [noc_filter, sport_filter, medal_filter]

        with gr.Tabs():
            # ==============================================================
            # TAB 1 — Overview & KPIs
            # ==============================================================
            with gr.Tab("Overview & KPIs"):
                kpi_html = gr.HTML(overview.kpi_cards_html(overview.compute_kpis(data)))
                with gr.Row():
                    donut_plot = gr.Plot(overview.donut_figure(data["medals"]), show_label=False)
                    top10_plot = gr.Plot(overview.top_standings_figure(data["medals"]), show_label=False)

            # ==============================================================
            # TAB 2 — Global & Continental Analysis
            # ==============================================================
            with gr.Tab("Global & Continental Analysis"):
                choropleth_plot = gr.Plot(geography.choropleth_figure(data["medals"]), show_label=False)
                map_note = gr.HTML(unmapped_note(data["medals"]))
                with gr.Row():
                    sunburst_plot = gr.Plot(geography.sunburst_figure(data["medals"]), show_label=False)
                    continent_plot = gr.Plot(geography.continent_grouped_figure(data["medals"]), show_label=False)
                with gr.Row():
                    compare_a = gr.Dropdown(
                        choices=medal_country_choices, value="FRA", label="Compare country A", filterable=True, scale=1
                    )
                    compare_b = gr.Dropdown(
                        choices=medal_country_choices, value="USA", label="Compare country B", filterable=True, scale=1
                    )
                compare_plot = gr.Plot(geography.compare_countries_figure(data["medals"], "FRA", "USA"), show_label=False)
                hierarchy_df = gr.Dataframe(
                    value=geography.hierarchy_table(data["medals"]),
                    label="Medal hierarchy: Continent → Country → Sport",
                    interactive=False,
                    wrap=True,
                    max_height=340,
                )

            # ==============================================================
            # TAB 3 — Athlete Performance & Profile Cards
            # ==============================================================
            with gr.Tab("Athlete Performance & Profiles"):
                athlete_dd = gr.Dropdown(
                    choices=athletes_analytics.athlete_choices(data["athletes"]),
                    value=data["athletes"].sort_values("name")["athlete_id"].iloc[0],
                    label="Search athlete (name, country or ID)",
                    filterable=True,
                    interactive=True,
                )
                profile_html = gr.HTML(
                    athletes_analytics.profile_card_html(
                        athletes_analytics.athlete_profile(
                            data, data["athletes"].sort_values("name")["athlete_id"].iloc[0]
                        )
                    )
                )
                with gr.Row():
                    age_plot = gr.Plot(athletes_analytics.age_distribution_figure(data["athletes"]), show_label=False)
                    gender_plot = gr.Plot(athletes_analytics.gender_distribution_figure(data["athletes"]), show_label=False)
                gender_sport_plot = gr.Plot(athletes_analytics.gender_by_sport_figure(data["athletes"]), show_label=False)

            # ==============================================================
            # TAB 4 — Competition Arena & Schedule
            # ==============================================================
            with gr.Tab("Competition Arena & Schedule"):
                with gr.Row():
                    timeline_dd = gr.Dropdown(
                        choices=discipline_choices,
                        value=default_discipline,
                        label="Discipline",
                        filterable=True,
                        scale=1,
                    )
                    tahiti_cb = gr.Checkbox(
                        value=False,
                        label="Show Teahupo'o (Tahiti) on the map",
                        scale=1,
                    )
                gantt_plot = gr.Plot(schedule_analytics.gantt_figure(data["schedules"], default_discipline), show_label=False)
                gr.HTML(
                    '<div class="note-box">Country and medal-type filters do not apply to the schedule.</div>'
                )
                venue_plot = gr.Plot(schedule_analytics.venue_map_figure(data["schedules"], data["venues"]), show_label=False)
                venue_note = gr.HTML(schedule_analytics.venue_note(data["schedules"], data["venues"]))
                event_dd = gr.Dropdown(
                    choices=event_choice_list,
                    value=default_event,
                    label="Event details",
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
        # Callbacks
        # ------------------------------------------------------------------
        def update_overview(countries, sports, medal_types):
            medals = filter_medals(data["medals"], countries, sports, medal_types)
            kpis = overview.compute_kpis(data, countries, sports, medal_types)
            return (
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
                empty_profile = '<div class="profile-empty">No athletes match the current filters.</div>'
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

        # Filter events -> every tab
        noc_filter.change(update_overview, filters, [kpi_html, donut_plot, top10_plot])
        sport_filter.change(update_overview, filters, [kpi_html, donut_plot, top10_plot])
        medal_filter.change(update_overview, filters, [kpi_html, donut_plot, top10_plot])

        geography_inputs = filters + [compare_a, compare_b]
        geography_outputs = [choropleth_plot, map_note, sunburst_plot, continent_plot, compare_plot, hierarchy_df]
        noc_filter.change(update_geography, geography_inputs, geography_outputs)
        sport_filter.change(update_geography, geography_inputs, geography_outputs)
        medal_filter.change(update_geography, geography_inputs, geography_outputs)
        compare_a.change(
            update_compare,
            filters + [compare_a, compare_b],
            compare_plot,
        )
        compare_b.change(
            update_compare,
            filters + [compare_a, compare_b],
            compare_plot,
        )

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
    import os

    server_name = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    server_port = int(os.getenv("PORT", os.getenv("GRADIO_SERVER_PORT", "7860")))
    share = os.getenv("GRADIO_SHARE", "false").lower() in {"1", "true", "yes"}
    build_app().launch(
        server_name=server_name,
        server_port=server_port,
        share=share,
        show_error=True,
    )
