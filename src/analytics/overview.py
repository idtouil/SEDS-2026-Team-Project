"""Tab 1 — Overview and high-level KPIs."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from src.config import GOLD, MEDAL_COLORS, MEDAL_TYPES, NAVY, SILVER, BRONZE
from src.data.preprocessing import filter_athletes, filter_events, filter_medals
from src.utils.helpers import empty_figure, format_int, style_figure

STANDINGS_COLUMNS = ["Rank", "country_code", "country_long", "Gold Medal", "Silver Medal", "Bronze Medal", "Total"]


def compute_kpis(
    data: dict[str, pd.DataFrame],
    countries: list[str] | None = None,
    sports: list[str] | None = None,
    medal_types: list[str] | None = None,
) -> dict[str, int]:
    """Compute the five headline KPIs for the current filters.

    Definitions
    -----------
    * athletes: distinct athlete IDs matching the country/sport filters.
    * countries: distinct NOCs present among the selected athletes or the
      selected medals.
    * sports: distinct disciplines present among selected athletes, medals or
      the official event list for the selected sports.
    * medals: awarded medals (one per country and event, team events counted
      once) matching country/sport/medal-type filters.
    * events: official events (sport x event) matching the sport filter;
      events have no country or medal type.
    """
    athletes = filter_athletes(data["athletes"], countries, sports)
    medals = filter_medals(data["medals"], countries, sports, medal_types)
    events = filter_events(data["events"], sports)

    country_set = set(athletes["country_code"]) | set(medals["country_code"])
    sport_set = (
        set(athletes["discipline_primary"].dropna())
        | set(medals["discipline"])
        | set(events["sport"])
    )
    if sports:
        sport_set &= set(sports)

    return {
        "athletes": int(athletes["athlete_id"].nunique()),
        "countries": int(len(country_set)),
        "sports": int(len(sport_set)),
        "medals": int(len(medals)),
        "events": int(events["event_key"].nunique()),
    }


def kpi_cards_html(kpis: dict[str, int]) -> str:
    """Render the five KPI cards as HTML."""
    cards = [
        ("Total Athletes", kpis["athletes"], "Athletes in selection", "blue"),
        ("Countries", kpis["countries"], "Countries in selection", "green"),
        ("Sports", kpis["sports"], "Sports in selection", "purple"),
        ("Medals", kpis["medals"], "Team events count once", "gold"),
        ("Events", kpis["events"], "Official events", "red"),
    ]
    parts = []
    for label, value, sub, accent in cards:
        parts.append(
            f'<div class="kpi-card kpi-{accent}">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{format_int(value)}</div>'
            f'<div class="kpi-sub">{sub}</div>'
            f"</div>"
        )
    return '<div class="kpi-row">' + "".join(parts) + "</div>"


def medal_distribution(medals: pd.DataFrame) -> pd.DataFrame:
    """Count awarded medals per medal type (all three types, zero-filled)."""
    counts = (
        medals.groupby("medal_type").size().reindex(MEDAL_TYPES, fill_value=0).astype(int)
    )
    return counts.rename_axis("medal_type").reset_index(name="medals")


def donut_figure(medals: pd.DataFrame) -> go.Figure:
    """Interactive donut chart of the filtered medal distribution."""
    dist = medal_distribution(medals)
    if dist["medals"].sum() == 0:
        return empty_figure("No medals match the current filters.")
    fig = go.Figure(
        go.Pie(
            labels=dist["medal_type"],
            values=dist["medals"],
            hole=0.58,
            sort=False,
            direction="clockwise",
            marker=dict(colors=[MEDAL_COLORS[m] for m in dist["medal_type"]], line=dict(color="#FFFFFF", width=2)),
            textinfo="label+percent",
            textfont=dict(size=12),
            hovertemplate="<b>%{label}</b><br>Medals: %{value:,}<br>Share: %{percent}<extra></extra>",
        )
    )
    total = int(dist["medals"].sum())
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:12px;color:#6B7280'>medals</span>",
        x=0.5, y=0.5, showarrow=False, font=dict(size=22, color=NAVY),
    )
    return style_figure(fig, "Medal Distribution", height=380, showlegend=False)


def top_medal_standings(medals: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """Rank countries by gold, then silver, then bronze medals.

    One medal = one row of the cleaned medal table, so a team event counts
    once per country and cannot be inflated by squad size.
    """
    if medals.empty:
        return pd.DataFrame(columns=STANDINGS_COLUMNS)
    table = (
        medals.pivot_table(
            index=["country_code", "country_long"],
            columns="medal_type",
            aggfunc="size",
            fill_value=0,
        )
        .reindex(columns=MEDAL_TYPES, fill_value=0)
        .reset_index()
    )
    table["Total"] = table[MEDAL_TYPES].sum(axis=1)
    table = table.sort_values(
        by=["Gold Medal", "Silver Medal", "Bronze Medal", "country_long"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    table.insert(0, "Rank", range(1, len(table) + 1))
    result = table[STANDINGS_COLUMNS].head(top).copy()
    result.columns.name = None
    return result


def top_standings_figure(medals: pd.DataFrame, top: int = 10) -> go.Figure:
    """Interactive Top-N medal standings bar chart (stacked by medal type)."""
    table = top_medal_standings(medals, top=top)
    if table.empty:
        return empty_figure("No medals match the current filters.")
    table = table.iloc[::-1]  # show rank 1 at the top
    fig = go.Figure()
    for medal_type, color in zip(MEDAL_TYPES, [GOLD, SILVER, BRONZE]):
        fig.add_trace(
            go.Bar(
                y=table["country_long"],
                x=table[medal_type],
                name=medal_type.replace(" Medal", ""),
                orientation="h",
                marker=dict(color=color, line=dict(color="#FFFFFF", width=1)),
                customdata=table[["Gold Medal", "Silver Medal", "Bronze Medal", "Total"]].to_numpy(),
                hovertemplate=(
                    "<b>%{y}</b><br>Gold: %{customdata[0]} · Silver: %{customdata[1]}"
                    " · Bronze: %{customdata[2]}<br>Total: %{customdata[3]}<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        barmode="stack",
        xaxis=dict(title=dict(text="Medals", standoff=10), showgrid=True, gridcolor="rgba(0,0,0,0.06)", nticks=6),
        yaxis=dict(title=""),
        legend=dict(orientation="h", yanchor="top", y=-0.16, x=0),
        margin=dict(l=20, r=20, t=64, b=96),
    )
    return style_figure(fig, f"Top {top} Medal Standings", height=max(460, 42 * len(table) + 220))
