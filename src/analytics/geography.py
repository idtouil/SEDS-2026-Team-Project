"""Tab 2 — Global and continental medal analysis."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import BLUE, MEDAL_COLORS, MEDAL_TYPES
from src.utils.helpers import empty_figure, style_figure

COUNTRY_COLUMNS = [
    "country_code", "country_long", "continent", "iso3",
    "Gold Medal", "Silver Medal", "Bronze Medal", "Total",
]
NO_CONTINENT = "Not applicable"


def _with_geo(medals: pd.DataFrame) -> pd.DataFrame:
    """Fill missing continent/iso3 so groupby operations keep every row."""
    df = medals.copy()
    df["continent"] = df["continent"].fillna("Unknown")
    df["iso3"] = df["iso3"].fillna("")
    return df


def medals_by_country(medals: pd.DataFrame) -> pd.DataFrame:
    """Medal summary per country with continent and ISO-3 identifiers."""
    if medals.empty:
        return pd.DataFrame(columns=COUNTRY_COLUMNS)
    df = _with_geo(medals)
    table = (
        df.pivot_table(
            index=["country_code", "country_long", "continent", "iso3"],
            columns="medal_type",
            aggfunc="size",
            fill_value=0,
        )
        .reindex(columns=MEDAL_TYPES, fill_value=0)
        .reset_index()
    )
    table["Total"] = table[MEDAL_TYPES].sum(axis=1)
    table = table.sort_values(["Total", "Gold Medal"], ascending=[False, False]).reset_index(drop=True)
    table.columns.name = None
    return table[COUNTRY_COLUMNS]


def unmapped_countries(country_table: pd.DataFrame) -> pd.DataFrame:
    """Countries without a reliable ISO-3 code (e.g. AIN, Refugee Team).

    They are kept in the statistics but cannot be placed on a world map.
    """
    if country_table.empty:
        return country_table
    return country_table[country_table["iso3"].astype(str).str.strip() == ""].copy()


def choropleth_figure(medals: pd.DataFrame) -> go.Figure:
    """World choropleth of total medals by country (ISO-3 locations)."""
    table = medals_by_country(medals)
    mapped = table[table["iso3"].astype(str).str.strip() != ""] if not table.empty else table
    if mapped.empty:
        return empty_figure("No mappable medals match the current filters.")

    fig = go.Figure(
        go.Choropleth(
            locations=mapped["iso3"],
            z=mapped["Total"],
            customdata=mapped[["country_long", "Gold Medal", "Silver Medal", "Bronze Medal", "Total"]].to_numpy(),
            colorscale=[[0, "#E8F1FA"], [0.35, "#9CC3E6"], [0.7, BLUE], [1, "#0B1F3A"]],
            zmin=0,
            marker=dict(line=dict(color="#FFFFFF", width=0.5)),
            colorbar=dict(title=dict(text="Medals", font=dict(size=12)), thickness=14, len=0.8),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>Gold: %{customdata[1]} · Silver: %{customdata[2]}"
                " · Bronze: %{customdata[3]}<br>Total: %{customdata[4]}<extra></extra>"
            ),
        )
    )
    fig.update_geos(
        projection_type="natural earth",
        showframe=False,
        showcoastlines=True,
        coastlinecolor="rgba(11,31,58,0.25)",
        landcolor="#F3F4F6",
        showland=True,
        showcountries=True,
        countrycolor="rgba(255,255,255,0.9)",
        bgcolor="rgba(0,0,0,0)",
    )
    return style_figure(fig, "Medals by Country (world map)", height=500, margin=dict(l=10, r=10, t=64, b=10))


def continent_summary(medals: pd.DataFrame) -> pd.DataFrame:
    """Medal totals per continent (``Not applicable`` kept as its own group)."""
    columns = ["continent", "Gold Medal", "Silver Medal", "Bronze Medal", "Total"]
    if medals.empty:
        return pd.DataFrame(columns=columns)
    df = _with_geo(medals)
    table = (
        df.pivot_table(index="continent", columns="medal_type", aggfunc="size", fill_value=0)
        .reindex(columns=MEDAL_TYPES, fill_value=0)
        .reset_index()
    )
    table["Total"] = table[MEDAL_TYPES].sum(axis=1)
    table = table.sort_values(["Total", "Gold Medal"], ascending=[False, False]).reset_index(drop=True)
    table.columns.name = None
    return table[columns]


def hierarchy_table(medals: pd.DataFrame) -> pd.DataFrame:
    """Flat Continent -> Country -> Sport -> Medal count table."""
    columns = ["continent", "country_long", "discipline", "Gold Medal", "Silver Medal", "Bronze Medal", "Total"]
    if medals.empty:
        return pd.DataFrame(columns=columns)
    df = _with_geo(medals)
    table = (
        df.pivot_table(
            index=["continent", "country_long", "discipline"],
            columns="medal_type",
            aggfunc="size",
            fill_value=0,
        )
        .reindex(columns=MEDAL_TYPES, fill_value=0)
        .reset_index()
    )
    table["Total"] = table[MEDAL_TYPES].sum(axis=1)
    table = table.sort_values(
        ["continent", "Total", "Gold Medal", "country_long", "discipline"],
        ascending=[True, False, False, True, True],
    ).reset_index(drop=True)
    table.columns.name = None
    return table[columns]


def sunburst_figure(medals: pd.DataFrame) -> go.Figure:
    """Continent -> Country -> Sport sunburst of the filtered medals."""
    hier = hierarchy_table(medals)
    if hier.empty:
        return empty_figure("No medals match the current filters.")
    fig = px.sunburst(
        hier,
        path=["continent", "country_long", "discipline"],
        values="Total",
        color="Total",
        color_continuous_scale=["#E8F1FA", "#9CC3E6", BLUE, "#0B1F3A"],
        hover_data={"Total": True, "Gold Medal": True, "Silver Medal": True, "Bronze Medal": True},
    )
    fig.update_traces(root_color="#F3F4F6", textinfo="label", insidetextorientation="auto")
    fig.update_layout(
        coloraxis=dict(showscale=False),
        # Hide labels of sectors too small to be read; hover still shows all values.
        uniformtext=dict(minsize=11, mode="hide"),
    )
    return style_figure(fig, "Medal Hierarchy: Continent → Country → Sport", height=620)


def continent_grouped_figure(medals: pd.DataFrame) -> go.Figure:
    """Side-by-side grouped bars: medal types per continent."""
    table = continent_summary(medals)
    if table.empty:
        return empty_figure("No medals match the current filters.")
    fig = go.Figure()
    for medal_type in MEDAL_TYPES:
        fig.add_trace(
            go.Bar(
                x=table["continent"],
                y=table[medal_type],
                name=medal_type.replace(" Medal", ""),
                marker=dict(color=MEDAL_COLORS[medal_type]),
                hovertemplate="<b>%{x}</b><br>%{fullData.name}: %{y}<extra></extra>",
            )
        )
    fig.update_layout(
        barmode="group",
        xaxis=dict(title=""),
        yaxis=dict(title="Medals", gridcolor="rgba(0,0,0,0.06)"),
        legend=dict(orientation="h", yanchor="top", y=-0.2, x=0),
        margin=dict(l=20, r=20, t=64, b=92),
    )
    return style_figure(fig, "Medals by Continent and Type", height=450)


def country_sport_comparison(
    medals: pd.DataFrame, country_a: str, country_b: str, top_sports: int = 10
) -> pd.DataFrame:
    """Medal counts per sport for two countries (for the grouped comparison chart)."""
    columns = ["discipline", "country_code", "Gold Medal", "Silver Medal", "Bronze Medal", "Total"]
    if medals.empty or not country_a or not country_b:
        return pd.DataFrame(columns=columns)
    df = medals[medals["country_code"].isin([country_a, country_b])]
    if df.empty:
        return pd.DataFrame(columns=columns)
    table = (
        df.pivot_table(
            index=["discipline", "country_code"], columns="medal_type", aggfunc="size", fill_value=0
        )
        .reindex(columns=MEDAL_TYPES, fill_value=0)
        .reset_index()
    )
    table["Total"] = table[MEDAL_TYPES].sum(axis=1)
    # Keep sports where either of the two countries won at least one medal.
    totals = table.groupby("discipline")["Total"].sum().sort_values(ascending=False)
    keep = totals.head(top_sports).index
    table = table[table["discipline"].isin(keep)]
    table["_order"] = table["discipline"].map({d: i for i, d in enumerate(keep)})
    table = table.sort_values(["_order", "country_code"]).drop(columns="_order").reset_index(drop=True)
    return table[columns]


def compare_countries_figure(medals: pd.DataFrame, country_a: str, country_b: str) -> go.Figure:
    """Side-by-side grouped bars comparing two countries sport by sport."""
    if not country_a or not country_b:
        return empty_figure("Choose two countries to compare.")
    if country_a == country_b:
        return empty_figure("Choose two different countries to compare.")
    table = country_sport_comparison(medals, country_a, country_b)
    if table.empty:
        return empty_figure("No medals for this pair of countries under the current filters.")

    labels = (
        medals.drop_duplicates("country_code").set_index("country_code")["country_long"].to_dict()
    )
    fig = go.Figure()
    for code in [country_a, country_b]:
        sub = table[table["country_code"] == code]
        for medal_type in MEDAL_TYPES:
            fig.add_trace(
                go.Bar(
                    x=sub["discipline"],
                    y=sub[medal_type],
                    name=f"{labels.get(code, code)} · {medal_type.replace(' Medal', '')}",
                    marker=dict(color=MEDAL_COLORS[medal_type], line=dict(color="#FFFFFF", width=0.6)),
                    legendgroup=code,
                    hovertemplate=(
                        f"<b>{labels.get(code, code)}</b> — %{{x}}<br>"
                        f"{medal_type.replace(' Medal', '')}: %{{y}}<extra></extra>"
                    ),
                )
            )
    fig.update_layout(
        barmode="group",
        bargap=0.25,
        xaxis=dict(title=""),
        yaxis=dict(title="Medals", gridcolor="rgba(0,0,0,0.06)"),
        legend=dict(orientation="h", yanchor="top", y=-0.26, x=0, font=dict(size=11)),
        margin=dict(l=20, r=20, t=64, b=120),
    )
    title = f"{labels.get(country_a, country_a)} vs {labels.get(country_b, country_b)} — medals by sport"
    return style_figure(fig, title, height=500)
