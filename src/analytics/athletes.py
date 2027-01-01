"""Tab 3 — Athlete performance, profile cards and distributions."""
from __future__ import annotations

import html
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import GENDER_COLORS, MEDAL_COLORS
from src.utils.helpers import empty_figure, format_int, style_figure

PROFILE_NOT_AVAILABLE = "Not available"
METRIC_NOT_RECORDED = "Not recorded"

EMPTY_PROFILE_HTML = (
    '<div class="profile-empty">Select an athlete to see the profile card.</div>'
)


def athlete_choices(athletes: pd.DataFrame) -> list[tuple[str, str]]:
    """Dropdown choices for Gradio: label includes NOC + id to disambiguate names."""
    ordered = athletes.sort_values(["name", "country_code", "athlete_id"])
    return [
        (f"{row.name} — {row.country_code} ({row.athlete_id})", str(row.athlete_id))
        for row in ordered.itertuples(index=False)
    ]


def search_athletes(athletes: pd.DataFrame, query: str) -> pd.DataFrame:
    """Case-insensitive search on athlete name, country name, NOC code or athlete id."""
    if query is None or not str(query).strip():
        return athletes.copy()
    q = str(query).strip().lower()
    mask = (
        athletes["name"].str.lower().str.contains(q, regex=False, na=False)
        | athletes["country_long"].str.lower().str.contains(q, regex=False, na=False)
        | athletes["country_code"].str.lower().str.contains(q, regex=False, na=False)
        | athletes["athlete_id"].str.contains(q, regex=False, na=False)
    )
    return athletes[mask].copy()


def initials(name: str) -> str:
    """Two-letter initials used as a neutral avatar placeholder."""
    parts = [p for p in re.split(r"[\s\-']+", str(name).strip()) if p]
    if not parts:
        return "?"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def athlete_profile(data: dict[str, pd.DataFrame], athlete_id: str) -> dict | None:
    """Return the profile dictionary of one athlete, or None if not found.

    Missing values stay missing (``None`` / empty lists). Nothing is invented.
    """
    athletes = data["athletes"]
    rows = athletes[athletes["athlete_id"] == str(athlete_id)]
    if rows.empty:
        return None
    row = rows.iloc[0]

    medallists = data["medallists"]
    med = medallists[
        (medallists["athlete_id"] == str(athlete_id)) & (medallists["is_medallist"])
    ]
    medals = [
        {"medal_type": r.medal_type, "discipline": r.discipline, "event": r.event}
        for r in med.itertuples(index=False)
    ]

    def _optional(value):
        if value is None or pd.isna(value):
            return None
        return value

    return {
        "athlete_id": str(athlete_id),
        "name": str(row["name"]),
        "name_short": _optional(row["name_short"]),
        "country_code": str(row["country_code"]),
        "country_long": _optional(row["country_long"]),
        "gender": _optional(row["gender"]),
        "function": _optional(row["function"]),
        "height_cm": _optional(row["height_cm"]),
        "weight_kg": _optional(row["weight_kg"]),
        "coach": _optional(row["coach"]),
        "disciplines": list(row["disciplines"]),
        "events": list(row["events"]),
        "birth_date": _optional(row["birth_date"]),
        "age": _optional(row["age"]),
        "medals": medals,
        "image_url": None,  # the Kaggle dataset contains no athlete photos
    }


def profile_card_html(profile: dict | None) -> str:
    """Render an athlete profile card as HTML. Missing fields are shown as such."""
    if profile is None:
        return EMPTY_PROFILE_HTML

    esc = html.escape
    name = profile["name"]
    country = profile["country_long"] or profile["country_code"]
    nc = profile["country_code"]

    def field(label: str, value: str) -> str:
        return f'<div class="pf-item"><div class="pf-label">{esc(label)}</div><div class="pf-value">{value}</div></div>'

    if profile["height_cm"] is not None:
        height_txt = f"{profile['height_cm']:.0f} cm"
    else:
        height_txt = f'<span class="pf-missing">{METRIC_NOT_RECORDED}</span>'
    if profile["weight_kg"] is not None:
        weight_txt = f"{profile['weight_kg']:.0f} kg"
    else:
        weight_txt = f'<span class="pf-missing">{METRIC_NOT_RECORDED}</span>'
    if profile["coach"]:
        coach_txt = esc(str(profile["coach"]))
    else:
        coach_txt = f'<span class="pf-missing">{PROFILE_NOT_AVAILABLE}</span>'

    age_txt = f"{profile['age']:.1f} years" if profile["age"] is not None else "—"
    birth_txt = profile["birth_date"].strftime("%d %b %Y") if profile["birth_date"] is not None else "—"
    gender_txt = esc(profile["gender"]) if profile["gender"] else "—"

    disciplines_txt = esc(", ".join(profile["disciplines"])) if profile["disciplines"] else "—"
    events_txt = esc("; ".join(profile["events"])) if profile["events"] else "—"

    if profile["medals"]:
        chips = "".join(
            f'<span class="medal-chip" style="border-color:{MEDAL_COLORS.get(m["medal_type"], "#9AA5B1")}">'
            f'{esc(m["medal_type"].replace(" Medal", ""))} · {esc(m["discipline"])} — {esc(m["event"])}</span>'
            for m in profile["medals"]
        )
    else:
        chips = '<span class="pf-missing">No medal at Paris 2024</span>'

    avatar = (
        f'<div class="pf-avatar" title="No photo available">'
        f'<span>{esc(initials(name))}</span></div>'
    )
    photo_note = '<div class="pf-photo-note">No photo available</div>'

    return (
        '<div class="profile-card">'
        f'<div class="pf-left">{avatar}{photo_note}</div>'
        '<div class="pf-right">'
        f'<div class="pf-name">{esc(name)}</div>'
        f'<div class="pf-meta"><span class="noc-badge">{esc(nc)}</span> {esc(country)}'
        f'<span class="pf-dot">·</span>{gender_txt}'
        f'<span class="pf-dot">·</span>{esc(profile["function"] or "Athlete")}</div>'
        '<div class="pf-grid">'
        + field("Age at Games start", age_txt)
        + field("Date of birth", birth_txt)
        + field("Height", height_txt)
        + field("Weight", weight_txt)
        + field("Coach", coach_txt)
        + field("Disciplines", disciplines_txt)
        + "</div>"
        f'<div class="pf-section"><div class="pf-label">Events</div><div class="pf-value">{events_txt}</div></div>'
        f'<div class="pf-section"><div class="pf-label">Medals at Paris 2024</div><div class="pf-medals">{chips}</div></div>'
        "</div></div>"
    )


def age_distribution_figure(athletes: pd.DataFrame) -> go.Figure:
    """Violin + box plot of athlete age at the start of the Games, by gender."""
    df = athletes.dropna(subset=["age"]).copy()
    if df.empty:
        return empty_figure("No athlete age data for the current filters.")
    df["gender"] = df["gender"].fillna("Unknown")
    counts = df["gender"].value_counts()
    df["gender_label"] = df["gender"].map(lambda g: f"{g} (n={counts[g]:,})")
    fig = px.violin(
        df,
        x="gender_label",
        y="age",
        color="gender",
        color_discrete_map=GENDER_COLORS,
        box=True,
        points=False,
    )
    fig.update_traces(meanline_visible=True, opacity=0.75, hoveron="violins")
    fig.update_layout(
        showlegend=False,
        xaxis=dict(title=""),
        yaxis=dict(title="Age at Games start (years)", gridcolor="rgba(0,0,0,0.06)"),
    )
    return style_figure(fig, "Athlete Age Distribution", height=440)


def gender_distribution_figure(athletes: pd.DataFrame) -> go.Figure:
    """Donut chart of the gender split among the selected athletes."""
    if athletes.empty:
        return empty_figure("No athletes match the current filters.")
    counts = athletes["gender"].fillna("Unknown").value_counts()
    colors = [GENDER_COLORS.get(g, "#9AA5B1") for g in counts.index]
    fig = go.Figure(
        go.Pie(
            labels=counts.index,
            values=counts.values,
            hole=0.58,
            sort=False,
            marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
            textinfo="label+percent",
            hovertemplate="<b>%{label}</b><br>Athletes: %{value:,}<br>Share: %{percent}<extra></extra>",
        )
    )
    fig.add_annotation(
        text=f"<b>{format_int(counts.sum())}</b><br><span style='font-size:12px;color:#6B7280'>athletes</span>",
        x=0.5, y=0.5, showarrow=False, font=dict(size=20, color="#0B1F3A"),
    )
    return style_figure(fig, "Gender Distribution", height=420, showlegend=False)


def gender_by_sport_figure(athletes: pd.DataFrame, top: int = 15) -> go.Figure:
    """Stacked horizontal bars: gender split for the top sports by athlete count."""
    df = athletes.dropna(subset=["discipline_primary"])
    if df.empty:
        return empty_figure("No athletes match the current filters.")
    counts = (
        df.groupby(["discipline_primary", "gender"]).size().unstack(fill_value=0)
    )
    counts["_total"] = counts.sum(axis=1)
    counts = counts.sort_values("_total", ascending=False).head(top).drop(columns="_total")
    counts = counts.iloc[::-1]
    fig = go.Figure()
    for gender in counts.columns:
        fig.add_trace(
            go.Bar(
                y=counts.index,
                x=counts[gender],
                name=gender,
                orientation="h",
                marker=dict(color=GENDER_COLORS.get(gender, "#9AA5B1")),
                hovertemplate="<b>%{y}</b><br>" + f"{gender}: " + "%{x:,}<extra></extra>",
            )
        )
    fig.update_layout(
        barmode="stack",
        xaxis=dict(title="Athletes", gridcolor="rgba(0,0,0,0.06)"),
        yaxis=dict(title=""),
        legend=dict(orientation="h", yanchor="top", y=-0.14, x=0),
        margin=dict(l=20, r=20, t=64, b=84),
    )
    return style_figure(fig, f"Gender Split by Sport (top {top} sports)", height=max(470, 26 * len(counts) + 200))

