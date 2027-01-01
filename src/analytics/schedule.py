"""Tab 4 — Competition arena and schedule (Gantt timeline + venue map)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import BLUE, GREEN, NAVY, PURPLE
from src.data.preprocessing import filter_schedules
from src.utils.helpers import empty_figure, style_figure

CEREMONY_MARKERS = ("Opening Ceremony", "Closing Ceremony")
GENDER_EVENT_LABELS = {"M": "Men", "W": "Women", "X": "Mixed", "O": "Open"}
GENDER_EVENT_COLORS = {"Men": BLUE, "Women": PURPLE, "Mixed": GREEN, "Open": "#5C6B7A", "Unknown": "#9AA5B1"}


# ---------------------------------------------------------------------------
# Event-level schedule
# ---------------------------------------------------------------------------
def valid_sessions(schedules: pd.DataFrame) -> pd.DataFrame:
    """Sessions that can be placed on a timeline (have event, dates and venue)."""
    df = schedules.dropna(subset=["event", "event_key", "start_date", "end_date", "venue_canonical"])
    return df


def available_disciplines(schedules: pd.DataFrame, sports: list[str] | None = None) -> list[str]:
    """Disciplines that have real scheduled events (ceremonies excluded)."""
    df = valid_sessions(filter_schedules(schedules, sports))
    return sorted(df["discipline"].dropna().unique().tolist())


def event_schedule(schedules: pd.DataFrame, sports: list[str] | None = None) -> pd.DataFrame:
    """Aggregate sessions to one row per event (start, end, duration, venues).

    Ceremonies (no event name) and rows without venue/date are excluded from
    the event-level view.
    """
    columns = ["discipline", "event", "event_key", "start_date", "end_date",
               "duration_days", "n_sessions", "venues", "has_medal_session", "gender"]
    df = valid_sessions(filter_schedules(schedules, sports))
    if df.empty:
        return pd.DataFrame(columns=columns)
    grouped = (
        df.groupby(["discipline", "event", "event_key"], as_index=False)
        .agg(
            start_date=("start_date", "min"),
            end_date=("end_date", "max"),
            n_sessions=("start_date", "size"),
            venues=("venue_canonical", lambda s: ", ".join(sorted(set(s)))),
            has_medal_session=("event_medal", lambda s: bool((s > 0).any())),
            gender=("gender", lambda s: s.dropna().iloc[0] if s.notna().any() else None),
        )
    )
    grouped["duration_days"] = (
        (grouped["end_date"] - grouped["start_date"]).dt.total_seconds() / 86400
    ).round(2)
    return grouped.sort_values(["discipline", "start_date", "event"]).reset_index(drop=True)


def gantt_figure(schedules: pd.DataFrame, discipline: str | None) -> go.Figure:
    """Interactive Gantt chart of events for one discipline."""
    if not discipline:
        return empty_figure("Select a discipline to see its event timeline.")
    events = event_schedule(schedules, sports=[discipline])
    if events.empty:
        return empty_figure(f"No scheduled events for {discipline} under the current filters.")

    # Plotly draws the first category at the bottom: latest start first puts
    # the earliest events at the top of the chart.
    events = events.sort_values(["start_date", "event"], ascending=[False, False])
    events["gender_label"] = events["gender"].map(GENDER_EVENT_LABELS).fillna("Unknown")
    height = int(min(1300, max(420, 24 * len(events) + 140)))

    fig = go.Figure()
    for label in ["Men", "Women", "Mixed", "Open", "Unknown"]:
        sub = events[events["gender_label"] == label]
        if sub.empty:
            continue
        color = GENDER_EVENT_COLORS[label]
        fig.add_trace(
            go.Bar(
                y=sub["event"],
                x=sub["end_date"] - sub["start_date"],
                base=sub["start_date"],
                orientation="h",
                name=label,
                marker=dict(color=color, line=dict(color="rgba(255,255,255,0.7)", width=0.5)),
                customdata=sub[
                    ["start_date", "end_date", "duration_days", "venues", "n_sessions"]
                ].to_numpy(),
                hovertemplate=(
                    f"<b>{discipline} — %{{y}}</b><br>"
                    "Start: %{customdata[0]|%d %b %Y %H:%M}<br>"
                    "End: %{customdata[1]|%d %b %Y %H:%M}<br>"
                    "Duration: %{customdata[2]:.2f} days<br>"
                    "Venue: %{customdata[3]}<br>"
                    "Sessions: %{customdata[4]}<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        barmode="overlay",
        bargap=0.28,
        xaxis=dict(
            title="Date (Paris local time)",
            type="date",
            gridcolor="rgba(0,0,0,0.06)",
            range=[
                events["start_date"].min() - pd.Timedelta(hours=12),
                events["end_date"].max() + pd.Timedelta(hours=12),
            ],
        ),
        yaxis=dict(title="", automargin=True, tickfont=dict(size=11)),
        legend=dict(orientation="h", yanchor="top", y=-0.1, x=0),
        margin=dict(l=20, r=20, t=64, b=80),
    )
    return style_figure(fig, f"Event Timeline — {discipline}", height=height + 40)


def event_choices(schedules: pd.DataFrame, sports: list[str] | None = None) -> list[tuple[str, str]]:
    """Dropdown choices (label, event_key) for the phase-level detail table."""
    ev = event_schedule(schedules, sports)
    return [(f"{r.discipline} — {r.event}", r.event_key) for r in ev.itertuples(index=False)]


def event_detail_table(schedules: pd.DataFrame, event_key: str | None) -> pd.DataFrame:
    """Phase-by-phase schedule of one event."""
    columns = ["Start", "End", "Phase", "Venue", "Status", "Medal session", "Duration (hours)"]
    if not event_key:
        return pd.DataFrame(columns=columns)
    df = schedules[schedules["event_key"] == event_key].copy()
    if df.empty:
        return pd.DataFrame(columns=columns)
    detail = pd.DataFrame(
        {
            "Start": df["start_date"].dt.strftime("%d %b %Y %H:%M"),
            "End": df["end_date"].dt.strftime("%d %b %Y %H:%M"),
            "Phase": df["phase"].fillna("—"),
            "Venue": df["venue_canonical"].fillna(df["venue"]).fillna("—"),
            "Status": df["status"].fillna("—"),
            "Medal session": np.where(df["event_medal"].fillna(0) > 0, "Yes", "No"),
            "Duration (hours)": df["duration_hours"].round(2),
        }
    )
    return detail.sort_values("Start").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Venue map
# ---------------------------------------------------------------------------
def venue_map_data(
    schedules: pd.DataFrame,
    venues: pd.DataFrame,
    sports: list[str] | None = None,
    include_tahiti: bool = False,
) -> pd.DataFrame:
    """Venues with coordinates enriched with schedule statistics for the filters.

    When a sport filter is active, venues without matching sessions are hidden
    so that the map reflects the filter.
    """
    sch = filter_schedules(schedules, sports).dropna(subset=["venue_canonical"])
    sess = (
        sch.groupby("venue_canonical")
        .agg(
            n_sessions=("start_date", "size"),
            n_events=("event_key", "nunique"),
            first_session=("start_date", "min"),
            last_session=("end_date", "max"),
        )
        .reset_index()
    )
    v = venues.merge(sess, left_on="venue", right_on="venue_canonical", how="left")
    if sports:
        v = v[v["n_sessions"].notna()].copy()
    if not include_tahiti:
        v = v[~v["is_tahiti"]].copy()
    v["n_sessions"] = v["n_sessions"].fillna(0).astype(int)
    v["n_events"] = v["n_events"].fillna(0).astype(int)
    # Prefer schedule-derived dates; fall back to the venue register.
    v["display_start"] = v["first_session"].fillna(v["date_start"])
    v["display_end"] = v["last_session"].fillna(v["date_end"])
    return v.dropna(subset=["lat", "lon"]).reset_index(drop=True)


def venue_map_figure(
    schedules: pd.DataFrame,
    venues: pd.DataFrame,
    sports: list[str] | None = None,
    include_tahiti: bool = False,
) -> go.Figure:
    """Interactive scatter-map of Paris 2024 venues (Plotly Scattermap / OSM tiles)."""
    v = venue_map_data(schedules, venues, sports, include_tahiti)
    if v.empty:
        return empty_figure("No venues match the current filters.")
    if not include_tahiti and v["is_tahiti"].any():
        v = v[~v["is_tahiti"]]

    sizes = 12 + 2.2 * np.sqrt(v["n_sessions"].astype(float).clip(lower=0))
    custom = np.stack(
        [
            v["venue"].astype(str),
            v["sports"].map(lambda s: ", ".join(s) if isinstance(s, list) else str(s)),
            v["n_events"].astype(str),
            v["n_sessions"].astype(str),
            v["display_start"].dt.strftime("%d %b %Y").fillna("—"),
            v["display_end"].dt.strftime("%d %b %Y").fillna("—"),
        ],
        axis=-1,
    )
    fig = go.Figure(
        go.Scattermap(
            lat=v["lat"],
            lon=v["lon"],
            mode="markers",
            marker=dict(
                size=sizes,
                color=v["n_events"],
                colorscale=[[0, "#9CC3E6"], [0.5, BLUE], [1, NAVY]],
                showscale=True,
                colorbar=dict(title=dict(text="Events", font=dict(size=12)), thickness=14, len=0.8),
                opacity=0.88,
            ),
            customdata=custom,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Sports: %{customdata[1]}<br>"
                "Events: %{customdata[2]} · Sessions: %{customdata[3]}<br>"
                "Dates: %{customdata[4]} → %{customdata[5]}<br>"
                "<extra></extra>"
            ),
        )
    )
    center_lat = float(v["lat"].mean())
    center_lon = float(v["lon"].mean())
    lat_span = float(v["lat"].max() - v["lat"].min())
    lon_span = float((v["lon"].max() - v["lon"].min()) * math.cos(math.radians(center_lat)))
    span = max(lat_span, lon_span, 0.15)
    zoom = max(0.5, min(11.0, 4.5 + math.log2(7.3 / span)))
    fig.update_layout(
        map=dict(
            style="open-street-map",
            center=dict(lat=center_lat, lon=center_lon),
            zoom=zoom,
        ),
        margin=dict(l=0, r=0, t=64, b=0),
    )
    return style_figure(fig, "Paris 2024 Venue Map (marker size = sessions, colour = events)", height=520)


def venue_note(
    schedules: pd.DataFrame,
    venues: pd.DataFrame,
    sports: list[str] | None = None,
    include_tahiti: bool = False,
) -> str:
    """Short caption under the venue map (venues shown, hidden Tahiti)."""
    v = venue_map_data(schedules, venues, sports, include_tahiti)
    total = len(venues)
    shown = len(v)
    hidden_tahiti = int(venues["is_tahiti"].sum()) if not include_tahiti else 0
    no_schedule = int((v["n_sessions"] == 0).sum()) if shown else 0
    parts = [f"{shown} of {total} venues shown."]
    if hidden_tahiti:
        parts.append("Teahupo'o (Tahiti) is hidden.")
    if no_schedule:
        parts.append("1 venue has no sessions in this selection." if no_schedule == 1 else f"{no_schedule} venues have no sessions in this selection.")
    return '<div class="note-box">' + " ".join(parts) + "</div>"
