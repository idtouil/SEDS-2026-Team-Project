"""Inference, confidence bands, and local feature-impact explanations."""
from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import plotly.graph_objects as go

from src.config import BLUE, GREEN, NAVY, RED
from src.ml.features import (
    ALL_FEATURES,
    FEATURE_LABELS,
    build_single_feature_row,
)
from src.ml.monitoring import MODELS_DIR
from src.utils.helpers import empty_figure, style_figure

MODEL_PATH = MODELS_DIR / "best_model.joblib"


def model_available(path: Path = MODEL_PATH) -> bool:
    return path.exists()


@lru_cache(maxsize=1)
def load_model_bundle(path: Path = MODEL_PATH) -> dict[str, Any]:
    """Load the trained scikit-learn pipeline and its metadata bundle."""
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. "
            "Run '.venv\\Scripts\\python.exe -m src.ml.train' first."
        )
    return joblib.load(path)


def _confidence_band(prob: float, threshold: float) -> str:
    margin = abs(prob - threshold)
    if margin >= 0.20:
        return "High"
    if margin >= 0.08:
        return "Moderate"
    return "Low"


def _format_feature_value(col: str, value: Any) -> str:
    if pd.isna(value):
        return "Not recorded"
    if col in {"height_recorded", "has_coach"}:
        return "Yes" if int(value) == 1 else "No"
    if col in {"n_disciplines", "n_events", "delegation_size", "country_sport_size"}:
        return str(int(round(float(value))))
    if col in {"age", "height_cm"}:
        return f"{float(value):.1f}"
    return str(value)


def _local_contributions(
    pipeline,
    row_df: pd.DataFrame,
    base_prob: float,
    baseline: dict[str, Any],
) -> list[dict[str, Any]]:
    """Estimate each feature's contribution by replacing it with the baseline value.

    A positive impact (in percentage points) means the user's input value pushes
    the predicted medal probability *above* the average/baseline athlete profile.
    """
    perturbed_rows: list[dict[str, Any]] = []
    cols: list[str] = []
    original = row_df.iloc[0].to_dict()

    for col in ALL_FEATURES:
        alt = dict(original)
        alt[col] = baseline.get(col)
        perturbed_rows.append(alt)
        cols.append(col)

    perturbed_df = pd.DataFrame(perturbed_rows, columns=ALL_FEATURES)
    alt_probs = pipeline.predict_proba(perturbed_df)[:, 1]

    contributions: list[dict[str, Any]] = []
    for col, alt_p in zip(cols, alt_probs):
        impact_pp = (base_prob - float(alt_p)) * 100.0
        contributions.append(
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "value": _format_feature_value(col, original[col]),
                "impact_pp": round(impact_pp, 2),
            }
        )

    contributions.sort(key=lambda item: abs(item["impact_pp"]), reverse=True)
    return contributions


def predict_athlete(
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
    bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run real-time inference with confidence score, latency, and local explanation."""
    loaded = bundle or load_model_bundle()
    pipeline = loaded["pipeline"]
    metadata = loaded["metadata"]
    threshold = float(metadata.get("threshold", 0.5))
    baseline = metadata.get("baseline_profile", {})

    row_df = build_single_feature_row(
        age=age,
        gender=gender,
        discipline_primary=discipline_primary,
        continent=continent,
        height_cm=height_cm,
        n_disciplines=n_disciplines,
        n_events=n_events,
        delegation_size=delegation_size,
        country_sport_size=country_sport_size,
        has_coach=has_coach,
    )

    t0 = time.perf_counter()
    prob = float(pipeline.predict_proba(row_df)[0, 1])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    predicted_label = int(prob >= threshold)
    decision = "Likely Medallist" if predicted_label == 1 else "Unlikely Medallist"
    confidence = _confidence_band(prob, threshold)
    contributions = _local_contributions(pipeline, row_df, prob, baseline)

    return {
        "probability": prob,
        "threshold": threshold,
        "predicted_label": predicted_label,
        "decision": decision,
        "confidence_band": confidence,
        "latency_ms": round(latency_ms, 2),
        "model_name": metadata.get("model_name", "unknown"),
        "model_family": metadata.get("model_family", "unknown"),
        "contributions": contributions,
        "inputs": {
            "age": float(age),
            "gender": str(gender),
            "discipline_primary": str(discipline_primary),
            "continent": str(continent),
            "height_cm": None if height_cm is None or height_cm <= 0 else float(height_cm),
            "n_disciplines": int(n_disciplines),
            "n_events": int(n_events),
            "delegation_size": int(delegation_size),
            "country_sport_size": int(country_sport_size),
            "has_coach": bool(has_coach),
        },
    }


def explanation_figure(contributions: list[dict[str, Any]]) -> go.Figure:
    """Horizontal bar chart showing how each feature shifts medal probability."""
    if not contributions:
        return empty_figure("Run a prediction to see feature impacts.", height=360)

    top = list(reversed(contributions[:10]))
    labels = [f"{c['label']} ({c['value']})" for c in top]
    values = [c["impact_pp"] for c in top]
    colors = [GREEN if v > 0 else (RED if v < 0 else BLUE) for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f} pp" for v in values],
            textposition="outside",
            hovertemplate="%{y}<br>Impact vs baseline: %{x:+.2f} percentage points<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color=NAVY, line_width=1)
    style_figure(
        fig,
        title="Why this prediction? (Impact vs baseline athlete, percentage points)",
        height=380,
        xaxis_title="Shift in predicted medal probability (pp)",
        yaxis_title="",
        margin=dict(l=20, r=60, t=64, b=40),
    )
    return fig


def model_comparison_dataframe(metadata: dict[str, Any]) -> pd.DataFrame:
    """Return a clean DataFrame comparing all evaluated ML runs."""
    rows = metadata.get("comparison", [])
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    rename = {
        "run_name": "Run",
        "family": "Model Family",
        "cv_roc_auc": "CV ROC-AUC",
        "cv_pr_auc": "CV PR-AUC",
        "test_roc_auc": "Test ROC-AUC",
        "test_pr_auc": "Test PR-AUC",
        "test_f1": "Test F1",
        "test_brier": "Test Brier",
        "threshold": "Threshold",
    }
    cols = [c for c in rename if c in df.columns]
    return df[cols].rename(columns=rename)
