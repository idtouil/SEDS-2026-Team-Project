"""Automated tests for Part B (ML pipeline, inference, monitoring, and UI)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.preprocessing import get_data
from src.ml.features import (
    ALL_FEATURES,
    baseline_profile,
    build_single_feature_row,
    build_training_table,
)
from src.ml.monitoring import get_monitoring_summary, log_inference_event, log_user_feedback
from src.ml.predict import (
    explanation_figure,
    load_model_bundle,
    model_available,
    model_comparison_dataframe,
    predict_athlete,
)


def test_training_table_has_expected_columns_and_no_nans_in_target():
    data = get_data()
    X, y, meta = build_training_table(data)

    assert len(X) == len(y) == len(meta)
    assert list(X.columns) == ALL_FEATURES
    assert set(y.unique()).issubset({0, 1})
    assert y.isna().sum() == 0
    # Paris 2024 has ~2,268 true medallists out of 11,113 athletes (~20%)
    assert 0.10 < y.mean() < 0.35


def test_build_single_feature_row_handles_missing_height():
    row = build_single_feature_row(
        age=24.0,
        gender="Female",
        discipline_primary="Swimming",
        continent="Europe",
        height_cm=None,
        n_disciplines=1,
        n_events=3,
        delegation_size=500,
        country_sport_size=30,
        has_coach=True,
    )
    assert list(row.columns) == ALL_FEATURES
    assert len(row) == 1
    assert pd.isna(row.loc[0, "height_cm"])
    assert row.loc[0, "height_recorded"] == 0
    assert row.loc[0, "has_coach"] == 1


def test_baseline_profile_covers_all_features():
    data = get_data()
    X, _, _ = build_training_table(data)
    base = baseline_profile(X)
    assert set(base.keys()) == set(ALL_FEATURES)


def test_trained_model_inference_and_explanation():
    assert model_available(), "Run '.venv\\Scripts\\python.exe -m src.ml.train' first."
    bundle = load_model_bundle()
    res = predict_athlete(
        age=24.5,
        gender="Female",
        discipline_primary="Swimming",
        continent="Americas",
        height_cm=182.0,
        n_disciplines=1,
        n_events=4,
        delegation_size=590,
        country_sport_size=48,
        has_coach=True,
        bundle=bundle,
    )
    assert 0.0 <= res["probability"] <= 1.0
    assert res["predicted_label"] in {0, 1}
    assert res["confidence_band"] in {"High", "Moderate", "Low"}
    assert res["latency_ms"] >= 0.0
    assert len(res["contributions"]) == len(ALL_FEATURES)

    fig = explanation_figure(res["contributions"])
    assert fig.data
    comp_df = model_comparison_dataframe(bundle["metadata"])
    assert not comp_df.empty
    assert "Test ROC-AUC" in comp_df.columns


def test_monitoring_summary_and_feedback(tmp_path: Path, monkeypatch):
    log_file = tmp_path / "inference_log.jsonl"
    monkeypatch.setattr("src.ml.monitoring.INFERENCE_LOG_PATH", log_file)
    monkeypatch.setattr("src.ml.monitoring._ensure_inference_run", lambda: None)

    pred_id = log_inference_event(
        inputs={"discipline_primary": "Athletics", "continent": "Europe"},
        probability=0.42,
        predicted_label=1,
        decision="Likely Medallist",
        confidence_band="Moderate",
        latency_ms=3.5,
        model_name="test-model",
    )
    log_user_feedback(prediction_id=pred_id, rating="Accurate / Helpful", comment="Looks good")

    summary = get_monitoring_summary(log_file)
    assert summary["total_predictions"] == 1
    assert summary["feedback_count"] == 1
    assert abs(summary["avg_probability"] - 0.42) < 1e-6
    assert abs(summary["avg_latency_ms"] - 3.5) < 1e-6
