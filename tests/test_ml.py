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
from src.ml.calibration import OutOfFoldCalibrator
from src.ml.monitoring import (
    compute_drift_report,
    get_monitoring_summary,
    log_inference_event,
    log_user_feedback,
)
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
    assert "drift_status" in summary and "drift_psi" in summary


def test_calibration_is_monotone_and_bounded():
    import numpy as np

    class DummyPipeline:
        def predict_proba(self, X):
            raw = np.asarray([row[0] for row in X], dtype=float)
            return np.column_stack([1.0 - raw, raw])

    raw_oof = np.linspace(0.05, 0.95, 50)
    y = (raw_oof > 0.6).astype(int)
    calibrator = OutOfFoldCalibrator.fit_from_oof(DummyPipeline(), raw_oof, y)
    calibrated = calibrator.calibrate(raw_oof)
    assert calibrated.min() >= 0.0 and calibrated.max() <= 1.0
    assert all(b >= a - 1e-9 for a, b in zip(calibrated, calibrated[1:]))
    proba = calibrator.predict_proba([[0.3], [0.8]])
    assert proba.shape == (2, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_drift_report_detects_stable_and_shifted_distributions():
    import numpy as np

    rng = np.random.default_rng(7)
    reference = {
        "probability_sample": rng.normal(0.25, 0.08, 400).clip(0, 1).tolist(),
        "categorical": {
            "discipline_primary": {"Swimming": 1.0},
            "continent": {"Europe": 1.0},
            "gender": {"Female": 1.0},
        },
        "numeric": {"age": {"mean": 25.0, "std": 4.0}},
    }

    def make_records(prob_mean: float, sport: str):
        return [
            {
                "probability": float(p),
                "latency_ms": 2.0,
                "predicted_label": int(p >= 0.32),
                "inputs": {
                    "discipline_primary": sport,
                    "continent": "Europe",
                    "gender": "Female",
                    "age": 25.0,
                },
            }
            for p in rng.normal(prob_mean, 0.08, 200).clip(0, 1)
        ]

    stable = compute_drift_report(make_records(0.25, "Swimming"), reference)
    assert stable["status"] == "Stable"
    assert stable["probability_psi"] < 0.1

    shifted = compute_drift_report(make_records(0.65, "Fencing"), reference)
    assert shifted["status"] == "Shift detected"
    assert shifted["probability_psi"] > 0.25


def test_sweep_config_is_valid():
    import yaml

    config = yaml.safe_load(Path("sweeps/rf_sweep.yaml").read_text(encoding="utf-8"))
    assert config["program"] == "scripts/sweep_agent.py"
    assert config["metric"]["name"] == "cv/roc_auc"
    for key in ["n_estimators", "max_depth", "min_samples_leaf", "max_features"]:
        assert key in config["parameters"]


def test_metadata_has_calibration_reference_and_learning_curve():
    import json

    metadata = json.loads(Path("models/model_metadata.json").read_text(encoding="utf-8"))
    assert metadata["calibrated"] is True
    assert metadata["test_metrics"]["brier_score"] < 0.15
    reference = metadata["monitoring_reference"]
    assert len(reference["probability_sample"]) > 100
    assert "discipline_primary" in reference["categorical"]
    assert "age" in reference["numeric"]
    assert len(metadata["learning_curve"]) >= 2
    assert metadata["learning_curve"][-1]["val_log_loss"] > 0


def test_rf_pipeline_from_params_fits_small_sample(data):
    from src.ml.train import _rf_pipeline_from_params

    X, y, _ = build_training_table(data)
    X_small, y_small = X.head(200), y.head(200)
    pipe = _rf_pipeline_from_params(
        {"n_estimators": 5, "max_depth": 3, "min_samples_leaf": 2, "max_features": "sqrt"}
    )
    pipe.fit(X_small, y_small)
    proba = pipe.predict_proba(X_small.head(5))[:, 1]
    assert len(proba) == 5
    assert ((proba >= 0) & (proba <= 1)).all()


def test_theme_exports():
    from src.ui.theme import CSS, FOOTER_HTML, HEADER_HTML, section_header_html

    assert ".pred-card" in CSS and ".filter-shell" in CSS
    assert "hero" in HEADER_HTML and "footnote" in FOOTER_HTML
    snippet = section_header_html("Title", "Short caption")
    assert "Title" in snippet and "Short caption" in snippet
