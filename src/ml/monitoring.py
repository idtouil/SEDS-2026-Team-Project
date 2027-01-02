"""W&B tracking, live inference monitoring, and prediction drift checks.

If ``WANDB_API_KEY`` is not configured (for example, during local offline
development), tracking degrades gracefully:
* Training runs use ``WANDB_MODE=offline`` (or whatever ``WANDB_MODE`` is set)
  so local W&B artifacts/logs are still recorded and can later be synced with
  ``wandb sync``.
* Live inference events are always appended to ``models/inference_log.jsonl``
  and are additionally logged to W&B when ``WANDB_API_KEY`` is set or when
  ``WANDB_MODE=online`` is explicitly requested.
* Drift checks compare the live prediction distribution (probability scores
  and categorical inputs) with the reference distribution stored in
  ``models/model_metadata.json`` at training time.
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from src.config import PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "models"
INFERENCE_LOG_PATH = MODELS_DIR / "inference_log.jsonl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
DEFAULT_WANDB_PROJECT = os.getenv("WANDB_PROJECT", "paris-2024-olympics-ml")
DEFAULT_WANDB_ENTITY = os.getenv("WANDB_ENTITY") or None

DRIFT_MIN_SAMPLES = 30
DRIFT_WINDOW = 200

_LOCK = threading.Lock()
_INFERENCE_RUN = None
_WANDB_INIT_ATTEMPTED = False
_WANDB_STATUS = "Not initialized"


def resolve_wandb_mode() -> str:
    """Choose a safe W&B mode based on environment variables."""
    explicit = os.getenv("WANDB_MODE")
    if explicit:
        return explicit.strip().lower()
    if os.getenv("WANDB_API_KEY"):
        return "online"
    return "offline"


def start_wandb_run(
    *,
    name: str,
    job_type: str,
    config: dict[str, Any] | None = None,
    tags: list[str] | None = None,
    project: str = DEFAULT_WANDB_PROJECT,
    entity: str | None = DEFAULT_WANDB_ENTITY,
    mode: str | None = None,
):
    """Start a W&B run safely, returning ``None`` if W&B is unavailable."""
    effective_mode = mode or resolve_wandb_mode()
    if effective_mode == "disabled":
        return None
    try:
        import wandb

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        run = wandb.init(
            project=project,
            entity=entity,
            name=name,
            job_type=job_type,
            config=config or {},
            tags=tags or [],
            mode=effective_mode,
            dir=str(PROJECT_ROOT),
            reinit="finish_previous",
        )
        return run
    except Exception:
        return None


def _ensure_inference_run():
    """Lazily initialize a single W&B run for live Gradio inference logging."""
    global _INFERENCE_RUN, _WANDB_INIT_ATTEMPTED, _WANDB_STATUS
    if _WANDB_INIT_ATTEMPTED:
        return _INFERENCE_RUN

    _WANDB_INIT_ATTEMPTED = True
    mode = resolve_wandb_mode()
    if mode == "disabled":
        _WANDB_STATUS = "W&B disabled (local logging active)"
        return None
    if mode == "offline":
        _WANDB_STATUS = "W&B offline (local logging active)"
        return None

    run = start_wandb_run(
        name=f"gradio-inference-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}",
        job_type="inference-monitoring",
        tags=["gradio", "live-monitoring", "part-b"],
        mode="online",
    )
    if run is not None:
        _INFERENCE_RUN = run
        url = getattr(run, "url", "")
        _WANDB_STATUS = f"W&B online ({url})" if url else "W&B online"
    else:
        _WANDB_STATUS = "W&B unavailable (local logging active)"
    return _INFERENCE_RUN


def get_wandb_status() -> str:
    """Return a concise human-readable status string for the UI."""
    if not _WANDB_INIT_ATTEMPTED:
        mode = resolve_wandb_mode()
        if mode == "online":
            return f"W&B online (project: {DEFAULT_WANDB_PROJECT})"
        if mode == "offline":
            return f"W&B offline (project: {DEFAULT_WANDB_PROJECT})"
        return "W&B disabled (local logging active)"
    return _WANDB_STATUS


def _append_jsonl(record: dict[str, Any], path: Path | None = None) -> None:
    target = path if path is not None else INFERENCE_LOG_PATH
    with _LOCK:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_records(path: Path | None = None) -> list[dict[str, Any]]:
    target = path if path is not None else INFERENCE_LOG_PATH
    if not target.exists():
        return []
    records: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


# ---------------------------------------------------------------------------
# Drift detection
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _load_reference(path: str | None = None) -> dict[str, Any] | None:
    target = Path(path) if path else METADATA_PATH
    if not target.exists():
        return None
    try:
        metadata = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return metadata.get("monitoring_reference")


def population_stability_index(
    reference: list[float],
    live: list[float],
    bins: int = 5,
    eps: float = 1e-6,
) -> float:
    """PSI between a reference sample and live values (quantile bins)."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(live, dtype=float)
    if ref.size == 0 or cur.size == 0:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, bins + 1)))
    if edges.size < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_pct = np.clip(np.histogram(ref, bins=edges)[0] / ref.size, eps, None)
    cur_pct = np.clip(np.histogram(cur, bins=edges)[0] / cur.size, eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def total_variation_distance(reference_freq: dict[str, float], live_values: list[str]) -> float:
    """TVD (0 = same distribution, 1 = disjoint) for a categorical feature."""
    total = len(live_values)
    if total == 0 or not reference_freq:
        return 0.0
    keys = set(reference_freq) | set(live_values)
    live_freq = {k: live_values.count(k) / total for k in keys}
    return float(0.5 * sum(abs(live_freq[k] - float(reference_freq.get(k, 0.0))) for k in keys))


def _drift_level(psi: float, tvd: float) -> str:
    if psi >= 0.25 or tvd >= 0.35:
        return "Shift detected"
    if psi >= 0.10 or tvd >= 0.20:
        return "Watch"
    return "Stable"


def compute_drift_report(
    prediction_records: list[dict[str, Any]],
    reference: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compare live prediction records with the training reference distribution."""
    empty = {
        "status": "No reference",
        "probability_psi": 0.0,
        "sport_tvd": 0.0,
        "continent_tvd": 0.0,
        "gender_tvd": 0.0,
        "age_mean_shift_pct": 0.0,
        "avg_latency_ms": 0.0,
        "positive_rate": 0.0,
        "n_live": 0,
        "min_samples": DRIFT_MIN_SAMPLES,
    }
    if not prediction_records:
        if reference:
            empty["status"] = "Collecting data"
        return empty

    window = prediction_records[-DRIFT_WINDOW:]
    probs = [float(r.get("probability", 0.0)) for r in window]
    latencies = [float(r.get("latency_ms", 0.0)) for r in window]
    labels = [int(r.get("predicted_label", 0)) for r in window]
    inputs = [r.get("inputs", {}) or {} for r in window]

    report = dict(empty)
    report["n_live"] = len(window)
    report["avg_latency_ms"] = float(np.mean(latencies))
    report["positive_rate"] = float(np.mean(labels))
    if not reference:
        return report

    report["probability_psi"] = round(
        population_stability_index(reference.get("probability_sample", []), probs), 4
    )
    categorical = reference.get("categorical", {})
    sports = [str(i.get("discipline_primary", "Unknown")) for i in inputs]
    continents = [str(i.get("continent", "Unknown")) for i in inputs]
    genders = [str(i.get("gender", "Unknown")) for i in inputs]
    report["sport_tvd"] = round(total_variation_distance(categorical.get("discipline_primary", {}), sports), 4)
    report["continent_tvd"] = round(total_variation_distance(categorical.get("continent", {}), continents), 4)
    report["gender_tvd"] = round(total_variation_distance(categorical.get("gender", {}), genders), 4)

    ref_age = reference.get("numeric", {}).get("age", {})
    ages = [float(i.get("age", 0.0)) for i in inputs if i.get("age") is not None]
    if ref_age.get("mean") and ages:
        report["age_mean_shift_pct"] = round(
            abs(float(np.mean(ages)) - float(ref_age["mean"])) / float(ref_age["mean"]) * 100.0, 2
        )

    if len(window) < DRIFT_MIN_SAMPLES:
        report["status"] = "Collecting data"
    else:
        report["status"] = _drift_level(
            report["probability_psi"],
            max(report["sport_tvd"], report["continent_tvd"], report["gender_tvd"]),
        )
    return report


def get_drift_report(path: Path | None = None, reference: dict[str, Any] | None = None) -> dict[str, Any]:
    """Drift report for the current inference log."""
    ref = reference if reference is not None else _load_reference()
    records = [r for r in _read_records(path) if r.get("event_type") == "prediction"]
    return compute_drift_report(records, ref)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def _log_live_monitoring(run, path: Path | None = None, reference: dict[str, Any] | None = None) -> None:
    """Send aggregated latency, rate and drift metrics to the active W&B run."""
    if run is None:
        return
    try:
        records = [r for r in _read_records(path) if r.get("event_type") == "prediction"]
        probs = [float(r.get("probability", 0.0)) for r in records[-DRIFT_WINDOW:]]
        latencies = [float(r.get("latency_ms", 0.0)) for r in records[-DRIFT_WINDOW:]]
        labels = [int(r.get("predicted_label", 0)) for r in records[-DRIFT_WINDOW:]]
        drift = compute_drift_report(records, reference if reference is not None else _load_reference())
        run.log(
            {
                "monitoring/total_predictions": len(records),
                "monitoring/avg_probability": float(np.mean(probs)) if probs else 0.0,
                "monitoring/positive_rate": float(np.mean(labels)) if labels else 0.0,
                "monitoring/avg_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
                "monitoring/drift_psi": drift["probability_psi"],
                "monitoring/sport_tvd": drift["sport_tvd"],
                "monitoring/continent_tvd": drift["continent_tvd"],
                "monitoring/gender_tvd": drift["gender_tvd"],
            }
        )
    except Exception:
        pass


def log_inference_event(
    *,
    inputs: dict[str, Any],
    probability: float,
    predicted_label: int,
    decision: str,
    confidence_band: str,
    latency_ms: float,
    model_name: str,
    prediction_id: str | None = None,
    log_path: Path | None = None,
) -> str:
    """Persist an inference event locally and optionally send it to W&B."""
    pred_id = prediction_id or uuid.uuid4().hex[:12]
    record = {
        "event_type": "prediction",
        "prediction_id": pred_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "probability": round(float(probability), 6),
        "predicted_label": int(predicted_label),
        "decision": decision,
        "confidence_band": confidence_band,
        "latency_ms": round(float(latency_ms), 3),
        "inputs": inputs,
    }
    _append_jsonl(record, log_path)

    run = _ensure_inference_run()
    if run is not None:
        try:
            run.log(
                {
                    "inference/probability": record["probability"],
                    "inference/predicted_label": record["predicted_label"],
                    "inference/latency_ms": record["latency_ms"],
                    "inference/sport": inputs.get("discipline_primary"),
                    "inference/continent": inputs.get("continent"),
                }
            )
        except Exception:
            pass
        _log_live_monitoring(run, log_path)
    return pred_id


def log_user_feedback(
    *,
    prediction_id: str | None,
    rating: str,
    comment: str = "",
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Log user feedback linked to the latest prediction."""
    record = {
        "event_type": "feedback",
        "prediction_id": prediction_id or "none",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "rating": str(rating),
        "comment": str(comment).strip(),
    }
    _append_jsonl(record, log_path)

    run = _ensure_inference_run()
    if run is not None:
        try:
            run.log(
                {
                    "feedback/positive": 1 if "Helpful" in rating or "Accurate" in rating else 0,
                    "feedback/count": 1,
                }
            )
        except Exception:
            pass
        _log_live_monitoring(run, log_path)
    return record


def get_monitoring_summary(path: Path | None = None) -> dict[str, Any]:
    """Aggregate local monitoring metrics for display inside the AI tab."""
    records = _read_records(path)
    predictions = [r for r in records if r.get("event_type") == "prediction"]
    probs = [float(r.get("probability", 0.0)) for r in predictions]
    latencies = [float(r.get("latency_ms", 0.0)) for r in predictions]
    labels = [int(r.get("predicted_label", 0)) for r in predictions]
    feedback_count = sum(1 for r in records if r.get("event_type") == "feedback")
    total = len(predictions)
    drift = compute_drift_report(predictions, _load_reference())
    return {
        "total_predictions": total,
        "avg_probability": (sum(probs) / total) if total else 0.0,
        "avg_latency_ms": (sum(latencies) / total) if total else 0.0,
        "positive_rate": (sum(labels) / total) if total else 0.0,
        "feedback_count": feedback_count,
        "wandb_status": get_wandb_status(),
        "drift_status": drift["status"],
        "drift_psi": drift["probability_psi"],
        "drift_samples": drift["n_live"],
    }
