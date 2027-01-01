"""Optional Weights & Biases (W&B) tracking and local inference monitoring.

If ``WANDB_API_KEY`` is not configured (for example, during local offline
development), tracking degrades gracefully:
* Training runs use ``WANDB_MODE=offline`` (or whatever ``WANDB_MODE`` is set)
  so local W&B artifacts/logs are still recorded and can later be synced with
  ``wandb sync``.
* Live inference events are always appended to ``models/inference_log.jsonl``
  and are additionally logged to W&B when ``WANDB_API_KEY`` is set or when
  ``WANDB_MODE=online`` is explicitly requested.
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "models"
INFERENCE_LOG_PATH = MODELS_DIR / "inference_log.jsonl"
DEFAULT_WANDB_PROJECT = os.getenv("WANDB_PROJECT", "paris-2024-olympics-ml")
DEFAULT_WANDB_ENTITY = os.getenv("WANDB_ENTITY") or None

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
        _WANDB_STATUS = "W&B disabled (local JSONL logging active)"
        return None
    if mode == "offline":
        _WANDB_STATUS = "W&B offline mode — set WANDB_API_KEY for live cloud sync (local JSONL active)"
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
        _WANDB_STATUS = "W&B unavailable (local JSONL logging active)"
    return _INFERENCE_RUN


def get_wandb_status() -> str:
    """Return a concise human-readable status string for the UI."""
    if not _WANDB_INIT_ATTEMPTED:
        mode = resolve_wandb_mode()
        if mode == "online":
            return f"W&B ready (online, project: {DEFAULT_WANDB_PROJECT})"
        if mode == "offline":
            return (
                f"W&B offline mode (project: {DEFAULT_WANDB_PROJECT}) — "
                "set WANDB_API_KEY to stream live logs to the cloud."
            )
        return "W&B disabled (local JSONL logging active)"
    return _WANDB_STATUS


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
    _append_jsonl(record)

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
    return pred_id


def log_user_feedback(
    *,
    prediction_id: str | None,
    rating: str,
    comment: str = "",
) -> dict[str, Any]:
    """Log user feedback linked to the latest prediction."""
    record = {
        "event_type": "feedback",
        "prediction_id": prediction_id or "none",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "rating": str(rating),
        "comment": str(comment).strip(),
    }
    _append_jsonl(record)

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
    return record


def _append_jsonl(record: dict[str, Any], path: Path | None = None) -> None:
    target = path if path is not None else INFERENCE_LOG_PATH
    with _LOCK:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def get_monitoring_summary(path: Path | None = None) -> dict[str, Any]:
    """Aggregate local monitoring metrics for display inside the AI tab."""
    target = path if path is not None else INFERENCE_LOG_PATH
    if not target.exists():
        return {
            "total_predictions": 0,
            "avg_probability": 0.0,
            "avg_latency_ms": 0.0,
            "positive_rate": 0.0,
            "feedback_count": 0,
            "wandb_status": get_wandb_status(),
        }

    probs: list[float] = []
    latencies: list[float] = []
    labels: list[int] = []
    feedback_count = 0

    with target.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("event_type") == "prediction":
                probs.append(float(rec.get("probability", 0.0)))
                latencies.append(float(rec.get("latency_ms", 0.0)))
                labels.append(int(rec.get("predicted_label", 0)))
            elif rec.get("event_type") == "feedback":
                feedback_count += 1

    total = len(probs)
    return {
        "total_predictions": total,
        "avg_probability": (sum(probs) / total) if total else 0.0,
        "avg_latency_ms": (sum(latencies) / total) if total else 0.0,
        "positive_rate": (sum(labels) / total) if total else 0.0,
        "feedback_count": feedback_count,
        "wandb_status": get_wandb_status(),
    }
