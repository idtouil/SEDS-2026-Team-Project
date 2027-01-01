"""Training, evaluation, and W&B experiment tracking for Paris 2024 ML (Part B).

Run from the project root:
    .venv\\Scripts\\python.exe -m src.ml.train

Environment variables (optional):
    WANDB_API_KEY   If set, runs and artifacts are synced online to W&B.
                    Without it, runs are recorded locally in offline mode.
    WANDB_PROJECT   W&B project name (default: "paris-2024-olympics-ml").
    WANDB_ENTITY    W&B entity/team name (optional).
    WANDB_MODE      "online", "offline", or "disabled".
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.preprocessing import get_data
from src.ml.features import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    baseline_profile,
    build_training_table,
    compute_context_lookups,
)
from src.ml.monitoring import MODELS_DIR, resolve_wandb_mode, start_wandb_run

MODEL_PATH = MODELS_DIR / "best_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
RANDOM_STATE = 42


def _make_preprocessor(scale_numeric: bool, impute_numeric: bool, sparse_ohe: bool) -> ColumnTransformer:
    num_steps = []
    if impute_numeric:
        num_steps.append(("imputer", SimpleImputer(strategy="median")))
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_transformer = Pipeline(num_steps) if num_steps else "passthrough"

    cat_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=sparse_ohe)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, NUMERIC_FEATURES),
            ("cat", cat_transformer, CATEGORICAL_FEATURES),
        ]
    )


def _candidate_configs() -> list[dict[str, Any]]:
    """Structured hyperparameter candidates across 3 model families."""
    return [
        {
            "run_name": "logreg-baseline-C1.0",
            "family": "LogisticRegression",
            "params": {"C": 1.0, "class_weight": "balanced", "max_iter": 1000},
            "pipeline": Pipeline(
                [
                    ("prep", _make_preprocessor(scale_numeric=True, impute_numeric=True, sparse_ohe=True)),
                    (
                        "clf",
                        LogisticRegression(
                            C=1.0, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
                        ),
                    ),
                ]
            ),
        },
        {
            "run_name": "logreg-C0.3",
            "family": "LogisticRegression",
            "params": {"C": 0.3, "class_weight": "balanced", "max_iter": 1000},
            "pipeline": Pipeline(
                [
                    ("prep", _make_preprocessor(scale_numeric=True, impute_numeric=True, sparse_ohe=True)),
                    (
                        "clf",
                        LogisticRegression(
                            C=0.3, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
                        ),
                    ),
                ]
            ),
        },
        {
            "run_name": "rf-depth10-n250",
            "family": "RandomForest",
            "params": {"n_estimators": 250, "max_depth": 10, "min_samples_leaf": 5, "class_weight": "balanced"},
            "pipeline": Pipeline(
                [
                    ("prep", _make_preprocessor(scale_numeric=False, impute_numeric=True, sparse_ohe=False)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=250,
                            max_depth=10,
                            min_samples_leaf=5,
                            class_weight="balanced",
                            n_jobs=-1,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        },
        {
            "run_name": "rf-depth16-n300",
            "family": "RandomForest",
            "params": {"n_estimators": 300, "max_depth": 16, "min_samples_leaf": 3, "class_weight": "balanced"},
            "pipeline": Pipeline(
                [
                    ("prep", _make_preprocessor(scale_numeric=False, impute_numeric=True, sparse_ohe=False)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=300,
                            max_depth=16,
                            min_samples_leaf=3,
                            class_weight="balanced",
                            n_jobs=-1,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        },
        {
            "run_name": "hgb-lr0.05-depth6",
            "family": "HistGradientBoosting",
            "params": {"learning_rate": 0.05, "max_iter": 250, "max_depth": 6, "min_samples_leaf": 20},
            "pipeline": Pipeline(
                [
                    ("prep", _make_preprocessor(scale_numeric=False, impute_numeric=False, sparse_ohe=False)),
                    (
                        "clf",
                        HistGradientBoostingClassifier(
                            learning_rate=0.05,
                            max_iter=250,
                            max_depth=6,
                            min_samples_leaf=20,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        },
        {
            "run_name": "hgb-lr0.03-depth8",
            "family": "HistGradientBoosting",
            "params": {"learning_rate": 0.03, "max_iter": 350, "max_depth": 8, "min_samples_leaf": 15, "l2_regularization": 1.0},
            "pipeline": Pipeline(
                [
                    ("prep", _make_preprocessor(scale_numeric=False, impute_numeric=False, sparse_ohe=False)),
                    (
                        "clf",
                        HistGradientBoostingClassifier(
                            learning_rate=0.03,
                            max_iter=350,
                            max_depth=8,
                            min_samples_leaf=15,
                            l2_regularization=1.0,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        },
    ]


def _best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    thresholds = np.linspace(0.15, 0.75, 61)
    best_t = 0.5
    best_f1 = -1.0
    for t in thresholds:
        preds = (probs >= t).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return round(best_t, 3)


def _compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    preds = (probs >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
    }


def _log_model_artifact(run, model_path: Path, metadata_path: Path, model_name: str) -> None:
    if run is None:
        return
    try:
        import wandb

        artifact = wandb.Artifact(
            name="paris2024-medal-predictor",
            type="model",
            description=f"Best Paris 2024 athlete medal classifier ({model_name})",
            metadata={"model_name": model_name},
        )
        artifact.add_file(str(model_path))
        artifact.add_file(str(metadata_path))
        run.log_artifact(artifact, aliases=["latest", "production"])
    except Exception:
        pass


def train_and_evaluate(
    output_dir: Path = MODELS_DIR,
    use_wandb: bool = True,
) -> dict[str, Any]:
    """Run CV comparison across candidates, evaluate winner on test set, save artifacts."""
    data = get_data()
    X, y, _ = build_training_table(data)
    lookups = compute_context_lookups(data)
    baseline = baseline_profile(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    wandb_mode = resolve_wandb_mode() if use_wandb else "disabled"

    comparison_rows: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None
    best_score: tuple[float, float] = (-1.0, -1.0)

    print(
        f"Training on {len(X_train)} athletes (test: {len(X_test)}), "
        f"positive rate: {y.mean():.3f} | W&B mode: {wandb_mode}"
    )

    for cfg in _candidate_configs():
        pipe = cfg["pipeline"]
        oof_probs = cross_val_predict(
            pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        threshold = _best_f1_threshold(y_train.to_numpy(), oof_probs)
        cv_metrics = _compute_metrics(y_train.to_numpy(), oof_probs, threshold)

        pipe.fit(X_train, y_train)
        test_probs = pipe.predict_proba(X_test)[:, 1]
        test_metrics = _compute_metrics(y_test.to_numpy(), test_probs, threshold)

        row = {
            "run_name": cfg["run_name"],
            "family": cfg["family"],
            "threshold": threshold,
            "cv_roc_auc": cv_metrics["roc_auc"],
            "cv_pr_auc": cv_metrics["pr_auc"],
            "cv_f1": cv_metrics["f1"],
            "test_roc_auc": test_metrics["roc_auc"],
            "test_pr_auc": test_metrics["pr_auc"],
            "test_f1": test_metrics["f1"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_brier": test_metrics["brier_score"],
        }
        comparison_rows.append(row)
        print(
            f"  [{cfg['run_name']}] CV ROC-AUC={cv_metrics['roc_auc']:.4f} | "
            f"CV PR-AUC={cv_metrics['pr_auc']:.4f} | "
            f"Test ROC-AUC={test_metrics['roc_auc']:.4f} | "
            f"Test F1={test_metrics['f1']:.4f} (thr={threshold})"
        )

        if use_wandb and wandb_mode != "disabled":
            run = start_wandb_run(
                name=cfg["run_name"],
                job_type="training",
                config={
                    "family": cfg["family"],
                    "features": ALL_FEATURES,
                    "n_train": len(X_train),
                    "n_test": len(X_test),
                    "positive_rate": round(float(y.mean()), 4),
                    **cfg["params"],
                },
                tags=["part-b", "medal-classification", cfg["family"]],
                mode=wandb_mode,
            )
            if run is not None:
                run.log(
                    {
                        **{f"cv/{k}": v for k, v in cv_metrics.items()},
                        **{f"test/{k}": v for k, v in test_metrics.items()},
                        "threshold": threshold,
                    }
                )
                run.finish()

        score = (cv_metrics["roc_auc"], cv_metrics["pr_auc"])
        if score > best_score:
            best_score = score
            best_entry = {
                "cfg": cfg,
                "pipeline": pipe,
                "threshold": threshold,
                "cv_metrics": cv_metrics,
                "test_metrics": test_metrics,
            }

    assert best_entry is not None
    winner_cfg = best_entry["cfg"]
    winner_pipe = best_entry["pipeline"]

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "best_model.joblib"
    metadata_path = output_dir / "model_metadata.json"

    metadata: dict[str, Any] = {
        "model_name": winner_cfg["run_name"],
        "model_family": winner_cfg["family"],
        "params": winner_cfg["params"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate": round(float(y.mean()), 4),
        "threshold": best_entry["threshold"],
        "cv_metrics": best_entry["cv_metrics"],
        "test_metrics": best_entry["test_metrics"],
        "features": ALL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "baseline_profile": baseline,
        "comparison": sorted(comparison_rows, key=lambda r: (r["cv_roc_auc"], r["cv_pr_auc"]), reverse=True),
        "choices": {
            "genders": sorted(X["gender"].dropna().unique().tolist()),
            "sports": sorted(X["discipline_primary"].dropna().unique().tolist()),
            "continents": sorted(X["continent"].dropna().unique().tolist()),
        },
        "context_lookups": lookups,
        "wandb_mode": wandb_mode,
    }

    joblib.dump({"pipeline": winner_pipe, "metadata": metadata}, model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    # Log the final production model artifact in a dedicated W&B run
    if use_wandb and wandb_mode != "disabled":
        final_run = start_wandb_run(
            name=f"final-model-{winner_cfg['run_name']}",
            job_type="model-registry",
            config={"winner": winner_cfg["run_name"], "threshold": best_entry["threshold"], **winner_cfg["params"]},
            tags=["part-b", "final-model", "registry"],
            mode=wandb_mode,
        )
        if final_run is not None:
            final_run.log(
                {
                    **{f"final/cv_{k}": v for k, v in best_entry["cv_metrics"].items()},
                    **{f"final/test_{k}": v for k, v in best_entry["test_metrics"].items()},
                }
            )
            _log_model_artifact(final_run, model_path, metadata_path, winner_cfg["run_name"])
            final_run.finish()

    print(
        f"\nSaved best model: {winner_cfg['run_name']} "
        f"(Test ROC-AUC={best_entry['test_metrics']['roc_auc']:.4f}) -> {model_path}"
    )
    return metadata


if __name__ == "__main__":
    train_and_evaluate()
