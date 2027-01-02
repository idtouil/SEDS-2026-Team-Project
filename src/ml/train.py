"""Training, evaluation, calibration, and W&B tracking for Paris 2024 ML (Part B).

Run from the project root:
    .venv\\Scripts\\python.exe -m src.ml.train

Hyperparameter sweep (W&B):
    .venv\\Scripts\\wandb.exe sweep sweeps/rf_sweep.yaml
    .venv\\Scripts\\python.exe scripts/sweep_agent.py <sweep_id>

Environment variables (optional):
    WANDB_API_KEY   If set, runs and artifacts are synced online to W&B.
                    Without it, runs are recorded locally in offline mode.
    WANDB_PROJECT   W&B project name (default: "paris-2024-olympics-ml").
    WANDB_ENTITY    W&B entity/team name (optional).
    WANDB_MODE      "online", "offline", or "disabled".
"""
from __future__ import annotations

import json
import tempfile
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
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    learning_curve,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.preprocessing import get_data
from src.ml.calibration import OutOfFoldCalibrator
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

# W&B artifact + registry names
DATASET_ARTIFACT_NAME = "paris2024-athletes-dataset"
MODEL_ARTIFACT_NAME = "paris2024-medal-predictor"
REGISTRY_COLLECTION = "paris2024-medal-predictor"
REGISTRY_TARGET = f"wandb-registry-model/{REGISTRY_COLLECTION}"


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


def _rf_pipeline_from_params(params: dict[str, Any]) -> Pipeline:
    """Build a RandomForest pipeline from sweep or fixed candidate parameters."""
    return Pipeline(
        [
            ("prep", _make_preprocessor(scale_numeric=False, impute_numeric=True, sparse_ohe=False)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=int(params.get("n_estimators", 300)),
                    max_depth=int(params["max_depth"]) if params.get("max_depth") is not None else None,
                    min_samples_leaf=int(params.get("min_samples_leaf", 3)),
                    max_features=params.get("max_features", "sqrt"),
                    class_weight=params.get("class_weight") or None,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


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


def _monitoring_reference(X_train: pd.DataFrame, test_probs: np.ndarray) -> dict[str, Any]:
    """Reference distributions used later to detect prediction drift in the app."""
    categorical: dict[str, dict[str, float]] = {}
    for col in CATEGORICAL_FEATURES:
        freq = X_train[col].astype(str).value_counts(normalize=True)
        categorical[col] = {str(k): round(float(v), 4) for k, v in freq.items()}

    numeric: dict[str, dict[str, float]] = {}
    for col in ["age", "delegation_size", "n_events", "country_sport_size"]:
        series = pd.to_numeric(X_train[col], errors="coerce")
        numeric[col] = {
            "mean": round(float(series.mean()), 4) if pd.notna(series.mean()) else 0.0,
            "std": round(float(series.std()), 4) if pd.notna(series.std()) else 0.0,
        }
    return {
        "probability_sample": [round(float(p), 5) for p in test_probs],
        "categorical": categorical,
        "numeric": numeric,
    }


def _learning_curve_rows(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> list[dict[str, float]]:
    """Train/validation log-loss curve for the winning model."""
    sizes, train_scores, val_scores = learning_curve(
        pipeline,
        X_train,
        y_train,
        cv=3,
        scoring="neg_log_loss",
        train_sizes=np.linspace(0.25, 1.0, 4),
        n_jobs=1,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    rows: list[dict[str, float]] = []
    for size, tr, va in zip(sizes, train_scores, val_scores):
        rows.append(
            {
                "train_size": int(size),
                "train_log_loss": round(float(-tr.mean()), 4),
                "val_log_loss": round(float(-va.mean()), 4),
            }
        )
    return rows


def evaluate_rf_params(
    params: dict[str, Any],
    *,
    data: dict[str, pd.DataFrame] | None = None,
    cv_folds: int = 5,
    log_run=None,
) -> dict[str, float]:
    """Cross-validate one RandomForest config (used by W&B sweep trials)."""
    if data is None:
        data = get_data()
    X, y, _ = build_training_table(data)
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    pipe = _rf_pipeline_from_params(params)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    threshold = _best_f1_threshold(y_train.to_numpy(), oof)
    metrics = _compute_metrics(y_train.to_numpy(), oof, threshold)
    metrics["log_loss"] = round(
        float(log_loss(y_train.to_numpy(), np.clip(oof, 1e-6, 1.0 - 1e-6))), 4
    )
    metrics["threshold"] = threshold
    if log_run is not None:
        log_run.log({f"cv/{k}": v for k, v in metrics.items()})
        log_run.log({"train/rows": len(X_train)})
    return metrics


def sweep_train() -> dict[str, float]:
    """Entry point run by the W&B sweep agent for one trial."""
    import wandb

    with wandb.init() as run:
        name = run.name
        config = dict(run.config)
        metrics = evaluate_rf_params(config, log_run=run)
    print(
        f"Sweep trial {name}: CV ROC-AUC={metrics['roc_auc']:.4f} | "
        f"CV PR-AUC={metrics['pr_auc']:.4f} | CV log-loss={metrics['log_loss']:.4f}"
    )
    return metrics


def _log_dataset_artifact(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    wandb_mode: str,
) -> None:
    run = start_wandb_run(
        name="dataset-paris2024-athletes",
        job_type="dataset",
        config={"rows": len(X), "features": ALL_FEATURES},
        tags=["part-b", "dataset"],
        mode=wandb_mode,
    )
    if run is None:
        return
    try:
        import wandb

        export = X.copy()
        export["won_medal"] = y.values
        export["athlete_id"] = meta["athlete_id"].values
        export["name"] = meta["name"].values
        export["country_code"] = meta["country_code"].values
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "medal_dataset.csv"
            export.to_csv(csv_path, index=False)
            artifact = wandb.Artifact(
                name=DATASET_ARTIFACT_NAME,
                type="dataset",
                description="Paris 2024 leakage-free athlete medal dataset (features + target)",
                metadata={
                    "rows": int(len(X)),
                    "positive_rate": round(float(y.mean()), 4),
                    "features": ALL_FEATURES,
                },
            )
            artifact.add_file(str(csv_path))
            run.log_artifact(artifact, aliases=["latest", "v1"])
    except Exception:
        pass
    finally:
        try:
            run.finish()
        except Exception:
            pass


def _log_model_artifact(
    run,
    model_path: Path,
    metadata_path: Path,
    model_name: str,
    threshold: float,
) -> bool:
    """Log the model artifact and link it to the W&B Model Registry."""
    if run is None:
        return False
    try:
        import wandb

        artifact = wandb.Artifact(
            name=MODEL_ARTIFACT_NAME,
            type="model",
            description=f"Best Paris 2024 athlete medal classifier ({model_name})",
            metadata={"model_name": model_name, "threshold": threshold},
        )
        artifact.add_file(str(model_path))
        artifact.add_file(str(metadata_path))
        run.log_artifact(artifact, aliases=["latest", "production"])
        try:
            run.link_artifact(artifact, REGISTRY_TARGET, aliases=["production"])
            return True
        except Exception:
            return False
    except Exception:
        return False


def train_and_evaluate(
    output_dir: Path = MODELS_DIR,
    use_wandb: bool = True,
) -> dict[str, Any]:
    """Run CV comparison across candidates, evaluate winner on test set, save artifacts."""
    data = get_data()
    X, y, meta = build_training_table(data)
    lookups = compute_context_lookups(data)
    baseline = baseline_profile(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    wandb_mode = resolve_wandb_mode() if use_wandb else "disabled"
    y_train_arr = y_train.to_numpy()
    y_test_arr = y_test.to_numpy()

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
        threshold = _best_f1_threshold(y_train_arr, oof_probs)
        cv_metrics = _compute_metrics(y_train_arr, oof_probs, threshold)

        pipe.fit(X_train, y_train)
        test_probs = pipe.predict_proba(X_test)[:, 1]
        test_metrics = _compute_metrics(y_test_arr, test_probs, threshold)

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
                "oof_probs": oof_probs,
                "threshold": threshold,
                "cv_metrics": cv_metrics,
                "test_metrics": test_metrics,
            }

    assert best_entry is not None
    winner_cfg = best_entry["cfg"]
    winner_pipe = best_entry["pipeline"]

    # Calibrate the winner's scores on out-of-fold predictions (no test leakage)
    calibrator = OutOfFoldCalibrator.fit_from_oof(
        winner_pipe, best_entry["oof_probs"], y_train_arr
    )
    calibrated_oof = calibrator.calibrate(best_entry["oof_probs"])
    threshold = _best_f1_threshold(y_train_arr, calibrated_oof)
    cv_metrics = _compute_metrics(y_train_arr, calibrated_oof, threshold)
    test_probs = calibrator.predict_proba(X_test)[:, 1]
    test_metrics = _compute_metrics(y_test_arr, test_probs, threshold)

    for row in comparison_rows:
        if row["run_name"] == winner_cfg["run_name"]:
            row.update(
                {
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
            )
    comparison_rows = sorted(
        comparison_rows,
        key=lambda r: (r["cv_roc_auc"], r["cv_pr_auc"]),
        reverse=True,
    )

    print(f"\nCalibrated winner: {winner_cfg['run_name']} (threshold={threshold})")
    print(
        f"  Test ROC-AUC={test_metrics['roc_auc']:.4f} | PR-AUC={test_metrics['pr_auc']:.4f} | "
        f"F1={test_metrics['f1']:.4f} | Precision={test_metrics['precision']:.4f} | "
        f"Recall={test_metrics['recall']:.4f} | Brier={test_metrics['brier_score']:.4f}"
    )

    try:
        learning_rows = _learning_curve_rows(winner_pipe, X_train, y_train)
    except Exception:
        learning_rows = []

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
        "threshold": threshold,
        "calibrated": True,
        "calibration_method": "isotonic (out-of-fold training scores)",
        "cv_metrics": cv_metrics,
        "test_metrics": test_metrics,
        "features": ALL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "baseline_profile": baseline,
        "comparison": comparison_rows,
        "learning_curve": learning_rows,
        "choices": {
            "genders": sorted(X["gender"].dropna().unique().tolist()),
            "sports": sorted(X["discipline_primary"].dropna().unique().tolist()),
            "continents": sorted(X["continent"].dropna().unique().tolist()),
        },
        "context_lookups": lookups,
        "monitoring_reference": _monitoring_reference(X_train, test_probs),
        "wandb_mode": wandb_mode,
        "registry_target": REGISTRY_TARGET,
        "registry_linked": False,
    }

    joblib.dump({"pipeline": calibrator, "metadata": metadata}, model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    # Log dataset version, final model artifact, and registry link
    if use_wandb and wandb_mode != "disabled":
        _log_dataset_artifact(X, y, meta, wandb_mode)
        final_run = start_wandb_run(
            name=f"final-model-{winner_cfg['run_name']}",
            job_type="model-registry",
            config={
                "winner": winner_cfg["run_name"],
                "threshold": threshold,
                "calibrated": True,
                **winner_cfg["params"],
            },
            tags=["part-b", "final-model", "registry"],
            mode=wandb_mode,
        )
        if final_run is not None:
            final_run.log(
                {
                    **{f"final/cv_{k}": v for k, v in cv_metrics.items()},
                    **{f"final/test_{k}": v for k, v in test_metrics.items()},
                    "final/threshold": threshold,
                }
            )
            for idx, row in enumerate(learning_rows):
                final_run.log(
                    {
                        "learning_curve/train_size": row["train_size"],
                        "learning_curve/train_log_loss": row["train_log_loss"],
                        "learning_curve/val_log_loss": row["val_log_loss"],
                    },
                    step=idx,
                )
            linked = _log_model_artifact(
                final_run, model_path, metadata_path, winner_cfg["run_name"], threshold
            )
            final_run.finish()
            if linked:
                metadata["registry_linked"] = True
                metadata_path.write_text(
                    json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
                )

    print(
        f"\nSaved best model: {winner_cfg['run_name']} "
        f"(Test ROC-AUC={test_metrics['roc_auc']:.4f}) -> {model_path}"
    )
    return metadata


if __name__ == "__main__":
    train_and_evaluate()
