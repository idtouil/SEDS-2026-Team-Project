"""Out-of-fold probability calibration for the winning classifier.

The balanced RandomForest produces scores that rank athletes well but are not
true probabilities (for example, a score of 0.6 is not a 60% chance of a
medal). We fit an isotonic mapping on the *out-of-fold* training scores, then
wrap the fitted pipeline so ``predict_proba`` returns calibrated probabilities.
The hold-out test set is never used to fit the calibrator.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression


class OutOfFoldCalibrator:
    """Fitted classifier plus a monotone score-to-probability mapping."""

    def __init__(self, pipeline: Any, calibrator: IsotonicRegression) -> None:
        self.pipeline = pipeline
        self.calibrator = calibrator
        self.classes_ = np.array([0, 1])

    @classmethod
    def fit_from_oof(
        cls,
        pipeline: Any,
        oof_probs: np.ndarray,
        y_true: np.ndarray,
    ) -> "OutOfFoldCalibrator":
        """Fit the isotonic map on out-of-fold scores."""
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(np.asarray(oof_probs, dtype=float), np.asarray(y_true, dtype=int))
        return cls(pipeline, iso)

    def calibrate(self, raw_probs: np.ndarray) -> np.ndarray:
        """Map raw classifier scores to calibrated probabilities in [0, 1]."""
        values = self.calibrator.predict(np.asarray(raw_probs, dtype=float))
        return np.clip(values, 0.0, 1.0)

    def predict_proba(self, X: Any) -> np.ndarray:
        raw = self.pipeline.predict_proba(X)[:, 1]
        calibrated = self.calibrate(raw)
        return np.column_stack([1.0 - calibrated, calibrated])

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
