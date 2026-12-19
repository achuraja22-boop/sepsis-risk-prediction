"""Validation-gated probability calibration, utility threshold optimization, and hybrid blending."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from sepsis_icu.metrics import group_by_stay, optimize_utility_threshold


@dataclass
class ProbabilityCalibrator:
    """Selects best smooth calibration mapping (raw vs Platt sigmoid) by validation Brier score."""

    method: str = "raw"
    platt: Optional[LogisticRegression] = None
    val_brier_raw: float = 0.0
    val_brier_calibrated: float = 0.0

    def fit(self, y_val: np.ndarray, p_val_raw: np.ndarray) -> "ProbabilityCalibrator":
        y_val = np.asarray(y_val, dtype=np.int64)
        p_raw = np.clip(np.asarray(p_val_raw, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        self.val_brier_raw = float(brier_score_loss(y_val, p_raw))

        best_method = "raw"
        best_brier = self.val_brier_raw

        if len(np.unique(y_val)) < 2:
            self.method = "raw"
            self.val_brier_calibrated = best_brier
            return self

        # Smooth parametric Platt scaling on log-odds (avoids isotonic staircase threshold quantization)
        logits = np.log(p_raw / (1.0 - p_raw)).reshape(-1, 1)
        platt = LogisticRegression(C=1.0, max_iter=500)
        platt.fit(logits, y_val)
        p_platt = platt.predict_proba(logits)[:, 1]
        brier_platt = float(brier_score_loss(y_val, p_platt))
        if brier_platt < best_brier - 1e-5:
            best_brier = brier_platt
            best_method = "platt"
            self.platt = platt

        self.method = best_method
        self.val_brier_calibrated = best_brier
        return self

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        p_arr = np.clip(np.asarray(p_raw, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if self.method == "platt" and self.platt is not None:
            logits = np.log(p_arr / (1.0 - p_arr)).reshape(-1, 1)
            return np.clip(self.platt.predict_proba(logits)[:, 1], 1e-6, 1.0 - 1e-6)
        return p_arr


@dataclass
class CalibratedThresholdPredictor:
    """Pairs a calibrated probability adapter with a utility-optimal alert threshold."""

    name: str
    calibrator: ProbabilityCalibrator
    threshold: float
    val_utility: float
    metadata: Dict[str, object] = field(default_factory=dict)

    @classmethod
    def fit_from_val(
        cls,
        name: str,
        stay_ids_val: np.ndarray,
        y_val: np.ndarray,
        p_val_raw: np.ndarray,
        metadata: Optional[Dict[str, object]] = None,
    ) -> "CalibratedThresholdPredictor":
        cal = ProbabilityCalibrator().fit(y_val, p_val_raw)
        p_cal = cal.transform(p_val_raw)
        s_lbls, s_prbs = group_by_stay(stay_ids_val, y_val, p_cal)
        thr, val_u = optimize_utility_threshold(s_lbls, s_prbs)
        return cls(
            name=name,
            calibrator=cal,
            threshold=thr,
            val_utility=val_u,
            metadata=metadata or {},
        )

    def predict_calibrated(self, p_raw: np.ndarray) -> np.ndarray:
        return self.calibrator.transform(p_raw)


@dataclass
class HybridEnsembleModel:
    """Utility-weighted blend between calibrated tree predictions and GRU-D predictions."""

    alpha_tree: float
    calibrator: ProbabilityCalibrator
    threshold: float
    val_utility: float

    @classmethod
    def fit(
        cls,
        stay_ids_val: np.ndarray,
        y_val: np.ndarray,
        p_tree_val: np.ndarray,
        p_grud_val: np.ndarray,
    ) -> "HybridEnsembleModel":
        best_alpha = 0.5
        best_u = -1e9
        best_thr = 0.5
        best_cal = ProbabilityCalibrator()

        for alpha in np.linspace(0.1, 0.9, 9):
            p_blend = alpha * p_tree_val + (1.0 - alpha) * p_grud_val
            cal = ProbabilityCalibrator().fit(y_val, p_blend)
            p_cal = cal.transform(p_blend)
            s_lbls, s_prbs = group_by_stay(stay_ids_val, y_val, p_cal)
            thr, u = optimize_utility_threshold(s_lbls, s_prbs)
            if u > best_u:
                best_u = u
                best_alpha = float(alpha)
                best_thr = thr
                best_cal = cal

        return cls(
            alpha_tree=best_alpha,
            calibrator=best_cal,
            threshold=best_thr,
            val_utility=best_u,
        )

    def predict_calibrated(self, p_tree_raw: np.ndarray, p_grud_raw: np.ndarray) -> np.ndarray:
        p_blend = self.alpha_tree * p_tree_raw + (1.0 - self.alpha_tree) * p_grud_raw
        return self.calibrator.transform(p_blend)
