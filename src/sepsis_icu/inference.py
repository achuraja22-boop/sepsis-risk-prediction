"""Unified bedside ICU inference engine with causal scoring & dual explainability."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from sepsis_icu.config import ALL_FEATURE_COLS, MODELS_DIR, TARGET_COL
from sepsis_icu.features import extract_stay_tabular_features
from sepsis_icu.models.trees import explain_tabular_row_shap


class SepsisScoringEngine:
    """Loads trained Tree + Recurrent sepsis models and scores ICU stays causally."""

    def __init__(self, bundle_path: Optional[Path] = None) -> None:
        self.bundle_path = bundle_path or (MODELS_DIR / "sepsis_models_bundle.joblib")
        if not self.bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found at {self.bundle_path}. Run training first.")
        bundle = joblib.load(self.bundle_path)
        self.tree_models = bundle["tree_models"]
        self.recurrent_models = bundle["recurrent_models"]
        self.calibrators = bundle["calibrators"]
        self.hybrid_ensemble = bundle["hybrid_ensemble"]
        self.best_tree_key: str = bundle["best_tree_key"]
        self.seq_stats = bundle["seq_stats"]

    @classmethod
    def from_bundle(cls, bundle: Dict[str, object]) -> "SepsisScoringEngine":
        obj = cls.__new__(cls)
        obj.bundle_path = MODELS_DIR / "sepsis_models_bundle.joblib"
        obj.tree_models = bundle["tree_models"]
        obj.recurrent_models = bundle["recurrent_models"]
        obj.calibrators = bundle["calibrators"]
        obj.hybrid_ensemble = bundle["hybrid_ensemble"]
        obj.best_tree_key = bundle["best_tree_key"]
        obj.seq_stats = bundle["seq_stats"]
        return obj

    def normalize_stay_frame(self, stay_df: pd.DataFrame, stay_id: str = "live_stay") -> pd.DataFrame:
        """Ensure a single-stay DataFrame contains all required columns sorted by hour."""
        df = stay_df.copy()
        for col in ALL_FEATURE_COLS:
            if col not in df.columns:
                df[col] = np.nan
        if TARGET_COL not in df.columns:
            df[TARGET_COL] = 0
        if "stay_id" not in df.columns:
            df["stay_id"] = stay_id
        if "hospital" not in df.columns:
            df["hospital"] = "LIVE"
        if "hour_idx" not in df.columns:
            df["hour_idx"] = np.arange(len(df), dtype=np.int64)
        if df["ICULOS"].isna().all():
            df["ICULOS"] = np.arange(1, len(df) + 1, dtype=np.float32)
        return df.sort_values("hour_idx", kind="mergesort").reset_index(drop=True)

    def score_stay(
        self,
        stay_df: pd.DataFrame,
        target_hour: Optional[int] = None,
        top_k_drivers: int = 6,
    ) -> Dict[str, object]:
        """Score every hour of a stay across Champion GBDT, LightGBM, Masked LSTM, GRU-D, and Hybrid."""
        df = self.normalize_stay_frame(stay_df)
        T = len(df)
        h_focus = T - 1 if target_hour is None else min(max(int(target_hour), 0), T - 1)

        # Tabular full_deltas features
        X_full = extract_stay_tabular_features(df, tier="full_deltas")

        trajectories: Dict[str, List[float]] = {}
        alerts: Dict[str, List[int]] = {}
        thresholds: Dict[str, float] = {}
        raw_cache: Dict[str, np.ndarray] = {}

        for key in ("A3_xgb_deltas", "A3_lgb_deltas"):
            if key in self.tree_models:
                p_raw = self.tree_models[key].predict_proba_positive(X_full)
                raw_cache[key] = p_raw
                cal = self.calibrators[key]
                p_cal = cal.predict_calibrated(p_raw)
                trajectories[key] = [round(float(v), 5) for v in p_cal]
                thresholds[key] = round(float(cal.threshold), 4)
                alerts[key] = [int(v >= cal.threshold) for v in p_cal]

        for key in ("B1_masked_lstm", "B2_grud"):
            if key in self.recurrent_models:
                p_raw = self.recurrent_models[key].predict_stay_dataframe(df)
                raw_cache[key] = p_raw
                cal = self.calibrators[key]
                p_cal = cal.predict_calibrated(p_raw)
                trajectories[key] = [round(float(v), 5) for v in p_cal]
                thresholds[key] = round(float(cal.threshold), 4)
                alerts[key] = [int(v >= cal.threshold) for v in p_cal]

        if self.best_tree_key in raw_cache and "B2_grud" in raw_cache:
            p_hyb = self.hybrid_ensemble.predict_calibrated(
                raw_cache[self.best_tree_key], raw_cache["B2_grud"]
            )
            thr_h = float(self.hybrid_ensemble.threshold)
            trajectories["C1_hybrid_blend"] = [round(float(v), 5) for v in p_hyb]
            thresholds["C1_hybrid_blend"] = round(thr_h, 4)
            alerts["C1_hybrid_blend"] = [int(v >= thr_h) for v in p_hyb]

        # Explainability at focused hour
        shap_drivers: List[Dict[str, object]] = []
        if self.best_tree_key in self.tree_models:
            shap_drivers = explain_tabular_row_shap(
                self.tree_models[self.best_tree_key],
                X_full[h_focus],
                top_k=top_k_drivers,
            )

        grud_drivers: List[Dict[str, object]] = []
        if "B2_grud" in self.recurrent_models:
            grud_drivers = self.recurrent_models["B2_grud"].explain_stay_temporal(
                df, target_hour=h_focus, top_k=top_k_drivers
            )

        primary_key = "C1_hybrid_blend" if "C1_hybrid_blend" in trajectories else "B2_grud"
        primary_prob = trajectories[primary_key][h_focus]
        primary_thr = thresholds[primary_key]
        high_cutoff = max(primary_thr * 1.35, primary_thr + 0.006)
        watch_cutoff = primary_thr * 0.80
        if primary_prob >= high_cutoff:
            risk_band = "HIGH_RISK_SEPSIS_ALERT"
        elif primary_prob >= watch_cutoff:
            risk_band = "ELEVATED_WATCH"
        else:
            risk_band = "LOW_RISK"

        return {
            "stay_id": str(df["stay_id"].iloc[0]),
            "hospital": str(df["hospital"].iloc[0]),
            "stay_hours": T,
            "focus_hour_idx": h_focus,
            "primary_model": primary_key,
            "focus_risk_score": primary_prob,
            "alert_threshold": primary_thr,
            "risk_band": risk_band,
            "first_alert_hour": {
                k: (int(a.index(1)) if 1 in a else None) for k, a in alerts.items()
            },
            "thresholds": thresholds,
            "trajectories": trajectories,
            "alerts": alerts,
            "shap_drivers_at_focus": shap_drivers,
            "grud_temporal_drivers_at_focus": grud_drivers,
        }
