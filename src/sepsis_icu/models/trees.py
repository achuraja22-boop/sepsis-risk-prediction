"""Missingness-aware XGBoost and LightGBM models with exact TreeSHAP attribution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import xgboost as xgb


@dataclass
class TreeModelWrapper:
    """Unified wrapper around XGBoost / LightGBM models with native TreeSHAP explainability."""

    model_type: str  # "xgboost" or "lightgbm"
    tier: str        # "ffill_only", "ffill_masks", or "full_deltas"
    feature_names: List[str]
    estimator: object
    best_iteration: int = 0
    scale_pos_weight: float = 1.0
    metadata: Dict[str, object] = field(default_factory=dict)

    def predict_proba_positive(self, X: np.ndarray) -> np.ndarray:
        """Predict raw probability of sepsis within the 6h pre-onset window."""
        if self.model_type == "xgboost":
            dmat = xgb.DMatrix(X, feature_names=self.feature_names, missing=np.nan)
            preds = self.estimator.predict(dmat, iteration_range=(0, self.best_iteration + 1))
            return np.clip(np.asarray(preds, dtype=np.float64), 1e-7, 1.0 - 1e-7)
        if self.model_type == "lightgbm":
            preds = self.estimator.predict(X, num_iteration=self.best_iteration)
            return np.clip(np.asarray(preds, dtype=np.float64), 1e-7, 1.0 - 1e-7)
        raise ValueError(f"Unsupported model_type: {self.model_type}")

    def compute_shap_values(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute exact TreeSHAP contributions (N, F) and base values (N,)."""
        if self.model_type == "xgboost":
            dmat = xgb.DMatrix(X, feature_names=self.feature_names, missing=np.nan)
            contribs = self.estimator.predict(
                dmat,
                pred_contribs=True,
                iteration_range=(0, self.best_iteration + 1),
            )
            return contribs[:, :-1], contribs[:, -1]
        if self.model_type == "lightgbm":
            contribs = self.estimator.predict(
                X,
                pred_contrib=True,
                num_iteration=self.best_iteration,
            )
            return contribs[:, :-1], contribs[:, -1]
        raise ValueError(f"Unsupported model_type: {self.model_type}")

    def global_feature_importance(self, X_sample: Optional[np.ndarray] = None) -> List[Dict[str, float]]:
        """Return sorted feature importance based on mean |SHAP| if X_sample given, else gain."""
        if X_sample is not None and len(X_sample) > 0:
            shap_vals, _ = self.compute_shap_values(X_sample)
            mean_abs = np.mean(np.abs(shap_vals), axis=0)
            rows = [
                {"feature": f, "importance": float(v)}
                for f, v in zip(self.feature_names, mean_abs)
            ]
        else:
            if self.model_type == "xgboost":
                scores = self.estimator.get_score(importance_type="gain")
                rows = [
                    {"feature": f, "importance": float(scores.get(f, 0.0))}
                    for f in self.feature_names
                ]
            else:
                gains = self.estimator.feature_importance(importance_type="gain")
                rows = [
                    {"feature": f, "importance": float(v)}
                    for f, v in zip(self.feature_names, gains)
                ]
        rows.sort(key=lambda r: r["importance"], reverse=True)
        return rows


def train_xgboost_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: List[str],
    tier: str = "full_deltas",
    seed: int = 42,
    n_estimators: int = 500,
    max_depth: int = 5,
    learning_rate: float = 0.04,
    max_pos_weight: float = 8.0,
) -> TreeModelWrapper:
    """Train missingness-aware XGBoost classifier with early stopping on val AUPRC."""
    pos = max(int(np.sum(y_train == 1)), 1)
    neg = max(int(np.sum(y_train == 0)), 1)
    spw = float(min(neg / pos, max_pos_weight))

    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_names, missing=np.nan)
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=feature_names, missing=np.nan)

    params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "max_depth": max_depth,
        "eta": learning_rate,
        "subsample": 0.85,
        "colsample_bytree": 0.75,
        "min_child_weight": 20.0,
        "lambda": 4.0,
        "alpha": 0.5,
        "scale_pos_weight": spw,
        "seed": seed,
        "nthread": -1,
    }
    booster = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=n_estimators,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=45,
        verbose_eval=False,
    )
    best_iter = int(getattr(booster, "best_iteration", n_estimators - 1))
    return TreeModelWrapper(
        model_type="xgboost",
        tier=tier,
        feature_names=feature_names,
        estimator=booster,
        best_iteration=best_iter,
        scale_pos_weight=spw,
    )


def train_lightgbm_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: List[str],
    tier: str = "full_deltas",
    seed: int = 42,
    n_estimators: int = 500,
    num_leaves: int = 31,
    learning_rate: float = 0.04,
    max_pos_weight: float = 8.0,
) -> TreeModelWrapper:
    """Train missingness-aware LightGBM classifier with early stopping on val average precision."""
    pos = max(int(np.sum(y_train == 1)), 1)
    neg = max(int(np.sum(y_train == 0)), 1)
    spw = float(min(neg / pos, max_pos_weight))

    dtrain = lgb.Dataset(X_train, label=y_train, feature_name=feature_names, free_raw_data=False)
    dval = lgb.Dataset(X_val, label=y_val, feature_name=feature_names, reference=dtrain, free_raw_data=False)

    params = {
        "objective": "binary",
        "metric": "average_precision",
        "boosting_type": "gbdt",
        "num_leaves": num_leaves,
        "max_depth": 6,
        "learning_rate": learning_rate,
        "feature_fraction": 0.75,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "min_child_samples": 40,
        "reg_lambda": 4.0,
        "reg_alpha": 0.5,
        "scale_pos_weight": spw,
        "seed": seed,
        "verbose": -1,
        "n_jobs": -1,
    }
    booster = lgb.train(
        params=params,
        train_set=dtrain,
        num_boost_round=n_estimators,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(stopping_rounds=45, first_metric_only=True, verbose=False)],
    )
    best_iter = int(booster.best_iteration) if booster.best_iteration > 0 else n_estimators
    return TreeModelWrapper(
        model_type="lightgbm",
        tier=tier,
        feature_names=feature_names,
        estimator=booster,
        best_iteration=best_iter,
        scale_pos_weight=spw,
    )


def explain_tabular_row_shap(
    wrapper: TreeModelWrapper,
    X_row: np.ndarray,
    top_k: int = 6,
) -> List[Dict[str, object]]:
    """Return top_k exact TreeSHAP attributions for a single ICU patient-hour."""
    row_2d = np.asarray(X_row, dtype=np.float32).reshape(1, -1)
    shap_vals, _ = wrapper.compute_shap_values(row_2d)
    sv = shap_vals[0]
    xv = row_2d[0]

    order = np.argsort(np.abs(sv))[::-1][:top_k]
    drivers: List[Dict[str, object]] = []
    for idx in order:
        val = float(xv[idx])
        drivers.append({
            "feature": wrapper.feature_names[int(idx)],
            "value": None if np.isnan(val) else round(val, 4),
            "shap_log_odds": round(float(sv[idx]), 4),
            "direction": "increases_risk" if sv[idx] > 0 else "decreases_risk",
        })
    return drivers
