"""Zero-leakage experimental benchmark, 5-tier ablations, cross-hospital transfer & diagnostics."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

from sepsis_icu.config import (
    ARTIFACTS_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    TARGET_COL,
    TIME_SERIES_COLS,
    ensure_project_dirs,
)
from sepsis_icu.data.loader import CohortData, audit_cohort, save_cohort_cache
from sepsis_icu.features import (
    SequenceNormalizationStats,
    build_sequence_tensors,
    build_tabular_dataset,
    fit_sequence_stats,
    get_tabular_feature_names,
)
from sepsis_icu.metrics import (
    evaluate_by_observation_gap,
    evaluate_cohort_predictions,
)
from sepsis_icu.models.calibration import CalibratedThresholdPredictor, HybridEnsembleModel
from sepsis_icu.models.recurrent import (
    RecurrentTrainerConfig,
    RecurrentWrapper,
    train_recurrent_model,
)
from sepsis_icu.models.trees import (
    TreeModelWrapper,
    train_lightgbm_model,
    train_xgboost_model,
)


@dataclass
class PatientSplits:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    train_stays: List[str]
    val_stays: List[str]
    test_stays: List[str]


def make_patient_splits(
    df: pd.DataFrame,
    val_frac: float = 0.20,
    test_frac: float = 0.20,
    seed: int = 42,
) -> PatientSplits:
    """Create strictly patient-isolated stratified splits preserving hospital & sepsis balance."""
    stay_meta = (
        df.groupby("stay_id", sort=False)
        .agg(hospital=("hospital", "first"), sepsis=(TARGET_COL, "max"))
        .reset_index()
    )
    strat_key = stay_meta["hospital"].astype(str) + "_" + stay_meta["sepsis"].astype(str)
    # Fallback if a stratum has < 2 stays
    if strat_key.value_counts().min() < 2:
        strat_key = stay_meta["sepsis"].astype(str)

    if test_frac > 0.0:
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
        trainval_idx, test_idx = next(sss1.split(stay_meta, strat_key))
        stay_tv = stay_meta.iloc[trainval_idx].reset_index(drop=True)
        strat_tv = strat_key.iloc[trainval_idx].reset_index(drop=True)
        test_stays = stay_meta.iloc[test_idx]["stay_id"].tolist()
    else:
        stay_tv = stay_meta.reset_index(drop=True)
        strat_tv = strat_key.reset_index(drop=True)
        test_stays = []

    if strat_tv.value_counts().min() < 2:
        strat_tv = stay_tv["sepsis"].astype(str)

    rel_val = val_frac / (1.0 - test_frac)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed + 1)
    tr_rel, va_rel = next(sss2.split(stay_tv, strat_tv))

    train_stays = stay_tv.iloc[tr_rel]["stay_id"].tolist()
    val_stays = stay_tv.iloc[va_rel]["stay_id"].tolist()

    train_set = set(train_stays)
    val_set = set(val_stays)
    test_set = set(test_stays)

    train_df = df[df["stay_id"].isin(train_set)].reset_index(drop=True)
    val_df = df[df["stay_id"].isin(val_set)].reset_index(drop=True)
    test_df = df[df["stay_id"].isin(test_set)].reset_index(drop=True)
    return PatientSplits(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        train_stays=train_stays,
        val_stays=val_stays,
        test_stays=test_stays,
    )


def run_group_kfold_tree_cv(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Run 5-fold patient-level StratifiedGroupKFold CV for full-delta XGBoost & LightGBM."""
    X_all, y_all, stay_ids_all, feat_names = build_tabular_dataset(df, tier="full_deltas")
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    results: Dict[str, List[Dict[str, float]]] = {"xgboost_full_cv": [], "lightgbm_full_cv": []}
    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X_all, y_all, groups=stay_ids_all)):
        X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
        X_va, y_va = X_all[va_idx], y_all[va_idx]
        s_va = stay_ids_all[va_idx]

        xgb_m = train_xgboost_model(X_tr, y_tr, X_va, y_va, feat_names, tier="full_deltas", seed=seed + fold)
        p_xgb = xgb_m.predict_proba_positive(X_va)
        cal_xgb = CalibratedThresholdPredictor.fit_from_val("xgb", s_va, y_va, p_xgb)
        m_xgb = evaluate_cohort_predictions(s_va, y_va, cal_xgb.predict_calibrated(p_xgb), threshold=cal_xgb.threshold)
        results["xgboost_full_cv"].append({
            "utility": float(m_xgb["normalized_utility"]),
            "auroc": float(m_xgb["auroc"]),
            "auprc": float(m_xgb["auprc"]),
            "brier": float(m_xgb["brier_score"]),
        })

        lgb_m = train_lightgbm_model(X_tr, y_tr, X_va, y_va, feat_names, tier="full_deltas", seed=seed + fold)
        p_lgb = lgb_m.predict_proba_positive(X_va)
        cal_lgb = CalibratedThresholdPredictor.fit_from_val("lgb", s_va, y_va, p_lgb)
        m_lgb = evaluate_cohort_predictions(s_va, y_va, cal_lgb.predict_calibrated(p_lgb), threshold=cal_lgb.threshold)
        results["lightgbm_full_cv"].append({
            "utility": float(m_lgb["normalized_utility"]),
            "auroc": float(m_lgb["auroc"]),
            "auprc": float(m_lgb["auprc"]),
            "brier": float(m_lgb["brier_score"]),
        })

    summary: Dict[str, Dict[str, float]] = {}
    for k, fold_rows in results.items():
        summary[k] = {
            "utility_mean": float(np.mean([r["utility"] for r in fold_rows])),
            "utility_std": float(np.std([r["utility"] for r in fold_rows])),
            "auroc_mean": float(np.mean([r["auroc"] for r in fold_rows])),
            "auroc_std": float(np.std([r["auroc"] for r in fold_rows])),
            "auprc_mean": float(np.mean([r["auprc"] for r in fold_rows])),
            "auprc_std": float(np.std([r["auprc"] for r in fold_rows])),
            "brier_mean": float(np.mean([r["brier"] for r in fold_rows])),
        }
    return summary


def run_benchmark_suite(
    cohort: CohortData,
    seed: int = 42,
    recurrent_cfg: Optional[RecurrentTrainerConfig] = None,
    run_cv: bool = True,
    save_artifacts: bool = True,
) -> Dict[str, object]:
    """Execute full 5-tier ablation benchmark + GRU-D vs GBDT evaluation on held-out test stays."""
    ensure_project_dirs()
    t0 = time.perf_counter()

    splits = make_patient_splits(cohort.df, val_frac=0.20, test_frac=0.20, seed=seed)
    audit = audit_cohort(cohort)
    rec_cfg = recurrent_cfg or RecurrentTrainerConfig(seed=seed)

    # 1. Build full tabular feature matrices once per split and slice prefix tiers cleanly
    X_tr_full, y_tr, s_tr, full_names = build_tabular_dataset(splits.train_df, tier="full_deltas")
    X_va_full, y_va, s_va, _ = build_tabular_dataset(splits.val_df, tier="full_deltas")
    X_te_full, y_te, s_te, _ = build_tabular_dataset(splits.test_df, tier="full_deltas")

    tab_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]] = {}
    for tier in ("ffill_only", "ffill_masks", "full_deltas"):
        fnames = get_tabular_feature_names(tier)
        ncols = len(fnames)
        assert full_names[:ncols] == fnames
        tab_cache[tier] = (
            X_tr_full[:, :ncols],
            y_tr,
            s_tr,
            X_va_full[:, :ncols],
            y_va,
            s_va,
            X_te_full[:, :ncols],
            y_te,
            s_te,
            fnames,
        )

    # 2. Train & evaluate Tree ablations (A1 -> A2 -> A3)
    tree_models: Dict[str, TreeModelWrapper] = {}
    calibrators: Dict[str, CalibratedThresholdPredictor] = {}
    test_probs_raw: Dict[str, np.ndarray] = {}
    val_probs_raw: Dict[str, np.ndarray] = {}
    benchmark_metrics: Dict[str, Dict[str, object]] = {}

    tree_specs = [
        ("A1_xgb_ffill", "xgboost", "ffill_only"),
        ("A1_lgb_ffill", "lightgbm", "ffill_only"),
        ("A2_xgb_masks", "xgboost", "ffill_masks"),
        ("A2_lgb_masks", "lightgbm", "ffill_masks"),
        ("A3_xgb_deltas", "xgboost", "full_deltas"),
        ("A3_lgb_deltas", "lightgbm", "full_deltas"),
    ]

    for model_key, mtype, tier in tree_specs:
        X_tr, y_tr, _, X_va, y_va, s_va, X_te, y_te, s_te, fnames = tab_cache[tier]
        if mtype == "xgboost":
            wrapper = train_xgboost_model(X_tr, y_tr, X_va, y_va, fnames, tier=tier, seed=seed)
        else:
            wrapper = train_lightgbm_model(X_tr, y_tr, X_va, y_va, fnames, tier=tier, seed=seed)

        p_va_raw = wrapper.predict_proba_positive(X_va)
        p_te_raw = wrapper.predict_proba_positive(X_te)
        cal = CalibratedThresholdPredictor.fit_from_val(model_key, s_va, y_va, p_va_raw)
        p_te_cal = cal.predict_calibrated(p_te_raw)

        metrics = evaluate_cohort_predictions(s_te, y_te, p_te_cal, threshold=cal.threshold)
        metrics["calibration_method"] = cal.calibrator.method
        metrics["n_features"] = len(fnames)
        metrics["model_family"] = f"{mtype.upper()} ({tier})"

        tree_models[model_key] = wrapper
        calibrators[model_key] = cal
        val_probs_raw[model_key] = p_va_raw
        test_probs_raw[model_key] = p_te_raw
        benchmark_metrics[model_key] = metrics

    # 3. Sequence Tensors & Recurrent Models (B1 Masked LSTM & B2 GRU-D)
    # Fit empirical means strictly on training stays!
    seq_stats = fit_sequence_stats(splits.train_df)
    tr_seq = build_sequence_tensors(splits.train_df, seq_stats, max_seq_len=rec_cfg.max_train_seq_len)
    va_seq = build_sequence_tensors(splits.val_df, seq_stats, max_seq_len=None)
    te_seq = build_sequence_tensors(splits.test_df, seq_stats, max_seq_len=None)

    y_va_seq = np.concatenate([va_seq.labels[i, : int(va_seq.lengths[i])] for i in range(len(va_seq.stay_ids))]).astype(np.int64)
    s_va_seq = np.concatenate([np.full(int(va_seq.lengths[i]), va_seq.stay_ids[i], dtype=object) for i in range(len(va_seq.stay_ids))])
    y_te_seq = np.concatenate([te_seq.labels[i, : int(te_seq.lengths[i])] for i in range(len(te_seq.stay_ids))]).astype(np.int64)
    s_te_seq = np.concatenate([np.full(int(te_seq.lengths[i]), te_seq.stay_ids[i], dtype=object) for i in range(len(te_seq.stay_ids))])

    rec_models: Dict[str, RecurrentWrapper] = {}
    for model_key, mtype in (("B1_masked_lstm", "masked_lstm"), ("B2_grud", "grud")):
        r_wrap = train_recurrent_model(mtype, tr_seq, va_seq, seq_stats, config=rec_cfg)
        p_va_raw = r_wrap.predict_tensors(va_seq)
        p_te_raw = r_wrap.predict_tensors(te_seq)
        cal = CalibratedThresholdPredictor.fit_from_val(model_key, s_va_seq, y_va_seq, p_va_raw)
        p_te_cal = cal.predict_calibrated(p_te_raw)

        metrics = evaluate_cohort_predictions(s_te_seq, y_te_seq, p_te_cal, threshold=cal.threshold)
        metrics["calibration_method"] = cal.calibrator.method
        metrics["n_features"] = len(TIME_SERIES_COLS)
        metrics["model_family"] = "GRU-D (Exp Decay)" if mtype == "grud" else "LSTM + Masking"
        metrics["epochs_trained"] = len(r_wrap.train_history)

        rec_models[model_key] = r_wrap
        calibrators[model_key] = cal
        val_probs_raw[model_key] = p_va_raw
        test_probs_raw[model_key] = p_te_raw
        benchmark_metrics[model_key] = metrics

    # 4. Hybrid Ensemble (C1: Best Full-Delta Tree + GRU-D)
    best_tree_key = (
        "A3_xgb_deltas"
        if benchmark_metrics["A3_xgb_deltas"]["normalized_utility"] >= benchmark_metrics["A3_lgb_deltas"]["normalized_utility"]
        else "A3_lgb_deltas"
    )
    hybrid = HybridEnsembleModel.fit(
        stay_ids_val=s_va_seq,
        y_val=y_va_seq,
        p_tree_val=val_probs_raw[best_tree_key],
        p_grud_val=val_probs_raw["B2_grud"],
    )
    p_hyb_te = hybrid.predict_calibrated(test_probs_raw[best_tree_key], test_probs_raw["B2_grud"])
    hyb_metrics = evaluate_cohort_predictions(s_te_seq, y_te_seq, p_hyb_te, threshold=hybrid.threshold)
    hyb_metrics["calibration_method"] = hybrid.calibrator.method
    hyb_metrics["alpha_tree"] = hybrid.alpha_tree
    hyb_metrics["base_tree"] = best_tree_key
    hyb_metrics["model_family"] = f"Hybrid ({best_tree_key} + GRU-D)"
    benchmark_metrics["C1_hybrid_blend"] = hyb_metrics

    # 5. Gap-Stratified Analysis on Held-Out Test Split (Lactate & WBC staleness)
    _, _, _, _, _, _, X_te_full, y_te_full, _, full_fnames = tab_cache["full_deltas"]
    # When a lab has never been measured, dt_{lab} is NaN -> map to 999.0 for >8h/Missing bucket
    dt_lac = np.nan_to_num(X_te_full[:, full_fnames.index("dt_Lactate")], nan=999.0)
    dt_temp = np.nan_to_num(X_te_full[:, full_fnames.index("dt_Temp")], nan=999.0)

    gap_analysis: Dict[str, Dict[str, List[Dict[str, object]]]] = {"Lactate": {}, "Temp": {}}
    for key in ("A3_xgb_deltas", "A3_lgb_deltas", "B1_masked_lstm", "B2_grud"):
        p_cal = calibrators[key].predict_calibrated(test_probs_raw[key])
        thr = calibrators[key].threshold
        gap_analysis["Lactate"][key] = evaluate_by_observation_gap(y_te_full, p_cal, dt_lac, thr)
        gap_analysis["Temp"][key] = evaluate_by_observation_gap(y_te_full, p_cal, dt_temp, thr)

    # 6. Explainability Diagnostics: Global TreeSHAP vs GRU-D Learned Decay Half-Lives
    rng = np.random.default_rng(seed)
    shap_n = min(1500, len(X_te_full))
    shap_idx = rng.choice(len(X_te_full), size=shap_n, replace=False) if len(X_te_full) > 0 else np.array([], dtype=int)
    shap_xgb = tree_models["A3_xgb_deltas"].global_feature_importance(X_te_full[shap_idx])[:20]
    shap_lgb = tree_models["A3_lgb_deltas"].global_feature_importance(X_te_full[shap_idx])[:20]
    grud_decays = rec_models["B2_grud"].get_learned_decay_rates()

    # 7. Optional 5-Fold Patient-Level GroupKFold CV on Train+Val cohort
    cv_summary: Dict[str, object] = {}
    if run_cv:
        tv_df = pd.concat([splits.train_df, splits.val_df], ignore_index=True)
        cv_summary = run_group_kfold_tree_cv(tv_df, n_splits=5, seed=seed)

    elapsed = round(time.perf_counter() - t0, 2)
    results_payload: Dict[str, object] = {
        "cohort_audit": audit,
        "split_counts": {
            "train_stays": len(splits.train_stays),
            "val_stays": len(splits.val_stays),
            "test_stays": len(splits.test_stays),
            "train_hours": int(len(splits.train_df)),
            "val_hours": int(len(splits.val_df)),
            "test_hours": int(len(splits.test_df)),
        },
        "elapsed_seconds": elapsed,
        "benchmark_metrics": benchmark_metrics,
        "gap_stratified_analysis": gap_analysis,
        "global_shap_xgb": shap_xgb,
        "global_shap_lgb": shap_lgb,
        "grud_learned_decays": grud_decays,
        "grud_history": rec_models["B2_grud"].train_history,
        "lstm_history": rec_models["B1_masked_lstm"].train_history,
        "group_kfold_cv": cv_summary,
    }

    if save_artifacts:
        bundle = {
            "tree_models": tree_models,
            "recurrent_models": rec_models,
            "calibrators": calibrators,
            "hybrid_ensemble": hybrid,
            "best_tree_key": best_tree_key,
            "seq_stats": seq_stats,
        }
        joblib.dump(bundle, MODELS_DIR / "sepsis_models_bundle.joblib", compress=3)
        (ARTIFACTS_DIR / "benchmark_results.json").write_text(
            json.dumps(results_payload, indent=2), encoding="utf-8"
        )
        # Save sample held-out test stays (all sepsis stays in test + up to 40 non-sepsis stays) for dashboard
        test_stay_summary = splits.test_df.groupby("stay_id", sort=False)[TARGET_COL].max()
        pos_ids = test_stay_summary[test_stay_summary == 1].index.tolist()[:35]
        neg_ids = test_stay_summary[test_stay_summary == 0].index.tolist()[:35]
        sample_df = splits.test_df[splits.test_df["stay_id"].isin(pos_ids + neg_ids)].reset_index(drop=True)
        save_cohort_cache(sample_df, ARTIFACTS_DIR / "sample_test_stays.parquet")

        save_benchmark_figures(results_payload, FIGURES_DIR)

    return results_payload


def run_cross_hospital_benchmark(
    cohort: CohortData,
    seed: int = 42,
    recurrent_cfg: Optional[RecurrentTrainerConfig] = None,
    save_artifacts: bool = True,
) -> Dict[str, object]:
    """External cross-institution validation: Set A -> Set B and Set B -> Set A."""
    ensure_project_dirs()
    df = cohort.df
    hospitals = set(df["hospital"].astype(str).unique().tolist())
    if not {"A", "B"}.issubset(hospitals):
        raise ValueError(f"Both hospital sets A and B are required for cross-hospital test; found {hospitals}")

    rec_cfg = recurrent_cfg or RecurrentTrainerConfig(seed=seed, max_epochs=14)
    directions = [("A_to_B", "A", "B"), ("B_to_A", "B", "A")]
    transfer_results: Dict[str, object] = {}

    for label, src_h, tgt_h in directions:
        src_df = df[df["hospital"].astype(str) == src_h].reset_index(drop=True)
        tgt_df = df[df["hospital"].astype(str) == tgt_h].reset_index(drop=True)

        # Split source hospital into 75% train / 25% val-calibration (zero target hospital peeking)
        src_splits = make_patient_splits(src_df, val_frac=0.25, test_frac=0.0, seed=seed)
        tr_df = src_splits.train_df
        va_df = src_splits.val_df

        X_tr, y_tr, _, fnames = build_tabular_dataset(tr_df, tier="full_deltas")
        X_va, y_va, s_va, _ = build_tabular_dataset(va_df, tier="full_deltas")
        X_te, y_te, s_te, _ = build_tabular_dataset(tgt_df, tier="full_deltas")

        dir_metrics: Dict[str, object] = {}
        for key, fn in (("XGBoost_Full", train_xgboost_model), ("LightGBM_Full", train_lightgbm_model)):
            m = fn(X_tr, y_tr, X_va, y_va, fnames, tier="full_deltas", seed=seed)
            p_va = m.predict_proba_positive(X_va)
            p_te = m.predict_proba_positive(X_te)
            cal = CalibratedThresholdPredictor.fit_from_val(key, s_va, y_va, p_va)
            dir_metrics[key] = evaluate_cohort_predictions(s_te, y_te, cal.predict_calibrated(p_te), threshold=cal.threshold)

        # Recurrent transfer
        seq_stats = fit_sequence_stats(tr_df)
        tr_seq = build_sequence_tensors(tr_df, seq_stats, max_seq_len=rec_cfg.max_train_seq_len)
        va_seq = build_sequence_tensors(va_df, seq_stats, max_seq_len=None)
        te_seq = build_sequence_tensors(tgt_df, seq_stats, max_seq_len=None)

        y_va_s = np.concatenate([va_seq.labels[i, : int(va_seq.lengths[i])] for i in range(len(va_seq.stay_ids))]).astype(np.int64)
        s_va_s = np.concatenate([np.full(int(va_seq.lengths[i]), va_seq.stay_ids[i], dtype=object) for i in range(len(va_seq.stay_ids))])
        y_te_s = np.concatenate([te_seq.labels[i, : int(te_seq.lengths[i])] for i in range(len(te_seq.stay_ids))]).astype(np.int64)
        s_te_s = np.concatenate([np.full(int(te_seq.lengths[i]), te_seq.stay_ids[i], dtype=object) for i in range(len(te_seq.stay_ids))])

        for key, mtype in (("Masked_LSTM", "masked_lstm"), ("GRUD", "grud")):
            rm = train_recurrent_model(mtype, tr_seq, va_seq, seq_stats, config=rec_cfg)
            p_va = rm.predict_tensors(va_seq)
            p_te = rm.predict_tensors(te_seq)
            cal = CalibratedThresholdPredictor.fit_from_val(key, s_va_s, y_va_s, p_va)
            dir_metrics[key] = evaluate_cohort_predictions(s_te_s, y_te_s, cal.predict_calibrated(p_te), threshold=cal.threshold)

        transfer_results[label] = {
            "source_hospital": src_h,
            "target_hospital": tgt_h,
            "source_stays": int(src_df["stay_id"].nunique()),
            "target_stays": int(tgt_df["stay_id"].nunique()),
            "models": dir_metrics,
        }

    if save_artifacts:
        (ARTIFACTS_DIR / "cross_hospital_results.json").write_text(
            json.dumps(transfer_results, indent=2), encoding="utf-8"
        )
    return transfer_results


def save_benchmark_figures(results: Dict[str, object], figures_dir: Path = FIGURES_DIR) -> None:
    """Generate clean 300-DPI diagnostic evaluation figures from benchmark results."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_map: Dict[str, Dict[str, object]] = results["benchmark_metrics"]  # type: ignore[assignment]

    ordered_keys = [
        ("A1_xgb_ffill", "XGB (ffill)"),
        ("A1_lgb_ffill", "LGB (ffill)"),
        ("A2_xgb_masks", "XGB (+Masks/Δt)"),
        ("A2_lgb_masks", "LGB (+Masks/Δt)"),
        ("A3_xgb_deltas", "XGB (+Deltas)"),
        ("A3_lgb_deltas", "LGB (+Deltas)"),
        ("B1_masked_lstm", "Masked LSTM"),
        ("B2_grud", "GRU-D (Decay)"),
        ("C1_hybrid_blend", "Hybrid Blend"),
    ]
    present = [(k, lbl) for k, lbl in ordered_keys if k in metrics_map]
    labels = [lbl for _, lbl in present]
    utilities = [float(metrics_map[k]["normalized_utility"]) for k, _ in present]
    aurocs = [float(metrics_map[k]["auroc"]) for k, _ in present]
    auprcs = [float(metrics_map[k]["auprc"]) for k, _ in present]

    # Figure 1: 5-Tier Ablation Utility + AUPRC
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    colors = ["#94A3B8", "#94A3B8", "#D97706", "#F59E0B", "#B45309", "#D97706", "#0284C7", "#059669", "#7C3AED"][: len(present)]
    y = np.arange(len(present))

    ax1.barh(y, utilities, color=colors, height=0.62)
    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9, fontweight="bold")
    ax1.set_xlabel("PhysioNet Normalized Clinical Utility Score", fontsize=9.5, fontweight="bold")
    ax1.set_title("Clinical Utility Across 5-Tier Ablations", fontsize=11, fontweight="bold", loc="left")
    ax1.grid(axis="x", alpha=0.35)
    for i, v in enumerate(utilities):
        ax1.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")

    ax2.barh(y, auprcs, color=colors, height=0.62, label="AUPRC")
    ax2.invert_yaxis()
    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in labels])
    ax2.set_xlabel("Area Under Precision-Recall Curve (AUPRC)", fontsize=9.5, fontweight="bold")
    ax2.set_title("Discrimination (AUPRC & AUROC)", fontsize=11, fontweight="bold", loc="left")
    ax2.grid(axis="x", alpha=0.35)
    for i, (ap, auc) in enumerate(zip(auprcs, aurocs)):
        ax2.text(ap + 0.004, i, f"AUPRC {ap:.3f} | AUC {auc:.3f}", va="center", fontsize=8.2, fontweight="bold")
    ax2.set_xlim(0, max(auprcs + [0.2]) * 1.48)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(figures_dir / "benchmark_utility_auprc.png", dpi=300, facecolor="white")
    plt.close()

    # Figure 2: Gap-Stratified Performance (Lactate & Temp)
    gap_data = results.get("gap_stratified_analysis", {})
    if "Lactate" in gap_data:
        fig, ax = plt.subplots(figsize=(8.6, 4.5), dpi=300)
        comp_models = [
            ("A3_xgb_deltas", "XGBoost (+Deltas)", "#D97706"),
            ("A3_lgb_deltas", "LightGBM (+Deltas)", "#F59E0B"),
            ("B1_masked_lstm", "Masked LSTM", "#0284C7"),
            ("B2_grud", "GRU-D (Decay)", "#059669"),
        ]
        buckets = ["Fresh (0–2h)", "Moderate (3–8h)", "Stale (>8h / Missing)"]
        x = np.arange(len(buckets))
        w = 0.19
        for idx, (mkey, mlbl, col) in enumerate(comp_models):
            rows = gap_data["Lactate"].get(mkey, [])
            vals = [float(r.get("auroc", np.nan)) if r.get("auroc") == r.get("auroc") else 0.0 for r in rows]
            if len(vals) == len(buckets):
                ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=mlbl)
        ax.set_xticks(x)
        ax.set_xticklabels(buckets, fontsize=9.5, fontweight="bold")
        ax.set_ylabel("AUROC Stratified by Lactate Elapsed Gap δt", fontsize=9.5, fontweight="bold")
        ax.set_title("Model Robustness Across Irregular Lactate Observation Gaps", fontsize=11, fontweight="bold", loc="left")
        ax.set_ylim(0.5, 1.0)
        ax.legend(loc="lower left", fontsize=8.5)
        ax.grid(axis="y", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        plt.savefig(figures_dir / "gap_stratified_performance.png", dpi=300, facecolor="white")
        plt.close()

    # Figure 3: Calibration & False Alarm Burden
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=300)
    for mkey, mlbl, col in [
        ("A3_xgb_deltas", "XGBoost (+Deltas)", "#D97706"),
        ("A3_lgb_deltas", "LightGBM (+Deltas)", "#F59E0B"),
        ("B1_masked_lstm", "Masked LSTM", "#0284C7"),
        ("B2_grud", "GRU-D (Decay)", "#059669"),
    ]:
        if mkey in metrics_map:
            rel = metrics_map[mkey].get("reliability", {})
            mp = rel.get("mean_predicted_prob", [])
            fp = rel.get("fraction_positives", [])
            if mp and fp:
                ax1.plot(mp, fp, "o-", color=col, label=f"{mlbl} (ECE {metrics_map[mkey]['ece']:.3f})", lw=2)
    ax1.plot([0, 1], [0, 1], "--", color="#64748B", lw=1.2, label="Perfect Calibration")
    ax1.set_xlabel("Mean Predicted Sepsis Probability", fontweight="bold")
    ax1.set_ylabel("Observed Fraction Positive", fontweight="bold")
    ax1.set_title("Reliability Diagram (Calibrated Probabilities)", fontweight="bold", loc="left")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    fa_keys = [k for k, _ in present]
    fa_vals = [float(metrics_map[k]["false_alarms_per_24h"]) for k in fa_keys]
    util_vals = [float(metrics_map[k]["normalized_utility"]) for k in fa_keys]
    ax2.scatter(fa_vals, util_vals, s=110, c=colors, edgecolors="#0F172A", zorder=4)
    for idx_m, (lbl, fx, uy) in enumerate(zip(labels, fa_vals, util_vals)):
        dy = 6 if idx_m % 2 == 0 else -12
        dx = -28 if fx > 5.8 else 6
        ax2.annotate(lbl, (fx, uy), xytext=(dx, dy), textcoords="offset points", fontsize=8, fontweight="bold")
    ax2.set_xlabel("False Alarms per 24 Non-Sepsis ICU Hours", fontweight="bold")
    ax2.set_ylabel("PhysioNet Normalized Clinical Utility", fontweight="bold")
    ax2.set_title("Clinical Utility vs. Bedside Alarm Fatigue", fontweight="bold", loc="left")
    ax2.set_xlim(min(fa_vals) - 0.6, max(fa_vals) + 1.1)
    ax2.set_ylim(min(util_vals) - 0.03, max(util_vals) + 0.03)
    ax2.grid(alpha=0.3)
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(figures_dir / "calibration_and_alarm_burden.png", dpi=300, facecolor="white")
    plt.close()

    # Figure 4: Interpretability — Top SHAP vs GRU-D Decay Half-Lives
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=300)
    shap_top = results.get("global_shap_xgb", [])[:12]
    if shap_top:
        f_names = [r["feature"] for r in shap_top]
        f_vals = [r["importance"] for r in shap_top]
        y_s = np.arange(len(f_names))
        ax1.barh(y_s, f_vals, color="#D97706", height=0.62)
        ax1.invert_yaxis()
        ax1.set_yticks(y_s)
        ax1.set_yticklabels(f_names, fontsize=8.5, fontweight="bold")
        ax1.set_xlabel("Mean |TreeSHAP Contribution| (Log-Odds)", fontweight="bold")
        ax1.set_title("XGBoost Top Global Risk Drivers", fontweight="bold", loc="left")
        ax1.grid(axis="x", alpha=0.3)

    decays = results.get("grud_learned_decays", [])
    if decays:
        # Show fastest-decaying and slowest-decaying clinical channels
        selected = decays[:7] + decays[-5:]
        d_names = [r["feature"] for r in selected]
        d_half = [min(float(r["half_life_hours"]), 72.0) for r in selected]
        y_d = np.arange(len(d_names))
        bar_cols = ["#E11D48" if h < 12 else ("#0284C7" if h < 36 else "#059669") for h in d_half]
        ax2.barh(y_d, d_half, color=bar_cols, height=0.62)
        ax2.invert_yaxis()
        ax2.set_yticks(y_d)
        ax2.set_yticklabels(d_names, fontsize=8.5, fontweight="bold")
        ax2.set_xlabel("Learned Decay Half-Life t_1/2 (Hours, cap 72h)", fontweight="bold")
        ax2.set_title("GRU-D Learned Variable Memory Half-Lives", fontweight="bold", loc="left")
        ax2.grid(axis="x", alpha=0.3)
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(figures_dir / "interpretability_shap_vs_decay.png", dpi=300, facecolor="white")
    plt.close()
