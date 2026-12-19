"""Official PhysioNet / CinC 2019 Clinical Utility Score & ICU Evaluation Suite."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from sepsis_icu.config import UTILITY_PARAMS


def compute_prediction_utility(
    labels: np.ndarray,
    predictions: np.ndarray,
    dt_early: float = UTILITY_PARAMS["dt_early"],
    dt_optimal: float = UTILITY_PARAMS["dt_optimal"],
    dt_late: float = UTILITY_PARAMS["dt_late"],
    max_u_tp: float = UTILITY_PARAMS["max_u_tp"],
    min_u_fn: float = UTILITY_PARAMS["min_u_fn"],
    u_fp: float = UTILITY_PARAMS["u_fp"],
    u_tn: float = UTILITY_PARAMS["u_tn"],
) -> np.ndarray:
    """Compute hourly utility score u(t) for a single ICU patient stay.

    Implements the official PhysioNet / CinC Challenge 2019 specification:
    - In PhysioNet 2019, `labels` transitions from 0 -> 1 at `t_sepsis - 6`
      (i.e. `t_sepsis + dt_optimal`).
    - True positive predictions inside [t_sepsis - 12, t_sepsis + 3] receive
      a piecewise linear positive reward peaking at +1.0 at t_sepsis - 6.
    - False negatives inside [t_sepsis - 6, t_sepsis + 3] incur an increasing
      negative penalty reaching -2.0 at t_sepsis + 3.
    - False positives on non-septic stays (or >12h before sepsis) incur -0.05/hr.
    """
    labels = np.asarray(labels, dtype=np.int64).ravel()
    predictions = np.asarray(predictions, dtype=np.int64).ravel()
    if labels.shape[0] != predictions.shape[0]:
        raise ValueError("labels and predictions must have identical length.")

    n = labels.shape[0]
    if np.any(labels == 1):
        is_septic = True
        t_sepsis = float(np.argmax(labels == 1)) - dt_optimal
    else:
        is_septic = False
        t_sepsis = float("inf")

    m_1 = float(max_u_tp) / float(dt_optimal - dt_early)
    b_1 = -m_1 * dt_early
    m_2 = float(-max_u_tp) / float(dt_late - dt_optimal)
    b_2 = -m_2 * dt_late
    m_3 = float(min_u_fn) / float(dt_late - dt_optimal)
    b_3 = -m_3 * dt_optimal

    u = np.zeros(n, dtype=np.float64)
    for t in range(n):
        if t <= t_sepsis + dt_late:
            if is_septic and predictions[t] == 1:
                if t <= t_sepsis + dt_optimal:
                    u[t] = max(m_1 * (t - t_sepsis) + b_1, u_fp)
                else:
                    u[t] = m_2 * (t - t_sepsis) + b_2
            elif is_septic and predictions[t] == 0:
                if t >= t_sepsis + dt_optimal:
                    u[t] = max(m_3 * (t - t_sepsis) + b_3, min_u_fn)
                else:
                    u[t] = 0.0
            elif not is_septic and predictions[t] == 1:
                u[t] = u_fp
            else:
                u[t] = u_tn
    return u


def compute_normalized_utility(
    stay_labels: Sequence[np.ndarray],
    stay_predictions: Sequence[np.ndarray],
) -> Dict[str, float]:
    """Compute cohort-level PhysioNet Normalized Clinical Utility Score."""
    if len(stay_labels) != len(stay_predictions):
        raise ValueError("stay_labels and stay_predictions lengths differ.")
    if len(stay_labels) == 0:
        return {"normalized_utility": 0.0, "observed_utility": 0.0, "inaction_utility": 0.0, "best_utility": 0.0}

    dt_early = UTILITY_PARAMS["dt_early"]
    dt_optimal = UTILITY_PARAMS["dt_optimal"]
    dt_late = UTILITY_PARAMS["dt_late"]

    observed_total = 0.0
    inaction_total = 0.0
    best_total = 0.0

    for labels, preds in zip(stay_labels, stay_predictions):
        labels_arr = np.asarray(labels, dtype=np.int64)
        preds_arr = np.asarray(preds, dtype=np.int64)
        n = labels_arr.shape[0]

        observed_total += float(np.sum(compute_prediction_utility(labels_arr, preds_arr)))
        inaction_total += float(np.sum(compute_prediction_utility(labels_arr, np.zeros(n, dtype=np.int64))))

        best_preds = np.zeros(n, dtype=np.int64)
        if np.any(labels_arr == 1):
            t_sepsis = float(np.argmax(labels_arr == 1)) - dt_optimal
            t_start = max(0, int(np.ceil(t_sepsis + dt_early)))
            t_end = min(n - 1, int(np.floor(t_sepsis + dt_late)))
            if t_start <= t_end:
                best_preds[t_start : t_end + 1] = 1
        best_total += float(np.sum(compute_prediction_utility(labels_arr, best_preds)))

    denom = best_total - inaction_total
    norm_u = (observed_total - inaction_total) / denom if abs(denom) > 1e-12 else 0.0
    return {
        "normalized_utility": float(norm_u),
        "observed_utility": float(observed_total),
        "inaction_utility": float(inaction_total),
        "best_utility": float(best_total),
    }


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Tuple[float, Dict[str, List[float]]]:
    """Compute Expected Calibration Error (ECE) and reliability curve points."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    mean_pred: List[float] = []
    frac_pos: List[float] = []
    bin_counts: List[int] = []
    n = max(len(y_true), 1)

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        bin_counts.append(cnt)
        if cnt > 0:
            p_bar = float(np.mean(y_prob[mask]))
            y_bar = float(np.mean(y_true[mask]))
            ece += (cnt / n) * abs(y_bar - p_bar)
            mean_pred.append(p_bar)
            frac_pos.append(y_bar)
    return float(ece), {
        "mean_predicted_prob": mean_pred,
        "fraction_positives": frac_pos,
        "bin_counts": bin_counts,
    }


def group_by_stay(
    stay_ids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Split flat hour-level arrays into per-stay sequences (preserving order within stays)."""
    # Assumes rows for each stay_id are contiguous (guaranteed by our pipeline)
    stay_ids = np.asarray(stay_ids)
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    if len(stay_ids) == 0:
        return [], []

    change_idx = np.flatnonzero(stay_ids[1:] != stay_ids[:-1]) + 1
    splits = np.split(np.arange(len(stay_ids)), change_idx)
    labels_list = [y_true[idx] for idx in splits]
    probs_list = [y_prob[idx] for idx in splits]
    return labels_list, probs_list


def optimize_utility_threshold(
    stay_labels: Sequence[np.ndarray],
    stay_probs: Sequence[np.ndarray],
    grid: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Sweep probability thresholds on a tuning split to maximize Normalized Clinical Utility."""
    if grid is None:
        grid = np.unique(
            np.concatenate([
                np.linspace(0.01, 0.25, 61),
                np.linspace(0.26, 0.70, 23),
            ])
        )

    if len(stay_labels) == 0:
        return 0.5, 0.0

    # Precompute hourly utility if predicted 1 vs 0 for each stay (50x speedup)
    dt_early = UTILITY_PARAMS["dt_early"]
    dt_optimal = UTILITY_PARAMS["dt_optimal"]
    dt_late = UTILITY_PARAMS["dt_late"]

    u1_parts: List[np.ndarray] = []
    u0_parts: List[np.ndarray] = []
    probs_parts: List[np.ndarray] = []
    inaction_total = 0.0
    best_total = 0.0

    for labels, probs in zip(stay_labels, stay_probs):
        lbl = np.asarray(labels, dtype=np.int64)
        prb = np.asarray(probs, dtype=np.float64)
        n = lbl.shape[0]
        u1 = compute_prediction_utility(lbl, np.ones(n, dtype=np.int64))
        u0 = compute_prediction_utility(lbl, np.zeros(n, dtype=np.int64))
        u1_parts.append(u1)
        u0_parts.append(u0)
        probs_parts.append(prb)
        inaction_total += float(np.sum(u0))

        best_p = np.zeros(n, dtype=np.int64)
        if np.any(lbl == 1):
            t_sepsis = float(np.argmax(lbl == 1)) - dt_optimal
            t0 = max(0, int(np.ceil(t_sepsis + dt_early)))
            t1 = min(n - 1, int(np.floor(t_sepsis + dt_late)))
            if t0 <= t1:
                best_p[t0 : t1 + 1] = 1
        best_total += float(np.sum(np.where(best_p == 1, u1, u0)))

    u1_all = np.concatenate(u1_parts)
    u0_all = np.concatenate(u0_parts)
    p_all = np.concatenate(probs_parts)
    denom = best_total - inaction_total

    best_thr = 0.5
    best_u = -1e9
    for thr in grid:
        obs_u = float(np.sum(np.where(p_all >= thr, u1_all, u0_all)))
        norm_u = (obs_u - inaction_total) / denom if abs(denom) > 1e-12 else 0.0
        if norm_u > best_u:
            best_u = norm_u
            best_thr = float(thr)
    return best_thr, float(best_u)


def evaluate_cohort_predictions(
    stay_ids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Compute full PhysioNet Utility, discrimination, lead-time, alarm-burden, and calibration metrics."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)

    stay_labels, stay_probs = group_by_stay(stay_ids, y_true_arr, y_prob_arr)
    stay_preds = [(p >= threshold).astype(np.int64) for p in stay_probs]

    util = compute_normalized_utility(stay_labels, stay_preds)

    # Frame-level metrics (guarded for degenerate single-class edge cases)
    if len(np.unique(y_true_arr)) > 1:
        auroc = float(roc_auc_score(y_true_arr, y_prob_arr))
        auprc = float(average_precision_score(y_true_arr, y_prob_arr))
    else:
        auroc = float("nan")
        auprc = float("nan")

    brier = float(brier_score_loss(y_true_arr, y_prob_arr))
    ece, reliability = compute_ece(y_true_arr, y_prob_arr, n_bins=10)

    # Patient-level early detection & false-alarm burden
    dt_early = UTILITY_PARAMS["dt_early"]
    dt_optimal = UTILITY_PARAMS["dt_optimal"]
    dt_late = UTILITY_PARAMS["dt_late"]

    tp_patients = 0
    fn_patients = 0
    fp_patients = 0
    tn_patients = 0
    lead_times_before_onset: List[float] = []
    false_alarm_hours = 0
    non_sepsis_hours = 0

    for lbl, prd in zip(stay_labels, stay_preds):
        if np.any(lbl == 1):
            t_sepsis = float(np.argmax(lbl == 1)) - dt_optimal  # clinical recognition hour
            win_start = max(0, int(np.ceil(t_sepsis + dt_early)))
            win_end = min(len(lbl) - 1, int(np.floor(t_sepsis + dt_late)))
            # Did an alert fire in the actionable window [t_sepsis-12, t_sepsis+3]?
            alert_idx = np.flatnonzero(prd[: win_end + 1] == 1)
            in_window = alert_idx[alert_idx >= win_start]
            if len(in_window) > 0:
                tp_patients += 1
                first_alert = float(in_window[0])
                lead_times_before_onset.append(t_sepsis - first_alert)
            else:
                fn_patients += 1
            # Very early pre-window alerts count toward alarm burden
            if win_start > 0:
                false_alarm_hours += int(np.sum(prd[:win_start] == 1))
                non_sepsis_hours += win_start
        else:
            non_sepsis_hours += len(lbl)
            fa = int(np.sum(prd == 1))
            false_alarm_hours += fa
            if fa > 0:
                fp_patients += 1
            else:
                tn_patients += 1

    patient_sens = tp_patients / max(tp_patients + fn_patients, 1)
    patient_spec = tn_patients / max(tn_patients + fp_patients, 1)
    patient_ppv = tp_patients / max(tp_patients + fp_patients, 1)
    false_alarms_per_24h = (false_alarm_hours / max(non_sepsis_hours, 1)) * 24.0
    median_lead_h = float(np.median(lead_times_before_onset)) if lead_times_before_onset else 0.0
    iqr_lead_h = (
        float(np.percentile(lead_times_before_onset, 75) - np.percentile(lead_times_before_onset, 25))
        if len(lead_times_before_onset) >= 2
        else 0.0
    )

    # Hour-level sensitivity/specificity at threshold
    y_pred_flat = (y_prob_arr >= threshold).astype(np.int64)
    pos_mask = y_true_arr == 1
    neg_mask = y_true_arr == 0
    hour_recall = float(np.mean(y_pred_flat[pos_mask] == 1)) if np.any(pos_mask) else 0.0
    hour_spec = float(np.mean(y_pred_flat[neg_mask] == 0)) if np.any(neg_mask) else 0.0

    # Oracle sensitivity-matched false alarm burden (at 80% patient sensitivity)
    fa_at_80_sens, lead_at_80_sens = _metrics_at_target_sensitivity(stay_labels, stay_probs, target_sens=0.80)

    return {
        "threshold": float(threshold),
        "normalized_utility": util["normalized_utility"],
        "observed_utility": util["observed_utility"],
        "inaction_utility": util["inaction_utility"],
        "best_utility": util["best_utility"],
        "auroc": auroc,
        "auprc": auprc,
        "brier_score": brier,
        "ece": ece,
        "hour_sensitivity": hour_recall,
        "hour_specificity": hour_spec,
        "patient_sensitivity": float(patient_sens),
        "patient_specificity": float(patient_spec),
        "patient_ppv": float(patient_ppv),
        "median_lead_time_h": median_lead_h,
        "iqr_lead_time_h": iqr_lead_h,
        "false_alarms_per_24h": float(false_alarms_per_24h),
        "fa_per_24h_at_80_sens": float(fa_at_80_sens),
        "median_lead_h_at_80_sens": float(lead_at_80_sens),
        "n_stays": len(stay_labels),
        "n_sepsis_stays": tp_patients + fn_patients,
        "n_hours": int(len(y_true_arr)),
        "reliability": reliability,
    }


def _metrics_at_target_sensitivity(
    stay_labels: Sequence[np.ndarray],
    stay_probs: Sequence[np.ndarray],
    target_sens: float = 0.80,
) -> Tuple[float, float]:
    """Find operating threshold achieving >= target patient sensitivity with lowest alarm burden."""
    dt_early = UTILITY_PARAMS["dt_early"]
    dt_optimal = UTILITY_PARAMS["dt_optimal"]
    dt_late = UTILITY_PARAMS["dt_late"]

    septic_peak_probs: List[float] = []
    for lbl, prb in zip(stay_labels, stay_probs):
        if np.any(lbl == 1):
            t_sepsis = float(np.argmax(lbl == 1)) - dt_optimal
            w0 = max(0, int(np.ceil(t_sepsis + dt_early)))
            w1 = min(len(lbl) - 1, int(np.floor(t_sepsis + dt_late)))
            septic_peak_probs.append(float(np.max(prb[w0 : w1 + 1])))

    if not septic_peak_probs:
        return 0.0, 0.0

    # Threshold at (1 - target_sens) quantile of septic patient peak window scores
    thr = float(np.quantile(septic_peak_probs, max(0.0, 1.0 - target_sens)))
    fa_hours = 0
    neg_hours = 0
    leads: List[float] = []
    for lbl, prb in zip(stay_labels, stay_probs):
        prd = (prb >= thr).astype(np.int64)
        if np.any(lbl == 1):
            t_sepsis = float(np.argmax(lbl == 1)) - dt_optimal
            w0 = max(0, int(np.ceil(t_sepsis + dt_early)))
            w1 = min(len(lbl) - 1, int(np.floor(t_sepsis + dt_late)))
            hits = np.flatnonzero(prd[w0 : w1 + 1] == 1) + w0
            if len(hits) > 0:
                leads.append(t_sepsis - float(hits[0]))
            if w0 > 0:
                fa_hours += int(np.sum(prd[:w0] == 1))
                neg_hours += w0
        else:
            fa_hours += int(np.sum(prd == 1))
            neg_hours += len(lbl)
    return (fa_hours / max(neg_hours, 1)) * 24.0, (float(np.median(leads)) if leads else 0.0)


def evaluate_by_observation_gap(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    gap_hours: np.ndarray,
    threshold: float,
    bins: Sequence[Tuple[str, float, float]] = (
        ("Fresh (0–2h)", 0.0, 2.0),
        ("Moderate (3–8h)", 3.0, 8.0),
        ("Stale (>8h / Missing)", 9.0, 1e9),
    ),
) -> List[Dict[str, object]]:
    """Stratify AUROC, AUPRC, and Brier score across elapsed measurement-gap buckets."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    gap_hours = np.asarray(gap_hours, dtype=np.float64)

    rows: List[Dict[str, object]] = []
    for label, lo, hi in bins:
        mask = (gap_hours >= lo) & (gap_hours <= hi)
        n_rows = int(np.sum(mask))
        if n_rows < 20 or len(np.unique(y_true[mask])) < 2:
            rows.append({
                "gap_bucket": label,
                "n_hours": n_rows,
                "pos_rate": float(np.mean(y_true[mask])) if n_rows > 0 else 0.0,
                "auroc": float("nan"),
                "auprc": float("nan"),
                "brier_score": float("nan"),
            })
            continue
        yt = y_true[mask]
        yp = y_prob[mask]
        rows.append({
            "gap_bucket": label,
            "n_hours": n_rows,
            "pos_rate": float(np.mean(yt)),
            "auroc": float(roc_auc_score(yt, yp)),
            "auprc": float(average_precision_score(yt, yp)),
            "brier_score": float(brier_score_loss(yt, yp)),
            "recall_at_thr": float(np.mean((yp >= threshold)[yt == 1])) if np.any(yt == 1) else 0.0,
        })
    return rows
