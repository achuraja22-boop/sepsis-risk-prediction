"""Strictly causal [0..t] ICU feature engineering and GRU-D sequence tensor builder.

Guarantees zero future lookahead and zero cross-patient contamination:
- Tabular GBDT features support 3 controlled ablation tiers:
  1. `ffill_only`: causal forward-fill + demographics + ICULOS
  2. `ffill_masks`: + binary missingness flags (m_t), elapsed gaps (delta_t), order intensity
  3. `full_deltas`: + 3h/6h/12h causal rolling vital stats, physiological deltas, Shock Index & SOFA proxies
- Sequence tensor builder computes fold-specific empirical means x_tilde_d and scalers
  strictly on training stays before transforming validation/test cohorts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sepsis_icu.config import (
    CORE_VITAL_COLS,
    KEY_SEPSIS_LABS,
    LAB_COLS,
    STATIC_COLS,
    TARGET_COL,
    TIME_INDEX_COL,
    TIME_SERIES_COLS,
    VITAL_COLS,
)

TABULAR_TIERS = ("ffill_only", "ffill_masks", "full_deltas")


def _causal_ffill_1d(arr: np.ndarray) -> np.ndarray:
    """Forward-fill NaNs along a single 1D trajectory; leading NaNs stay NaN."""
    out = arr.copy()
    last = np.nan
    for t in range(len(out)):
        v = out[t]
        if not np.isnan(v):
            last = v
        elif not np.isnan(last):
            out[t] = last
    return out


def _causal_ffill_2d(mat: np.ndarray) -> np.ndarray:
    """Vectorized causal forward-fill across columns for a (T, D) stay matrix."""
    out = mat.copy()
    T, D = out.shape
    last = np.full(D, np.nan, dtype=np.float32)
    for t in range(T):
        row = out[t]
        obs = ~np.isnan(row)
        last[obs] = row[obs]
        miss_and_seen = (~obs) & (~np.isnan(last))
        row[miss_and_seen] = last[miss_and_seen]
    return out


def _causal_elapsed_gap_2d(obs_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute elapsed hours since last observation for tabular GBDT features.

    Returns:
        gap_tabular: float32 (T, D) — 0 if observed at t, k if k hours since last obs, NaN if never seen up to t.
        ever_obs: float32 (T, D) — 1 if channel has been observed at any tau <= t, else 0.
    """
    T, D = obs_mask.shape
    gap = np.full((T, D), np.nan, dtype=np.float32)
    ever = np.zeros((T, D), dtype=np.float32)
    last_t = np.full(D, -1, dtype=np.int32)
    for t in range(T):
        obs = obs_mask[t]
        last_t[obs] = t
        seen = last_t >= 0
        ever[t, seen] = 1.0
        gap[t, seen] = (t - last_t[seen]).astype(np.float32)
    return gap, ever


def _causal_rolling_stats_matrix(mat: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal trailing window [max(0, t-window+1)..t] mean, min, max, std for (T, V)."""
    T, V = mat.shape
    rmean = np.full((T, V), np.nan, dtype=np.float32)
    rmin = np.full((T, V), np.nan, dtype=np.float32)
    rmax = np.full((T, V), np.nan, dtype=np.float32)
    rstd = np.full((T, V), np.nan, dtype=np.float32)

    for t in range(T):
        w0 = max(0, t - window + 1)
        sub = mat[w0 : t + 1]
        valid_any = ~np.all(np.isnan(sub), axis=0)
        if np.any(valid_any):
            s_sub = sub[:, valid_any]
            rmean[t, valid_any] = np.nanmean(s_sub, axis=0)
            rmin[t, valid_any] = np.nanmin(s_sub, axis=0)
            rmax[t, valid_any] = np.nanmax(s_sub, axis=0)
            # ddof=0 avoids NaN when only 1 point is present
            rstd[t, valid_any] = np.nanstd(s_sub, axis=0)
    return rmean, rmin, rmax, rstd


def _causal_lag_delta(mat: np.ndarray, lag: int) -> np.ndarray:
    """Compute mat[t] - mat[t - lag] causally; NaN if t < lag or either side is NaN."""
    T, V = mat.shape
    out = np.full((T, V), np.nan, dtype=np.float32)
    if T > lag:
        out[lag:] = mat[lag:] - mat[:-lag]
    return out


def _causal_expanding_drift(mat: np.ndarray) -> np.ndarray:
    """Compute mat[t] - expanding_mean(mat[0..t]) strictly causally."""
    T, V = mat.shape
    out = np.full((T, V), np.nan, dtype=np.float32)
    sums = np.zeros(V, dtype=np.float64)
    counts = np.zeros(V, dtype=np.int32)
    for t in range(T):
        row = mat[t]
        ok = ~np.isnan(row)
        sums[ok] += row[ok]
        counts[ok] += 1
        valid = ok & (counts > 0)
        out[t, valid] = (row[valid] - (sums[valid] / counts[valid])).astype(np.float32)
    return out


def _causal_lab_change(raw_mat: np.ndarray) -> np.ndarray:
    """Difference between current lab draw and previous distinct lab draw (carried forward)."""
    T, L = raw_mat.shape
    out = np.full((T, L), np.nan, dtype=np.float32)
    prev_val = np.full(L, np.nan, dtype=np.float32)
    last_diff = np.full(L, np.nan, dtype=np.float32)
    for t in range(T):
        row = raw_mat[t]
        obs = ~np.isnan(row)
        has_prev = obs & (~np.isnan(prev_val))
        last_diff[has_prev] = row[has_prev] - prev_val[has_prev]
        prev_val[obs] = row[obs]
        out[t] = last_diff
    return out


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full_like(num, np.nan, dtype=np.float32)
    ok = (~np.isnan(num)) & (~np.isnan(den)) & (np.abs(den) > 1e-6)
    out[ok] = num[ok] / den[ok]
    return out


def get_tabular_feature_names(tier: str = "full_deltas") -> List[str]:
    """Return ordered list of engineered tabular feature names for a given ablation tier."""
    if tier not in TABULAR_TIERS:
        raise ValueError(f"Unknown tier '{tier}'. Expected one of {TABULAR_TIERS}.")

    names: List[str] = []
    # Tier 1: causal ffill + static + ICULOS
    names.extend([f"{c}_ffill" for c in TIME_SERIES_COLS])
    names.extend(STATIC_COLS)
    names.append(TIME_INDEX_COL)

    if tier == "ffill_only":
        return names

    # Tier 2: missingness flags + elapsed gap + order intensity
    names.extend([f"m_{c}" for c in TIME_SERIES_COLS])
    names.extend([f"dt_{c}" for c in TIME_SERIES_COLS])
    names.extend([f"ever_{c}" for c in KEY_SEPSIS_LABS])
    names.extend([
        "vitals_measured_t",
        "labs_measured_t",
        "labs_ordered_6h",
        "labs_ordered_12h",
        "unique_labs_ordered_cum",
    ])

    if tier == "ffill_masks":
        return names

    # Tier 3: rolling vital stats (3h, 6h, 12h), deltas, lab change, clinical ratios & SOFA proxies
    for win in (3, 6, 12):
        for stat in ("mean", "min", "max", "std"):
            names.extend([f"{c}_r{win}_{stat}" for c in CORE_VITAL_COLS])

    names.extend([f"{c}_delta_3h" for c in CORE_VITAL_COLS])
    names.extend([f"{c}_delta_6h" for c in CORE_VITAL_COLS])
    names.extend([f"{c}_drift_base" for c in CORE_VITAL_COLS])
    names.extend([f"{c}_lab_diff" for c in KEY_SEPSIS_LABS])

    names.extend([
        "shock_index",
        "mod_shock_index",
        "pulse_pressure",
        "bun_creatinine_ratio",
        "o2sat_fio2_ratio",
        "qsofa_proxy",
        "sofa_partial_proxy",
    ])
    return names


def extract_stay_tabular_features(stay_df: pd.DataFrame, tier: str = "full_deltas") -> np.ndarray:
    """Compute strictly causal feature matrix (T, F) for a single patient stay."""
    if tier not in TABULAR_TIERS:
        raise ValueError(f"Unknown tier '{tier}'. Expected one of {TABULAR_TIERS}.")

    raw_ts = stay_df[TIME_SERIES_COLS].to_numpy(dtype=np.float32, copy=True)
    T = raw_ts.shape[0]
    ffill_ts = _causal_ffill_2d(raw_ts)
    static_mat = stay_df[STATIC_COLS].to_numpy(dtype=np.float32, copy=True)
    iculos = stay_df[TIME_INDEX_COL].to_numpy(dtype=np.float32, copy=True).reshape(T, 1)

    blocks: List[np.ndarray] = [ffill_ts, static_mat, iculos]
    if tier == "ffill_only":
        return np.hstack(blocks).astype(np.float32)

    obs_mask = (~np.isnan(raw_ts)).astype(np.float32)
    gap_tab, ever_obs = _causal_elapsed_gap_2d(obs_mask > 0.5)
    key_lab_indices = [TIME_SERIES_COLS.index(c) for c in KEY_SEPSIS_LABS]

    n_vitals = len(VITAL_COLS)
    vitals_cnt = np.sum(obs_mask[:, :n_vitals], axis=1, keepdims=True)
    labs_cnt = np.sum(obs_mask[:, n_vitals:], axis=1, keepdims=True)

    # Trailing 6h and 12h lab order intensity (causal prefix sum)
    labs_flat = labs_cnt.ravel()
    csum = np.cumsum(labs_flat, dtype=np.float32)
    labs_6h = csum.copy()
    if T > 6:
        labs_6h[6:] = csum[6:] - csum[:-6]
    labs_12h = csum.copy()
    if T > 12:
        labs_12h[12:] = csum[12:] - csum[:-12]

    unique_labs_cum = np.sum(ever_obs[:, n_vitals:], axis=1, keepdims=True)

    blocks.extend([
        obs_mask,
        gap_tab,
        ever_obs[:, key_lab_indices],
        vitals_cnt,
        labs_cnt,
        labs_6h.reshape(T, 1),
        labs_12h.reshape(T, 1),
        unique_labs_cum,
    ])

    if tier == "ffill_masks":
        return np.hstack(blocks).astype(np.float32)

    # Tier 3: rolling stats, vital deltas, lab changes, clinical indices
    vital_indices = [TIME_SERIES_COLS.index(c) for c in CORE_VITAL_COLS]
    ffill_vitals = ffill_ts[:, vital_indices]

    for win in (3, 6, 12):
        rmean, rmin, rmax, rstd = _causal_rolling_stats_matrix(ffill_vitals, window=win)
        blocks.extend([rmean, rmin, rmax, rstd])

    d3 = _causal_lag_delta(ffill_vitals, lag=3)
    d6 = _causal_lag_delta(ffill_vitals, lag=6)
    drift = _causal_expanding_drift(ffill_vitals)
    lab_diff = _causal_lab_change(raw_ts[:, key_lab_indices])
    blocks.extend([d3, d6, drift, lab_diff])

    # Clinical hemodynamic & organ-dysfunction proxies
    idx = {c: i for i, c in enumerate(TIME_SERIES_COLS)}
    hr = ffill_ts[:, idx["HR"]]
    sbp = ffill_ts[:, idx["SBP"]]
    map_v = ffill_ts[:, idx["MAP"]]
    dbp = ffill_ts[:, idx["DBP"]]
    resp = ffill_ts[:, idx["Resp"]]
    o2sat = ffill_ts[:, idx["O2Sat"]]
    fio2 = ffill_ts[:, idx["FiO2"]]
    bun = ffill_ts[:, idx["BUN"]]
    creat = ffill_ts[:, idx["Creatinine"]]
    plat = ffill_ts[:, idx["Platelets"]]
    bili = ffill_ts[:, idx["Bilirubin_total"]]

    shock_idx = _safe_div(hr, sbp)
    mod_shock_idx = _safe_div(hr, map_v)
    pulse_press = sbp - dbp
    bun_creat = _safe_div(bun, creat)
    o2_fio2 = _safe_div(o2sat, np.where(np.isnan(fio2), 0.21, np.clip(fio2, 0.21, 1.0)))

    qsofa = ((np.nan_to_num(resp, nan=16.0) >= 22.0).astype(np.float32)
             + (np.nan_to_num(sbp, nan=120.0) <= 100.0).astype(np.float32))
    sofa_partial = (
        (np.nan_to_num(map_v, nan=80.0) < 70.0).astype(np.float32)
        + (np.nan_to_num(plat, nan=200.0) < 150.0).astype(np.float32)
        + (np.nan_to_num(creat, nan=0.9) >= 1.2).astype(np.float32)
        + (np.nan_to_num(bili, nan=0.8) >= 1.2).astype(np.float32)
        + (np.nan_to_num(o2_fio2, nan=450.0) < 300.0).astype(np.float32)
    )

    ratios = np.column_stack([
        shock_idx,
        mod_shock_idx,
        pulse_press,
        bun_creat,
        o2_fio2,
        qsofa,
        sofa_partial,
    ]).astype(np.float32)
    blocks.append(ratios)

    return np.hstack(blocks).astype(np.float32)


def build_tabular_dataset(
    df: pd.DataFrame,
    tier: str = "full_deltas",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Build aligned tabular (X, y, stay_ids, feature_names) from a cohort DataFrame."""
    feature_names = get_tabular_feature_names(tier)
    X_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    stay_parts: List[np.ndarray] = []

    # Group preserves contiguous stay order when sort=False
    for stay_id, grp in df.groupby("stay_id", sort=False):
        grp_sorted = grp.sort_values("hour_idx", kind="mergesort")
        X_stay = extract_stay_tabular_features(grp_sorted, tier=tier)
        y_stay = grp_sorted[TARGET_COL].to_numpy(dtype=np.int64)
        X_parts.append(X_stay)
        y_parts.append(y_stay)
        stay_parts.append(np.full(len(y_stay), str(stay_id), dtype=object))

    X = np.vstack(X_parts) if X_parts else np.empty((0, len(feature_names)), dtype=np.float32)
    y = np.concatenate(y_parts) if y_parts else np.empty((0,), dtype=np.int64)
    stay_ids = np.concatenate(stay_parts) if stay_parts else np.empty((0,), dtype=object)
    return X, y, stay_ids, feature_names


# ---------------------------------------------------------------------------
# Sequence Tensor Preparation for GRU-D & Masked LSTM (Zero-Leakage)
# ---------------------------------------------------------------------------

@dataclass
class SequenceNormalizationStats:
    """Training-fold-only empirical statistics for GRU-D / Masked LSTM preprocessing."""

    ts_mean: np.ndarray        # (D_ts,) empirical mean x_tilde_d in original scale
    ts_std: np.ndarray         # (D_ts,) empirical std
    static_mean: np.ndarray    # (D_static + 1,) mean for static + ICULOS
    static_std: np.ndarray     # (D_static + 1,) std for static + ICULOS
    ts_cols: List[str]
    static_cols: List[str]


@dataclass
class SequenceCohortTensors:
    """Padded 3D tensors ready for GRU-D & Masked LSTM training/inference."""

    x_last: np.ndarray         # (N, T_max, D_ts) standardized last observed value (emp mean 0 before first obs)
    x_ffill: np.ndarray        # (N, T_max, D_ts) standardized causal forward-fill (identical to x_last when emp mean=0)
    mask: np.ndarray           # (N, T_max, D_ts) 1.0 if observed at t else 0.0
    delta: np.ndarray          # (N, T_max, D_ts) Che et al. (2018) elapsed time gap in hours
    static_seq: np.ndarray     # (N, T_max, D_static + 1 + 2) standardized static + ICULOS + missing flags
    labels: np.ndarray         # (N, T_max) float32 labels
    valid_mask: np.ndarray     # (N, T_max) 1.0 for real ICU hours, 0.0 for padding
    lengths: np.ndarray        # (N,) int64 actual stay lengths
    stay_ids: List[str]
    empirical_mean_norm: np.ndarray  # (D_ts,) zeros after z-scoring around training mean


def fit_sequence_stats(train_df: pd.DataFrame) -> SequenceNormalizationStats:
    """Compute empirical feature means and standard deviations strictly on training stays."""
    ts_vals = train_df[TIME_SERIES_COLS].to_numpy(dtype=np.float64)
    ts_mean = np.zeros(ts_vals.shape[1], dtype=np.float64)
    ts_std = np.ones(ts_vals.shape[1], dtype=np.float64)
    for j in range(ts_vals.shape[1]):
        col = ts_vals[:, j]
        valid = col[~np.isnan(col)]
        if len(valid) > 0:
            ts_mean[j] = float(np.mean(valid))
            sd = float(np.std(valid))
            ts_std[j] = sd if sd >= 1e-5 else 1.0

    st_cols = STATIC_COLS + [TIME_INDEX_COL]
    st_vals = train_df[st_cols].to_numpy(dtype=np.float64)
    st_mean = np.zeros(st_vals.shape[1], dtype=np.float64)
    st_std = np.ones(st_vals.shape[1], dtype=np.float64)
    for j in range(st_vals.shape[1]):
        col = st_vals[:, j]
        valid = col[~np.isnan(col)]
        if len(valid) > 0:
            st_mean[j] = float(np.mean(valid))
            sd = float(np.std(valid))
            st_std[j] = sd if sd >= 1e-5 else 1.0

    return SequenceNormalizationStats(
        ts_mean=ts_mean.astype(np.float32),
        ts_std=ts_std.astype(np.float32),
        static_mean=st_mean.astype(np.float32),
        static_std=st_std.astype(np.float32),
        ts_cols=list(TIME_SERIES_COLS),
        static_cols=st_cols,
    )


def build_sequence_tensors(
    df: pd.DataFrame,
    stats: SequenceNormalizationStats,
    max_seq_len: Optional[int] = None,
) -> SequenceCohortTensors:
    """Convert an ICU cohort DataFrame into padded causal tensors for GRU-D and Masked LSTM.

    For stays longer than `max_seq_len`, the most recent `max_seq_len` hours are kept during
    training/batched evaluation unless `max_seq_len` is None (full trajectory, used at inference).
    """
    grouped: List[Tuple[str, pd.DataFrame]] = []
    for sid, grp in df.groupby("stay_id", sort=False):
        g = grp.sort_values("hour_idx", kind="mergesort")
        if max_seq_len is not None and len(g) > max_seq_len:
            g = g.iloc[-max_seq_len:]
        grouped.append((str(sid), g))

    N = len(grouped)
    D_ts = len(TIME_SERIES_COLS)
    D_st = len(stats.static_cols) + 2  # + missing flags for Unit1, Unit2
    T_max = max((len(g) for _, g in grouped), default=1)

    x_last = np.zeros((N, T_max, D_ts), dtype=np.float32)
    mask = np.zeros((N, T_max, D_ts), dtype=np.float32)
    delta = np.zeros((N, T_max, D_ts), dtype=np.float32)
    static_seq = np.zeros((N, T_max, D_st), dtype=np.float32)
    labels = np.zeros((N, T_max), dtype=np.float32)
    valid_mask = np.zeros((N, T_max), dtype=np.float32)
    lengths = np.zeros(N, dtype=np.int64)
    stay_ids: List[str] = []

    for i, (sid, g) in enumerate(grouped):
        stay_ids.append(sid)
        T = len(g)
        lengths[i] = T
        valid_mask[i, :T] = 1.0
        labels[i, :T] = g[TARGET_COL].to_numpy(dtype=np.float32)

        raw = g[TIME_SERIES_COLS].to_numpy(dtype=np.float32)
        obs = (~np.isnan(raw))
        # Z-score around training fold empirical mean -> empirical mean becomes 0.0
        normed = (raw - stats.ts_mean[None, :]) / stats.ts_std[None, :]
        normed = np.where(obs, normed, 0.0)

        # Causal last-observed tracking + Che et al. (2018) elapsed time gap delta_t
        last_val = np.zeros(D_ts, dtype=np.float32)  # 0.0 == normalized empirical mean
        d_prev = np.zeros(D_ts, dtype=np.float32)
        for t in range(T):
            m_t = obs[t]
            mask[i, t] = m_t.astype(np.float32)
            if t == 0:
                d_t = np.zeros(D_ts, dtype=np.float32)
            else:
                m_prev = obs[t - 1]
                d_t = np.where(m_prev, 1.0, 1.0 + d_prev)
            delta[i, t] = d_t
            d_prev = d_t

            last_val = np.where(m_t, normed[t], last_val)
            x_last[i, t] = last_val

        # Static + ICULOS features (impute missing static with training mean -> 0.0, keep Unit missing flags)
        st_raw = g[stats.static_cols].to_numpy(dtype=np.float32)
        st_norm = (st_raw - stats.static_mean[None, :]) / stats.static_std[None, :]
        st_norm = np.where(np.isnan(st_norm), 0.0, st_norm)
        u1_miss = np.isnan(g["Unit1"].to_numpy(dtype=np.float32)).astype(np.float32).reshape(T, 1)
        u2_miss = np.isnan(g["Unit2"].to_numpy(dtype=np.float32)).astype(np.float32).reshape(T, 1)
        static_seq[i, :T] = np.hstack([st_norm, u1_miss, u2_miss])

    return SequenceCohortTensors(
        x_last=x_last,
        x_ffill=x_last.copy(),
        mask=mask,
        delta=delta,
        static_seq=static_seq,
        labels=labels,
        valid_mask=valid_mask,
        lengths=lengths,
        stay_ids=stay_ids,
        empirical_mean_norm=np.zeros(D_ts, dtype=np.float32),
    )
