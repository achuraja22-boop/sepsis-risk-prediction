"""Causality, missingness mask, and elapsed time-gap (delta_t) tests."""

import numpy as np
import pandas as pd

from sepsis_icu.data.simulator import generate_synthetic_icu_cohort
from sepsis_icu.features import (
    build_sequence_tensors,
    build_tabular_dataset,
    extract_stay_tabular_features,
    fit_sequence_stats,
    get_tabular_feature_names,
)


def test_strict_causal_feature_invariance():
    """Modifying future hours t > k must NEVER alter engineered features at hour <= k."""
    df = generate_synthetic_icu_cohort(n_stays=4, seed=7)
    stay = df[df["stay_id"] == df["stay_id"].iloc[0]].sort_values("hour_idx").reset_index(drop=True)
    k = 10
    assert len(stay) > k + 5

    f_orig = extract_stay_tabular_features(stay, tier="full_deltas")

    stay_mut = stay.copy()
    stay_mut.loc[k + 1 :, "HR"] = 195.0
    stay_mut.loc[k + 1 :, "Lactate"] = 14.0
    stay_mut.loc[k + 1 :, "MAP"] = 35.0
    f_mut = extract_stay_tabular_features(stay_mut, tier="full_deltas")

    np.testing.assert_allclose(f_orig[: k + 1], f_mut[: k + 1], rtol=0, atol=0, equal_nan=True)


def test_missingness_masks_and_delta_t_semantics():
    df = generate_synthetic_icu_cohort(n_stays=2, seed=11)
    stay = df[df["stay_id"] == df["stay_id"].iloc[0]].sort_values("hour_idx").reset_index(drop=True).iloc[:6].copy()

    # Controlled observation pattern on Lactate: observed at t=1 (val=2.0), missing at t=0,2,3,4,5
    stay["Lactate"] = np.nan
    stay.loc[1, "Lactate"] = 2.0

    fnames = get_tabular_feature_names("full_deltas")
    X = extract_stay_tabular_features(stay, tier="full_deltas")

    idx_ffill = fnames.index("Lactate_ffill")
    idx_m = fnames.index("m_Lactate")
    idx_dt = fnames.index("dt_Lactate")
    idx_ever = fnames.index("ever_Lactate")

    assert np.isnan(X[0, idx_ffill])
    assert X[0, idx_m] == 0.0
    assert np.isnan(X[0, idx_dt])
    assert X[0, idx_ever] == 0.0

    assert X[1, idx_ffill] == 2.0
    assert X[1, idx_m] == 1.0
    assert X[1, idx_dt] == 0.0
    assert X[1, idx_ever] == 1.0

    assert X[4, idx_ffill] == 2.0
    assert X[4, idx_m] == 0.0
    assert X[4, idx_dt] == 3.0
    assert X[4, idx_ever] == 1.0


def test_sequence_tensor_delta_and_zero_leakage_stats():
    df = generate_synthetic_icu_cohort(n_stays=10, seed=13)
    train_df = df[df["stay_id"].isin(df["stay_id"].unique()[:6])]
    val_df = df[df["stay_id"].isin(df["stay_id"].unique()[6:])]

    stats = fit_sequence_stats(train_df)
    tensors = build_sequence_tensors(val_df, stats, max_seq_len=None)
    assert tensors.x_last.shape[0] == 4
    assert tensors.mask.shape == tensors.delta.shape == tensors.x_last.shape
    # Step t=0 always has delta == 0 under Che et al. (2018)
    assert np.all(tensors.delta[:, 0, :] == 0.0)
    # Build tabular tiers cleanly
    for tier in ("ffill_only", "ffill_masks", "full_deltas"):
        X, y, sids, fn = build_tabular_dataset(train_df, tier=tier)
        assert X.shape == (len(y), len(fn))
        assert len(sids) == len(y)
