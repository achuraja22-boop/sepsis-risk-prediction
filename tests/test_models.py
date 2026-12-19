"""Model math & training tests for GRU-D decay, Masked LSTM, XGBoost, and LightGBM."""

import numpy as np
import torch

from sepsis_icu.data.simulator import generate_synthetic_icu_cohort
from sepsis_icu.features import build_sequence_tensors, build_tabular_dataset, fit_sequence_stats
from sepsis_icu.models.recurrent import GRUDCell, RecurrentTrainerConfig, train_recurrent_model
from sepsis_icu.models.trees import explain_tabular_row_shap, train_lightgbm_model, train_xgboost_model


def test_grud_decay_limits():
    """As gap delta -> infinity, decayed input x_hat blends strictly toward empirical mean (0.0)."""
    cell = GRUDCell(input_dim=4, static_dim=2, hidden_dim=8)
    with torch.no_grad():
        cell.w_gamma_x.fill_(0.5)
        cell.b_gamma_x.zero_()

    delta_small = torch.zeros(1, 1, 4)
    delta_large = torch.full((1, 1, 4), 100.0)
    g_small = cell.compute_input_decay(delta_small)
    g_large = cell.compute_input_decay(delta_large)

    assert torch.allclose(g_small, torch.ones_like(g_small))
    assert torch.all(g_large < 1e-6)


def test_tree_and_recurrent_models_train_and_explain():
    df = generate_synthetic_icu_cohort(n_stays=40, sepsis_rate=0.25, seed=21)
    stays = df["stay_id"].unique()
    tr_df = df[df["stay_id"].isin(stays[:28])].reset_index(drop=True)
    va_df = df[df["stay_id"].isin(stays[28:])].reset_index(drop=True)

    X_tr, y_tr, _, fnames = build_tabular_dataset(tr_df, tier="full_deltas")
    X_va, y_va, _, _ = build_tabular_dataset(va_df, tier="full_deltas")

    xgb_m = train_xgboost_model(X_tr, y_tr, X_va, y_va, fnames, n_estimators=30)
    lgb_m = train_lightgbm_model(X_tr, y_tr, X_va, y_va, fnames, n_estimators=30)

    p_xgb = xgb_m.predict_proba_positive(X_va)
    p_lgb = lgb_m.predict_proba_positive(X_va)
    assert p_xgb.shape == (len(y_va),)
    assert p_lgb.shape == (len(y_va),)
    assert np.all((p_xgb > 0.0) & (p_xgb < 1.0))

    shap_drivers = explain_tabular_row_shap(xgb_m, X_va[0], top_k=5)
    assert len(shap_drivers) == 5

    stats = fit_sequence_stats(tr_df)
    tr_seq = build_sequence_tensors(tr_df, stats, max_seq_len=60)
    va_seq = build_sequence_tensors(va_df, stats, max_seq_len=None)
    cfg = RecurrentTrainerConfig(hidden_dim=16, max_epochs=2, batch_size=8, seed=21)

    grud_m = train_recurrent_model("grud", tr_seq, va_seq, stats, config=cfg)
    lstm_m = train_recurrent_model("masked_lstm", tr_seq, va_seq, stats, config=cfg)
    p_grud = grud_m.predict_tensors(va_seq)
    p_lstm = lstm_m.predict_tensors(va_seq)
    assert p_grud.shape == (len(y_va),)
    assert p_lstm.shape == (len(y_va),)
    assert len(grud_m.get_learned_decay_rates()) == len(stats.ts_cols)
