"""End-to-end pipeline integration & FastAPI TestClient verification (isolated in tmp_path)."""

from fastapi.testclient import TestClient

import sepsis_icu.api as api_mod
import sepsis_icu.config as cfg_mod
import sepsis_icu.experiment as exp_mod
import sepsis_icu.inference as inf_mod
from sepsis_icu.data.loader import CohortData
from sepsis_icu.data.simulator import generate_synthetic_icu_cohort
from sepsis_icu.models.recurrent import RecurrentTrainerConfig


def test_end_to_end_benchmark_and_scoring(tmp_path, monkeypatch):
    art_dir = tmp_path / "artifacts"
    mod_dir = art_dir / "models"
    fig_dir = art_dir / "figures"
    for d in (art_dir, mod_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Isolate all artifact paths so tests never overwrite trained PhysioNet artifacts
    for mod in (cfg_mod, exp_mod, inf_mod, api_mod):
        if hasattr(mod, "ARTIFACTS_DIR"):
            monkeypatch.setattr(mod, "ARTIFACTS_DIR", art_dir)
        if hasattr(mod, "MODELS_DIR"):
            monkeypatch.setattr(mod, "MODELS_DIR", mod_dir)
        if hasattr(mod, "FIGURES_DIR"):
            monkeypatch.setattr(mod, "FIGURES_DIR", fig_dir)

    api_mod.get_engine.cache_clear()

    df = generate_synthetic_icu_cohort(n_stays=50, sepsis_rate=0.22, seed=55)
    cohort = CohortData(df=df, source_name="test_synthetic")
    cfg = RecurrentTrainerConfig(hidden_dim=16, max_epochs=2, batch_size=16, seed=55)

    res = exp_mod.run_benchmark_suite(cohort, seed=55, recurrent_cfg=cfg, run_cv=False, save_artifacts=True)
    assert "A1_xgb_ffill" in res["benchmark_metrics"]
    assert "A3_xgb_deltas" in res["benchmark_metrics"]
    assert "A3_lgb_deltas" in res["benchmark_metrics"]
    assert "B1_masked_lstm" in res["benchmark_metrics"]
    assert "B2_grud" in res["benchmark_metrics"]
    assert "C1_hybrid_blend" in res["benchmark_metrics"]

    cross = exp_mod.run_cross_hospital_benchmark(cohort, seed=55, recurrent_cfg=cfg, save_artifacts=True)
    assert "A_to_B" in cross and "B_to_A" in cross

    engine = inf_mod.SepsisScoringEngine(mod_dir / "sepsis_models_bundle.joblib")
    sample_stay = df[df["stay_id"] == df["stay_id"].iloc[0]].copy()
    scored = engine.score_stay(sample_stay)
    assert scored["stay_hours"] == len(sample_stay)
    assert len(scored["trajectories"]["B2_grud"]) == len(sample_stay)

    client = TestClient(api_mod.app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["bundle_ready"] is True

    r_bench = client.get("/benchmark")
    assert r_bench.status_code == 200

    r_pred = client.post(
        "/predict/stay",
        json={
            "stay_id": "test_live",
            "hospital": "A",
            "records": [
                {"HR": 82, "MAP": 84, "SBP": 122, "Resp": 16, "O2Sat": 98, "Age": 64},
                {"HR": 98, "MAP": 72, "SBP": 106, "Resp": 21, "O2Sat": 95, "Temp": 38.2},
                {"HR": 114, "MAP": 62, "SBP": 92, "Resp": 24, "O2Sat": 93, "Lactate": 3.1, "WBC": 16.4},
            ],
        },
    )
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["stay_hours"] == 3
    assert "B2_grud" in body["trajectories"]
    assert len(body["shap_drivers_at_focus"]) > 0
    api_mod.get_engine.cache_clear()
