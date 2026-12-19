"""FastAPI clinical inference microservice for Early Sepsis Risk Prediction."""

from __future__ import annotations

import json
import time
from functools import lru_cache
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from sepsis_icu.config import ALL_FEATURE_COLS, ARTIFACTS_DIR, MODELS_DIR
from sepsis_icu.inference import SepsisScoringEngine

app = FastAPI(
    title="ICU Early Sepsis Risk Prediction API",
    description=(
        "Causal hourly Sepsis-3 early warning service comparing missingness-aware "
        "XGBoost/LightGBM against GRU-D exponential decay & Masked LSTM (6h pre-onset)."
    ),
    version="0.1.0",
)


class HourlyClinicalRecord(BaseModel):
    """Single hourly bedside observation vector (sparse fields default to None/NaN)."""

    HR: Optional[float] = None
    O2Sat: Optional[float] = None
    Temp: Optional[float] = None
    SBP: Optional[float] = None
    MAP: Optional[float] = None
    DBP: Optional[float] = None
    Resp: Optional[float] = None
    EtCO2: Optional[float] = None
    BaseExcess: Optional[float] = None
    HCO3: Optional[float] = None
    FiO2: Optional[float] = None
    pH: Optional[float] = None
    PaCO2: Optional[float] = None
    SaO2: Optional[float] = None
    AST: Optional[float] = None
    BUN: Optional[float] = None
    Alkalinephos: Optional[float] = None
    Calcium: Optional[float] = None
    Chloride: Optional[float] = None
    Creatinine: Optional[float] = None
    Bilirubin_direct: Optional[float] = None
    Glucose: Optional[float] = None
    Lactate: Optional[float] = None
    Magnesium: Optional[float] = None
    Phosphate: Optional[float] = None
    Potassium: Optional[float] = None
    Bilirubin_total: Optional[float] = None
    TroponinI: Optional[float] = None
    Hct: Optional[float] = None
    Hgb: Optional[float] = None
    PTT: Optional[float] = None
    WBC: Optional[float] = None
    Fibrinogen: Optional[float] = None
    Platelets: Optional[float] = None
    Age: Optional[float] = 65.0
    Gender: Optional[float] = 1.0
    Unit1: Optional[float] = 1.0
    Unit2: Optional[float] = 0.0
    HospAdmTime: Optional[float] = -10.0
    ICULOS: Optional[float] = None


class StayPredictionRequest(BaseModel):
    stay_id: str = Field(default="ICU_STAY_001")
    hospital: str = Field(default="A")
    focus_hour_idx: Optional[int] = Field(default=None, description="Hour index to explain; defaults to latest hour")
    records: List[HourlyClinicalRecord] = Field(..., min_length=1)


@lru_cache(maxsize=1)
def get_engine() -> SepsisScoringEngine:
    bundle_path = MODELS_DIR / "sepsis_models_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle missing at {bundle_path}")
    return SepsisScoringEngine(bundle_path)


@app.get("/health")
def health() -> Dict[str, Any]:
    bundle_exists = (MODELS_DIR / "sepsis_models_bundle.joblib").exists()
    return {
        "status": "ok" if bundle_exists else "models_not_trained",
        "bundle_ready": bundle_exists,
        "feature_count": len(ALL_FEATURE_COLS),
    }


@app.get("/benchmark")
def get_benchmark_summary() -> Dict[str, Any]:
    bench_path = ARTIFACTS_DIR / "benchmark_results.json"
    if not bench_path.exists():
        raise HTTPException(status_code=404, detail="Benchmark artifacts not found. Run `sepsis-icu train`.")
    return json.loads(bench_path.read_text(encoding="utf-8"))


@app.get("/cross-hospital")
def get_cross_hospital_summary() -> Dict[str, Any]:
    path = ARTIFACTS_DIR / "cross_hospital_results.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Cross-hospital artifacts not found. Run `sepsis-icu cross-hospital`.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/predict/stay")
def predict_stay(payload: StayPredictionRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        engine = get_engine()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    rows = [rec.model_dump() for rec in payload.records]
    df = pd.DataFrame(rows)
    df["stay_id"] = payload.stay_id
    df["hospital"] = payload.hospital
    df["hour_idx"] = list(range(len(df)))
    if "ICULOS" not in df.columns or df["ICULOS"].isna().all():
        df["ICULOS"] = [float(i + 1) for i in range(len(df))]

    result = engine.score_stay(df, target_hour=payload.focus_hour_idx, top_k_drivers=6)
    result["inference_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return result
