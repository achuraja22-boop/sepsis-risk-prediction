"""Configuration, PhysioNet 2019 clinical schema, and benchmark constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

PHYSIONET_S3_BASE = "https://physionet-open.s3.amazonaws.com"
PHYSIONET_PREFIX_A = "challenge-2019/1.0.0/training/training_setA/"
PHYSIONET_PREFIX_B = "challenge-2019/1.0.0/training/training_setB/"

VITAL_COLS: List[str] = [
    "HR",
    "O2Sat",
    "Temp",
    "SBP",
    "MAP",
    "DBP",
    "Resp",
    "EtCO2",
]

CORE_VITAL_COLS: List[str] = [
    "HR",
    "O2Sat",
    "Temp",
    "SBP",
    "MAP",
    "DBP",
    "Resp",
]

LAB_COLS: List[str] = [
    "BaseExcess",
    "HCO3",
    "FiO2",
    "pH",
    "PaCO2",
    "SaO2",
    "AST",
    "BUN",
    "Alkalinephos",
    "Calcium",
    "Chloride",
    "Creatinine",
    "Bilirubin_direct",
    "Glucose",
    "Lactate",
    "Magnesium",
    "Phosphate",
    "Potassium",
    "Bilirubin_total",
    "TroponinI",
    "Hct",
    "Hgb",
    "PTT",
    "WBC",
    "Fibrinogen",
    "Platelets",
]

# Key labs most strongly tied to Sepsis-3 organ dysfunction and clinical suspicion
KEY_SEPSIS_LABS: List[str] = [
    "Lactate",
    "WBC",
    "Creatinine",
    "Platelets",
    "Bilirubin_total",
    "Glucose",
    "Potassium",
    "BUN",
    "HCO3",
    "pH",
    "FiO2",
]

TIME_SERIES_COLS: List[str] = VITAL_COLS + LAB_COLS  # 34 dynamic clinical channels

STATIC_COLS: List[str] = [
    "Age",
    "Gender",
    "Unit1",
    "Unit2",
    "HospAdmTime",
]

TIME_INDEX_COL = "ICULOS"
TARGET_COL = "SepsisLabel"

ALL_FEATURE_COLS: List[str] = TIME_SERIES_COLS + STATIC_COLS + [TIME_INDEX_COL]  # 40 predictors
ALL_PSV_COLS: List[str] = ALL_FEATURE_COLS + [TARGET_COL]  # 41 columns in .psv

# Official PhysioNet / CinC 2019 Clinical Utility Score parameters
UTILITY_PARAMS = {
    "dt_early": -12.0,
    "dt_optimal": -6.0,
    "dt_late": 3.0,
    "max_u_tp": 1.0,
    "min_u_fn": -2.0,
    "u_fp": -0.05,
    "u_tn": 0.0,
}


@dataclass(frozen=True)
class ClinicalVarMeta:
    name: str
    group: str
    unit: str
    normal_low: float
    normal_high: float
    sepsis_direction: str  # "high", "low", "either", "neutral"
    description: str


CLINICAL_METADATA: Dict[str, ClinicalVarMeta] = {
    "HR": ClinicalVarMeta("HR", "Vital", "bpm", 60.0, 100.0, "high", "Heart rate (tachycardia precedes shock)"),
    "O2Sat": ClinicalVarMeta("O2Sat", "Vital", "%", 94.0, 100.0, "low", "Pulse oximetry oxygen saturation"),
    "Temp": ClinicalVarMeta("Temp", "Vital", "°C", 36.0, 38.0, "either", "Core/peripheral temperature (fever or hypothermia)"),
    "SBP": ClinicalVarMeta("SBP", "Vital", "mmHg", 90.0, 140.0, "low", "Systolic blood pressure (qSOFA <= 100)"),
    "MAP": ClinicalVarMeta("MAP", "Vital", "mmHg", 70.0, 105.0, "low", "Mean arterial pressure (SOFA CV < 70)"),
    "DBP": ClinicalVarMeta("DBP", "Vital", "mmHg", 60.0, 90.0, "low", "Diastolic blood pressure"),
    "Resp": ClinicalVarMeta("Resp", "Vital", "breaths/min", 12.0, 20.0, "high", "Respiratory rate (tachypnea, qSOFA >= 22)"),
    "EtCO2": ClinicalVarMeta("EtCO2", "Vital", "mmHg", 35.0, 45.0, "low", "End-tidal CO2 (hypocapnia / hyperventilation)"),
    "Lactate": ClinicalVarMeta("Lactate", "Lab", "mmol/L", 0.5, 2.0, "high", "Serum lactate (tissue hypoperfusion marker)"),
    "WBC": ClinicalVarMeta("WBC", "Lab", "10^3/uL", 4.0, 11.0, "either", "White blood cell count (leukocytosis or leukopenia)"),
    "Creatinine": ClinicalVarMeta("Creatinine", "Lab", "mg/dL", 0.6, 1.2, "high", "Serum creatinine (SOFA renal dysfunction)"),
    "Platelets": ClinicalVarMeta("Platelets", "Lab", "10^3/uL", 150.0, 400.0, "low", "Platelet count (SOFA coagulation < 150)"),
    "Bilirubin_total": ClinicalVarMeta("Bilirubin_total", "Lab", "mg/dL", 0.1, 1.2, "high", "Total bilirubin (SOFA hepatic dysfunction)"),
    "FiO2": ClinicalVarMeta("FiO2", "Lab", "fraction", 0.21, 0.40, "high", "Inspired oxygen fraction"),
    "pH": ClinicalVarMeta("pH", "Lab", "pH", 7.35, 7.45, "low", "Arterial pH (metabolic acidosis)"),
    "BUN": ClinicalVarMeta("BUN", "Lab", "mg/dL", 7.0, 20.0, "high", "Blood urea nitrogen"),
    "Glucose": ClinicalVarMeta("Glucose", "Lab", "mg/dL", 70.0, 140.0, "high", "Blood glucose (stress hyperglycemia)"),
    "HCO3": ClinicalVarMeta("HCO3", "Lab", "mmol/L", 22.0, 26.0, "low", "Serum bicarbonate"),
}

# Physiological reference statistics (mean, std) used for simulator priors & clipping bounds
DEFAULT_CLINICAL_PRIORS: Dict[str, tuple[float, float, float, float]] = {
    # col: (mean, std, min_clip, max_clip)
    "HR": (84.0, 16.5, 30.0, 220.0),
    "O2Sat": (97.2, 2.7, 50.0, 100.0),
    "Temp": (36.95, 0.72, 32.0, 42.5),
    "SBP": (122.0, 22.0, 45.0, 250.0),
    "MAP": (81.5, 15.0, 30.0, 180.0),
    "DBP": (63.5, 13.0, 20.0, 150.0),
    "Resp": (18.5, 4.8, 4.0, 55.0),
    "EtCO2": (33.5, 7.5, 10.0, 75.0),
    "BaseExcess": (-0.5, 4.2, -30.0, 25.0),
    "HCO3": (24.0, 4.3, 5.0, 50.0),
    "FiO2": (0.48, 0.20, 0.21, 1.0),
    "pH": (7.38, 0.07, 6.8, 7.75),
    "PaCO2": (40.5, 8.8, 12.0, 110.0),
    "SaO2": (93.5, 8.5, 40.0, 100.0),
    "AST": (85.0, 140.0, 5.0, 5000.0),
    "BUN": (23.0, 18.5, 1.0, 180.0),
    "Alkalinephos": (98.0, 75.0, 10.0, 1500.0),
    "Calcium": (8.3, 0.8, 4.0, 14.0),
    "Chloride": (105.5, 5.5, 75.0, 135.0),
    "Creatinine": (1.45, 1.35, 0.1, 16.0),
    "Bilirubin_direct": (1.4, 2.2, 0.05, 30.0),
    "Glucose": (136.0, 48.0, 25.0, 750.0),
    "Lactate": (2.1, 1.7, 0.3, 22.0),
    "Magnesium": (2.05, 0.38, 0.5, 5.5),
    "Phosphate": (3.5, 1.2, 0.5, 12.0),
    "Potassium": (4.1, 0.62, 1.8, 8.5),
    "Bilirubin_total": (1.8, 2.8, 0.1, 45.0),
    "TroponinI": (2.5, 6.0, 0.01, 100.0),
    "Hct": (31.0, 5.4, 12.0, 60.0),
    "Hgb": (10.4, 1.85, 4.0, 20.0),
    "PTT": (38.0, 18.0, 15.0, 150.0),
    "WBC": (11.2, 6.2, 0.2, 80.0),
    "Fibrinogen": (290.0, 145.0, 40.0, 1100.0),
    "Platelets": (198.0, 102.0, 5.0, 1200.0),
}


def ensure_project_dirs() -> None:
    """Create standard data and artifact directories if they do not exist."""
    for d in (DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, ARTIFACTS_DIR, MODELS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
