"""Physiologically grounded irregular ICU time-series simulator for tests & offline runs."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from sepsis_icu.config import ALL_PSV_COLS, DEFAULT_CLINICAL_PRIORS, LAB_COLS, VITAL_COLS


# Realistic PhysioNet-2019-calibrated missingness rates
_MISSING_PROBS: Dict[str, float] = {
    "HR": 0.09,
    "O2Sat": 0.13,
    "Temp": 0.66,
    "SBP": 0.14,
    "MAP": 0.12,
    "DBP": 0.30,
    "Resp": 0.15,
    "EtCO2": 0.96,
    "BaseExcess": 0.94,
    "HCO3": 0.95,
    "FiO2": 0.91,
    "pH": 0.93,
    "PaCO2": 0.94,
    "SaO2": 0.96,
    "AST": 0.98,
    "BUN": 0.93,
    "Alkalinephos": 0.98,
    "Calcium": 0.94,
    "Chloride": 0.95,
    "Creatinine": 0.94,
    "Bilirubin_direct": 0.99,
    "Glucose": 0.83,
    "Lactate": 0.97,
    "Magnesium": 0.94,
    "Phosphate": 0.96,
    "Potassium": 0.90,
    "Bilirubin_total": 0.98,
    "TroponinI": 0.99,
    "Hct": 0.91,
    "Hgb": 0.92,
    "PTT": 0.97,
    "WBC": 0.94,
    "Fibrinogen": 0.99,
    "Platelets": 0.94,
}


def generate_synthetic_icu_cohort(
    n_stays: int = 300,
    sepsis_rate: float = 0.12,
    seed: int = 42,
    split_hospitals: bool = True,
) -> pd.DataFrame:
    """Generate a realistic irregular multi-hospital ICU cohort matching PhysioNet 2019 schema.

    Includes:
    - Correlated vital-sign baseline trajectories and pre-shock physiological drift
      starting 8-12h prior to t_sepsis (HR up, MAP/SBP down, Resp up, Temp shift,
      Lactate/WBC/Creatinine rise, Platelets drop).
    - Informative Missing Not At Random (MNAR): lab ordering probability increases
      as latent physiological instability rises, creating realistic delta-t signals.
    - Hospital A vs Hospital B charting-cadence & demographic domain shifts.
    """
    rng = np.random.default_rng(seed)
    frames: List[pd.DataFrame] = []

    n_sepsis = max(1, int(round(n_stays * sepsis_rate)))
    is_sepsis_arr = np.zeros(n_stays, dtype=bool)
    is_sepsis_arr[:n_sepsis] = True
    rng.shuffle(is_sepsis_arr)

    for idx in range(n_stays):
        hospital = "A" if (not split_hospitals or idx % 2 == 0) else "B"
        septic = bool(is_sepsis_arr[idx])

        # Stay duration in hours (24..96)
        stay_len = int(rng.integers(26, 88))
        # Clinical Sepsis-3 recognition time t_sepsis (so label flips to 1 at t_sepsis - 6)
        if septic:
            t_sepsis = int(rng.integers(16, max(17, stay_len - 4)))
            t_label_start = max(0, t_sepsis - 6)
        else:
            t_sepsis = 9999
            t_label_start = stay_len + 10

        # Patient baseline characteristics
        age = float(np.clip(rng.normal(63.5 if hospital == "A" else 60.5, 15.5), 18.0, 95.0))
        gender = int(rng.integers(0, 2))
        unit1 = 1.0 if (hospital == "A" and rng.random() < 0.65) or (hospital == "B" and rng.random() < 0.45) else 0.0
        unit2 = 1.0 - unit1 if rng.random() < 0.85 else np.nan
        hosp_adm_time = float(-np.abs(rng.exponential(18.0 if hospital == "A" else 28.0)))

        # Latent patient state trajectories (AR(1) + sepsis pre-shock drift)
        t_arr = np.arange(stay_len, dtype=np.float64)
        drift = np.zeros(stay_len, dtype=np.float64)
        if septic:
            # Smooth sigmoidal escalation beginning ~10h before t_sepsis
            drift = 1.0 / (1.0 + np.exp(-0.42 * (t_arr - (t_sepsis - 4.5))))

        # Baseline patient offsets
        hr_base = rng.normal(80.0, 10.0)
        sbp_base = rng.normal(124.0, 14.0)
        map_base = sbp_base * 0.67 + rng.normal(0.0, 4.0)
        dbp_base = sbp_base * 0.52 + rng.normal(0.0, 4.0)
        resp_base = rng.normal(17.5, 2.5)
        temp_base = rng.normal(36.85, 0.35)
        o2_base = rng.normal(97.3, 1.4)

        # Latent true signals
        latent: Dict[str, np.ndarray] = {}
        noise = lambda s: rng.normal(0.0, s, size=stay_len)

        latent["HR"] = hr_base + 24.0 * drift + np.cumsum(noise(1.1)) * 0.3 + noise(2.5)
        latent["SBP"] = sbp_base - 24.0 * drift + np.cumsum(noise(1.2)) * 0.3 + noise(3.5)
        latent["MAP"] = map_base - 17.5 * drift + np.cumsum(noise(0.9)) * 0.25 + noise(2.5)
        latent["DBP"] = dbp_base - 12.0 * drift + noise(2.4)
        latent["Resp"] = resp_base + 7.2 * drift + noise(1.5)
        temp_sign = 1.0 if rng.random() < 0.8 else -0.8
        latent["Temp"] = temp_base + temp_sign * 1.45 * drift + noise(0.22)
        latent["O2Sat"] = o2_base - 3.8 * drift + noise(0.9)
        latent["EtCO2"] = 36.0 - 6.5 * drift + noise(2.0)

        latent["Lactate"] = rng.normal(1.25, 0.35) + 2.65 * drift + np.abs(noise(0.25))
        latent["WBC"] = rng.normal(9.2, 2.4) + 7.5 * drift + noise(1.1)
        latent["Creatinine"] = rng.normal(1.05, 0.32) + 1.35 * drift + noise(0.15)
        latent["Platelets"] = rng.normal(225.0, 48.0) - 85.0 * drift + noise(12.0)
        latent["Bilirubin_total"] = rng.normal(0.9, 0.4) + 1.8 * drift + np.abs(noise(0.2))
        latent["BUN"] = rng.normal(17.0, 6.0) + 16.0 * drift + noise(2.0)
        latent["HCO3"] = rng.normal(24.5, 2.2) - 4.8 * drift + noise(1.0)
        latent["pH"] = rng.normal(7.40, 0.03) - 0.09 * drift + noise(0.02)
        latent["BaseExcess"] = rng.normal(0.2, 1.8) - 5.2 * drift + noise(0.8)
        latent["Glucose"] = rng.normal(122.0, 22.0) + 45.0 * drift + noise(12.0)
        latent["FiO2"] = rng.normal(0.35, 0.08) + 0.25 * drift + np.abs(noise(0.04))

        for col in LAB_COLS + VITAL_COLS:
            if col not in latent:
                mu, sd, lo, hi = DEFAULT_CLINICAL_PRIORS[col]
                latent[col] = rng.normal(mu, sd * 0.55, size=stay_len) + 0.35 * sd * drift
            _, _, lo, hi = DEFAULT_CLINICAL_PRIORS[col]
            latent[col] = np.clip(latent[col], lo, hi)

        # Apply MNAR observation masking: lab probability increases when drift rises; Hospital B slightly sparser
        hosp_sparse_mult = 1.0 if hospital == "A" else 0.85
        rows_dict: Dict[str, np.ndarray] = {}
        for col in VITAL_COLS + LAB_COLS:
            base_miss = _MISSING_PROBS[col]
            obs_prob = (1.0 - base_miss) * hosp_sparse_mult
            if col in LAB_COLS:
                # MNAR: sicker patients get ordered ~2.8x more often
                obs_prob = np.clip(obs_prob * (1.0 + 2.2 * drift), 0.005, 0.55)
            else:
                obs_prob = np.clip(obs_prob + 0.04 * drift, 0.15, 0.98)
            observed = rng.random(stay_len) < obs_prob
            # Ensure hour 1 or 2 has at least basic vitals observed
            if col in ("HR", "O2Sat", "MAP", "SBP", "Resp") and stay_len > 2:
                observed[1] = True
            vals = np.where(observed, np.round(latent[col], 2), np.nan)
            rows_dict[col] = vals

        rows_dict["Age"] = np.full(stay_len, round(age, 2))
        rows_dict["Gender"] = np.full(stay_len, gender, dtype=np.float64)
        rows_dict["Unit1"] = np.full(stay_len, unit1)
        rows_dict["Unit2"] = np.full(stay_len, unit2)
        rows_dict["HospAdmTime"] = np.full(stay_len, round(hosp_adm_time, 2))
        rows_dict["ICULOS"] = np.arange(1, stay_len + 1, dtype=np.float64)
        labels = (np.arange(stay_len) >= t_label_start).astype(np.int64)
        rows_dict["SepsisLabel"] = labels

        stay_df = pd.DataFrame(rows_dict, columns=ALL_PSV_COLS)
        stay_df.insert(0, "hour_idx", np.arange(stay_len, dtype=np.int64))
        stay_df.insert(0, "hospital", hospital)
        stay_df.insert(0, "stay_id", f"sim_{hospital}_{idx:05d}")
        frames.append(stay_df)

    return pd.concat(frames, ignore_index=True)
