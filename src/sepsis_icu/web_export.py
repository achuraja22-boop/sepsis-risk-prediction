"""Export real scored PhysioNet test stays and benchmark artifacts for the Vercel static web app."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from sepsis_icu.config import ARTIFACTS_DIR, MODELS_DIR, PROJECT_ROOT, TARGET_COL
from sepsis_icu.inference import SepsisScoringEngine


def _humanize_reason(feat: str, val: Any, direction: str) -> str:
    up = direction == "increases_risk"
    arrow = "🔺" if up else "🟢"
    val_str = "" if val is None else f" ({float(val):.1f})"
    if feat == "ICULOS":
        return f"{arrow} Patient has been in ICU for {float(val):.0f} hours" if val is not None else f"{arrow} Length of ICU stay"
    if feat == "Age":
        return f"{arrow} Patient Age{val_str} years"
    if feat.startswith("HR"):
        return f"{arrow} Heart Rate is {'elevated / rising' if up else 'steady'}{val_str}"
    if feat.startswith(("MAP", "SBP", "DBP")):
        return f"{arrow} Blood Pressure is {'dropping / low' if up else 'stable'}{val_str}"
    if feat.startswith("Temp"):
        return f"{arrow} Body Temperature shift{val_str}"
    if feat.startswith("Resp"):
        return f"{arrow} Breathing Rate is {'fast' if up else 'normal'}{val_str}"
    if feat.startswith("O2Sat"):
        return f"{arrow} Blood Oxygen (SpO2){val_str}"
    if feat.startswith("Lactate"):
        return f"{arrow} Lactate lab level{val_str}"
    if feat.startswith("WBC"):
        return f"{arrow} White Blood Cell count{val_str}"
    if feat.startswith("dt_"):
        lab = feat[3:]
        return f"{arrow} {lab} test not ordered yet" if val is None else f"{arrow} {lab} checked {float(val):.0f}h ago"
    if feat == "unique_labs_ordered_cum":
        return f"{arrow} {float(val):.0f} lab types ordered (clinical suspicion)" if val is not None else f"{arrow} Lab order intensity"
    return f"{arrow} {feat.replace('_', ' ')}{val_str}"


def _clean_series(arr: np.ndarray) -> List[Any]:
    out: List[Any] = []
    for v in arr:
        if v is None:
            out.append(None)
        else:
            fv = float(v)
            out.append(None if not np.isfinite(fv) else round(fv, 2))
    return out


def export_vercel_dashboard_data(out_path: Path | None = None) -> Path:
    """Build compact JSON with real scored held-out stays and benchmark tables."""
    target_path = out_path or (PROJECT_ROOT / "web" / "data" / "dashboard_data.json")
    target_path.parent.mkdir(parents=True, exist_ok=True)

    bench = json.loads((ARTIFACTS_DIR / "benchmark_results.json").read_text(encoding="utf-8"))
    cross_path = ARTIFACTS_DIR / "cross_hospital_results.json"
    cross = json.loads(cross_path.read_text(encoding="utf-8")) if cross_path.exists() else {}

    stays_df = pd.read_parquet(ARTIFACTS_DIR / "sample_test_stays.parquet")
    engine = SepsisScoringEngine(MODELS_DIR / "sepsis_models_bundle.joblib")

    stay_summary = (
        stays_df.groupby("stay_id", sort=False)
        .agg(sepsis=(TARGET_COL, "max"), hours=("hour_idx", "count"))
        .reset_index()
    )
    pos_ids = stay_summary[stay_summary["sepsis"] == 1].sort_values("hours", ascending=False)["stay_id"].head(12).tolist()
    neg_ids = stay_summary[stay_summary["sepsis"] == 0].sort_values("hours", ascending=False)["stay_id"].head(8).tolist()

    patients_payload: List[Dict[str, Any]] = []
    for sid in pos_ids + neg_ids:
        p_df = stays_df[stays_df["stay_id"] == sid].sort_values("hour_idx").reset_index(drop=True)
        has_sepsis = bool(p_df[TARGET_COL].max() == 1)
        focus_hr = int(np.argmax(p_df[TARGET_COL].to_numpy() == 1)) if has_sepsis else len(p_df) - 1
        scored = engine.score_stay(p_df, target_hour=focus_hr, top_k_drivers=5)

        show_from = max(0, len(p_df) - 48)
        p_view = p_df.iloc[show_from:].reset_index(drop=True)
        hrs_all = p_df["ICULOS"].to_numpy()

        onset_hr = None
        early_start_hr = None
        if has_sepsis:
            lbl_idx = int(np.argmax(p_df[TARGET_COL].to_numpy() == 1))
            onset_hr = int(hrs_all[min(len(hrs_all) - 1, lbl_idx + 6)])
            early_start_hr = int(hrs_all[max(show_from, lbl_idx)])

        reasons: List[str] = []
        seen = set()
        for d in scored["shap_drivers_at_focus"]:
            txt = _humanize_reason(str(d["feature"]), d["value"], str(d["direction"]))
            if txt not in seen:
                seen.add(txt)
                reasons.append(txt)

        first_alerts = {
            k: (int(hrs_all[v]) if v is not None else None)
            for k, v in scored["first_alert_hour"].items()
        }

        patients_payload.append({
            "stay_id": sid,
            "hospital": str(p_df["hospital"].iloc[0]),
            "has_sepsis": has_sepsis,
            "total_hours": int(len(p_df)),
            "onset_hour": onset_hr,
            "early_window_start": early_start_hr,
            "alert_threshold_pct": round(float(scored["alert_threshold"]) * 100.0, 2),
            "grud_threshold_pct": round(float(scored["thresholds"].get("B2_grud", 0.02)) * 100.0, 2),
            "first_alert_hours": first_alerts,
            "reasons": reasons,
            "hours": [int(x) for x in p_view["ICULOS"].to_numpy()],
            "vitals": {
                "HR": _clean_series(p_view["HR"].to_numpy()),
                "MAP": _clean_series(p_view["MAP"].to_numpy()),
                "Lactate": _clean_series(p_view["Lactate"].to_numpy()),
            },
            "risk_pct": {
                "grud": [round(float(v) * 100.0, 2) for v in scored["trajectories"]["B2_grud"][show_from:]],
                "xgb": [round(float(v) * 100.0, 2) for v in scored["trajectories"]["A3_xgb_deltas"][show_from:]],
                "lstm": [round(float(v) * 100.0, 2) for v in scored["trajectories"]["B1_masked_lstm"][show_from:]],
                "hybrid": [round(float(v) * 100.0, 2) for v in scored["trajectories"]["C1_hybrid_blend"][show_from:]],
            },
        })

    # Extract Lactate & Temp learned GRU-D decay parameters for accurate simulator display
    decay_map = {r["feature"]: r for r in bench.get("grud_learned_decays", [])}

    payload = {
        "cohort_audit": {
            "total_stays": bench["cohort_audit"]["total_stays"],
            "sepsis_stays": bench["cohort_audit"]["sepsis_stays"],
            "sepsis_patient_rate": bench["cohort_audit"]["sepsis_patient_rate"],
            "total_hours": bench["cohort_audit"]["total_hours"],
            "mean_vital_missingness": bench["cohort_audit"]["mean_vital_missingness"],
            "mean_lab_missingness": bench["cohort_audit"]["mean_lab_missingness"],
        },
        "benchmark_metrics": {
            k: {
                "model_family": v.get("model_family", k),
                "normalized_utility": round(float(v["normalized_utility"]), 4),
                "auroc": round(float(v["auroc"]), 4),
                "auprc": round(float(v["auprc"]), 4),
                "patient_sensitivity": round(float(v["patient_sensitivity"]), 4),
                "false_alarms_per_24h": round(float(v["false_alarms_per_24h"]), 2),
                "fa_per_24h_at_80_sens": round(float(v["fa_per_24h_at_80_sens"]), 2),
                "median_lead_time_h": round(float(v["median_lead_time_h"]), 1),
                "ece": round(float(v["ece"]), 4),
            }
            for k, v in bench["benchmark_metrics"].items()
        },
        "cross_hospital": {
            d: {
                mk: {
                    "normalized_utility": round(float(mv["normalized_utility"]), 4),
                    "auroc": round(float(mv["auroc"]), 4),
                }
                for mk, mv in info.get("models", {}).items()
            }
            for d, info in cross.items()
        },
        "grud_decays_top": bench.get("grud_learned_decays", [])[:12],
        "lactate_decay_params": decay_map.get("Lactate", {"w_gamma_x": 0.0627, "b_gamma_x": -0.0538, "half_life_hours": 11.05}),
        "patients": patients_payload,
    }

    target_path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    return target_path


if __name__ == "__main__":
    out = export_vercel_dashboard_data()
    print("Exported:", out, "size_kb=", round(out.stat().st_size / 1024, 1))
