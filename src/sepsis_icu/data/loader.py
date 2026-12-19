"""Unified ICU cohort loader, binary cache builder, and missingness auditor."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sepsis_icu.config import (
    ALL_PSV_COLS,
    LAB_COLS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    TARGET_COL,
    TIME_SERIES_COLS,
    VITAL_COLS,
    ensure_project_dirs,
)
from sepsis_icu.data.simulator import generate_synthetic_icu_cohort


@dataclass
class CohortData:
    """In-memory structured container for an hourly ICU patient cohort."""

    df: pd.DataFrame
    source_name: str

    @property
    def n_hours(self) -> int:
        return int(len(self.df))

    @property
    def n_stays(self) -> int:
        return int(self.df["stay_id"].nunique())

    def stay_summary(self) -> pd.DataFrame:
        """Return one summary row per stay_id with hospital, stay length, and sepsis status."""
        return (
            self.df.groupby("stay_id", sort=False)
            .agg(
                hospital=("hospital", "first"),
                length=("hour_idx", "count"),
                sepsis=(TARGET_COL, "max"),
            )
            .reset_index()
        )


def _read_single_psv(path: Path, hospital: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="|")
    # Ensure exact canonical column ordering
    for col in ALL_PSV_COLS:
        if col not in df.columns:
            df[col] = np.nan
    df = df[ALL_PSV_COLS].copy()
    for col in ALL_PSV_COLS:
        if col == TARGET_COL:
            df[col] = df[col].fillna(0).astype(np.int8)
        else:
            df[col] = df[col].astype(np.float32)

    stay_id = f"{hospital}_{path.stem}"
    df.insert(0, "hour_idx", np.arange(len(df), dtype=np.int32))
    df.insert(0, "hospital", hospital)
    df.insert(0, "stay_id", stay_id)
    return df


def load_psv_directories(
    raw_dir: Path = RAW_DATA_DIR,
    max_per_hospital: int = 0,
) -> pd.DataFrame:
    """Load real PhysioNet 2019 .psv files from training_setA and training_setB."""
    dir_a = raw_dir / "training_setA"
    dir_b = raw_dir / "training_setB"

    frames: List[pd.DataFrame] = []
    for hosp, d in (("A", dir_a), ("B", dir_b)):
        if not d.exists():
            continue
        files = sorted(d.glob("*.psv"))
        if max_per_hospital > 0:
            files = files[:max_per_hospital]
        for fp in files:
            frames.append(_read_single_psv(fp, hospital=hosp))

    if not frames:
        raise FileNotFoundError(
            f"No .psv patient files found under {raw_dir}. "
            "Run `sepsis-icu download` to fetch PhysioNet 2019 data."
        )

    df = pd.concat(frames, ignore_index=True)
    df["hospital"] = df["hospital"].astype("category")
    df["stay_id"] = df["stay_id"].astype(str)
    return df


def save_cohort_cache(df: pd.DataFrame, cache_path: Path) -> Path:
    """Persist loaded cohort DataFrame to parquet (or gzipped pickle fallback)."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.name.endswith(".pkl.gz"):
        parquet_target = Path(str(cache_path)[: -len(".pkl.gz")] + ".parquet")
        pickle_target = cache_path
    else:
        parquet_target = cache_path.with_suffix(".parquet")
        pickle_target = cache_path.with_suffix(".pkl.gz")

    try:
        df.to_parquet(parquet_target, index=False)
        return parquet_target
    except Exception:
        df.to_pickle(pickle_target, compression="gzip")
        return pickle_target


def load_cohort(
    source: str = "auto",
    raw_dir: Path = RAW_DATA_DIR,
    cache_dir: Path = PROCESSED_DATA_DIR,
    max_per_hospital: int = 0,
    synthetic_stays: int = 400,
    seed: int = 42,
) -> CohortData:
    """Load an ICU cohort from cache, raw PhysioNet .psv files, or synthetic fallback.

    Args:
        source: "auto" (prefers cached/raw PhysioNet, falls back to synthetic only if requested),
                "physionet" (requires real .psv or cache), or "synthetic".
    """
    ensure_project_dirs()
    parquet_cache = cache_dir / "physionet_cohort.parquet"
    pickle_cache = cache_dir / "physionet_cohort.pkl.gz"

    if source in ("auto", "physionet"):
        if parquet_cache.exists():
            df = pd.read_parquet(parquet_cache)
            if max_per_hospital > 0:
                df = _cap_per_hospital(df, max_per_hospital)
            return CohortData(df=df, source_name=f"physionet_2019_cached ({parquet_cache.name})")
        if pickle_cache.exists():
            df = pd.read_pickle(pickle_cache, compression="gzip")
            if max_per_hospital > 0:
                df = _cap_per_hospital(df, max_per_hospital)
            return CohortData(df=df, source_name=f"physionet_2019_cached ({pickle_cache.name})")

        has_a = (raw_dir / "training_setA").exists() and any((raw_dir / "training_setA").glob("*.psv"))
        has_b = (raw_dir / "training_setB").exists() and any((raw_dir / "training_setB").glob("*.psv"))
        if has_a or has_b:
            df = load_psv_directories(raw_dir=raw_dir, max_per_hospital=max_per_hospital)
            save_cohort_cache(df, parquet_cache)
            return CohortData(df=df, source_name="physionet_2019_raw")

        if source == "physionet":
            raise FileNotFoundError(
                f"PhysioNet data not found in {raw_dir} or {cache_dir}. "
                "Run `sepsis-icu download` first."
            )

    df_syn = generate_synthetic_icu_cohort(n_stays=synthetic_stays, seed=seed)
    return CohortData(df=df_syn, source_name="synthetic_icu_fallback")


def _cap_per_hospital(df: pd.DataFrame, max_per_hospital: int) -> pd.DataFrame:
    keep_ids: List[str] = []
    for hosp in ("A", "B"):
        ids = df.loc[df["hospital"].astype(str) == hosp, "stay_id"].drop_duplicates().tolist()
        keep_ids.extend(ids[:max_per_hospital])
    return df[df["stay_id"].isin(keep_ids)].reset_index(drop=True)


def audit_cohort(cohort: CohortData) -> Dict[str, object]:
    """Compute cohort statistics, sepsis prevalence, Set A vs Set B counts, and missingness profile."""
    df = cohort.df
    stays = cohort.stay_summary()
    miss_rates = {col: float(df[col].isna().mean()) for col in TIME_SERIES_COLS}
    sorted_miss = dict(sorted(miss_rates.items(), key=lambda kv: kv[1], reverse=True))

    hosp_breakdown: Dict[str, Dict[str, float]] = {}
    for hosp, grp in stays.groupby("hospital", observed=True):
        h_df = df[df["hospital"].astype(str) == str(hosp)]
        hosp_breakdown[str(hosp)] = {
            "n_stays": int(len(grp)),
            "sepsis_stays": int(grp["sepsis"].sum()),
            "sepsis_patient_rate": float(grp["sepsis"].mean()),
            "n_hours": int(len(h_df)),
            "sepsis_hour_rate": float(h_df[TARGET_COL].mean()),
            "median_stay_hours": float(grp["length"].median()),
        }

    return {
        "source": cohort.source_name,
        "total_stays": int(len(stays)),
        "sepsis_stays": int(stays["sepsis"].sum()),
        "sepsis_patient_rate": float(stays["sepsis"].mean()),
        "total_hours": int(len(df)),
        "sepsis_hour_rate": float(df[TARGET_COL].mean()),
        "median_stay_hours": float(stays["length"].median()),
        "mean_vital_missingness": float(np.mean([miss_rates[c] for c in VITAL_COLS])),
        "mean_lab_missingness": float(np.mean([miss_rates[c] for c in LAB_COLS])),
        "hospitals": hosp_breakdown,
        "variable_missingness": sorted_miss,
    }
