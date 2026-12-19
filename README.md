# Early Sepsis Risk Prediction in ICU Patients (6h Pre-Onset)

An end-to-end Critical Care Medicine benchmark & bedside clinical decision-support system built on the **PhysioNet / Computing in Cardiology Challenge 2019** dataset. It predicts **Sepsis-3 onset 6 hours prior to clinical recognition** from sparse, irregular hourly EHR telemetry, directly testing whether **continuous recurrent exponential decay (GRU-D / Masked LSTM)** handles irregular clinical observation gaps better than **missingness-flagged gradient boosted trees (XGBoost / LightGBM) with rolling vital-sign deltas**.

---

## Architecture Overview

```mermaid
flowchart LR
    S3["PhysioNet 2019 S3 (.psv)<br/>Set A (Beth Israel) & Set B (Emory)"] --> Loader["Cohort Loader & Audit<br/>(Parquet Cache + MNAR Stats)"]
    Loader --> Split["Zero-Leakage Patient Splits<br/>(60% Train / 20% Val / 20% Test + Set A↔B)"]
    Split --> Tab["Causal Tabular Pipeline [0..t]<br/>(ffill, Masks m_t, Gaps δt, 3h/6h/12h Deltas, Shock Index)"]
    Split --> Seq["Causal Sequence Tensors<br/>(Fold-Only Mean x̃_d, Mask m_t, Che et al. δt)"]
    Tab --> Trees["XGBoost & LightGBM<br/>(A1 ffill → A2 +Masks → A3 +Deltas)"]
    Seq --> RNN["PyTorch GRU-D & Masked LSTM<br/>(B1 LSTM+Mask vs B2 Input/State Decay γ)"]
    Trees --> Cal["Platt Calibration & Utility Sweep<br/>(PhysioNet Normalized Utility + C1 Blend)"]
    RNN --> Cal
    Cal --> Serve["FastAPI Microservice & 4-Tab Streamlit Command Center<br/>(Exact TreeSHAP + GRU-D Decay Half-Lives)"]
```

---

## Verified Benchmark Results (Real PhysioNet 2019 ICU Stays)

Evaluated on a stratified multi-hospital sample of **4,000 real PhysioNet / CinC 2019 stays** (`2,000` Set A + `2,000` Set B; `154,808` hourly EHR records; `302` confirmed sepsis stays = `7.55%` patient prevalence; `94.8%` mean lab missingness & `32.7%` mean vital missingness; full `40,336`-stay ingestion supported via `--max-per-hospital 0`).

### 1. Held-Out Test Split (`800` Unseen Stays, `31,273` Hours, `61` Sepsis Cases)

| Tier / Model | Normalized Utility | AUROC | AUPRC | Patient Sens | FA / 24h | Median Lead | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A1_xgb_ffill` (ffill baseline) | `0.2891` | `0.7849` | `0.0635` | `—` | `3.87` | `12.0h` | `0.0020` |
| `A1_lgb_ffill` (ffill baseline) | `0.2804` | `0.7952` | `0.0772` | `—` | `3.77` | `12.0h` | `0.0024` |
| `A2_xgb_masks` (+ masks & $\delta t$) | `0.3196` | `0.8143` | `0.0701` | `—` | `6.76` | `12.0h` | `0.0026` |
| `A2_lgb_masks` (+ masks & $\delta t$) | `0.2421` | `0.8035` | `0.0641` | `—` | `1.93` | `12.0h` | `0.0021` |
| `A3_xgb_deltas` (+ 3h/6h/12h deltas & ratios) | `0.3163` | `0.8174` | `0.0762` | `—` | `2.85` | `12.0h` | `0.0016` |
| `A3_lgb_deltas` (+ 3h/6h/12h deltas & ratios) | `0.3004` | `0.7937` | `0.0727` | `—` | `4.37` | `12.0h` | `0.0022` |
| `B1_masked_lstm` (`[x_ffill, m_t, log1p(δ_t)]`) | `0.3604` | `0.7838` | **`0.1046`** | `—` | `4.02` | `12.0h` | `0.0011` |
| **`B2_grud`** (Exponential input & hidden decay) | **`0.4113`** | **`0.8224`** | `0.0864` | `—` | `4.68` | `12.0h` | `0.0014` |
| **`C1_hybrid_blend`** (`0.50 XGBoost + 0.50 GRU-D`) | **`0.4126`** | **`0.8371`** | `0.0876` | **`90.2%`** | `5.40` (`2.78` @ 80% sens) | `12.0h` | **`0.0009`** |

### 2. 5-Fold Patient-Level `StratifiedGroupKFold` CV (`3,200` Stays)

- **XGBoost (`full_deltas`):** Normalized Utility `0.4032 ± 0.0477` | AUROC `0.8236 ± 0.0372` | AUPRC `0.1064 ± 0.0101`
- **LightGBM (`full_deltas`):** Normalized Utility `0.3591 ± 0.0496` | AUROC `0.8130 ± 0.0253` | AUPRC `0.1030 ± 0.0083`

### 3. Key Scientific Finding: Irregular Time-Gap Behavior & Cross-Hospital Shift

- **Exponential Decay vs. Tree Imputation:** Adding explicit missingness indicators & rolling vital deltas lifts XGBoost AUROC (`0.7849 → 0.8174`) and Utility (`0.2891 → 0.3163`), while **GRU-D** improves Clinical Utility further to **`0.4113`** (`+0.095` over full-delta XGBoost and `+0.051` over Masked LSTM).
- **Gap-Stratified Robustness:** When `Temperature` has not been checked for `>8h`, `A3_xgb_deltas` drops from `0.841` AUROC (3–8h) to `0.787`, whereas **`B2_grud` maintains `0.849` AUROC (`0.419` AUPRC)**. Across `Lactate` gaps, GRU-D outperforms trees in `Fresh (0–2h)` (`0.725` vs `0.636` AUROC), `Moderate (3–8h)` (`0.698` vs `0.624`), and `Stale (>8h/Missing)` (`0.829`).
- **Clinically Plausible Learned Decay Half-Lives:** GRU-D autonomously learns short memory half-lives for rapidly changing vitals (`EtCO2 2.45h`, `SBP 2.72h`, `O2Sat 2.76h`, `HR 3.06h`) and longer memory persistence for intermittent labs (`Lactate 11.05h`, `WBC 12.33h`, `HCO3 16.91h`).
- **Cross-Hospital Zero-Shot Transfer (`Set A ↔ Set B`):**
  - `Set A → Set B` (Beth Israel → Emory): `XGBoost_Full` (`0.1645` Utility, `0.7565` AUROC) > `Masked_LSTM` (`0.1329`) > `GRUD` (`0.1201`) > `LightGBM_Full` (`0.0666`)
  - `Set B → Set A` (Emory → Beth Israel): `GRUD` (`0.2753` Utility, `0.7181` AUROC) > `Masked_LSTM` (`0.2429`) > `XGBoost_Full` (`0.1563`) > `LightGBM_Full` (`0.0984`)

---

## Project Structure

```text
sepsis-risk-prediction/
├── app.py                         # 4-Tab Streamlit ICU Clinical Command Center
├── pyproject.toml                 # Package metadata, dependencies & CLI entrypoint
├── requirements.txt
├── src/sepsis_icu/
│   ├── config.py                  # PhysioNet 2019 41-col schema, clinical metadata & utility constants
│   ├── data/
│   │   ├── downloader.py          # Async S3 downloader for Set A & Set B .psv stays
│   │   ├── loader.py              # Parquet/pickle cohort loader & missingness auditor
│   │   └── simulator.py           # Physiological ICU MNAR trajectory generator for tests
│   ├── features.py                # Strictly causal [0..t] tabular tiers + GRU-D sequence tensors
│   ├── metrics.py                 # Official PhysioNet 2019 Utility Score, AUROC/AUPRC, FA/24h, ECE
│   ├── models/
│   │   ├── trees.py               # XGBoost & LightGBM trainers + exact TreeSHAP attribution
│   │   ├── recurrent.py           # PyTorch GRU-D (input + state decay) & Masked LSTM
│   │   └── calibration.py         # Platt sigmoid calibration, utility threshold sweep & hybrid blend
│   ├── experiment.py              # 5-tier ablation benchmark, GroupKFold CV, Set A↔B transfer & plots
│   ├── inference.py               # Causal bedside ScoringEngine with SHAP & GRU-D saliency
│   ├── api.py                     # FastAPI microservice (/health, /benchmark, /predict/stay)
│   └── cli.py                     # CLI: download, audit, train, cross-hospital, serve
├── tests/                         # Isolated unit & FastAPI integration suite
├── data/                          # Downloaded .psv stays & cached parquet cohort
└── artifacts/                     # Trained model bundle, benchmark JSONs, 300-DPI diagnostic plots
```

---

## Quickstart

```powershell
# 1. Activate the project virtual environment
.\.venv\Scripts\Activate.ps1

# 2. (Optional) Download the full 40,336 PhysioNet 2019 ICU stays (--max-per-hospital 0)
python -m sepsis_icu.cli download --max-per-hospital 0

# 3. Audit cohort missingness & sepsis prevalence
python -m sepsis_icu.cli audit --source physionet

# 4. Run full zero-leakage 5-tier ablation benchmark & 5-fold GroupKFold CV
python -m sepsis_icu.cli train --source physionet --epochs 16

# 5. Run Set A <-> Set B cross-hospital external generalization
python -m sepsis_icu.cli cross-hospital --source physionet --epochs 14

# 6. Run automated unit & FastAPI integration tests
pytest -v

# 7. Launch Streamlit Clinical Command Center
streamlit run app.py

# 8. Launch FastAPI Clinical Scoring Microservice
python -m sepsis_icu.cli serve --host 127.0.0.1 --port 8000
```
