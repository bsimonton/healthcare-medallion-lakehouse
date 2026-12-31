# Healthcare Medallion Lakehouse & Dual-Model Clinical Triage Pipeline

An end-to-end **Bronze → Silver → Gold** healthcare analytics architecture built in **Python** and **DuckDB SQL** that unifies **15,000 outpatient EHR scheduling records** with **50,000 continuous wearable telemetry events** (`Heart Rate`, `Systolic Blood Pressure`, and `Blood Glucose`) under **HIPAA Safe Harbor (`45 CFR § 164.514(b)`)** de-identification controls.

<img width="1581" height="753" alt="image" src="https://github.com/user-attachments/assets/8e9d924f-4e4d-4ae4-b6e8-2d7572804aa7" />


---

## Business Problem & Architecture Overview

Healthcare systems lose millions annually to missed outpatient appointments while struggling to monitor post-discharge patients between clinic visits. This project implements a governed three-tier Medallion Lakehouse to solve both operational bottlenecks simultaneously:

1. **Bronze Layer (`data_bronze/`) — Raw Multi-Modal Ingestion:**
   * Ingests `15,250` raw outpatient EHR appointment records (`CSV`, containing simulated PHI, duplicate bookings, and missing lead times) alongside `50,000` raw hourly wearable biometric telemetry events (`JSON`).
2. **Silver Layer (`data_silver/`) — HIPAA Safe Harbor De-Identification & Data Hygiene:**
   * Enforces **HIPAA Safe Harbor (`45 CFR § 164.514(b)`)** compliance prior to downstream analytics:
     * Strips direct identifiers (`patient_name`) and replaces raw `patient_id` values with an irreversible **16-character salted SHA-256 `patient_token`** (`preserving deterministic cross-table joins without exposing PHI`).
     * Truncates 5-digit ZIP codes to **3-digit prefixes (`zip_3digit`)**.
     * Top-codes patient ages `90+` to **`90` (`age_safe_harbor`)**.
   * Eliminates `250` duplicate appointment rows (`15,250 → 15,000`) and imputes `180` missing scheduling lead times via median imputation.
3. **Gold Layer (`data_gold/`) — Analytical SQL Feature Engineering & Dual ML Triage:**
   * **DuckDB SQL (`CTEs & Rolling Window Functions`):** Computes rolling 24-hour personal patient baselines (`AVG`, `STDDEV_SAMP`, and personal heart-rate Z-scores) and joins patient wearable summaries onto outpatient scheduling records on `patient_token`.
   * **Model A — 48-Hour Appointment No-Show Predictor (`XGBoost`):** Achieves **`0.761 Test ROC-AUC`**, ranking the top `500` highest-risk appointments (`gold_noshow_triage_queue.csv`) driven by scheduling lead time and prior no-show history for proactive outreach.
   * **Model B — Post-Discharge Physiological Anomaly Detector (`Isolation Forest`):** Unsupervised anomaly detection across `Heart Rate`, `Systolic BP`, and `Blood Glucose` that flags **`400` acute clinical danger spikes** (`gold_clinical_alerts_queue.csv`) for care-team review.

---

## Repository Structure

```text
healthcare_medallion_lakehouse/
├── data_bronze/
│   ├── ehr_appointments_raw.csv          # 15,250 raw outpatient records with simulated PHI & anomalies
│   └── wearable_vitals_raw.json          # 50,000 raw hourly wearable telemetry events
├── data_silver/
│   ├── ehr_appointments_silver.csv       # 15,000 deduplicated, HIPAA Safe Harbor tokenized records
│   └── wearable_vitals_silver.csv        # 50,000 tokenized, schema-validated telemetry records
├── data_gold/
│   ├── gold_scheduling_features.csv      # SQL-enriched outpatient scheduling feature table
│   ├── gold_vitals_features.csv          # Rolling 24h window-enriched biometric table
│   ├── gold_noshow_triage_queue.csv      # Top 500 XGBoost high-risk no-show appointments
│   └── gold_clinical_alerts_queue.csv    # 400 Isolation Forest acute physiological alerts
├── src/
│   ├── 01_generate_healthcare_data.ipynb # Synthetic EHR + wearable telemetry generator
│   ├── 02_bronze_to_silver_hipaa_etl.ipynb # HIPAA Safe Harbor de-identification & hygiene ETL
│   └── 03_gold_sql_and_ml_models.ipynb   # DuckDB SQL window features + XGBoost & Isolation Forest
└── README.md
```

---

## Tech Stack

* **Languages & Query Engines:** Python (`pandas`, `numpy`, `hashlib`), DuckDB SQL (`CTEs`, `RANGE` window functions, `LEFT JOIN`)
* **Machine Learning:** `XGBoost` (`XGBClassifier`), `scikit-learn` (`IsolationForest`, `roc_auc_score`)
* **Data Governance:** HIPAA Safe Harbor (`45 CFR § 164.514(b)`) Salted SHA-256 Tokenization, ZIP-3 Truncation, Age 90+ Top-Coding
