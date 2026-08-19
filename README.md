# Production Excellence Intelligence Platform

An ML + classical industrial-engineering platform for shop-floor
manufacturing operations — built around the concepts an Assistant Manager
(Manufacturing) role actually uses day to day: OEE, downtime root cause,
cycle time, Six Sigma/SPC, and CAPA tracking.

## Live Demo : https://forgesightoee.streamlit.app/

## What it does

- **OEE Calculation** (classical formula: Availability × Performance ×
  Quality) with full loss breakdown by line/shift.
- **Downtime Cause Prediction** (XGBoost classifier) — predicts why a
  downtime event is likely to occur from shift context.
- **Cycle Time Prediction** (XGBoost regression) — predicts cycle time from
  operational factors, with a what-if simulator for lean-initiative targets.
- **Quality Control / Six Sigma (SPC)** — classical 3-sigma control charts
  and Cp/Cpk process capability indices, PLUS an ML text classifier that
  reads defect descriptions and predicts root cause.
- **CAPA Tracker** — recurring defect issues grouped by line + root cause,
  prioritized, and tracked through Open → In Progress → Closed.

## Model performance (on the current synthetic dataset)

- **Downtime Cause Classifier (XGBoost):** 68.3% accuracy across 6 classes
  (vs 16.7% random baseline). Strongest on Changeover (89% recall),
  Mechanical Failure (83% recall), Planned Maintenance (91% recall).
- **Cycle Time Predictor (XGBoost regression):** MAE 2.7% of average cycle
  time, R² = 0.83.
- **Defect Root Cause Classifier (TF-IDF + Logistic Regression):** 90.1%
  accuracy across 4 classes (vs 25% random baseline).

## How this differs from the Industry 4.0 project

This platform predicts operational/contextual causes (why did downtime
happen given the shift's conditions, what drives cycle time, what's the
root cause of a defect from its text description) using classification and
regression on shift-level operational data.

The Industry 4.0 project predicts machine-level failure from sensor
signals (vibration, temperature, tool wear) using anomaly detection and
RUL-style degradation modeling. Different question, different data shape,
different techniques — no overlap.

## Folder structure

```
oee-production-excellence-platform/
├── data/processed/          -> generated datasets + trained models
├── src/
│   ├── data_generation.py         -> synthetic shift/defect data generator
│   ├── oee_calculation.py         -> OEE formula (classical)
│   ├── downtime_cause_model.py    -> XGBoost downtime cause classifier
│   ├── cycle_time_model.py        -> XGBoost cycle time regressor
│   ├── defect_root_cause_model.py -> TF-IDF + LogReg text classifier
│   ├── spc_analysis.py            -> SPC control charts + Cp/Cpk (classical)
│   ├── capa_tracker.py            -> CAPA issue log builder
│   ├── theme.py / utils.py        -> shared UI theme + data loaders
├── pages/                    -> Streamlit multi-page app
│   ├── 1_OEE_Loss_Analysis.py
│   ├── 2_Downtime_Cause_Prediction.py
│   ├── 3_Cycle_Time_Analysis.py
│   ├── 4_Quality_Control_SPC.py
│   └── 5_CAPA_Tracker.py
├── Home.py
└── requirements.txt
```

## How to run it

```bash
pip install -r requirements.txt --break-system-packages
streamlit run Home.py
```

**To regenerate data/models (run in this order):**
```bash
python3 src/data_generation.py
python3 src/oee_calculation.py
python3 src/downtime_cause_model.py
python3 src/cycle_time_model.py
python3 src/defect_root_cause_model.py
python3 src/spc_analysis.py
python3 src/capa_tracker.py
```

## Assumptions used

- Ideal production rate: 12 units/min
- Planned shift length: 480 minutes (8 hours)
- Quality spec: defect rate target below 1.5% (matches JD's stated
  deliverable), upper spec limit 3.0%
- Downtime cause prediction is per-event from shift context (not a
  time-series forecast)
- Data is realistic synthetic (mirrors real FMCG plant patterns --
  changeover-linked downtime, weekend material shortages, night-shift
  operator delays, weekly maintenance schedules) rather than a real
  company's actual production data
