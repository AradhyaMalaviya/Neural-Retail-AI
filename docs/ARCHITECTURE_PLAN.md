# 🏗️ Architecture Plan
# NeuralRetail — AI Sales Intelligence Platform

> **Version:** 1.0  
> **Date:** 2026-06-23  
> **Author:** Aaradhya Malaviya  
> **Organization:** Amdox Technologies | AMX-DS-2026-04 | June 2026  
> **Status:** Draft / Implementation Ready  
> **Source Documents:** `fastapi_app.py` · `NeuralRetail_Dashboard.py` · `README.md` · `PRD.md`

---

## Table of Contents

1. [What This Document Is](#1-what-this-document-is)
2. [What the System Does — In One Paragraph](#2-what-the-system-does--in-one-paragraph)
3. [The Main Components](#3-the-main-components)
4. [The Full Data Journey — Step by Step](#4-the-full-data-journey--step-by-step)
5. [How the Components Interact — The Order of Operations](#5-how-the-components-interact--the-order-of-operations)
6. [How User Input Is Processed](#6-how-user-input-is-processed)
7. [How Success Is Confirmed](#7-how-success-is-confirmed)
8. [What Happens When Something Goes Wrong](#8-what-happens-when-something-goes-wrong)
9. [The Complete System Map](#9-the-complete-system-map)
10. [Key Rules the Architecture Must Follow](#10-key-rules-the-architecture-must-follow)
11. [Summary — The Architecture in 60 Seconds](#11-summary--the-architecture-in-60-seconds)

---

## 1. What This Document Is

This document outlines the system architecture plan for the **NeuralRetail AI Sales Intelligence Platform**. It describes how the transactional data pipelines, machine learning inference engines, REST API services, and analytics UI components fit together. It is designed to act as a technical blueprint for engineers, developers, and data scientists maintaining or extending the NeuralRetail stack.

---

## 2. What the System Does — In One Paragraph

The NeuralRetail AI platform transforms raw transactional logs into high-frequency operational decisions by automating data cleaning pipelines, running KMeans customer segmentation, classifying customer churn risk via an XGBoost and LightGBM ensemble, forecasting future item demand through Prophet, and outputting Economic Order Quantity (EOQ) and ABC-XYZ reorder parameters. These processes are served through a FastAPI backend (running on port 8000 with sub-5ms RAM-cached response latencies) and represented in an interactive Streamlit BI Dashboard (port 8501) that guides inventory managers, CRM marketers, and executive planners.

---

## 3. The Main Components

The NeuralRetail system is partitioned into six core components:

```
+-------------------------------------------------------------------------------+
|                               NEURALRETAIL CORE                               |
|                                                                               |
|  +--------------------+   +--------------------+   +--------------------+     |
|  | 1. Data Cleaner    |   | 2. Feature Engineer|   | 3. ML Model Suite  |     |
|  | neuralretail1.ipynb|   | temporal/weather/  |   | KMeans / XGBoost / |     |
|  |                    |   | competitor prices  |   | LightGBM / Prophet |     |
|  +---------+----------+   +---------+----------+   +---------+----------+     |
|            |                        |                        |                |
|            v                        v                        v                |
|  +---------+----------+   +---------+----------+   +---------+----------+     |
|  | 4. Data Store      |   | 5. REST API Layer  |   | 6. BI Dashboard    |     |
|  | 4 Excel files /    |   | fastapi_app.py     |   | NeuralRetail_      |     |
|  | 3 Pickle models    |   | (Port 8000)        |   | Dashboard.py       |     |
|  +--------------------+   +--------------------+   +--------------------+     |
+-------------------------------------------------------------------------------+
```

### 3.1 — Data Cleaner (`neuralretail1.ipynb`)
Handles raw Excel logs. Drops rows with missing critical IDs (e.g., CustomerID), handles null values in other columns, eliminates duplicates, filters invalid values (e.g., Quantity $\le 0$ or UnitPrice $\le 0$), removes cancellations (invoices starting with "C"), and applies Interquartile Range (IQR) filters to clean outlier transactions.

### 3.2 — Feature Engineer
Derives variables from transaction records. Calculates total Revenue (`Quantity * UnitPrice`), extracts datetime segments (Year, Month, DayOfWeek, IsWeekend, Quarter), incorporates competitor pricing indexes, and adds mock local weather records (temperature, rainfall) to train models.

### 3.3 — Machine Learning Model Suite
Contains the serialized inference architectures:
- **KMeans Segmenter:** Grouping customer profiles into four categories based on standardized RFM (Recency, Frequency, Monetary) vectors.
- **Ensemble Churn Classifier:** LightGBM and XGBoost models combined to output probability estimates of customer attrition.
- **Time-Series Prophet:** Predicts daily stocking demand by item code, modeling yearly and weekly seasonal adjustments.

### 3.4 — Data Store
Persists cleaned tables and models locally:
- `data/online_retail_CLEANED.xlsx` (~25.2 MB)
- `data/rfm_segments_churn.xlsx` (~1.2 MB)
- `data/inventory_eoq.xlsx` (~546 KB)
- `data/demand_forecast.xlsx` (~307 KB)
- `models/churn_model.pkl` (~632 KB)
- `models/forecast_model.pkl` (~61 KB)
- `models/segment_model.pkl` (49 bytes KMeans pointer metadata)

### 3.5 — REST API serving Layer (`fastapi_app.py`)
A FastAPI wrapper exposing 8 predictive and administrative endpoints on port 8000. It reads data files into local RAM at startup to serve validation schemas and inference scores in under 5ms, avoiding slow disk read operations.

### 3.6 — BI Dashboard UI (`NeuralRetail_Dashboard.py`)
A Streamlit web application running on port 8501. It accesses the backend REST APIs and visualizes data using Plotly charts. Key pages include Executive KPIs, Sales Details, Customer Retention Lookup, Demand Forecasting, Inventory Optimization, and MLOps performance audits.

---

## 4. The Full Data Journey — Step by Step

```
+-----------+     +------------+     +-------------+     +-------------+
| Ingestion | --> | Cleaning   | --> | Feature Eng | --> | ML Modeling |
+-----------+     +------------+     +-------------+     +-------------+
                                                                |
+-----------+     +------------+     +-------------+            v
| UI Render | <-- | API Server | <-- | RAM Cache   | <-- | Data Export |
+-----------+     +------------+     +-------------+     +-------------+
```

1. **Transaction Ingestion:** Raw transactional spreadsheets are gathered from databases.
2. **Standardization:** Datetimes are cast, labels are cleaned, and null entries are imputed.
3. **Outlier Filtration:** Interquartile Range thresholds remove skew from bulk orders.
4. **Calculations:** Adds engineered temporal indicators, competitor prices, and temperature features.
5. **Segmentation Fitting:** Standardizes Recency, Frequency, and Monetary scores, then trains the KMeans segmenter.
6. **Supervised Fitting:** Trains XGBoost and LightGBM models on historical customer activity.
7. **Demand Fitting:** Prophet generates 30/60/90 days demand profiles for each SKU.
8. **Operational Integration:** Computes Economic Order Quantity (EOQ), Safety Stock boundaries, and Reorder Points.
9. **Exporting:** Cleaned data sheets are saved to the `data/` folder.
10. **Pre-loading:** FastAPI parses spreadsheets into memory arrays on startup.
11. **REST Request scoring:** Validates input parameters via Pydantic, evaluates inputs against memory tables, and returns JSON payloads.
12. **Dashboard Visualizing:** Streamlit retrieves metrics from the REST API and renders interactive charts.

---

## 5. How the Components Interact — The Order of Operations

### 5.1 — REST API Serving Loop

```
[Web UI / CRM Client]             [FastAPI Gateway]            [In-Memory RAM Cache]
         |                                |                              |
         |--- POST /predict/churn ------->|                              |
         |    (CustomerID: "17850")       |                              |
         |                                |--- Query customer ID ------->|
         |                                |<-- Return RFM features ------|
         |                                |                              |
         |                                |--- Run Ensemble Predict ---->|
         |                                |<-- Return Churn Proba -------|
         |                                |                              |
         |                                |--- Resolve CRM Recs -------->|
         |                                |<-- Return recommendation ----|
         |<-- Return ChurnResponse JSON --|                              |
         |                                |                              |
```

### 5.2 — Dashboard Presentation Loop

```
[User Browser]                   [Streamlit Page]             [FastAPI REST Port 8000]
      |                                 |                                |
      |--- Select SKU "22423" --------->|                                |
      |                                 |--- Check local cache ----------|
      |                                 |    (Cache Miss)                |
      |                                 |                                |
      |                                 |--- POST /inventory/reorder --->|
      |                                 |<-- Return ReorderResponse -----|
      |                                 |                                |
      |                                 |--- Save result to cache -------|
      |                                 |--- Render Plotly visual -------|
      |<-- Show reorder parameters -----|                                |
      |                                 |                                |
```

---

## 6. How User Input Is Processed

### 6.1 — API Schema Input Processing
The FastAPI backend parses requests using typed validation schemas. Below is the step-by-step verification pipeline for an inventory query:

```python
# Pydantic model enforces structural type safety
class ReorderRequest(BaseModel):
    stock_code: str = Field(..., example="85123A")

@app.post("/inventory/reorder", response_model=ReorderResponse)
def inventory_reorder(req: ReorderRequest):
    df = DATA["inventory"]
    # Verify inventory datastore is loaded
    if df.empty:
        raise HTTPException(503, "inventory_eoq.xlsx not loaded.")
        
    # Match alphanumeric SKU code
    mask = df["StockCode"].astype(str) == str(req.stock_code)
    if not mask.any():
        raise HTTPException(404, f"StockCode '{req.stock_code}' not found.")
        
    row = df[mask].iloc[0]
    return ReorderResponse(
        stock_code    = req.stock_code,
        eoq           = round(float(row.get("EOQ",          0)), 0),
        safety_stock  = round(float(row.get("SafetyStock",  0)), 0),
        reorder_point = round(float(row.get("ReorderPoint", 0)), 0),
        avg_daily_qty = round(float(row.get("AvgDailyQty",  0)), 2),
        abc_class     = str(row.get("ABC",       "")),
        xyz_class     = str(row.get("XYZ",       "")),
        abc_xyz       = str(row.get("ABC_XYZ",   "")),
        is_dead_stock = bool(row.get("IsDeadStock", 0)),
        stockout_risk = str(row.get("StockoutRisk", "")),
        recommendation= get_reorder_recommendation(row),
    )
```

---

## 7. How Success Is Confirmed

System operations are validated through both per-request checks and system-level performance evaluations:

### 7.1 — Per-Request Verification
- **API Schema Compliance:** Automatically enforced via Pydantic model checks on every request.
- **Latency Monitoring:** Logs output performance times for all calls.
- **Lookup Verification:** Validates that IDs exist in the loaded datastores, returning explicit HTTP 404 errors for invalid queries.

### 7.2 — System-Level Verification
- **Health Checks:** The `/health` endpoint tracks system state and loaded data counts.
- **Model Monitoring:** The `/summary` endpoint provides key performance metrics to monitor system status.
- **Decoupled Configuration:** Absolute path resolution dynamically resolves target paths relative to the current directory structure.

---

## 8. What Happens When Something Goes Wrong

The architecture handles four common operational failure scenarios:

### Failure Scenario 1: Malformed Client Payload
- **Action:** User submits a request with an invalid structure (e.g. missing `customer_id` fields).
- **Behavior:** FastAPI's Pydantic validation interceptor catches the request and returns an `HTTP 422 Unprocessable Entity` response, detailing the validation error without executing backend code.

### Failure Scenario 2: Missing Data Spreadsheets
- **Action:** An Excel source file (e.g. `demand_forecast.xlsx`) is missing from the server directory.
- **Behavior:** The system outputs a critical startup log warning, but allows other endpoints to run. If the missing resource is requested, the system returns an `HTTP 503 Service Unavailable` message.

### Failure Scenario 3: Request for Non-Existent ID
- **Action:** User queries an unrecognized customer ID or SKU stock code.
- **Behavior:** The system returns an `HTTP 404 Not Found` response with a clear message (e.g., `Customer '99999' not found.`), preventing database errors.

### Failure Scenario 4: Front-end to Back-end Disconnect
- **Action:** The Streamlit dashboard cannot communicate with the FastAPI backend.
- **Behavior:** The dashboard UI displays a clear connection error message and falls back to locally parsed data files, allowing the user to continue analyzing data offline.

---

## 9. System Map

```
======================================= SYSTEM DIRECTORY MAP =======================================

NeuralRetail-AI-Sales-Intelligence/
│
├── requirements.txt                    # Pinned library dependencies
├── README.md                           # System instructions
│
├── data/                               # Cleaned data files (xlsx)
│   ├── online_retail_CLEANED.xlsx      # Cleaned transaction dataset
│   ├── rfm_segments_churn.xlsx         # Customer profiles & Churn probability
│   ├── inventory_eoq.xlsx              # Optimized reorder quantities
│   └── demand_forecast.xlsx            # Prophet demand forecast values
│
├── models/                             # Serialized ML model binaries
│   ├── churn_model.pkl                 # XGBoost / LightGBM ensemble
│   ├── segment_model.pkl               # KMeans cluster model
│   └── forecast_model.pkl              # Prophet forecast model
│
├── app/                                # Serving and UI layers
│   ├── fastapi_app.py                  # API scoring backend (port 8000)
│   └── NeuralRetail_Dashboard.py       # Analytical dashboard (port 8501)
│
└── docs/                               # Documentation assets
    ├── architecture.png                # Structural design layout
    ├── PRD.md                          # Product Requirements Document
    └── ARCHITECTURE_PLAN.md            # System Architecture Plan

====================================================================================================
```

---

## 10. Key Rules the Architecture Must Follow

- **Rule 1:** Decouple components so that the Streamlit UI and FastAPI backend run as independent services.
- **Rule 2:** All data files and ML models must be loaded into memory at startup to keep response times under 5ms.
- **Rule 3:** Resolve all directory references using absolute paths relative to `__file__` with `pathlib`.
- **Rule 4:** Enforce type safety on all REST inputs and outputs using Pydantic validation schemas.
- **Rule 5:** Keep the dashboard responsive by using `@st.cache_data` for heavy data loading operations.
- **Rule 6:** Convert GBP to INR using a multiplier of 107 in the dashboard.
- **Rule 7:** Use Gunicorn with Uvicorn workers to support concurrent requests in production.
- **Rule 8:** Standardize error tracking using Python's built-in `logging` module.
- **Rule 9:** Expose health status and summary statistics via `/health` and `/summary` endpoints.
- **Rule 10:** Separate development notebooks from core production code.

---

## 11. Summary — The Architecture in 60 Seconds

The NeuralRetail platform separates the frontend and backend into two decoupled services. Machine learning models and data files are pre-loaded into memory at server startup to achieve sub-5ms response times. The Streamlit dashboard queries the FastAPI backend to visualize key metrics, and path variables are dynamically resolved to ensure easy cross-platform deployment.

---
> **Document Status:** Draft v1.0  
> **Prepared by:** Aaradhya Malaviya (Data Science & Analytics)
