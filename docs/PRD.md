# 📋 Product Requirements Document (PRD)
# NeuralRetail — AI Sales Intelligence Platform

> **Version:** 1.0  
> **Date:** 2026-06-23  
> **Author:** Aaradhya Malaviya  
> **Organization:** Amdox Technologies | AMX-DS-2026-04 | June 2026  
> **Status:** Draft / Implementation Ready  
> **Source Documents:** `fastapi_app.py` · `NeuralRetail_Dashboard.py` · `README.md`

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Product Vision & Objectives](#2-product-vision--objectives)
3. [Stakeholders & Target Users](#3-stakeholders--target-users)
4. [System Overview](#4-system-overview)
5. [Current State Assessment](#5-current-state-assessment)
6. [Functional Requirements](#6-functional-requirements)
7. [Non-Functional Requirements](#7-non-functional-requirements)
8. [System Architecture](#8-system-architecture)
9. [Data Requirements](#9-data-requirements)
10. [API Specification](#10-api-specification)
11. [Technology Stack](#11-technology-stack)
12. [Dashboard Requirements](#12-dashboard-requirements)
13. [Machine Learning Pipeline Requirements](#13-machine-learning-pipeline-requirements)
14. [Testing Strategy](#14-testing-strategy)
15. [Deployment & Infrastructure](#15-deployment--infrastructure)
16. [Implementation Roadmap](#16-implementation-roadmap)
17. [Risk Register](#17-risk-register)
18. [Quality Gates & Acceptance Criteria](#18-quality-gates--acceptance-criteria)
19. [Future Scope](#19-future-scope)
20. [Appendices](#20-appendices)

---

## 1. Executive Summary

### 1.1 — Product Overview

NeuralRetail AI is an end-to-end, machine learning-powered retail analytics and decision-support platform designed to transform raw transactional data into actionable predictive insights. The platform leverages advanced segmentation, forecasting, and classification models to address customer retention, demand planning, and inventory cost control. 

The system consists of two primary operational components:
1. A high-performance **FastAPI REST API** serving real-time model inferences and inventory recommendations.
2. A feature-rich **Streamlit BI Dashboard** enabling interactive exploratory analysis, customer profile lookup, demand forecasting visualization, and MLOps performance monitoring.

### 1.2 — Problem Statement

Modern retail operations suffer from fragmented and siloed transactional data, leading to severe operational inefficiencies:
- **High Churn Rates:** Difficulty in identifying early churn indicators before high-value customers lapse.
- **Suboptimal Inventory Levels:** Lack of systematic safety stock and reorder point calculations, causing costly stockouts or bloated capital lockup.
- **Inaccurate Demand Visibility:** Inability to predict future SKU-level demand with seasonal adjustments, leading to reactive supply-chain decisions.
- **Lack of Unified Intelligence:** No single operational layer bridging predictive customer value (CLV) with daily warehousing metrics.

### 1.3 — Proposed Solution

NeuralRetail AI provides a unified, production-ready environment that closes the loop between data science and operational execution. The platform utilizes:
- **RFM Customer Segmentation:** Standardizing customer behaviors into four distinct segments (Champions, Loyal, At Risk, Lost) using KMeans.
- **Ensemble Churn Classification:** An XGBoost and LightGBM ensemble classifier to estimate the probability of customer churn.
- **Prophet Demand Forecasting:** A time-series forecasting model to predict future daily SKU demand.
- **EOQ & ABC-XYZ Warehousing:** Systematic economic order quantity (EOQ) optimization linked to service-level classifications.

### 1.4 — Success Metrics

| Metric | Target | Measurement Method |
|---|---|---|
| Churn Prediction Quality | AUC-ROC $\ge 0.91$ | Cross-validation on testing split |
| Demand Forecast Accuracy | MAPE $\le 8.4\%$ | Historical backtesting on SKU demand |
| API Response Latency (P99) | $\le 5$ ms | RAM-caching performance logging |
| Dashboard Render Time | $\le 2.0$ seconds | Streamlit `@st.cache_data` audit |
| Inventory Cost Reduction | $\ge 20\%$ decrease in safety stock costs | EOQ vs. traditional ordering backtest |
| Active Coverage | 100% SKU mapping in inventory engine | Database check on input items |

---

## 2. Product Vision & Objectives

### 2.1 — Vision Statement

To establish a state-of-the-art retail intelligence platform that empowers decision-makers with millisecond-latency predictive insights, bridging the gap between customer relationship management and automated supply chain optimization.

### 2.2 — Core Objectives

- **OBJ-01:** Synchronize the machine learning lifecycle from offline notebook experimentation to real-time production API serving.
- **OBJ-02:** Provide an interactive, premium-quality executive UI utilizing customized theme tokens, interactive Plotly charts, and clear actionable labels.
- **OBJ-03:** Maintain sub-5ms API response latencies for core endpoint scoring by utilizing in-memory RAM caches of cleaned datasets.
- **OBJ-04:** Enforce structural data contracts on all incoming API requests using Pydantic request/response validations.
- **OBJ-05:** Establish robust inventory rules linking customer segmentation profiles directly to warehouse reorder patterns.
- **OBJ-06:** Ensure all local file operations leverage absolute paths relative to `__file__` using python's `pathlib` library to guarantee cross-platform deployment.

### 2.3 — Out of Scope (v1.0)

The following components are excluded from the current v1.0 release:
- Real-time Kafka-based transaction streaming pipelines.
- Neural time-series architectures (e.g., DeepAR, LSTM) for forecasting.
- Natural Language Processing (NLP) chat interfaces for query parsing.
- User authentication and role-based access control (RBAC).
- Multi-region database replication or external Snowflake/BigQuery sync.
- Automated email/SMS alerting triggers for low stock or high churn risk.

---

## 3. Stakeholders & Target Users

### 3.1 — Stakeholders

- **Amdox Technologies Leadership:** Oversees operational alignment, product positioning, and resource allocation.
- **Product Owner:** aaradhya.malaviya@amdox.com — Directs feature prioritization, design approval, and compliance tracking.
- **Lead Data Scientist & Developer:** Aaradhya Malaviya — Leads model training, backend FastAPI construction, dashboard engineering, and deployment planning.

### 3.2 — Target Users

| Persona | Role | Primary Goals | Dashboard Focus |
|---|---|---|---|
| **Inventory Manager** | Warehouse & Stock Control | Minimize stockouts, manage reorder alerts, optimize storage costs. | Inventory Dashboard |
| **Marketing Manager** | CRM & Loyalty Operations | Deploy targeted campaigns, identify VIPs, prevent customer churn. | Customer Dashboard |
| **Executive Leader** | Strategic Business Planning | Monitor top-level revenue, customer growth, and inventory health metrics. | Executive Overview |
| **Data Engineer / MLOps** | System Performance & Retraining | Monitor API health, track model drift, debug endpoints, oversee latency. | MLOps Monitor |

---

## 4. System Overview

### 4.1 — System Architecture

NeuralRetail AI decouples the serving layer (FastAPI) from the user interface (Streamlit), allowing independent scaling. Data files and model serialization artifacts are loaded into memory at server startup to ensure rapid response times.

```
+----------------------------------------------------------------------------------------+
|                                  USER (Web Browser)                                    |
|                                                                                        |
|    +------------------------------------------------------------------------------+    |
|    |                          Streamlit Dashboard UI (Port 8501)                  |    |
|    |  [Executive]    [Sales]    [Customer]    [Forecast]    [Inventory]    [MLOps]    |    |
|    +----------------------------------------+-------------------------------------+    |
|                                             | HTTP Requests (REST)                     |
+---------------------------------------------|------------------------------------------+
                                              v
+----------------------------------------------------------------------------------------+
|                                 FastAPI Serving API (Port 8000)                        |
|                                                                                        |
|     +-------------------------+  +-------------------------+  +------------------+     |
|     | /predict/churn          |  | /predict/demand         |  | /health          |     |
|     +-------------------------+  +-------------------------+  +------------------+     |
|     +-------------------------+  +-------------------------+  +------------------+     |
|     | /segment/score          |  | /inventory/reorder      |  | /summary         |     |
|     +-------------------------+  +-------------------------+  +------------------+     |
|     +-------------------------+  +-------------------------+                           |
|     | /predict/churn/high-risk|  | /inventory/alerts       |                           |
|     +-------------------------+  +-------------------------+                           |
|                                             |                                          |
|                                             | RAM Data Access                          |
|                                             v                                          |
|     +----------------------------------------------------------------------------+     |
|     |                         In-Memory Data Structures (RAM Cache)              |     |
|     |  * rfm_df (~4,300 rows)                       * inventory_df (~3,600 rows) |     |
|     |  * forecast_df (~100,000 rows)                * cleaned_sales (~380K rows) |     |
|     +---------------------------------------+------------------------------------+     |
|                                             |                                          |
|                                             | Serialization Artifacts                  |
|                                             v                                          |
|     +----------------------------------------------------------------------------+     |
|     |                            Trained Serialization Models                    |     |
|     |  * churn_model.pkl (XGBoost/LightGBM)         * forecast_model.pkl (Prophet)|     |
|     |  * segment_model.pkl (KMeans k=4)                                          |     |
|     +----------------------------------------------------------------------------+     |
+----------------------------------------------------------------------------------------+
```

### 4.2 — End-to-End Data Flow

The full system data journey comprises 12 distinct steps from initial ingestion to end-user visualization:

1. **Ingestion:** Raw transaction spreadsheets are fetched from source databases.
2. **Cleaning:** `neuralretail1.ipynb` runs outlier rejection, datetime casting, and null imputation.
3. **Feature Engineering:** Temporal features (Year, Month, DayOfWeek), mock weather statistics, and competitor prices are calculated.
4. **Segmentation Processing:** KMeans scores RFM vectors to produce Champion/Loyal/At Risk/Lost labels.
5. **Churn Modeling:** XGBoost and LightGBM predict probability scores on RFM histories.
6. **Time-Series Forecasting:** Prophet models seasonal SKU demand, generating 30/60/90 days demand profiles.
7. **Inventory Calculation:** Economic Order Quantity, Safety Stock, and Reorder Points are evaluated.
8. **Exporting:** Cleaned and engineered features are exported to excel datastores (`data/`).
9. **Startup Loading:** FastAPI parses all excel tables using `pandas` at server boot.
10. **Schema Validation:** FastAPI validates incoming customer and stock request payloads using Pydantic.
11. **API Calculation:** API resolves request parameters against memory tables to produce a JSON response.
12. **UI Render:** Streamlit parses the API payloads, caches identical parameters, and draws plotly components.

---

## 5. Current State Assessment

### 5.1 — What Is Working

- **Data Ingestion & Formatting:** Decoupled data files are placed under `data/` and loaded via relative paths.
- **Model Files:** `churn_model.pkl`, `forecast_model.pkl`, and `segment_model.pkl` are fully serialized and present.
- **Scoring Layer:** FastAPI application runs successfully on port 8000 and serves all 8 endpoints.
- **Dashboard Interface:** Streamlit app runs successfully on port 8501, referencing a customized sidebar and color scheme.
- **GBP to INR Multiplier:** Fully implemented in Dashboard loader to convert UK dataset currency to local operations.

### 5.2 — Outstanding & Next Steps

- **Containerization:** Create `Dockerfile` and `docker-compose.yml` to package FastAPI and Streamlit services.
- **Test Suite:** Set up unit tests for churn rules and inventory boundary cases under a `tests/` subdirectory.
- **CI/CD Integration:** Design a GitHub Actions workflow to check imports, code compliance, and tests.
- **API Observability:** Standardize logging statements, removing legacy print statements in favor of Python's structured `logging` module.

---

## 6. Functional Requirements

### 6.1 — Customer Churn Prediction (FR-001)

- **Input:** `customer_id` via a JSON POST request.
- **Processing:** Look up customer index in the RFM datastore. Extract Recency, Frequency, and Monetary scores. Score these features against the XGBoost ensemble model.
- **Output:** Churn probability (0.0 to 1.0), risk categorizations (Low, Medium, High), and CRM action directives.

### 6.2 — RFM Customer Segmentation (FR-002)

- **Input:** `customer_id` via a JSON POST request.
- **Processing:** Retrieve RFM parameters and KMeans cluster index. Determine VIP designation if the customer RFM score is in the top 10%.
- **Output:** Human-readable segment label, KMeans cluster identifier, cumulative RFM score, and VIP flag.

### 6.3 — Demand Forecasting (FR-003)

- **Input:** `stock_code` and `days_ahead` (integer range 1 to 90).
- **Processing:** Fetch forecasted rows from the time-series forecasting datastore. Sort by target date.
- **Output:** List of predicted daily quantity demands, confidence bounds (upper/lower), and long-term average daily volume.

### 6.4 — Inventory Optimization (FR-004)

- **Input:** `stock_code` via a JSON POST request.
- **Processing:** Map product demand characteristics. Compute safety stock boundaries, Reorder Point (ROP), and Economic Order Quantity (EOQ). Apply ABC-XYZ value-variability classification.
- **Output:** EOQ (integer units), safety stock limit, reorder point threshold, ABC classification, stockout risk indicator, and replenishment suggestion.

### 6.5 — Health & Status Metrics (FR-005)

- **Input:** GET request to `/health` or `/summary`.
- **Processing:** Count active rows across the memory database. Summarize high stockout risk counts, VIP count, and overall average churn probability.
- **Output:** System uptime confirmation, loaded record sizes, and high-level KPIs.

### 6.6 — Interactive Business Intelligence (FR-006)

- **Input:** Sidebar page navigation selection.
- **Processing:** Periodically queries the API to pull model metadata and logs. Loads Plotly visualizations.
- **Output:** Visual graphs of sales trends, RFM cluster scatterplots, Prophet forecasts with uncertainty bands, and warehouse stock matrices.

---

## 7. Non-Functional Requirements

### 7.1 — Performance & Scalability

- **API Serving Latency:** Average request duration must be under 5 milliseconds (P95 < 10ms) by utilizing in-memory tables.
- **Startup Time:** The FastAPI service must start and parse all Excel datastores into memory in under 15 seconds.
- **Memory Footprint:** In-memory dataset caching must consume less than 1.5 GB of RAM.

### 7.2 — Reliability & Fault Tolerance

- **Graceful Failure Mode:** If a data file is missing at startup, the system must log a critical warning and allow the server to run in a degraded state rather than crashing.
- **Validation Bounds:** Requests for missing customer IDs or SKU stock codes must return clear, descriptive HTTP 404 responses.
- **Gunicorn Resiliency:** Use multiple worker processes for FastAPI in production to support concurrent request handling.

### 7.3 — Design & Aesthetics

- **Brand Font:** Space Grotesk.
- **Color Tokens:**
  - `Primary` (Orange): `#E84E1B`
  - `Secondary` (Orange-Yellow): `#F7941D`
  - `Accent` (Yellow): `#FBBA13`
  - `Background`: `#0f0f1a`
  - `Cards`: `#1a1a2e`
- **Responsive Guidelines:** All interactive charts must use responsive CSS sizing to scale down on mobile screens.

---

## 8. System Architecture Details

### 8.1 — Component Mapping

```
NeuralRetail-AI-Sales-Intelligence/
│
├── app/
│   ├── fastapi_app.py                 <-- Rest API serving model metrics
│   └── NeuralRetail_Dashboard.py      <-- Front-end analytics dashboard
│
├── data/
│   ├── online_retail_CLEANED.xlsx     <-- Cleaned transaction tables
│   ├── rfm_segments_churn.xlsx        <-- Segment assignment database
│   ├── inventory_eoq.xlsx             <-- Warehousing metrics (EOQ, ROP)
│   └── demand_forecast.xlsx           <-- Prophet prediction forecasts
│
├── models/
│   ├── churn_model.pkl                <-- XGBoost / LightGBM ensemble
│   ├── segment_model.pkl              <-- KMeans cluster centroids
│   └── forecast_model.pkl             <-- Prophet forecast model
```

### 8.2 — Dependency Lifecycle

```mermaid
graph TD
    Data[data/*.xlsx] -->|Loaded at startup| API[fastapi_app.py]
    Models[models/*.pkl] -->|Imported via joblib| API
    API -->|Port 8000 REST| UI[NeuralRetail_Dashboard.py]
    UI -->|Port 8501 Browser| User[Category Manager]
```

---

## 9. Data Requirements

### 9.1 — Input Data Fields

| Name | Source Data Column | Type | Target Range | Description |
|---|---|---|---|---|
| `CustomerID` | Customer ID | String / Int | 5-digit code | Unique customer ID |
| `StockCode` | StockCode | String | Alphanumeric | Unique product identifier |
| `Quantity` | Quantity | Integer | $>0$ | Transaction quantity |
| `UnitPrice` | UnitPrice | Float | $>0.0$ | Price per item in GBP |
| `InvoiceDate` | InvoiceDate | Datetime | 2009-12 to 2011-12 | Timestamp of order |

### 9.2 — Feature Engineering Rules

- **Revenue:** Computed as `Quantity * UnitPrice`.
- **Temporal Extraction:** `Year`, `Month`, `DayOfWeek` (0-6), and `IsWeekend` (1 if DayOfWeek $\ge 5$, else 0).
- **Recency (R):** Number of days between a customer's last purchase and the snapshot date (`max(InvoiceDate) + 1 day`).
- **Frequency (F):** Cumulative transaction count for the customer.
- **Monetary (M):** Cumulative customer revenue.
- **ABC Classification:** Based on revenue contribution (A: top 80%, B: next 15%, C: bottom 5%).
- **XYZ Classification:** Based on variability in daily sales demand (X: stable, Y: fluctuating, Z: highly volatile).

---

## 10. API Specification

### 10.1 — `GET /`
- **Description:** Server health status check.
- **Response:**
```json
{
  "project": "NeuralRetail AI Sales Intelligence",
  "status": "running",
  "docs": "/docs"
}
```

### 10.2 — `GET /health`
- **Description:** Validates database counts.
- **Response:**
```json
{
  "status": "healthy",
  "timestamp": "2026-06-23T13:20:00.000000",
  "data_loaded": {
    "rfm_customers": 4372,
    "inventory_skus": 3684,
    "forecast_rows": 110520,
    "sales_rows": 381420
  }
}
```

### 10.3 — `POST /predict/churn`
- **Request Body:**
```json
{
  "customer_id": "17850"
}
```
- **Response (200 OK):**
```json
{
  "customer_id": "17850",
  "churn_proba": 0.8951,
  "churn_risk": "High",
  "segment": "At Risk",
  "recency_days": 125,
  "frequency": 34,
  "monetary": 5340.25,
  "recommendation": "Immediate action: Send win-back offer with 20% discount. Flag for CRM."
}
```

### 10.4 — `POST /predict/demand`
- **Request Body:**
```json
{
  "stock_code": "85123A",
  "days_ahead": 7
}
```
- **Response (200 OK):**
```json
{
  "stock_code": "85123A",
  "forecast_days": 7,
  "predictions": [
    {"date": "2011-12-10", "yhat": 15.2, "yhat_lower": 10.1, "yhat_upper": 20.3},
    {"date": "2011-12-11", "yhat": 14.8, "yhat_lower": 9.5, "yhat_upper": 19.8},
    {"date": "2011-12-12", "yhat": 16.5, "yhat_lower": 11.2, "yhat_upper": 21.9},
    {"date": "2011-12-13", "yhat": 17.1, "yhat_lower": 12.0, "yhat_upper": 22.5},
    {"date": "2011-12-14", "yhat": 15.9, "yhat_lower": 10.7, "yhat_upper": 21.0},
    {"date": "2011-12-15", "yhat": 16.2, "yhat_lower": 11.0, "yhat_upper": 21.5},
    {"date": "2011-12-16", "yhat": 14.5, "yhat_lower": 9.1, "yhat_upper": 19.9}
  ],
  "avg_daily_qty": 14.85,
  "message": "Forecast for 7 days returned successfully."
}
```

### 10.5 — `POST /segment/score`
- **Request Body:**
```json
{
  "customer_id": "14646"
}
```
- **Response (200 OK):**
```json
{
  "customer_id": "14646",
  "segment": "Champions",
  "kmeans_cluster": 0,
  "rfm_score": 15.0,
  "is_vip": true,
  "clv_estimate": 280205.15,
  "churn_risk": "Low"
}
```

### 10.6 — `POST /inventory/reorder`
- **Request Body:**
```json
{
  "stock_code": "22423"
}
```
- **Response (200 OK):**
```json
{
  "stock_code": "22423",
  "eoq": 120.0,
  "safety_stock": 45.0,
  "reorder_point": 65.0,
  "avg_daily_qty": 3.85,
  "abc_class": "A",
  "xyz_class": "X",
  "abc_xyz": "AX",
  "is_dead_stock": false,
  "stockout_risk": "High",
  "recommendation": "URGENT: Reorder 120.0 units now. Below safety stock."
}
```

### 10.7 — `GET /predict/churn/high-risk`
- **Response:**
```json
{
  "total_high_risk": 2,
  "customers": [
    {
      "customer_id": "13047",
      "churn_proba": 0.9852,
      "churn_risk": "High",
      "segment": "At Risk",
      "monetary": 3200.5,
      "recency_days": 182
    },
    {
      "customer_id": "12584",
      "churn_proba": 0.9125,
      "churn_risk": "High",
      "segment": "At Risk",
      "monetary": 1405.2,
      "recency_days": 95
    }
  ]
}
```

### 10.8 — `GET /inventory/alerts`
- **Response:**
```json
{
  "total_alerts": 1,
  "skus": [
    {
      "stock_code": "22423",
      "eoq": 120,
      "safety_stock": 45,
      "reorder_point": 65,
      "avg_daily_qty": 3.85,
      "abc_xyz": "AX",
      "stockout_risk": "High"
    }
  ]
}
```

---

## 11. Technology Stack

| Layer | Component | Version | Role in Project |
|---|---|---|---|
| Runtime | Python | 3.10+ | Primary execution runtime |
| serving | FastAPI | 0.110+ | Rest API layer for serving predictions |
| Web Server | Uvicorn | 0.28+ | Asynchronous server gateway (ASGI) |
| UI Dashboard | Streamlit | 1.33+ | Analytical interface |
| Visualization | Plotly | 5.20+ | Multi-page charting engine |
| Modeling | scikit-learn | 1.4+ | KMeans clustering / preprocessing models |
| Time-Series | Prophet | 1.1+ | SKU demand forecast predictions |
| Data Layer | openpyxl / Pandas | 2.1+ | Reading and storing dataframes |
| Validation | Pydantic | 2.6+ | Data contract typing and serialization |

---

## 12. Dashboard Requirements

### 12.1 — Page Directory

- **🏠 Executive Overview:** Visualizes top-level revenue, customer counts, VIP shares, and active stock alert counts.
- **📊 Sales Dashboard:** Drills down into temporal revenue patterns (hourly, weekly, monthly) and product rankings.
- **👥 Customer Dashboard:** Customer profile lookup, including churn scoring and marketing recommendations.
- **📈 Forecast Dashboard:** Time-series demand forecasting by SKU with Prophet.
- **📦 Inventory Dashboard:** Visualizes Economic Order Quantities, Safety Stock levels, Reorder Points, and ABC-XYZ matrices.
- **⚙️ MLOps Monitor:** Verifies model integrity, REST API endpoints status, latency metrics, and database shape.

### 12.2 — Design Specifications

- **Brand Font:** Space Grotesk.
- **Color Tokens:**
  - `Primary` (Orange): `#E84E1B`
  - `Secondary` (Orange-Yellow): `#F7941D`
  - `Accent` (Yellow): `#FBBA13`
  - `Background`: `#0f0f1a`
  - `Cards`: `#1a1a2e`
- **Responsive Guidelines:** All interactive charts must use responsive CSS sizing to scale down on mobile screens.

---

## 13. Machine Learning Pipeline Requirements

### 13.1 — Segmentation (KMeans)
Standardizes customer transaction records on Recency, Frequency, and Monetary scores. Preprocesses vectors using a standard scaler before applying KMeans with $k=4$.

### 13.2 — Churn Ensemble
Predicts churn likelihood using an ensemble model based on XGBoost and LightGBM. The model returns probability values to separate customers into risk bands:
- $>0.7$: High Churn Risk
- $0.3 - 0.7$: Medium Churn Risk
- $<0.3$: Low Churn Risk

### 13.3 — Demand Forecasting (Prophet)
Models daily transactional volume patterns by SKU. Includes weekly and yearly seasonal adjustments to predict stocking needs over a 30 to 90-day window.

---

## 14. Testing Strategy

- **Test Infrastructure:** Python standard testing tool `pytest`.
- **Unit Testing:** Tests logic blocks in `fastapi_app.py` (e.g. reorder recommendations and risk categorizations) using mock datasets.
- **Integration Testing:** Tests API endpoints (`/predict/churn`, `/predict/demand`) via `fastapi.testclient.TestClient`.
- **Acceptance Threshold:** At least 80% code coverage across the FastAPI serving layer.

---

## 15. Deployment & Infrastructure

- **Containerization:** Decouples container profiles:
  - `fastapi-app`: Serves backend endpoints on port 8000.
  - `streamlit-dashboard`: Serves dashboard UI on port 8501.
- **Production Server:** Runs FastAPI via Uvicorn within Gunicorn.
- **Path Resolution:** All data references must resolve absolute paths using `pathlib` relative to `__file__`.

---

## 16. Implementation Roadmap

- **Phase 1: Environment Hardening** — centralizes configs and resolves path imports.
- **Phase 2: Validation Enforcement** — implements validation checks for all request payloads.
- **Phase 3: Unit Testing Setup** — sets up testing suites and asserts baseline predictions.
- **Phase 4: Containerization** — creates Docker setups for decoupled services.
- **Phase 5: Observability Implementation** — implements standard logging patterns.

---

## 17. Risk Register

| ID | Description | Likelihood | Impact | Mitigation Plan |
|---|---|---|---|---|
| **R-001** | Relative path resolution issues across different platforms | Medium | High | Use `Path(__file__).resolve()` to generate absolute paths. |
| **R-002** | Slow response times during large-scale lookups | Low | High | Pre-load and cache Excel spreadsheets into memory at startup. |
| **R-003** | Mismatch between preprocessing steps in training and serving | High | Critical | Export preprocessing standardizers from notebooks as `.pkl` files. |
| **R-004** | Missing columns or missing data fields in source spreadsheets | Medium | Medium | Implement data validation rules at startup. |

---

## 18. Quality Gates & Acceptance Criteria

- **Code Quality:** All imports must resolve, and files must be free of hardcoded paths.
- **Latency Threshold:** Real-time lookup requests must resolve in under 5ms.
- **Coverage:** Automated tests must cover at least 80% of backend functions.
- **Visual Design:** Dashboard colors and fonts must match the brand guidelines.

---

## 19. Future Scope

- **Real-Time Data Streams:** Integrate Apache Kafka to process transactions in real time.
- **Enhanced Deep Learning Models:** Experiment with LSTM architectures for complex seasonal demand forecasting.
- **Natural Language Querying:** Build an LLM-based chat interface to allow natural language queries.
- **Third-Party CRM Integration:** Connect prediction outputs directly to marketing tools like Twilio or Salesforce.

---

## 20. Appendices

### Appendix A — File Inventory

- `app/fastapi_app.py`: FastAPI server script.
- `app/NeuralRetail_Dashboard.py`: Streamlit dashboard script.
- `data/online_retail_CLEANED.xlsx`: Main cleaned transaction dataset.
- `data/rfm_segments_churn.xlsx`: Customer segmentation and churn metrics.
- `data/inventory_eoq.xlsx`: Inventory metrics (EOQ, ABC-XYZ, Safety Stock).
- `data/demand_forecast.xlsx`: Prophet demand forecast values.
- `models/churn_model.pkl`: XGBoost/LightGBM churn model.
- `models/segment_model.pkl`: KMeans clustering model.
- `models/forecast_model.pkl`: Prophet forecast model.

### Appendix B — Glossary

- **RFM:** Recency, Frequency, Monetary value analysis.
- **EOQ:** Economic Order Quantity.
- **ROP:** Reorder Point.
- **VIP:** High-value customers scoring in the top 10% of RFM vectors.
- **CLV:** Customer Lifetime Value.
- **MAPE:** Mean Absolute Percentage Error.
- **ASGI:** Asynchronous Server Gateway Interface.

---
> **Document Status:** Draft v1.0  
> **Prepared by:** Aaradhya Malaviya (Data Science & Analytics)
