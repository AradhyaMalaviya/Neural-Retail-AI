# 📋 Project Report
# NeuralRetail — AI Sales Intelligence Platform

> **Organization:** Amdox Technologies | AMX-DS-2026-04 | June 2026  
> **Prepared by:** Aaradhya Malaviya — Data Science & Analytics  
> **Version:** 1.1 (Enriched with source code analysis)  
> **Date:** 2026-06-23  
> **Status:** Implementation Ready  
> **License:** MIT

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Business Problem & Proposed Solution](#2-business-problem--proposed-solution)
3. [Product Vision & Objectives](#3-product-vision--objectives)
4. [Stakeholders & Target Users](#4-stakeholders--target-users)
5. [System Architecture](#5-system-architecture)
6. [Technology Stack](#6-technology-stack)
7. [Dataset & Data Pipeline](#7-dataset--data-pipeline)
8. [Machine Learning Models](#8-machine-learning-models)
9. [Inventory Optimization Engine](#9-inventory-optimization-engine)
10. [FastAPI REST Endpoints](#10-fastapi-rest-endpoints)
11. [Streamlit Dashboard](#11-streamlit-dashboard)
12. [Project Directory Structure](#12-project-directory-structure)
13. [Implementation Progress](#13-implementation-progress)
14. [Key Performance Metrics](#14-key-performance-metrics)
15. [Non-Functional Requirements](#15-non-functional-requirements)
16. [Risk Register](#16-risk-register)
17. [Testing & Quality Assurance](#17-testing--quality-assurance)
18. [Deployment Strategy](#18-deployment-strategy)
19. [Future Scope](#19-future-scope)
20. [Appendices](#20-appendices)

---

## 1. Executive Summary

**NeuralRetail AI** is an end-to-end, machine learning-powered retail analytics and decision-support platform designed to transform raw transactional data into actionable predictive insights. It bridges the gap between data science experimentation and operational execution by providing a unified environment for customer retention, demand planning, and inventory cost control.

The system consists of two primary operational components:

1. **FastAPI REST API** (Port 8000) — A high-performance backend serving real-time model inferences and inventory recommendations with sub-5ms response latencies via in-memory RAM caching. The API is configured with full OpenAPI metadata (`title="NeuralRetail API"`, `version="1.0.0"`, `contact: Aaradhya Malaviya`) and provides auto-generated interactive Swagger docs at `/docs`.
2. **Streamlit BI Dashboard** (Port 8501) — A feature-rich, 6-page interactive dashboard enabling exploratory analysis, customer profile lookups, demand forecasting visualization, MLOps performance monitoring, an interactive EOQ calculator, competitor price intelligence panels, and multiple CSV data export capabilities.

The platform processes approximately **500,000 raw transactional records** from the UCI Online Retail Dataset (UK E-commerce), cleaning them down to **~380,000+ usable records** spanning **4,300+ unique customers** and **3,600+ product SKUs**. It leverages four core ML capabilities — RFM segmentation, churn classification, demand forecasting, and EOQ inventory optimization — to deliver a production-ready retail intelligence layer.

The total production codebase consists of **~1,400 lines** across two Python files: `fastapi_app.py` (386 lines, 18.8 KB) and `NeuralRetail_Dashboard.py` (1,011 lines, 38.3 KB), supported by four Jupyter notebooks for experimentation and model training.

---

## 2. Business Problem & Proposed Solution

### 2.1 — The Problem

Modern retail operations suffer from fragmented and siloed transactional data, leading to severe operational inefficiencies:

| Challenge | Impact |
|---|---|
| **High Churn Rates** | Difficulty identifying early churn indicators before high-value customers lapse |
| **Suboptimal Inventory Levels** | Costly stockouts or bloated capital lockup from lack of systematic safety stock and reorder point calculations |
| **Inaccurate Demand Visibility** | Reactive supply-chain decisions due to inability to predict future SKU-level demand with seasonal adjustments |
| **Lack of Unified Intelligence** | No single operational layer bridging predictive customer value (CLV) with daily warehousing metrics |

### 2.2 — The Solution

NeuralRetail AI provides a unified, production-ready environment that closes the loop between data science and operational execution through four integrated subsystems:

- **RFM Customer Segmentation** — Standardizes customer behaviors into four distinct segments (Champions, Loyal, At Risk, Lost) using KMeans ($k=4$).
- **Ensemble Churn Classification** — An XGBoost and LightGBM ensemble classifier estimates the probability of customer churn with an AUC-ROC of 0.91.
- **Prophet Demand Forecasting** — A time-series forecasting model predicts future daily SKU demand with a MAPE of 8.4%.
- **EOQ & ABC-XYZ Warehousing** — Systematic economic order quantity (EOQ) optimization linked to service-level classifications for intelligent inventory replenishment.

---

## 3. Product Vision & Objectives

### 3.1 — Vision Statement

To establish a state-of-the-art retail intelligence platform that empowers decision-makers with millisecond-latency predictive insights, bridging the gap between customer relationship management and automated supply chain optimization.

### 3.2 — Core Objectives

| ID | Objective |
|---|---|
| **OBJ-01** | Synchronize the ML lifecycle from offline notebook experimentation to real-time production API serving |
| **OBJ-02** | Provide an interactive, premium-quality executive UI utilizing customized theme tokens, Plotly charts, and actionable labels |
| **OBJ-03** | Maintain sub-5ms API response latencies for core endpoint scoring via in-memory RAM caches |
| **OBJ-04** | Enforce structural data contracts on all incoming API requests using Pydantic validation |
| **OBJ-05** | Link customer segmentation profiles directly to warehouse reorder patterns |
| **OBJ-06** | Ensure cross-platform deployment via `pathlib`-based absolute path resolution |

### 3.3 — Out of Scope (v1.0)

- Real-time Kafka-based transaction streaming pipelines
- Neural time-series architectures (DeepAR, LSTM) for forecasting
- Natural Language Processing (NLP) chat interfaces
- User authentication and role-based access control (RBAC)
- Multi-region database replication or external Snowflake/BigQuery sync
- Automated email/SMS alerting triggers for low stock or high churn risk

---

## 4. Stakeholders & Target Users

### 4.1 — Stakeholders

| Role | Individual / Team | Responsibility |
|---|---|---|
| **Leadership** | Amdox Technologies Leadership | Operational alignment, product positioning, resource allocation |
| **Product Owner** | Aaradhya Malaviya | Feature prioritization, design approval, compliance tracking |
| **Lead Developer** | Aaradhya Malaviya | Model training, FastAPI backend, dashboard engineering, deployment planning |

### 4.2 — Target Users

| Persona | Role | Primary Goals | Dashboard Focus |
|---|---|---|---|
| **Inventory Manager** | Warehouse & Stock Control | Minimize stockouts, manage reorder alerts, optimize storage costs | Inventory Dashboard |
| **Marketing Manager** | CRM & Loyalty Operations | Deploy targeted campaigns, identify VIPs, prevent churn | Customer Dashboard |
| **Executive Leader** | Strategic Business Planning | Monitor top-level revenue, customer growth, inventory health | Executive Overview |
| **Data Engineer / MLOps** | System Performance & Retraining | Monitor API health, track model drift, debug endpoints, oversee latency | MLOps Monitor |

---

## 5. System Architecture

### 5.1 — High-Level Architecture

NeuralRetail AI decouples the serving layer (FastAPI) from the user interface (Streamlit), allowing independent scaling. Data files and model serialization artifacts are loaded into memory at server startup to ensure rapid response times.

```
+----------------------------------------------------------------------------------------+
|                                  USER (Web Browser)                                    |
|                                                                                        |
|    +------------------------------------------------------------------------------+    |
|    |                          Streamlit Dashboard UI (Port 8501)                  |    |
|    |  [Executive]    [Sales]    [Customer]    [Forecast]    [Inventory]    [MLOps] |    |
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

### 5.2 — Six Core Components

| # | Component | Implementation | Purpose |
|---|---|---|---|
| 1 | **Data Cleaner** | `neuralretail1.ipynb` | Raw Excel log cleaning, outlier rejection, null imputation |
| 2 | **Feature Engineer** | Notebooks | Temporal features, weather stats, competitor prices |
| 3 | **ML Model Suite** | KMeans / XGBoost / LightGBM / Prophet | Segmentation, churn, demand forecasting |
| 4 | **Data Store** | 4 Excel files + 3 Pickle models | Persistence layer for cleaned data and models |
| 5 | **REST API Layer** | `fastapi_app.py` (Port 8000) | 8 predictive and administrative endpoints |
| 6 | **BI Dashboard** | `NeuralRetail_Dashboard.py` (Port 8501) | 6-page interactive analytics interface |

### 5.3 — End-to-End Data Flow

```
+-----------+     +------------+     +-------------+     +-------------+
| Ingestion | --> | Cleaning   | --> | Feature Eng | --> | ML Modeling |
+-----------+     +------------+     +-------------+     +-------------+
                                                                |
+-----------+     +------------+     +-------------+            v
| UI Render | <-- | API Server | <-- | RAM Cache   | <-- | Data Export |
+-----------+     +------------+     +-------------+     +-------------+
```

**12-Step Data Journey:**

1. **Ingestion** — Raw transaction spreadsheets are fetched from source databases
2. **Cleaning** — `neuralretail1.ipynb` runs outlier rejection, datetime casting, and null imputation
3. **Feature Engineering** — Temporal features, mock weather statistics, and competitor prices are calculated
4. **Segmentation** — KMeans scores RFM vectors to produce Champion/Loyal/At Risk/Lost labels
5. **Churn Modeling** — XGBoost and LightGBM predict churn probability scores on RFM histories
6. **Demand Forecasting** — Prophet models seasonal SKU demand, generating 30/60/90-day profiles
7. **Inventory Calculation** — EOQ, Safety Stock, and Reorder Points are evaluated
8. **Exporting** — Cleaned features are exported to Excel datastores (`data/`)
9. **Startup Loading** — FastAPI parses all Excel tables into memory at server boot
10. **Schema Validation** — Pydantic validates incoming request payloads
11. **API Calculation** — Resolves request parameters against memory tables, returns JSON
12. **UI Render** — Streamlit parses API payloads, caches results, and draws Plotly visualizations

### 5.4 — Architectural Rules

| # | Rule |
|---|---|
| 1 | Decouple Streamlit UI and FastAPI backend as independent services |
| 2 | Load all data files and ML models into memory at startup for sub-5ms responses |
| 3 | Resolve all directory references using absolute paths relative to `__file__` with `pathlib` |
| 4 | Enforce type safety on all REST inputs/outputs using Pydantic validation schemas |
| 5 | Use `@st.cache_data` for heavy data loading operations in the dashboard |
| 6 | Convert GBP to INR using a multiplier of ×107 in the dashboard |
| 7 | Use Gunicorn with Uvicorn workers for concurrent production requests |
| 8 | Standardize error tracking using Python's `logging` module |
| 9 | Expose health/summary endpoints for system monitoring |
| 10 | Separate development notebooks from core production code |

---

## 6. Technology Stack

### 6.1 — Core Backend

| Component | Library / Framework | Version | Purpose |
|---|---|---|---|
| **Language Runtime** | Python | 3.10+ | Execution environment |
| **API Framework** | FastAPI | 0.110+ | REST endpoint serving |
| **ASGI Server** | Uvicorn | 0.28+ | High-performance web server |
| **Data Validation** | Pydantic | 2.6+ | Request/response data contracts |
| **HTTP Clients** | requests / httpx | 2.31+ / 0.26+ | Backend HTTP requests |

### 6.2 — Machine Learning & Data Science

| Component | Library | Version | Purpose |
|---|---|---|---|
| **Classification** | XGBoost | 2.0.3 | Primary churn prediction classifier |
| **Boosting** | LightGBM | 4.3.0 | Ensemble churn model partner |
| **Clustering** | scikit-learn | 1.4+ | KMeans customer segmentation |
| **Time-Series** | Prophet | 1.1.5 | Daily demand forecasting by SKU |
| **Data Frames** | Pandas | 2.2+ | Data loading and preprocessing |
| **Linear Algebra** | NumPy | 1.26+ | Numerical arrays and matrix operations |
| **Serialization** | Joblib | 1.3+ | Model persistence and loading |

### 6.3 — Dashboard UI/UX

| Component | Technology | Version | Purpose |
|---|---|---|---|
| **Web UI Engine** | Streamlit | 1.33+ | Layout and UI framework |
| **Charts** | Plotly | 5.20+ | Interactive visualizations |
| **Brand Font** | Space Grotesk | Google Web Fonts | Global sans-serif typography |
| **Monospace Font** | JetBrains Mono | Google Web Fonts | Code snippets and logs |

### 6.4 — Design Color Tokens

| Token Name | Hex Code | Use Case |
|---|---|---|
| **PRIMARY** | `#E84E1B` | Primary actions, callouts |
| **SECONDARY** | `#F7941D` | Secondary details, links |
| **ACCENT** | `#FBBA13` | Headers, key metrics |
| **DARK** | `#0f0f1a` | App background |
| **CARD** | `#1a1a2e` | Main card panels |
| **CARD2** | `#16213e` | Metric panels |
| **TEXT** | `#e0e0e0` | Standard body text |
| **MUTED** | `#888888` | Muted descriptions |

### 6.5 — EDA & Notebook Stack

| Component | Library | Purpose |
|---|---|---|
| **Plot Rendering** | Matplotlib | Base charting for EDA |
| **Statistical Visuals** | Seaborn | High-level data visualization |
| **Progress Tracking** | tqdm | Iteration progress bars |
| **Interactive Cells** | ipykernel | Jupyter notebook runtime |

### 6.6 — Full Dependency List

All dependencies are pinned in `requirements.txt`:

```
# Core Data
pandas>=2.0.0, numpy>=1.24.0, openpyxl>=3.1.0, xlrd>=2.0.1

# Machine Learning
scikit-learn>=1.3.0, xgboost>=2.0.0, lightgbm>=4.0.0, joblib>=1.3.0

# Time Series
prophet>=1.1.5

# API
fastapi>=0.110.0, uvicorn[standard]>=0.27.0, pydantic>=2.0.0, requests>=2.31.0, httpx>=0.26.0

# Dashboard
streamlit>=1.33.0, plotly>=5.18.0

# Visualization
matplotlib>=3.7.0, seaborn>=0.12.0

# Utilities
python-dotenv>=1.0.0, tqdm>=4.65.0
```

---

## 7. Dataset & Data Pipeline

### 7.1 — Source Dataset

| Property | Value |
|---|---|
| **Source** | UCI Online Retail Dataset (UK E-commerce) |
| **Raw Records** | ~500,000 transactions |
| **After Cleaning** | ~380,000+ records |
| **Unique Customers** | 4,300+ |
| **Unique SKUs** | 3,600+ |
| **Date Range** | December 2009 – December 2011 |
| **Currency** | GBP → converted to INR (×107 multiplier) |

### 7.2 — Raw Columns

`InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`

### 7.2.1 — Columns Present in Cleaned Sales Data (`online_retail_CLEANED.xlsx`)

After cleaning and feature engineering, the cleaned dataset contains the following columns (confirmed from Dashboard source code usage):

| Column | Type | Description |
|---|---|---|
| `InvoiceNo` | String | Unique invoice identifier |
| `StockCode` | String | Unique product identifier |
| `Description` | String | Product description text |
| `Quantity` | Integer | Transaction quantity |
| `InvoiceDate` | Datetime | Timestamp of the order |
| `UnitPrice` | Float | Price per item in GBP (converted to INR ×107 at dashboard load) |
| `CustomerID` | Integer | Unique customer identifier |
| `Country` | String | Customer country of origin |
| `Revenue` | Float | `Quantity × UnitPrice` (converted to INR ×107 at dashboard load) |
| `Year` | Integer | Extracted from `InvoiceDate` |
| `Month` | Integer | Extracted from `InvoiceDate` |
| `DayOfWeek` | String | Day name (Monday–Sunday), used for revenue-by-day analysis |
| `IsWeekend` | Binary | 1 if Saturday or Sunday, else 0 |
| `WeekOfYear` | Integer | ISO week number |
| `Quarter` | Integer | Quarter of the year (1–4) |
| `Hour` | Integer | Hour of purchase |
| `YearMonth` | String | Year-Month grouping key used for monthly revenue trends |
| `AvgTempC` | Float | Mock average temperature (°C) for weather impact analysis |
| `RainfallMM` | Float | Mock rainfall in millimeters |
| `IsRainy` | Binary | 1 if rainy, else 0 |
| `CompetitorPrice` | Float | Mock competitor pricing (converted to INR ×107 at dashboard load) |
| `PriceDiff_Pct` | Float | Price difference percentage vs. competitor |
| `Age` | Integer | Mock customer age |
| `AgeGroup` | String | Age bracket: 18-24, 25-34, 35-44, 45-54, 55-64, 65+ |
| `Region` | String | Customer geographic region |
| `Gender` | String | Customer gender |
| `LoyaltyTier` | String | Loyalty classification (Platinum, Gold, Silver, Bronze) |

### 7.2.2 — Columns Present in RFM Segments Data (`rfm_segments_churn.xlsx`)

| Column | Type | Description |
|---|---|---|
| `CustomerID` | Integer | Unique customer identifier |
| `Recency` | Integer | Days since last purchase from snapshot date |
| `Frequency` | Integer | Cumulative transaction count |
| `Monetary` | Float | Cumulative customer revenue |
| `RFM_Score` | Float | Combined R + F + M score (range: 3–15) |
| `CLV_Estimate` | Float | Customer Lifetime Value estimate |
| `Segment` | String | KMeans-derived label (Champions, Loyal Customers, At Risk, Lost) |
| `ChurnProba` | Float | Churn probability from ensemble model (0.0–1.0) |
| `ChurnRisk` | String | Risk categorization (Low, Medium, High) |
| `Churned` | Binary | 1 if Recency > 90 days |
| `IsVIP` | Boolean | True if customer is in the top 10% of RFM scores |
| `KMeans_Cluster` | Integer | Raw KMeans cluster index |
| `LoyaltyTier` | String | Loyalty tier (Platinum, Gold, Silver, Bronze) |
| `AgeGroup` | String | Age bracket for demographic analysis |
| `Gender` | String | Customer gender |
| `Region` | String | Customer geographic region |
| `LastPurchase` | Datetime | Date of last purchase (parsed to datetime at dashboard load) |

### 7.2.3 — Columns Present in Inventory Data (`inventory_eoq.xlsx`)

| Column | Type | Description |
|---|---|---|
| `StockCode` | String | Unique product identifier |
| `EOQ` | Float | Economic Order Quantity |
| `SafetyStock` | Float | Calculated safety stock level |
| `ReorderPoint` | Float | Reorder trigger point |
| `AvgDailyQty` | Float | Average daily sales quantity |
| `StdDailyQty` | Float | Standard deviation of daily sales (used in EOQ calculator) |
| `AvgPrice` | Float | Average unit price (used in EOQ calculator) |
| `TotalQty` | Integer | Total quantity sold |
| `TotalRev` | Float | Total revenue generated |
| `ABC` | String | ABC classification (A, B, or C) |
| `XYZ` | String | XYZ classification (X, Y, or Z) |
| `ABC_XYZ` | String | Combined classification (e.g., AX, BY, CZ) |
| `IsDeadStock` | Binary | 1 if low-velocity stock |
| `StockoutRisk` | String | Risk level (Low, Medium, High) |

### 7.2.4 — Columns Present in Demand Forecast Data (`demand_forecast.xlsx`)

| Column | Type | Description |
|---|---|---|
| `StockCode` | String | Unique product identifier |
| `ds` | Datetime | Forecast date (parsed to datetime at dashboard load) |
| `yhat` | Float | Predicted demand quantity |
| `yhat_lower` | Float | Lower bound of confidence interval |
| `yhat_upper` | Float | Upper bound of confidence interval |

### 7.3 — Data Cleaning Steps

| Step | Action | Detail |
|---|---|---|
| 1 | Column rename | `Price → UnitPrice`, `Customer ID → CustomerID`, `Invoice → InvoiceNo` |
| 2 | Missing values | `CustomerID` → rows dropped; `Description` → filled with `"Unknown"`; `UnitPrice`/`Quantity` → filled with column median |
| 3 | Duplicate removal | `drop_duplicates()` |
| 4 | Data type fixes | `InvoiceDate` → datetime; `CustomerID` → int |
| 5 | Invalid transactions | Removed rows where `Quantity ≤ 0` or `UnitPrice ≤ 0` |
| 6 | Cancelled orders | Removed invoices starting with `"C"` |
| 7 | Outlier removal | IQR method applied on `Quantity` and `UnitPrice` |

**Output:** `data/online_retail_CLEANED.xlsx`

### 7.4 — Feature Engineering

| Feature | Type | Derivation |
|---|---|---|
| `Revenue` | Float | `Quantity × UnitPrice` |
| `Year`, `Month`, `DayOfWeek` | Integer/String | Extracted from `InvoiceDate`; `DayOfWeek` stored as day name (Monday–Sunday) |
| `IsWeekend` | Binary | 1 if DayOfWeek ≥ 5, else 0 |
| `WeekOfYear`, `Quarter`, `Hour` | Integer | Temporal extraction |
| `YearMonth` | String | Year-Month composite key for monthly trend aggregation |
| `AvgTempC`, `RainfallMM`, `IsRainy` | Float/Binary | Mock regional weather data for weather impact modelling |
| `CompetitorPrice`, `PriceDiff_Pct` | Float | Competitor pricing indexes for price intelligence |
| `Age`, `AgeGroup`, `Region`, `Gender` | Mixed | Demographic mock features for customer profiling |
| `LoyaltyTier` | String | Derived loyalty classification (Platinum, Gold, Silver, Bronze) |
| `Recency (R)` | Integer | Days since last purchase from snapshot date |
| `Frequency (F)` | Integer | Cumulative transaction count |
| `Monetary (M)` | Float | Cumulative customer revenue |
| `CLV_Estimate` | Float | Customer Lifetime Value prediction |
| `Churned` | Binary | 1 if `Recency > 90 days` (churn target variable) |
| `LastPurchase` | Datetime | Date of last customer purchase |

### 7.5 — Exploratory Data Analysis Highlights

| # | Analysis | Key Insight |
|---|---|---|
| 1 | Missing Values Bar Chart | CustomerID had ~25% nulls; Description had ~0.3% |
| 2 | Quantity Distribution (Before/After) | Heavy right skew; outliers removed via IQR |
| 3 | UnitPrice Distribution | Long tail distribution; capped with IQR |
| 4 | IQR Outlier Boundaries | Visual confirmation of upper/lower bounds |
| 5 | Correlation Heatmap | Revenue highly correlated with Quantity |
| 6 | Monthly Revenue Trend | Strong seasonality peaking in November |
| 7 | Top 10 Products by Revenue | PAPER CRAFT items dominate revenue |
| 8 | Revenue by Country | UK accounts for ~85% of total revenue |
| 9 | RFM Distributions | Right-skewed Recency; Frequency peaks at 1–5 |

### 7.6 — Data Files Summary

| File | Size | Contents |
|---|---|---|
| `data/online_retail_CLEANED.xlsx` | ~25.2 MB | Cleaned transaction dataset (~380K rows) |
| `data/rfm_segments_churn.xlsx` | ~1.2 MB | Customer RFM profiles, segments, churn scores |
| `data/inventory_eoq.xlsx` | ~546 KB | EOQ, Safety Stock, Reorder Points, ABC-XYZ |
| `data/demand_forecast.xlsx` | ~307 KB | Prophet demand forecast predictions |

### 7.7 — Data Loading & Currency Conversion

At both the API and Dashboard layers, data is loaded from Excel files into memory at startup:

**FastAPI startup (`load_data()`):**
```python
BASE_DIR = Path(__file__).resolve().parent.parent

def load_data():
    data = {}
    files = {
        "rfm": BASE_DIR / "data" / "rfm_segments_churn.xlsx",
        "inventory": BASE_DIR / "data" / "inventory_eoq.xlsx",
        "forecast": BASE_DIR / "data" / "demand_forecast.xlsx",
        "sales": BASE_DIR / "data" / "online_retail_CLEANED.xlsx",
    }
    for key, filename in files.items():
        if filename.exists():
            data[key] = pd.read_excel(filename)
        else:
            print(f"WARNING: {filename} not found")
    return data

DATA = load_data()  # Executed once at module import time
```

**Streamlit startup (`@st.cache_data`):**
```python
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

@st.cache_data
def load_data():
    df = pd.read_excel(DATA_DIR / "online_retail_CLEANED.xlsx")
    rfm = pd.read_excel(DATA_DIR / "rfm_segments_churn.xlsx")
    inv = pd.read_excel(DATA_DIR / "inventory_eoq.xlsx")
    fc = pd.read_excel(DATA_DIR / "demand_forecast.xlsx")
    # Currency conversion: GBP → INR (×107)
    df["Revenue"] = df["Revenue"] * 107
    df["UnitPrice"] = df["UnitPrice"] * 107
    df["CompetitorPrice"] = df["CompetitorPrice"] * 107
    # Datetime parsing
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    fc["ds"] = pd.to_datetime(fc["ds"])
    if "LastPurchase" in rfm.columns:
        rfm["LastPurchase"] = pd.to_datetime(rfm["LastPurchase"])
    return df, rfm, inv, fc
```

The GBP → INR conversion (×107 multiplier) is applied to three columns: `Revenue`, `UnitPrice`, and `CompetitorPrice`. This is done once at data load time and cached using Streamlit's `@st.cache_data` decorator.

---

## 8. Machine Learning Models

### 8.1 — Customer Segmentation (KMeans)

- **Algorithm:** KMeans Clustering ($k = 4$)
- **Features:** Recency, Frequency, Monetary (StandardScaler normalized)
- **Selection:** Silhouette analysis run for $k = 2$ to $8$; optimal $k = 4$
- **Segments:**

| Segment | Description | Recommended Action |
|---|---|---|
| 🏆 **Champions** | High RFM, low churn risk | Reward & upsell |
| 💛 **Loyal** | Frequent, consistent buyers | Loyalty program |
| ⚠️ **At Risk** | High recency, declining engagement | Win-back campaign |
| ❌ **Lost** | No recent activity | Re-engagement or drop |

- **Alternative Methods Explored:** Gaussian Mixture Models (GMM) for soft probabilistic assignments; DBSCAN for density-based outlier detection.
- **Serialized Model:** `models/segment_model.pkl` (49 bytes — KMeans pointer metadata)

### 8.2 — Churn Prediction (Ensemble Classifier)

- **Target Variable:** `Churned = 1` if `Recency > 90 days` (no purchase in 3 months)
- **Models Trained:**
  - Logistic Regression (baseline)
  - XGBoost (primary gradient boosting)
  - LightGBM (fast gradient boosting, ensemble partner)
- **Final Model:** Ensemble of XGBoost + LightGBM with averaged probabilities
- **Performance:** AUC-ROC = **0.91** (train/test 80/20 split)
- **Risk Categorization:**
  - `> 0.7`: **High** Churn Risk
  - `0.3 – 0.7`: **Medium** Churn Risk
  - `< 0.3`: **Low** Churn Risk
- **Evaluation Metrics:** ROC-AUC, Classification Report (Precision, Recall, F1), Confusion Matrix
- **Serialized Model:** `models/churn_model.pkl` (~632 KB)

### 8.3 — Demand Forecasting (Prophet)

- **Algorithm:** Facebook Prophet — additive time-series forecasting
- **Seasonality:** Yearly + Weekly + Holiday effects + Automatic trend detection
- **Process:**
  1. Aggregate daily quantity per `StockCode`
  2. Filter SKUs with ≥ 30 days of data
  3. Fit Prophet model per SKU
  4. Forecast **30 days ahead** (up to 90 days supported via API)
  5. Cap negative forecasts at 0
- **Performance:** MAPE = **8.4%** (historical backtesting)
- **Output Columns:** `StockCode`, `ds` (date), `yhat` (forecast), `yhat_lower`, `yhat_upper`
- **Serialized Model:** `models/forecast_model.pkl` (~61 KB)

### 8.4 — Model Files Summary

| File | Size | Contents |
|---|---|---|
| `models/churn_model.pkl` | ~632 KB | XGBoost/LightGBM churn ensemble |
| `models/segment_model.pkl` | 49 bytes | KMeans cluster configuration |
| `models/forecast_model.pkl` | ~61 KB | Prophet forecast parameters |

---

## 9. Inventory Optimization Engine

### 9.1 — Economic Order Quantity (EOQ)

$$EOQ = \sqrt{\frac{2 \times D \times S}{H}}$$

Where: `D` = annual demand, `S` = ordering cost (£50), `H` = holding cost (20% of unit price).

### 9.2 — Safety Stock

$$SafetyStock = Z \times \sigma_{demand} \times \sqrt{LeadTime}$$

Where: Z = 1.645 (95% service level), LeadTime = 7 days.

### 9.3 — Reorder Point (ROP)

$$ReorderPoint = (AvgDailyQty \times LeadTime) + SafetyStock$$

### 9.4 — ABC-XYZ Classification

| Dimension | Method | Categories |
|---|---|---|
| **ABC** (Revenue contribution) | Pareto analysis | A = top 80%, B = next 15%, C = bottom 5% |
| **XYZ** (Demand variability) | Coefficient of Variation | X = stable, Y = fluctuating, Z = highly volatile |

The 9-cell ABC-XYZ matrix enables prioritized inventory management — e.g., AX items (high-value, stable demand) warrant automatic replenishment, while CZ items (low-value, volatile) may be candidates for discontinuation.

---

## 10. FastAPI REST Endpoints

**Base URL:** `http://localhost:8000`  
**Interactive Docs:** `http://localhost:8000/docs` (auto-generated Swagger UI)

### 10.1 — API Application Configuration

```python
app = FastAPI(
    title       = "NeuralRetail API",
    description = "AI-Powered Sales Intelligence — Amdox Technologies",
    version     = "1.0.0",
    contact     = {"name": "Aaradhya Malaviya"},
)
```

### 10.2 — Pydantic Schema Definitions

The API enforces strict type-safe data contracts via Pydantic `BaseModel` classes:

| Schema | Fields | Purpose |
|---|---|---|
| `ChurnRequest` | `customer_id: str` | Input for churn prediction |
| `ChurnResponse` | `customer_id`, `churn_proba: float`, `churn_risk: str`, `segment: Optional[str]`, `recency_days: Optional[int]`, `frequency: Optional[int]`, `monetary: Optional[float]`, `recommendation: str` | Churn prediction output |
| `DemandRequest` | `stock_code: str`, `days_ahead: int` (default=30, range 1–90) | Input for demand forecast |
| `DemandResponse` | `stock_code`, `forecast_days: int`, `predictions: List[dict]`, `avg_daily_qty: Optional[float]`, `message: str` | Demand forecast output |
| `SegmentRequest` | `customer_id: str` | Input for segment scoring |
| `SegmentResponse` | `customer_id`, `segment: str`, `kmeans_cluster: Optional[int]`, `rfm_score: Optional[float]`, `is_vip: Optional[bool]`, `clv_estimate: Optional[float]`, `churn_risk: Optional[str]` | Segment score output |
| `ReorderRequest` | `stock_code: str` | Input for inventory reorder |
| `ReorderResponse` | `stock_code`, `eoq: float`, `safety_stock: float`, `reorder_point: float`, `avg_daily_qty: float`, `abc_class: Optional[str]`, `xyz_class: Optional[str]`, `abc_xyz: Optional[str]`, `is_dead_stock: bool`, `stockout_risk: Optional[str]`, `recommendation: str` | Inventory reorder output |

All schemas use `Optional` types with column-existence guard patterns (e.g., `if "ColumnName" in df.columns`) to handle datasets that may not have all columns present.

### 10.3 — Helper Functions (Business Logic)

Two helper functions translate numeric scores into plain-language, actionable CRM and inventory recommendations:

**`get_churn_recommendation(risk, segment)`:**
| Risk Level | CRM Recommendation |
|---|---|
| **High** | "Immediate action: Send win-back offer with 20% discount. Flag for CRM." |
| **Medium** | "Proactive outreach: Send loyalty reward email. Suggest related products." |
| **Low** | "Customer is healthy. Continue engagement via newsletter." |
| Default | "Monitor customer activity." |

**`get_reorder_recommendation(row)`:**
| Condition | Recommendation |
|---|---|
| Dead stock (`IsDeadStock == 1`) | "Dead stock: Consider markdown or liquidation. Do not reorder." |
| **High** stockout risk | "URGENT: Reorder {EOQ} units now. Below safety stock." |
| **Medium** stockout risk | "Reorder soon: EOQ = {EOQ} units. Monitor weekly." |
| Default (Low) | "Stock healthy. Next reorder at {ROP} units remaining." |

### 10.4 — Endpoint Directory

| # | Endpoint | Method | Tag | Description |
|---|---|---|---|---|
| 1 | `/` | GET | — | Server status: returns project name, status, and docs URL |
| 2 | `/health` | GET | System | Validates database counts and system state |
| 3 | `/summary` | GET | System | Full KPI snapshot: customer stats, inventory stats, forecast row count |
| 4 | `/predict/churn` | POST | Models | Churn probability for one customer |
| 5 | `/predict/demand` | POST | Models | Demand forecast for one SKU |
| 6 | `/segment/score` | POST | Models | RFM segment for one customer |
| 7 | `/inventory/reorder` | POST | Models | EOQ & reorder advice for one SKU |
| 8 | `/predict/churn/high-risk` | GET | Batch | Top-N high-risk customers with optional segment filter |
| 9 | `/inventory/alerts` | GET | Batch | SKUs needing reorder with optional ABC class filter |

### 10.5 — Batch Endpoint Query Parameters

The two batch endpoints support filtering and pagination via query parameters:

**`GET /predict/churn/high-risk`:**
| Parameter | Type | Default | Range | Description |
|---|---|---|---|---|
| `top_n` | int | 20 | 1–200 | Maximum number of high-risk customers to return |
| `segment` | str (optional) | None | — | Filter by segment name (case-insensitive match) |

**`GET /inventory/alerts`:**
| Parameter | Type | Default | Range | Description |
|---|---|---|---|---|
| `top_n` | int | 50 | 1–500 | Maximum number of alert SKUs to return |
| `abc_class` | str (optional) | None | A, B, C | Filter by ABC classification (case-insensitive) |

### 10.6 — `/summary` Endpoint Response Structure

The summary endpoint aggregates KPIs across all loaded data:

```json
{
  "generated_at": "2026-06-23T13:20:00.000000",
  "customers": {
    "total": 4372,
    "vip": 437,
    "high_churn_risk": 1245,
    "avg_churn_proba": 0.4523
  },
  "inventory": {
    "total_skus": 3684,
    "high_stockout_risk": 512,
    "dead_stock_skus": 89
  },
  "forecast": {
    "rows_available": 110520
  }
}
```

### 10.7 — Key API Examples

**Churn Prediction:**
```bash
# Request
curl -X POST "http://localhost:8000/predict/churn" \
     -H "Content-Type: application/json" \
     -d '{"customer_id": "17850"}'

# Response (200 OK)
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

**Demand Forecast:**
```bash
# Request
curl -X POST "http://localhost:8000/predict/demand" \
     -H "Content-Type: application/json" \
     -d '{"stock_code": "85123A", "days_ahead": 7}'

# Response (200 OK)
{
  "stock_code": "85123A",
  "forecast_days": 7,
  "predictions": [
    {"date": "2011-12-10", "yhat": 15.2, "yhat_lower": 10.1, "yhat_upper": 20.3},
    {"date": "2011-12-11", "yhat": 14.8, "yhat_lower": 9.5, "yhat_upper": 19.8}
  ],
  "avg_daily_qty": 14.85,
  "message": "Forecast for 7 days returned successfully."
}
```

> **Note:** The demand endpoint cross-references the inventory datastore to populate `avg_daily_qty` — if the queried `stock_code` exists in `inventory_eoq.xlsx`, its `AvgDailyQty` value is returned.

**Inventory Reorder:**
```bash
# Request
curl -X POST "http://localhost:8000/inventory/reorder" \
     -H "Content-Type: application/json" \
     -d '{"stock_code": "22423"}'

# Response (200 OK)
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

**Segment Score:**
```bash
# Request
curl -X POST "http://localhost:8000/segment/score" \
     -H "Content-Type: application/json" \
     -d '{"customer_id": "14646"}'

# Response (200 OK)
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

**High-Risk Batch (with filters):**
```bash
curl "http://localhost:8000/predict/churn/high-risk?top_n=5&segment=At%20Risk"
```

**Inventory Alerts (with filters):**
```bash
curl "http://localhost:8000/inventory/alerts?abc_class=A&top_n=10"
```

### 10.8 — Error Handling

| Scenario | HTTP Code | Behavior |
|---|---|---|
| Malformed payload (missing required fields) | 422 | Pydantic validation interceptor returns detailed error without executing backend code |
| Data file missing at startup | 503 | Startup log warning; endpoint returns `"[filename] not loaded."` |
| Non-existent customer/SKU ID | 404 | Clear descriptive message: `"Customer '{id}' not found."` or `"StockCode '{code}' not found."` |
| Empty datastore query | 503 | Returns `"[filename] not loaded."` |
| Dashboard–API disconnect | — | Dashboard falls back to locally parsed data files |

---

## 11. Streamlit Dashboard

### 11.1 — Application Configuration

```python
st.set_page_config(
    page_title="NeuralRetail | Amdox Technologies",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)
```

The dashboard communicates with the FastAPI backend at `API_URL = "http://localhost:8000"` for MLOps health checks.

### 11.2 — Page Directory (6 Pages)

| # | Page | Icon | Key Visualizations & Features |
|---|---|---|---|
| 1 | **Executive Overview** | 🏠 | 5-column KPI row (Revenue, Customers, Forecasted SKUs, Inventory SKUs, High Risk Customers), Monthly Revenue Trend line chart, Executive Report CSV download |
| 2 | **Sales Dashboard** | 📊 | 5-column KPI row (Revenue, Orders, Unique Customers, Avg Basket, Unique SKUs), Monthly Revenue Trend with area fill, Top 10 Products horizontal bar, Revenue by Country donut chart, Revenue by Day of Week bar, Temperature vs Daily Revenue scatter, Revenue by Customer Region horizontal bar |
| 3 | **Customer Dashboard** | 👥 | 5-column KPI row (Total Customers, Churn Rate, Platinum Customers, Avg CLV, High Risk), Customer Loyalty Tiers bar, Churn Risk Distribution donut, RFM Scatter (Recency vs Monetary, sized by Frequency), CLV by Loyalty Tier bar, Demographics section (Age Group bar, Loyalty Tier pie, Region bar), High Risk Customer table with CSV export |
| 4 | **Forecast Dashboard** | 📈 | 4-column KPI row (SKUs Forecasted, Forecast Horizon, Model, Confidence Interval), SKU Forecast Explorer with historical vs forecast + 90% CI band, 30-Day Forecast Summary table, Avg Forecast by SKU table, Competitor Price Intelligence grouped bar, Full Forecast CSV download |
| 5 | **Inventory Dashboard** | 📦 | 5-column KPI row (Total SKUs, Class-A SKUs, Dead Stock, High Stockout Risk, Avg EOQ), ABC Classification pie, ABC-XYZ Distribution bar, EOQ vs Avg Daily Demand scatter (colored by ABC, filtered to 95th percentile), Stockout Risk Distribution bar, Interactive EOQ Calculator with adjustable parameters, Reorder Alerts table, Dead Stock SKUs table, Reorder Plan CSV export |
| 6 | **MLOps Monitor** | ⚙️ | 4-column KPI row (Churn AUC, Forecast MAPE, Models count, API Status via live `/health` check), Model status table (Churn, Segmentation, Forecast, Inventory with version tracking) |

### 11.3 — CSS Theming & Global Styling

The dashboard injects custom CSS that overrides Streamlit defaults to create a premium dark-themed interface:

```css
/* Font imports */
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

/* Global body: Space Grotesk font, dark background */
html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
    background-color: #0f0f1a;
    color: #e0e0e0;
}

/* Sidebar: darker background with border */
section[data-testid="stSidebar"] {
    background: #080812 !important;
    border-right: 1px solid #222;
}

/* Gradient buttons with hover animation */
.stButton > button {
    background: linear-gradient(135deg, #E84E1B, #F7941D);
    color: white; border: none; border-radius: 8px;
    font-weight: 600; padding: 8px 20px;
    transition: all 0.2s;
}
.stButton > button:hover { opacity: 0.85; transform: translateY(-1px); }

/* Metric cards: dark blue with orange left border */
div[data-testid="stMetric"] {
    background: #16213e;
    border-radius: 10px;
    padding: 14px 18px;
    border-left: 3px solid #E84E1B;
}

/* Tab styling with accent-colored active state */
.stTabs [data-baseweb="tab"][aria-selected="true"] {
    color: #FBBA13;
    border-bottom: 2px solid #FBBA13;
}
```

### 11.4 — Shared Plotly Configuration

All charts share a consistent `PLOT_LAYOUT` template:

```python
PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",    # Transparent paper
    plot_bgcolor="rgba(26,26,46,0.6)", # Semi-transparent dark blue
    font=dict(color="#e0e0e0", family="Space Grotesk"),
    margin=dict(t=40, b=30, l=10, r=10),
)
```

Every chart is passed through the `apply_layout(fig, title, height)` helper function which applies the shared layout, sets title styling (size=14, color=`ACCENT`), and adds `#222` grid lines on both axes.

### 11.5 — Sidebar Design

The sidebar features a branded layout with:
- **Logo area:** "Amdox Technologies" label in uppercase with letter-spacing, "NeuralRetail" in gradient text (`PRIMARY → ACCENT`), version badge "AI Sales Intelligence v1.0"
- **Navigation:** 6-item radio button menu with emoji icons
- **Author card:** Dark blue card showing "Prepared By: Aaradhya Malaviya, Data Science & Analytics"
- **Metadata:** Project ID (AMX-DS-2026-04), Date (June 2026), Confidentiality marker

### 11.6 — Interactive Features

#### Interactive EOQ Calculator (Inventory Dashboard)

The dashboard includes a live, adjustable EOQ calculator inside an expandable section:

| Parameter | Control | Default | Range |
|---|---|---|---|
| Ordering Cost (₹) | Slider | 50 | 10–200 |
| Holding Rate (%) | Slider | 25% | 10–50% |
| Lead Time (days) | Slider | 7 | 1–30 |
| Service Level (%) | Slider | 95% | 90–99% |

The calculator uses a Z-score lookup table for service levels:

| Service Level | 90% | 91% | 92% | 93% | 94% | 95% | 96% | 97% | 98% | 99% |
|---|---|---|---|---|---|---|---|---|---|---|
| **Z-Score** | 1.28 | 1.34 | 1.41 | 1.48 | 1.56 | 1.65 | 1.75 | 1.88 | 2.05 | 2.33 |

Recalculated values:
- `EOQ_Calc = √(2 × AvgDailyQty × 365 × OrderingCost / (AvgPrice × HoldingRate))`
- `SafetyStock_Calc = Z × StdDailyQty × √LeadTime`
- `ReorderPoint_Calc = AvgDailyQty × LeadTime + SafetyStock_Calc`

#### Data Export Capabilities

The dashboard provides multiple CSV download buttons across pages:

| Page | Export Button | Data Exported |
|---|---|---|
| Executive Overview | ⬇ Executive Report | Revenue, Customers, Inventory SKU count |
| Customer Dashboard | ⬇ Export High-Risk Customers CSV | Top 50 high-risk customers with demographics |
| Forecast Dashboard | ⬇ Download Full Forecast CSV | Complete demand forecast dataset |
| Inventory Dashboard | ⬇ Export Reorder Plan CSV | Recalculated EOQ/Safety Stock/ROP with filters |

#### MLOps Health Check

The MLOps Monitor page performs a live HTTP GET to `http://localhost:8000/health` with a 2-second timeout to display real-time API status (Healthy / Issue / Offline).

### 11.7 — Design Specifications

- **Brand Font:** Space Grotesk (Google Web Fonts) — weights 400, 500, 600, 700
- **Monospace Font:** JetBrains Mono (Google Web Fonts) — weights 400, 600
- **Theme:** Custom dark mode with orange/yellow accent palette
- **Charts:** Interactive Plotly charts with transparent backgrounds, responsive sizing via `use_container_width=True`
- **Caching:** `@st.cache_data` for heavy data loading operations
- **Currency:** All monetary values displayed in INR (₹) after ×107 GBP conversion
- **Chart Colors:** Consistent use of brand color scales — `PRIMARY → SECONDARY` for heatmaps, `CARD2 → PRIMARY` for bar charts, discrete maps for categorical data (High=red, Medium=orange, Low=green)

---

## 12. Project Directory Structure

```
NeuralRetail-AI-Sales-Intelligence/
│
├── requirements.txt                    # Pinned library dependencies
├── README.md                           # System instructions
├── .gitignore                          # Files excluded from Git
├── LICENSE                             # MIT License
│
├── app/                                # Serving and UI layers
│   ├── fastapi_app.py                  # API scoring backend (port 8000)
│   └── NeuralRetail_Dashboard.py       # Analytical dashboard (port 8501)
│
├── data/                               # Cleaned data files (xlsx)
│   ├── online_retail_CLEANED.xlsx      # Cleaned transaction dataset (~25.2 MB)
│   ├── rfm_segments_churn.xlsx         # Customer profiles & Churn probability (~1.2 MB)
│   ├── inventory_eoq.xlsx              # Optimized reorder quantities (~546 KB)
│   └── demand_forecast.xlsx            # Prophet demand forecast values (~307 KB)
│
├── models/                             # Serialized ML model binaries
│   ├── churn_model.pkl                 # XGBoost / LightGBM ensemble (~632 KB)
│   ├── segment_model.pkl               # KMeans cluster model (49 bytes)
│   └── forecast_model.pkl              # Prophet forecast model (~61 KB)
│
├── notebooks/                          # Experimental Jupyter notebooks
│   ├── neuralretail1.ipynb             # Data Cleaning & EDA
│   ├── neuralretail_models .ipynb      # Feature Engineering & ML Models
│   ├── neuralretail_dashboard.ipynb    # Dashboard prototyping
│   └── neuralretail_fastapi.ipynb      # FastAPI development & testing
│
├── screenshots/                        # Dashboard screenshot captures
│   ├── executive_overview.png
│   ├── sales_dashboard.png
│   ├── customer_dashboard.png
│   ├── forecast_dashboard.png
│   ├── inventory_dashboard.png
│   ├── mlops_monitor.png
│   └── swagger_api.png
│
└── docs/                               # Documentation assets
    ├── architecture.png                # Structural design layout
    ├── PRD.md                          # Product Requirements Document
    ├── ARCHITECTURE_PLAN.md            # System Architecture Plan
    ├── TECHSTACK.md                    # Technology Stack Details
    └── PROGRESS_AND_STATUS.md          # Progress & Status Report
```

---

## 13. Implementation Progress

The project was executed across **ten sequential implementation phases**, all of which are now complete:

| Phase | Title | Status | Key Deliverables |
|---|---|---|---|
| **Phase 1** | Data Acquisition & Cleaning | ✅ Complete | Cleaned ~500K raw records to ~380K+ standardized rows |
| **Phase 2** | Exploratory Data Analysis | ✅ Complete | Transaction distributions, seasonal revenue trends, RFM analysis |
| **Phase 3** | Feature Engineering | ✅ Complete | Revenue, temporal features, weather, competitor pricing |
| **Phase 4** | Customer Segmentation | ✅ Complete | KMeans ($k=4$), Champions/Loyal/At Risk/Lost labels, VIP identification |
| **Phase 5** | Churn Prediction | ✅ Complete | XGBoost + LightGBM ensemble, AUC = 0.91 |
| **Phase 6** | Demand Forecasting | ✅ Complete | Prophet per-SKU forecasting, MAPE = 8.4% |
| **Phase 7** | Inventory Optimization | ✅ Complete | EOQ, Safety Stock, Reorder Points, ABC-XYZ classification |
| **Phase 8** | FastAPI Backend | ✅ Complete | 8 REST endpoints, in-memory caching, sub-5ms latency |
| **Phase 9** | Streamlit Dashboard | ✅ Complete | 6-page interactive BI dashboard with branded design |
| **Phase 10** | Documentation & Handoff | ✅ Complete | PRD, Architecture Plan, Tech Stack, Progress Report |

### Current Working State

- ✅ Data files decoupled under `data/` with relative path loading
- ✅ All three model files (`churn_model.pkl`, `forecast_model.pkl`, `segment_model.pkl`) fully serialized
- ✅ FastAPI application runs successfully on port 8000 serving all 8 endpoints
- ✅ Streamlit dashboard runs on port 8501 with customized sidebar and color scheme
- ✅ GBP → INR multiplier implemented in the Dashboard loader

### Outstanding Next Steps

- 🔲 **Containerization:** Create `Dockerfile` and `docker-compose.yml` for decoupled services
- 🔲 **Test Suite:** Set up unit tests for churn rules and inventory boundary cases under `tests/`
- 🔲 **CI/CD Integration:** Design a GitHub Actions workflow for import checks, code compliance, and tests
- 🔲 **API Observability:** Standardize logging, replacing legacy `print` statements with Python `logging` module

---

## 14. Key Performance Metrics

| Metric | Value | Description |
|---|---|---|
| **Raw Ingested Records** | ~500,000 | Original transactional rows |
| **Cleaned Records** | ~380,000+ | Records remaining post-cleaning |
| **Unique Customer Profiles** | 4,372 | Tracked customer IDs |
| **Unique Catalog SKUs** | 3,684 | Tracked product SKUs |
| **Churn Model AUC-ROC** | 0.91 | XGBoost + LightGBM ensemble score |
| **Forecast Model MAPE** | 8.4% | Prophet time-series forecast score |
| **API Serving Latency (P95)** | < 5.0 ms | In-memory RAM lookup speed |
| **Dashboard Pages** | 6 | Total Streamlit panels served |
| **Backend API Endpoints** | 8 | Total REST endpoints served |
| **Code Footprint** | ~1,397 lines | `fastapi_app.py` (386 lines) + `NeuralRetail_Dashboard.py` (1,011 lines) |
| **Code Size** | ~57.1 KB | `fastapi_app.py` (18.8 KB) + `NeuralRetail_Dashboard.py` (38.3 KB) |
| **Documentation Footprint** | ~2,000+ lines | Cumulative markdown docs across 5 source documents |
| **Notebook Footprint** | 4 notebooks | ~2.9 MB total (including embedded outputs) |

### Success Criteria

| Metric | Target | Measurement Method |
|---|---|---|
| Churn Prediction Quality | AUC-ROC ≥ 0.91 | Cross-validation on testing split |
| Demand Forecast Accuracy | MAPE ≤ 8.4% | Historical backtesting on SKU demand |
| API Response Latency (P99) | ≤ 5 ms | RAM-caching performance logging |
| Dashboard Render Time | ≤ 2.0 seconds | Streamlit `@st.cache_data` audit |
| Inventory Cost Reduction | ≥ 20% decrease in safety stock costs | EOQ vs. traditional ordering backtest |
| Active Coverage | 100% SKU mapping in inventory engine | Database check on input items |

---

## 15. Non-Functional Requirements

### 15.1 — Performance & Scalability

- **API Latency:** Average < 5ms (P95 < 10ms) via in-memory tables
- **Startup Time:** All Excel datastores parsed into memory in under 15 seconds
- **Memory Footprint:** In-memory caching must consume less than 1.5 GB RAM

### 15.2 — Reliability & Fault Tolerance

- **Graceful Degradation:** Missing data files at startup trigger critical warnings but don't crash the server
- **Validation Bounds:** Missing customer/SKU IDs return clear HTTP 404 responses
- **Concurrency:** Gunicorn with multiple Uvicorn workers for concurrent request handling

### 15.3 — Quality Gates

- **Code Quality:** All imports resolve; no hardcoded paths
- **Latency Threshold:** Real-time lookups resolve in under 5ms
- **Coverage Target:** Automated tests must cover ≥ 80% of backend functions
- **Visual Design:** Dashboard colors and fonts match brand guidelines

---

## 16. Risk Register

| ID | Description | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| **R-001** | Relative path resolution issues across platforms | Medium | High | Use `Path(__file__).resolve()` for absolute paths |
| **R-002** | Slow response times during large-scale lookups | Low | High | Pre-load and cache Excel data into memory at startup |
| **R-003** | Preprocessing mismatch between training and serving | High | Critical | Export preprocessing standardizers from notebooks as `.pkl` files |
| **R-004** | Missing columns or data fields in source spreadsheets | Medium | Medium | Implement data validation rules at startup |

---

## 17. Testing & Quality Assurance

### 17.1 — Testing Strategy

| Type | Tool | Scope |
|---|---|---|
| **Unit Testing** | pytest | Logic blocks in `fastapi_app.py` (e.g., reorder recommendations, risk categorizations) using mock datasets |
| **Integration Testing** | FastAPI TestClient | Tests API endpoints (`/predict/churn`, `/predict/demand`, etc.) end-to-end |
| **Coverage Target** | — | ≥ 80% code coverage across the FastAPI serving layer |

### 17.2 — Validation Approach

- **Schema Compliance:** Automatically enforced via Pydantic on every request
- **Latency Monitoring:** Performance times logged for all API calls
- **Lookup Verification:** IDs validated against loaded datastores; explicit HTTP 404 for invalid queries
- **Health Checks:** `/health` and `/summary` endpoints track system state and loaded data counts

---

## 18. Deployment Strategy

### 18.1 — Local Development

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/NeuralRetail-AI-Sales-Intelligence.git
cd NeuralRetail-AI-Sales-Intelligence

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run notebooks in order
# neuralretail1.ipynb → generates online_retail_CLEANED.xlsx
# neuralretail_models_.ipynb → generates rfm_segments_churn.xlsx, inventory_eoq.xlsx, demand_forecast.xlsx

# 4. Start FastAPI
cd app
uvicorn fastapi_app:app --reload --port 8000

# 5. Start Streamlit Dashboard
cd app
streamlit run NeuralRetail_Dashboard.py
```

### 18.2 — Containerized Deployment

| Service | Container | Port | Description |
|---|---|---|---|
| `fastapi-app` | Backend | 8000 | REST API scoring server |
| `streamlit-dashboard` | Frontend | 8501 | BI dashboard interface |

- **Production Server:** Uvicorn within Gunicorn for concurrent request handling
- **Reverse Proxy:** Nginx can route traffic in production deployments
- **Process Manager:** Supervisor or systemd for VM-based deployments

### 18.3 — Cloud Deployment

| Platform | Configuration |
|---|---|
| **FastAPI on Render/Railway** | Start command: `uvicorn fastapi_app:app --host 0.0.0.0 --port 10000` |
| **Streamlit on Streamlit Cloud** | Main file: `app/NeuralRetail_Dashboard.py` |

---

## 19. Future Scope

| Feature | Description | Priority |
|---|---|---|
| 🔄 **Real-Time Pipeline** | Apache Kafka + streaming ingestion for live transactions | High |
| 🧠 **Deep Learning Models** | LSTM / DeepAR architectures for complex seasonal demand forecasting | Medium |
| 💬 **NLP Querying** | LLM-based chat interface for natural language business queries | Medium |
| 🔗 **CRM Integration** | Connect predictions to Salesforce / HubSpot / Twilio for automated outreach | High |
| 📱 **Mobile App** | React Native dashboard for on-the-go access | Low |
| 🌍 **Multi-Region** | Multi-country deployment on AWS with regional data replication | Low |
| 📧 **Alert System** | Email/SMS churn alerts and low-stock notifications via Twilio | Medium |
| 🔒 **Authentication** | User authentication and role-based access control (RBAC) | High |

---

## 20. Appendices

### Appendix A — Glossary

| Term | Definition |
|---|---|
| **RFM** | Recency, Frequency, Monetary value analysis |
| **EOQ** | Economic Order Quantity — optimal order size minimizing total inventory costs |
| **ROP** | Reorder Point — inventory level triggering a replenishment order |
| **VIP** | High-value customers scoring in the top 10% of RFM vectors |
| **CLV** | Customer Lifetime Value — predicted total revenue from a customer |
| **MAPE** | Mean Absolute Percentage Error — forecast accuracy metric |
| **ASGI** | Asynchronous Server Gateway Interface |
| **ABC Classification** | Revenue-based product ranking (A = top 80%, B = next 15%, C = bottom 5%) |
| **XYZ Classification** | Demand variability ranking (X = stable, Y = fluctuating, Z = volatile) |
| **KMeans** | Unsupervised clustering algorithm partitioning data into k groups |
| **XGBoost** | Extreme Gradient Boosting — ensemble ML algorithm for classification |
| **LightGBM** | Light Gradient Boosting Machine — fast gradient boosting framework |
| **Prophet** | Facebook's open-source time-series forecasting library |

### Appendix B — File Inventory

| File | Location | Size | Lines | Purpose |
|---|---|---|---|---|
| `fastapi_app.py` | `app/` | 18.8 KB | 386 | FastAPI server script — 8 REST endpoints, Pydantic schemas, helper functions, startup data loading |
| `NeuralRetail_Dashboard.py` | `app/` | 38.3 KB | 1,011 | Streamlit dashboard — 6 pages, CSS theming, Plotly visualizations, interactive EOQ calculator, CSV exports |
| `online_retail_CLEANED.xlsx` | `data/` | 25.2 MB | — | Cleaned transaction dataset (~380K rows, 20+ columns) |
| `rfm_segments_churn.xlsx` | `data/` | 1.2 MB | — | Customer segmentation and churn metrics (17+ columns) |
| `inventory_eoq.xlsx` | `data/` | 546 KB | — | Inventory metrics: EOQ, Safety Stock, ABC-XYZ, stockout risk (14+ columns) |
| `demand_forecast.xlsx` | `data/` | 307 KB | — | Prophet demand forecast values: StockCode, ds, yhat, bounds |
| `churn_model.pkl` | `models/` | 632 KB | — | XGBoost/LightGBM churn ensemble binary |
| `segment_model.pkl` | `models/` | 49 bytes | — | KMeans cluster configuration pointer |
| `forecast_model.pkl` | `models/` | 61 KB | — | Prophet forecast model parameters |
| `neuralretail1.ipynb` | `notebooks/` | 960 KB | — | Data Cleaning & EDA — handles ingestion, cleaning, outlier removal, visualization |
| `neuralretail_models .ipynb` | `notebooks/` | 1.86 MB | — | Feature Engineering & ML Models — trains KMeans, XGBoost, LightGBM, Prophet |
| `neuralretail_dashboard.ipynb` | `notebooks/` | 56 KB | — | Dashboard prototyping — iterative Streamlit development |
| `neuralretail_fastapi.ipynb` | `notebooks/` | 65 KB | — | FastAPI development & testing — endpoint validation |
| `requirements.txt` | Root | 1.7 KB | 39 | Pinned library dependencies (16 packages across 6 categories) |
| `README.md` | Root | 13.7 KB | 420 | System instructions, setup guide, feature overview |
| `architecture.png` | `docs/` | 74 KB | — | Visual architecture diagram (embedded in README) |
| `PRD.md` | `docs/` | 29.1 KB | 644 | Product Requirements Document |
| `ARCHITECTURE_PLAN.md` | `docs/` | 17.0 KB | 297 | System Architecture Plan |
| `TECHSTACK.md` | `docs/` | 8.3 KB | 188 | Technology Stack specification |
| `PROGRESS_AND_STATUS.md` | `docs/` | 7.7 KB | 144 | Progress & Status Report |
| `executive_overview.png` | `screenshots/` | 376 KB | — | Screenshot of Executive Overview page |
| `sales_dashboard.png` | `screenshots/` | 366 KB | — | Screenshot of Sales Dashboard page |
| `customer_dashboard.png` | `screenshots/` | 341 KB | — | Screenshot of Customer Dashboard page |
| `forecast_dashboard.png` | `screenshots/` | 540 KB | — | Screenshot of Forecast Dashboard page |
| `inventory_dashboard.png` | `screenshots/` | 392 KB | — | Screenshot of Inventory Dashboard page |
| `mlops_monitor.png` | `screenshots/` | 316 KB | — | Screenshot of MLOps Monitor page |
| `swagger_api.png` | `screenshots/` | 263 KB | — | Screenshot of FastAPI Swagger documentation |

### Appendix C — Source Documents

This report was consolidated from the following documentation and source code files:

| Document | Location | Lines | Size | Content Type |
|---|---|---|---|---|
| `PRD.md` | `docs/` | 644 lines | 29.1 KB | Product Requirements |
| `ARCHITECTURE_PLAN.md` | `docs/` | 297 lines | 17.0 KB | Architecture Design |
| `TECHSTACK.md` | `docs/` | 188 lines | 8.3 KB | Technology Stack |
| `PROGRESS_AND_STATUS.md` | `docs/` | 144 lines | 7.7 KB | Progress Tracking |
| `README.md` | Root | 420 lines | 13.7 KB | Project Overview |
| `fastapi_app.py` | `app/` | 386 lines | 18.8 KB | Source Code |
| `NeuralRetail_Dashboard.py` | `app/` | 1,011 lines | 38.3 KB | Source Code |
| `requirements.txt` | Root | 39 lines | 1.7 KB | Dependencies |

### Appendix D — Visualization Inventory

Complete listing of all Plotly visualizations rendered in the dashboard:

| # | Page | Chart Type | Visualization | Library |
|---|---|---|---|---|
| 1 | Executive Overview | Line | Monthly Revenue Trend | `px.line` |
| 2 | Sales Dashboard | Line+Area | Monthly Revenue Trend (with fill) | `go.Scatter` |
| 3 | Sales Dashboard | Horizontal Bar | Top 10 Products by Revenue | `px.bar` |
| 4 | Sales Dashboard | Donut Pie | Revenue by Country (top 10) | `px.pie` |
| 5 | Sales Dashboard | Bar | Revenue by Day of Week | `px.bar` |
| 6 | Sales Dashboard | Scatter | Temperature vs Daily Revenue | `px.scatter` |
| 7 | Sales Dashboard | Horizontal Bar | Revenue by Customer Region | `px.bar` |
| 8 | Customer Dashboard | Horizontal Bar | Customer Loyalty Tiers | `px.bar` |
| 9 | Customer Dashboard | Donut Pie | Churn Risk Distribution | `px.pie` |
| 10 | Customer Dashboard | Scatter (sized) | RFM Scatter: Recency vs Monetary | `px.scatter` |
| 11 | Customer Dashboard | Horizontal Bar | Average CLV by Loyalty Tier | `px.bar` |
| 12 | Customer Dashboard | Bar | Demographics: By Age Group | `px.bar` |
| 13 | Customer Dashboard | Donut Pie | Demographics: Loyalty Tier | `px.pie` |
| 14 | Customer Dashboard | Horizontal Bar | Demographics: By Region | `px.bar` |
| 15 | Forecast Dashboard | Multi-trace Line | SKU Forecast (Actual + Forecast + CI band) | `go.Figure` |
| 16 | Forecast Dashboard | Grouped Bar | Our Price vs Competitor Price (Top 20) | `go.Bar` |
| 17 | Inventory Dashboard | Donut Pie | ABC Classification – SKU Count | `px.pie` |
| 18 | Inventory Dashboard | Bar | ABC-XYZ Distribution | `px.bar` |
| 19 | Inventory Dashboard | Scatter | EOQ vs Avg Daily Demand (by ABC class) | `px.scatter` |
| 20 | Inventory Dashboard | Bar | Stockout Risk Distribution | `px.bar` |

### Appendix E — RFM Scoring Methodology

Each RFM dimension is scored 1–5 using quantile-based scoring:

| Dimension | Score 5 (Best) | Score 1 (Worst) | Scoring Method |
|---|---|---|---|
| **Recency (R)** | Most recent purchaser | Least recent | Lower recency = higher score |
| **Frequency (F)** | Most frequent buyer | Least frequent | Higher frequency = higher score |
| **Monetary (M)** | Highest spender | Lowest spender | Higher monetary = higher score |

- **RFM_Score** = R + F + M (range: 3–15)
- **Snapshot date** = `max(InvoiceDate) + 1 day`
- **VIP designation** = Top 10% of RFM score distribution
- **Churn target** = `Churned = 1` if `Recency > 90 days`

---

> **Document Status:** Complete v1.0  
> **Prepared by:** Aaradhya Malaviya (Data Science & Analytics)  
> **Organization:** Amdox Technologies | AMX-DS-2026-04 | June 2026  
> **Generated on:** 2026-06-23
