# 🚀 Progress & Status Report
# NeuralRetail — AI Sales Intelligence Platform

> **Version:** 1.0  
> **Date:** 2026-06-23  
> **Author:** Aaradhya Malaviya  
> **Organization:** Amdox Technologies | AMX-DS-2026-04 | June 2026  
> **Status:** Draft / Implementation Ready  
> **Source Documents:** `fastapi_app.py` · `NeuralRetail_Dashboard.py` · `README.md` · `PRD.md` · `ARCHITECTURE_PLAN.md` · `TECHSTACK.md`

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Completed Tasks So Far](#2-completed-tasks-so-far)
3. [Current Project Directory Structure](#3-current-project-directory-structure)
4. [Key Metrics Summary](#4-key-metrics-summary)
5. [Future Enhancements](#5-future-enhancements)

---

## 1. Project Overview

The **NeuralRetail AI Sales Intelligence Platform** is a machine learning-driven analytics and decision-support system designed to optimize customer retention, demand forecasting, and inventory stocking. The project leverages transactional logs to generate customer segmentation tags and inventory recommendations. These metrics are served via a FastAPI backend on port 8000 and visualized in a Streamlit dashboard on port 8501.

---

## 2. Completed Tasks So Far

The project is structured into ten sequential implementation phases, all of which are complete:

### 2.1 — Phase 1: Data Acquisition & Cleaning
- Cleaned the raw transaction logs (~500,000 records) to form a standardized dataset (~380,000+ rows).
- Imputed missing values in critical columns, removed duplicate entries, and filtered out outlier transactions.

### 2.2 — Phase 2: Exploratory Data Analysis (EDA)
- Analyzed transaction distributions and seasonal revenue trends.
- Visualized sales patterns by country and calculated baseline metrics for Recency, Frequency, and Monetary (RFM) distributions.

### 2.3 — Phase 3: Feature Engineering
- Derived total transaction revenue and extracted temporal features (e.g. Month, Year, DayOfWeek, IsWeekend).
- Generated mock regional weather records and competitor pricing factors to help train predictive models.

### 2.4 — Phase 4: Customer Segmentation
- Trained a KMeans clustering model ($k=4$) on standardized RFM vectors.
- Labeled customer cohorts as Champions, Loyal Customers, At Risk, or Lost, and identified VIP customer profiles.

### 2.5 — Phase 5: Churn Prediction
- Defined churn targets based on customer recency periods (>90 days of inactivity).
- Trained an ensemble classifier combining XGBoost and LightGBM models, achieving a validation AUC score of 0.91.

### 2.6 — Phase 6: Demand Forecasting
- Configured Prophet time-series models for product-level demand forecasting.
- Captured seasonal sales variations to project demand trends over a 30 to 90-day horizon (validation MAPE of 8.4%).

### 2.7 — Phase 7: Inventory Optimization
- Calculated safety stock levels, reorder points, and Economic Order Quantities (EOQ) for all product SKUs.
- Applied ABC-XYZ matrices to prioritize inventory based on item value and demand predictability.

### 2.8 — Phase 8: FastAPI Backend Development
- Built a FastAPI application exposing 8 REST endpoints for churn scoring, segment evaluations, demand forecasts, and inventory alerts.
- Configured in-memory data caching on server startup to keep request response times under 5ms.

### 2.9 — Phase 9: Streamlit Dashboard UI
- Developed a 6-page interactive dashboard (Executive Overview, Sales details, Customer profiles, Demand forecasts, Inventory replenishment, and MLOps metrics).
- Standardized UI typography using the Space Grotesk font and applied a custom dark brand theme.

### 2.10 — Phase 10: Documentation & Handoff
- Wrote comprehensive documentation outlining system requirements, deployment guides, and architectural designs.
- Unified directory structures and verified absolute file path resolutions.

---

## 3. Current Project Directory Structure

```
NeuralRetail-AI-Sales-Intelligence/
│
├── requirements.txt                    # Pinned library dependencies
├── README.md                           # System instructions
├── .gitignore                          # Files excluded from Git
├── LICENSE                             # MIT License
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
├── notebooks/                          # Experimental Jupyter notebooks
│   ├── neuralretail1.ipynb             # Data Cleaning & EDA
│   ├── neuralretail_models_.ipynb      # Model training & serialization
│   ├── neuralretail_dashboard.ipynb    # Dashboard prototyping
│   └── neuralretail_fastapi.ipynb      # FastAPI testing & validation
│
└── docs/                               # Documentation assets
    ├── architecture.png                # Structural design layout
    ├── PRD.md                          # Product Requirements Document
    ├── ARCHITECTURE_PLAN.md            # System Architecture Plan
    ├── TECHSTACK.md                    # Technology Stack Details
    └── PROGRESS_AND_STATUS.md          # Progress & Status Report
```

---

## 4. Key Metrics Summary

| Feature / Metric | Output Value | Description |
|---|---|---|
| **Raw Ingested Records** | ~500,000 transactions | Original source transactional rows |
| **Cleaned Ingested Records** | ~380,000+ transactions | Records remaining post-cleaning and validation |
| **Unique Customer Profiles** | 4,372 customers | Tracked customer IDs |
| **Unique Catalog SKUs** | 3,684 products | Tracked SKU catalog items |
| **Churn Prediction Quality** | 0.91 AUC-ROC | XGBoost + LightGBM model score |
| **Forecast Model Quality** | 8.4% MAPE | Prophet time-series forecast score |
| **REST API Serving Latency** | < 5.0 ms | In-memory RAM lookup speed (P95) |
| **Dashboard Interface** | 6 pages | Total Streamlit panels served |
| **Backend API Endpoints** | 8 endpoints | Total REST endpoints served |
| **Code Footprint** | ~1,400 lines | Cumulative backend and dashboard code |
| **Documentation Footprint**| ~2,000 lines | Cumulative markdown documentation lines |

---

## 5. Future Enhancements

- **Real-Time Data Integration:** Transition from spreadsheet files to live streaming pipelines using Apache Kafka or AWS Kinesis.
- **Deep Learning Architectures:** Evaluate recurrent neural network (RNN) architectures for advanced seasonal demand forecasting.
- **Self-Service Natural Language Queries:** Build LLM-powered interfaces to let users query business metrics using natural language.
- **Automated CRM Workflows:** Connect the churn prediction engine directly to marketing tools to automate customer outreach.

---
> **Document Status:** Complete v1.0  
> **Prepared by:** Aaradhya Malaviya (Data Science & Analytics)
