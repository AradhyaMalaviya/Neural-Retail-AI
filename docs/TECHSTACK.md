# 🛠️ Technology Stack
# NeuralRetail — AI Sales Intelligence Platform

> **Version:** 1.0  
> **Date:** 2026-06-23  
> **Author:** Aaradhya Malaviya  
> **Organization:** Amdox Technologies | AMX-DS-2026-04 | June 2026  
> **Status:** Draft / Implementation Ready  
> **Source Documents:** `fastapi_app.py` · `NeuralRetail_Dashboard.py` · `requirements.txt`

---

## Table of Contents

1. [High-Level Architectural Layers](#1-high-level-architectural-layers)
2. [Core Backend Stack](#2-core-backend-stack)
3. [Machine Learning & Data Science Stack](#3-machine-learning--data-science-stack)
4. [Dashboard UI/UX Stack](#4-dashboard-uiux-stack)
5. [EDA & Notebook Stack](#5-eda--notebook-stack)
6. [Data Storage & Serialization Formats](#6-data-storage--serialization-formats)
7. [Configuration & Environment](#7-configuration--environment)
8. [Complete Project File Directory Map](#8-complete-project-file-directory-map)
9. [Deployment Stack](#9-deployment-stack)

---

## 1. High-Level Architectural Layers

The NeuralRetail AI Sales Intelligence platform is designed with three distinct, decoupled architectural layers:

```mermaid
graph TD
    User[Category Manager / Marketer] -->|Browser UI Port 8501| Streamlit[Streamlit BI Dashboard]
    Streamlit -->|HTTP REST JSON Port 8000| FastAPI[FastAPI Serving Layer]
    FastAPI -->|In-Memory Cache Lookup| Data[RAM Data Cache / Excel Tables]
    FastAPI -->|Joblib Model Inference| Inference[ML Model Suite: XGBoost, LightGBM, KMeans, Prophet]
```

---

## 2. Core Backend Stack

The serving layer processes requests, runs model inference, queries caches, and handles data validation.

| Component | Library / Framework | Version | Purpose | Reference |
|---|---|---|---|---|
| **Language Runtime** | Python | 3.10+ | Execution environment | [python.org](https://python.org) |
| **API Framework** | FastAPI | 0.110.0+ | Serves REST endpoints | [fastapi.tiangolo.com](https://fastapi.tiangolo.com) |
| **ASGI Server** | Uvicorn | 0.28.0+ | High-performance web server | [uvicorn.org](https://www.uvicorn.org) |
| **Data Validation** | Pydantic | 2.6.4+ | Defines request/response data contracts | [pydantic.dev](https://pydantic.dev) |
| **HTTP Clients** | requests / httpx | 2.31.0+ | Handles backend requests | [python-requests.org](https://requests.readthedocs.io) |

---

## 3. Machine Learning & Data Science Stack

Handles feature extraction, customer classification, segmentation, and daily demand predictions.

| Component | Library / Framework | Version | Purpose |
|---|---|---|---|
| **Classification Engine** | XGBoost | 2.0.3 | Primary churn prediction classifier |
| **Boosting Framework** | LightGBM | 4.3.0 | Part of the churn ensemble model |
| **Clustering Engine** | scikit-learn | 1.4.1.post1 | KMeans clustering for customer segmentation |
| **Time-Series Engine** | Prophet | 1.1.5 | Daily demand forecasting by SKU |
| **Data Frames** | Pandas | 2.2.1 | Data loading and feature preprocessing |
| **Linear Algebra** | NumPy | 1.26.4 | Numerical arrays and matrix operations |
| **Serialization** | Joblib | 1.3.2 | Model persistence and loading |

---

## 4. Dashboard UI/UX Stack

Streamlit processes incoming inputs, interacts with backend API services, and visualizes analytical insights.

| Component | Technology | Version / Code | Purpose |
|---|---|---|---|
| **Web UI Engine** | Streamlit | 1.33.0 | Layout and UI framework |
| **Chart Visualization** | Plotly | 5.20.0 | Interactive charts and matrices |
| **Design Typography** | Space Grotesk | Google Web Fonts | Global sans-serif font family |
| **Monospace Font** | JetBrains Mono | Google Web Fonts | Used for code snippets and logs |

### Color Tokens

| Name | Hex Code | Visual Use Case |
|---|---|---|
| **PRIMARY** | `#E84E1B` | Primary actions and callouts |
| **SECONDARY** | `#F7941D` | Secondary details and links |
| **ACCENT** | `#FBBA13` | Headers and key metrics |
| **DARK** | `#0f0f1a` | App background |
| **CARD** | `#1a1a2e` | Main card panels |
| **CARD2** | `#16213e` | Metric panels |
| **TEXT** | `#e0e0e0` | Standard body text |
| **MUTED** | `#888888` | Muted descriptions |

---

## 5. EDA & Notebook Stack

The experimental notebooks under `notebooks/` utilize visualization libraries to analyze and prototype models.

| Component | Library | Purpose |
|---|---|---|
| **Plot Rendering** | Matplotlib | Base charting for EDA |
| **Statistical Visuals** | Seaborn | High-level data visualization |
| **Progress Tracking** | tqdm | Iteration progress bars |
| **Interactive Cells** | ipykernel | Jupyter notebook runtime |

---

## 6. Data Storage & Serialization Formats

The platform stores cleaned datasets and serialized model files locally.

### 6.1 — Data Files (`data/`)
- `online_retail_CLEANED.xlsx` (~25.2 MB): Main cleaned transaction dataset.
- `rfm_segments_churn.xlsx` (~1.2 MB): Customer segmentation and churn metrics.
- `inventory_eoq.xlsx` (~546 KB): Inventory replenishment metrics.
- `demand_forecast.xlsx` (~307 KB): Prophet demand forecast values.

### 6.2 — Model Files (`models/`)
- `churn_model.pkl` (~632 KB): XGBoost/LightGBM churn model binary.
- `forecast_model.pkl` (~60.6 KB): Serialized Prophet forecast model parameters.
- `segment_model.pkl` (49 bytes): KMeans model configuration details.

---

## 7. Configuration & Environment

- **Relative Resolution:** Utilizes python's `pathlib.Path` to resolve file references relative to the active file.
- **Port Assignment:** Ports are assigned using standard configurations:
  - FastAPI: Port 8000
  - Streamlit: Port 8501
- **Process Spawning:** In production, Uvicorn processes run within Gunicorn to handle concurrent requests.

---

## 8. Complete Project File Directory Map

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
    └── TECHSTACK.md                    # Technology Stack Details
```

---

## 9. Deployment Stack

- **Containerization:** Container configurations can run as separate services:
  - `fastapi-app`: Runs the scoring server.
  - `streamlit-dashboard`: Serves the BI dashboard interface.
- **Reverse Proxy:** Production deployments can use Nginx as a reverse proxy to route traffic.
- **Process Manager:** Supervisor or systemd can manage processes in VM-based deployments.

---
> **Document Status:** Draft v1.0  
> **Prepared by:** Aaradhya Malaviya (Data Science & Analytics)
