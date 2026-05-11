# PetroGuard AI — Predictive Maintenance Platform

Welcome to **PetroGuard AI**, an industrial-grade predictive maintenance platform designed specifically for the Oil & Gas sector. This repository contains the machine learning models, data analytics pipelines, and a real-time monitoring dashboard to predict equipment failures before they happen.

## Table of Contents
1. [Project Overview](#project-overview)
2. [Data Processing & Architecture Flowcharts (12 Diagrams)](#flowcharts)
3. [Dataset Analytics & Model Performance (10 Tables)](#tables)
4. [Training Steps & Methodology](#training-steps)
5. [Getting Started](#getting-started)

---

## 1. Project Overview
PetroGuard AI leverages robust Stacking Ensemble Models to analyze telemetry data from two distinct sources:
1. **Field Sensors**: Collecting data across various wells, pads, and intervention statuses.
2. **IIoT Machines**: High-frequency telemetry (vibration, temperature, load) from critical equipment.

---

<a name="flowcharts"></a>
## 2. Architecture & Processing Flowcharts

### Diagram 1: Overall Architecture Flow
```mermaid
graph TD
    A[Raw Data Sources] --> B(Field Sensor Data)
    A --> C(IIoT Machine Data)
    B --> D[Data Preprocessing]
    C --> D
    D --> E{Feature Engineering}
    E --> F[Stacking Classifier Model]
    F --> G[Flask Backend API]
    G --> H[Web Dashboard UI]
```

### Diagram 2: Data Processing Pipeline
```mermaid
graph LR
    A[Raw CSV] --> B[Missing Value Imputation]
    B --> C[Timestamp Parsing]
    C --> D[Categorical Encoding]
    D --> E[Standard Scaling]
    E --> F[Cleaned Feature Space]
```

### Diagram 3: Model Training Flow
```mermaid
graph TD
    A[Train/Test Split 80/20] --> B[SMOTE Oversampling]
    B --> C[Train Base Models: RF, XGB, LGBM]
    C --> D[Train Meta-Model: Logistic Regression]
    D --> E[Evaluate Metrics]
    E --> F[Save .joblib Models]
```

### Diagram 4: Model Selection & Evaluation
```mermaid
graph TD
    A[Cross-Validation] -->|Calculate F1| B(Model A: Random Forest)
    A -->|Calculate F1| C(Model B: XGBoost)
    A -->|Calculate F1| D(Model C: LightGBM)
    B --> E{Stacking Aggregation}
    C --> E
    D --> E
    E --> F[Final Stacking Classifier]
```

### Diagram 5: Field Sensor Prediction Workflow
```mermaid
graph LR
    A[User Inputs/API Request] --> B[Apply Label Encoders]
    B --> C[Apply Standard Scaler]
    C --> D[Model Inference]
    D --> E[Calculate Risk Level]
    E --> F[Return JSON Payload]
```

### Diagram 6: IIoT Machine Prediction Workflow
```mermaid
graph LR
    A[Raw Sensor Telemetry] --> B[Calculate Derived Features]
    B --> C[Scale Vector]
    C --> D[Predict Probabilities]
    D --> E{Failure Probability > Threshold?}
    E -->|Yes| F[Trigger CRITICAL Alert]
    E -->|No| G[Status NORMAL]
```

### Diagram 7: Dashboard Data Flow
```mermaid
graph TD
    A[UI Javascript] -->|HTTP fetch| B[Flask API]
    B -->|GET /api/stats| C[Dataset Stats JSON]
    B -->|GET /api/metrics| D[Model Metrics JSON]
    B -->|GET /api/predict/batch| E[Batch CSV Inference]
    C --> F[Render KPI Cards]
    D --> G[Render Performance Bars]
    E --> H[Render Chart.js Graphs]
```

### Diagram 8: Data Classes Count & Failure Impact
```mermaid
graph TD
    A[Total Field Records: 10,000] --> B(Normal: 9,173)
    A --> C(Failure: 827)
    C --> D[High Risk Interventions]
    C --> E[Critical Equipment Wear]
    B --> F[Optimal Operating State]
```

### Diagram 9: Operating State Failure Impact
```mermaid
graph LR
    A[Operating State] --> B(Run: 6508)
    A --> C(Idle: 1248)
    A --> D(Stop: 1007)
    A --> E(Shutdown: 628)
    A --> F(Startup: 609)
    F -.-> G[Highest Failure Spike]
    E -.-> H[Secondary Failure Risk]
```

### Diagram 10: IIoT Feature Engineering
```mermaid
graph TD
    A[Raw Temp & Vibration] --> B[temp_vibration_ratio]
    C[Active & Reactive Power] --> D[power_factor]
    E[Motor & Gearbox Temp] --> F[motor_gear_temp_diff]
    B --> G[Enhanced Feature Vector]
    D --> G
    F --> G
```

### Diagram 11: Categorical Encoding Process
```mermaid
graph LR
    A[Raw Text Fields: Field, Pad, Location] --> B[LabelEncoder fitting]
    B --> C[Transform to Integers]
    C --> D[Handle Unknowns as 0]
    D --> E[Scaled Array]
```

### Diagram 12: Batch Prediction Visualization
```mermaid
graph TD
    A[Load 10,000 CSV Records] --> B[Downsample to 200 via linspace]
    B --> C[Predict Failure Probabilities]
    C --> D[Extract Actual Flags]
    D --> E[Pass to Chart.js Line Chart]
    E --> F[Render Prediction vs Actual]
```

---

<a name="tables"></a>
## 3. Dataset Analytics & Performance Metrics (10 Tables)

### Table 1: Field Sensor Model Performance
| Metric | Value |
|--------|-------|
| **Accuracy** | 95.20% |
| **Precision** | 68.45% |
| **Recall** | 77.58% |
| **F1 Score** | 72.73% |
| **ROC AUC** | 94.50% |

### Table 2: IIoT Machine Model Performance
| Metric | Value |
|--------|-------|
| **Accuracy** | 83.50% |
| **Precision** | 47.37% |
| **Recall** | 28.12% |
| **F1 Score** | 35.29% |
| **ROC AUC** | 77.10% |

### Table 3: Field Sensor Confusion Matrix
| Actual \ Predicted | Predicted Normal | Predicted Failure |
|--------------------|------------------|-------------------|
| **Actual Normal**  | 1776             | 59                |
| **Actual Failure** | 37               | 128               |

### Table 4: IIoT Machine Confusion Matrix
| Actual \ Predicted | Predicted Normal | Predicted Failure |
|--------------------|------------------|-------------------|
| **Actual Normal**  | 158              | 10                |
| **Actual Failure** | 23               | 9                 |

### Table 5: Field Sensor Dataset Summary
| Statistic | Value |
|-----------|-------|
| **Total Records** | 10,000 |
| **Failures** | 827 |
| **Normal Operations** | 9,173 |
| **Failure Rate** | 8.27% |
| **Equipment Count** | 50 |

### Table 6: IIoT Machine Dataset Summary
| Statistic | Value |
|-----------|-------|
| **Total Records** | 1,000 |
| **Failures** | 162 |
| **Normal Operations** | 838 |
| **Failure Rate** | 16.20% |
| **Features** | 20 |

### Table 7: Operating States (Field Sensor)
| State | Record Count | Impact on Failure |
|-------|--------------|-------------------|
| **Run** | 6,508 | Baseline Risk |
| **Idle** | 1,248 | Low Risk |
| **Stop** | 1,007 | Low Risk |
| **Shutdown** | 628 | Elevated Risk |
| **Startup** | 609 | Highest Risk |

### Table 8: Field Sensor Measurement Statistics
| Metric | Mean | Std Dev | Min | Max |
|--------|------|---------|-----|-----|
| **Measurement Value** | 80.08 | 142.02 | 0.0 | 688.2 |
| **Temperature (°C)** | 65.03 | 10.09 | 36.0 | 130.0 |

### Table 9: IIoT Telemetry Statistics (Part 1)
| Sensor | Mean | Std Dev | Min | Max |
|--------|------|---------|-----|-----|
| **Temperature** | 75.10 | 4.90 | 58.79 | 94.26 |
| **Vibration** | 0.51 | 0.10 | 0.21 | 0.82 |
| **Pressure** | 30.02 | 2.95 | 20.94 | 41.78 |
| **Humidity** | 39.91 | 5.14 | 25.35 | 56.22 |
| **Rotation Speed** | 1497.54 | 49.62 | 1341.16 | 1655.65 |

### Table 10: IIoT Telemetry Statistics (Part 2)
| Sensor | Mean | Std Dev | Min | Max |
|--------|------|---------|-----|-----|
| **Voltage** | 219.53 | 10.07 | 191.00 | 250.98 |
| **Current** | 4.99 | 0.51 | 3.64 | 6.76 |
| **Oil Level** | 70.10 | 5.21 | 51.56 | 85.59 |
| **Load** | 80.18 | 10.12 | 41.63 | 113.77 |
| **Sound Level** | 74.97 | 3.04 | 64.87 | 85.13 |

---

<a name="training-steps"></a>
## 4. Training Steps & Methodology

The models inside the `model/` directory were trained using a rigorous end-to-end Machine Learning pipeline:

1. **Data Ingestion**: Loading historical sensor data `oilgas_predictive_maintenance_10000.csv` and IIoT dataset.
2. **Exploratory Data Analysis (EDA)**: Calculating feature variance, identifying nulls, and creating summary statistics.
3. **Data Preprocessing**:
   - Imputed missing continuous variables with Medians.
   - Handled categorical variables using `LabelEncoder`.
   - Scaled feature matrices using `StandardScaler`.
4. **Feature Engineering**:
   - Engineered time-series factors: `hour`, `day_of_week`, `month`.
   - Created ratio features: `temp_vibration_ratio`, `load_speed_ratio`, `power_factor`.
5. **Class Imbalance Handling**: Utilized Synthetic Minority Over-sampling Technique (SMOTE) to balance the failure minority classes prior to training.
6. **Model Selection (Stacking)**:
   - Base Models: Random Forest, XGBoost, LightGBM.
   - Meta-Model: Logistic Regression (blends predictions for maximized F1 and AUC).
7. **Evaluation**: Evaluated using stratified K-Fold Cross Validation. Extracted ROC-AUC, PR-AUC, Confusion Matrices, and precision-recall metrics.
8. **Export**: Pickled the pipelines (`.joblib`) into the `model/` folder alongside their metrics configurations.

---

## 5. Getting Started

### Prerequisites
- Python 3.9+
- A virtual environment (recommended)

### Installation
```bash
git clone https://github.com/Ahmad-Abudllah-Ahmad/alpha-priority-1-.git
cd alpha-priority-1-
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Running the App
```bash
python3 app.py
```
Visit `http://localhost:5500` in your browser.
