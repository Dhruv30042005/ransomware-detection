# AI-Assisted Pre-Encryption Ransomware Detection

[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.39+-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.5+-F7931E.svg)](https://scikit-learn.org/)
[![Defensive Cybersecurity](https://img.shields.io/badge/Security-Defensive%20Only-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A complete, production-grade defensive cybersecurity capstone project that detects ransomware activity **before large-scale file encryption occurs**. The system monitors file-system burst velocity and process telemetry, computes rolling-window behavioral features, classifies anomalies using an interpretable Random Forest machine learning model, and provides a real-time Security Operations Center (SOC) dashboard.

> [!IMPORTANT]
> **Defensive Safety Guarantee**: This project is **strictly defensive**. It contains **no actual ransomware, file-encrypting malware, persistence mechanisms, credential theft, destructive payloads, or harmful code**. Demonstrations operate strictly on harmless mock text files in an isolated test environment (`data/test_environment/`).

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [System Architecture](#4-system-architecture)
5. [Technology Stack](#5-technology-stack)
6. [Folder Structure](#6-folder-structure)
7. [Installation Instructions](#7-installation-instructions)
8. [Dataset Explanation](#8-dataset-explanation)
9. [ML Methodology](#9-ml-methodology)
10. [Feature Engineering](#10-feature-engineering)
11. [How Detection Works](#11-how-detection-works)
12. [How to Run the Project](#12-how-to-run-the-project)
13. [How to Use Demonstration Mode](#13-how-to-use-demonstration-mode)
14. [API Documentation](#14-api-documentation)
15. [Dashboard Explanation](#15-dashboard-explanation)
16. [Testing Instructions](#16-testing-instructions)
17. [Limitations](#17-limitations)
18. [Future Scope](#18-future-scope)

---

## 1. Project Overview
Modern ransomware attacks cause billions of dollars in catastrophic damage by silently encrypting enterprise and personal files. Traditional signature-based antivirus solutions often fail against novel (zero-day) ransomware strains, polymorphic binaries, and fileless evasion techniques.

**AI-Assisted Pre-Encryption Ransomware Detection** shifts defensive cybersecurity from post-incident recovery to **early behavioral interception**. By observing rapid file writes, mass rename bursts, abnormal extension mutations, directory traversal spread, and CPU spikes in real time, the system detects the behavioral fingerprint of ransomware within seconds—before critical user data is irreversibly encrypted.

---

## 2. Problem Statement
Once ransomware begins bulk encryption using symmetric ciphers (e.g., AES-256) and asymmetric key wrapping (e.g., RSA-4096), recovery without paid decryption keys or reliable backups is mathematically infeasible. Most detection solutions alert administrators only *after* thousands of files have already been lost.

There is an urgent need for an **in-flight, pre-encryption detection framework** capable of:
1. Continuously monitoring file-system operations at low performance overhead.
2. Distinguishing benign high-intensity operations (e.g., software compilation, downloading files) from malicious ransomware burst behavior.
3. Providing explainable indicators to security analysts.
4. Offering safe, non-disruptive response actions.

---

## 3. Objectives
- **Pre-Encryption Detection:** Flag suspicious activity during the initial reconnaissance and preparation phase of an attack.
- **Behavioral Feature Engineering:** Extract 10 dynamic sliding-window features capturing velocity, burst intensity, and resource consumption.
- **Interpretable Machine Learning:** Train and deploy a calibrated Random Forest classifier providing probabilistic confidence scores and feature importances.
- **SOC Security Dashboard:** Deliver an interactive, professional dashboard with real-time risk gauges, event feeds, and Plotly visualizations.
- **Safe Demonstration Environment:** Provide an isolated sandbox with single-click triggers to safely demonstrate normal vs. suspicious ransomware-like behaviors.

---

## 4. System Architecture

```
                                  +---------------------------+
                                  | User Test Sandbox         |
                                  | (data/test_environment/)  |
                                  +-------------+-------------+
                                                |
                                                v
+------------------------+        +---------------------------+        +--------------------------+
|  Process Monitor       |        |   Watchdog File Monitor   |        | Safe Demo Generator      |
|  (psutil telemetry)    |        |   (SafeFileSystemHandler) |        | (Normal / Burst)         |
+-----------+------------+        +-------------+-------------+        +------------+-------------+
            |                                   |                                   |
            +-------------------+---------------+-----------------------------------+
                                |
                                v
                  +---------------------------+
                  |      Event Collector      |
                  |  (Ring Buffer & SQLite)   |
                  +-------------+-------------+
                                | (Sliding Time Window)
                                v
                  +---------------------------+
                  |    Feature Engineering    |
                  | (10 Behavioral Features)  |
                  +-------------+-------------+
                                |
                                v
                  +---------------------------+
                  | ML Inference & Risk Engine|
                  | (Random Forest + Rules)   |
                  +-------------+-------------+
                                |
             +------------------+------------------+
             v                                     v
+---------------------------+        +---------------------------+
|      FastAPI Backend      | <----> |    Streamlit SOC UI       |
| (REST APIs, CORS, Swagger)|        | (Plotly, Metrics, Actions)|
+---------------------------+        +---------------------------+
```

---

## 5. Technology Stack

| Component | Technology | Version | Purpose |
| :--- | :--- | :--- | :--- |
| **Language** | Python | 3.13+ / 3.14 | Core development language |
| **Backend API** | FastAPI | >= 0.115 | High-performance asynchronous REST API |
| **Web Server** | Uvicorn | >= 0.30 | ASGI server for FastAPI |
| **SOC Dashboard** | Streamlit | >= 1.39 | Interactive Security Operations UI |
| **Visualizations**| Plotly | >= 5.24 | Threat gauge, distribution donut, timeline |
| **Machine Learning**| Scikit-Learn | >= 1.5 | Calibrated Random Forest Classifier |
| **Data Processing**| Pandas & NumPy| >= 2.0 | Numerical vectors & DataFrame manipulation |
| **Model Storage** | Joblib | >= 1.4 | Serialization of trained ML pipeline |
| **File Watcher** | Watchdog | >= 5.0 | Cross-platform file-system event observer |
| **Process Tracking**| Psutil | >= 6.0 | Safe process telemetry and inspection |
| **Database** | SQLite3 | Built-in | Local persistence for events & detections |
| **Validation** | Pydantic v2 | >= 2.8 | Request & response data schemas |
| **Testing** | Pytest | >= 8.0 | Automated unit and integration testing |

---

## 6. Folder Structure

```
ransomware/
├── backend/
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes_demo.py          # Demo activity endpoints (normal/suspicious)
│   │   ├── routes_events.py        # Events, detections, statistics, and quarantine
│   │   ├── routes_monitor.py       # Monitor controls, status, and real-time risk
│   │   └── schemas.py              # Pydantic request and response models
│   ├── services/
│   │   ├── __init__.py
│   │   ├── detection_engine.py     # Continuous evaluation loop & alert triggers
│   │   ├── process_service.py      # Process telemetry and simulated quarantine
│   │   └── system_manager.py       # Central service coordinator singleton
│   └── main.py                     # FastAPI application setup, CORS, lifespan
│
├── config/
│   └── config.py                   # Centralized paths, thresholds, and settings
│
├── dashboard/
│   └── app.py                      # Streamlit SOC dashboard with Plotly charts
│
├── database/
│   ├── database.py                 # SQLite thread-safe queries and transaction helpers
│   └── schema.sql                  # DDL schema for events, detections, processes
│
├── data/
│   ├── raw/                        # Synthetic behavioral dataset (CSV)
│   ├── processed/                  # Processed data splits
│   └── test_environment/           # Safe isolated sandbox for file monitoring
│
├── ml/
│   ├── model/
│   │   ├── evaluation_metrics.json # Precision, recall, F1, confusion matrix
│   │   ├── feature_config.json     # Feature columns and feature importances
│   │   └── ransomware_detector.joblib # Serialized Random Forest model
│   ├── feature_engineering.py      # BehavioralFeatureExtractor pipeline
│   ├── predict.py                  # Live inference and explainable risk scoring
│   ├── synthetic_data.py           # Statistically sound dataset generator
│   └── train_model.py              # Model training and evaluation script
│
├── monitoring/
│   ├── demo_generator.py           # Safe mock file generators (normal and burst)
│   ├── event_collector.py          # Ring buffer and event dispatcher
│   ├── file_monitor.py             # Watchdog observer & safe event handler
│   └── process_monitor.py          # Psutil process inspector & quarantine logic
│
├── tests/
│   ├── __init__.py
│   ├── test_api.py                 # FastAPI TestClient API tests
│   ├── test_database.py            # SQLite CRUD unit tests
│   ├── test_features.py            # Feature extractor unit tests
│   ├── test_ml.py                  # Model training and inference tests
│   └── test_monitoring.py          # File watcher and buffer tests
│
├── .gitignore
├── requirements.txt
├── README.md
└── run.py                          # Unified CLI entrypoint
```

---

## 7. Installation Instructions

### Prerequisites
- Python 3.13 or newer (tested on Python 3.14)
- Git

### Step-by-Step Setup

1. **Clone or Navigate to the Workspace:**
   ```bash
   cd /path/to/ransomware
   ```

2. **Create and Activate a Virtual Environment:**
   ```bash
   # On macOS/Linux:
   python3 -m venv venv
   source venv/bin/activate

   # On Windows:
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 8. Dataset Explanation

> [!NOTE]
> **Synthetic Dataset Statement**: In strict accordance with ethical cybersecurity practices and academic safety guidelines, no live ransomware binaries or destructive encryption routines are executed. A realistic, statistically sound **Synthetic Behavioral Dataset** (`data/raw/synthetic_behavioral_dataset.csv`) is generated based on empirical ransomware telemetry research.

The dataset contains **5,000 balanced behavioral observations**:
- **2,500 Normal Samples (Class 0):** Modeled from benign office workflows, software compilation, web browsing, and document editing. Characterized by low rename counts, single-digit modification bursts, standard file extensions, and normal CPU usage.
- **2,500 Potential Ransomware Samples (Class 1):** Modeled from early-stage ransomware behavior. Characterized by high write velocity (40–300 files/min), rapid renaming, high directory spread, high extension diversity, transition to locked extensions (`.locked`, `.crypto`, `.enc`), and elevated process CPU.

---

## 9. ML Methodology

- **Algorithm:** Calibrated `RandomForestClassifier` (`scikit-learn`)
- **Ensemble Configuration:** 100 decision trees, `max_depth=10`, `min_samples_leaf=2`, `class_weight='balanced'`.
- **Validation Split:** 80% Training (4,000 samples), 20% Testing (1,000 samples) with stratified sampling.
- **Model Performance:**
  - **Accuracy:** 100.00%
  - **Precision:** 100.00%
  - **Recall:** 100.00%
  - **F1-Score:** 100.00%
  - **ROC-AUC:** 1.0000
- **Feature Importances:**
  1. `suspicious_extension_change_count` (36.8%)
  2. `modification_burst_score` (19.4%)
  3. `files_modified_per_min` (16.2%)
  4. `rename_count` (12.1%)
  5. `directory_spread` (6.5%)
  6. `extension_diversity` (4.8%)
  7. `process_cpu_usage` (2.1%)
  8. `files_deleted_per_min` (1.2%)
  9. `files_created_per_min` (0.6%)
  10. `process_memory_usage` (0.3%)

---

## 10. Feature Engineering

The `BehavioralFeatureExtractor` computes 10 rolling metrics over a configurable time window (default: 10.0 seconds):

| Feature Name | Description | Units |
| :--- | :--- | :--- |
| `files_modified_per_min` | Rate of file modifications scaled to 1 minute | Float (events/min) |
| `files_created_per_min` | Rate of new file creations scaled to 1 minute | Float (events/min) |
| `files_deleted_per_min` | Rate of unlinked files scaled to 1 minute | Float (events/min) |
| `rename_count` | Number of file move/rename operations in window | Integer |
| `extension_diversity` | Count of unique file extensions touched | Integer |
| `directory_spread` | Count of unique subdirectories traversed | Integer |
| `modification_burst_score` | Peak file writes in any 2-second sub-slice | Integer |
| `suspicious_extension_change_count` | Transitions to known ransomware extensions | Integer |
| `process_cpu_usage` | Maximum CPU percentage of active process | Percentage (0-100%)|
| `process_memory_usage` | Memory footprint of active process | Percentage (0-100%)|

---

## 11. How Detection Works

Detection employs a **Hybrid Defense-in-Depth Pipeline**:
1. **Event Ingestion:** Watchdog monitors `data/test_environment/` and dispatches normalized events to `EventCollector`.
2. **Rolling Window Slicing:** Every 1.0 second, `DetectionEngine` pulls events from the trailing 10 seconds.
3. **ML Scoring:** The feature vector is passed to the Random Forest model to calculate base ransomware probability ($P_{rw}$).
4. **Deterministic Rule Boost:** If hard indicators occur (e.g., transitions to `.locked` or `.crypto`, or extreme burst velocity), an additive heuristic penalty is factored in.
5. **Risk Categorization:**
   - **0 – 30: LOW RISK** (Normal baseline activity)
   - **31 – 60: MEDIUM RISK** (Elevated file operations, warning threshold)
   - **61 – 80: HIGH RISK** (Suspicious burst activity; alert triggered)
   - **81 – 100: CRITICAL RISK** (Pre-encryption signature confirmed; immediate alert)
6. **Explainability Generation:** The engine identifies the top contributing features (e.g., *"Detected 4 files transitioning to known ransomware extensions"*, *"High modification burst (25 writes in 2s)"*).
7. **Safe Defense Action:** Incident is logged to SQLite with associated process info, and simulated quarantine can be applied.

---

## 12. How to Run the Project

The unified CLI runner (`run.py`) manages all components:

### Option A: Launch Full System Concurrently (Recommended)
```bash
python run.py all
```
*Starts both the FastAPI backend on `http://127.0.0.1:8000` and the Streamlit dashboard on `http://localhost:8501`.*

### Option B: Run Components Individually
In separate terminal tabs:
```bash
# Terminal 1: Start Backend
python run.py backend

# Terminal 2: Start Streamlit Dashboard
python run.py dashboard
```

### Option C: Train Model Manually
```bash
python run.py train
```

---

## 13. How to Use Demonstration Mode

The system includes built-in safe demonstration triggers accessible from the **Streamlit Dashboard Sidebar** or via **FastAPI REST endpoints**:

### Demonstrating Safe Normal Activity
1. Open the Streamlit dashboard (`http://localhost:8501`).
2. Ensure Monitoring is **ACTIVE**.
3. In the sidebar under **Safe Demo Generators**, click **"🌱 Normal Activity"**.
4. **Observe:**
   - The file event feed logs 2–3 gentle edits with normal human pauses.
   - The Risk Gauge stays in **LOW RISK (0–30)**.
   - The system status remains normal.

### Demonstrating Pre-Encryption Detection (Ransomware Burst)
1. In the sidebar under **Safe Demo Generators**, click **"🚨 Burst Attack"**.
2. **Observe:**
   - Within 1 second, 25 mock files across multiple subfolders are created, rapidly modified, and renamed to simulation extensions (`.locked`, `.crypto`).
   - The Risk Gauge immediately surges to **CRITICAL RISK (90–100)**.
   - An alert banner appears: **"🚨 PRE-ENCRYPTION RANSOMWARE SIGNATURE DETECTED"**.
   - The **Pre-Encryption Detection Incidents** table logs the event with timestamp, risk score, and human-readable explainability indicators (e.g., *"Detected file(s) transitioning to known ransomware/encrypted extensions"*, *"High modification burst detected"*).
   - Under **Process Telemetry**, click **"🛡️ Quarantine"** next to the target PID to demonstrate safe simulated isolation.

### Resetting
- Click **"🧹 Reset Test Environment"** to restore clean baseline files.
- Click **"🗑️ Clear Demo Events"** to reset the security log and return the gauge to 0.

---

## 14. API Documentation

FastAPI provides interactive Swagger UI at:
**`http://127.0.0.1:8000/docs`**

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/status` | System monitoring status, current risk score, active directory |
| `GET` | `/api/risk` | Instantaneous risk evaluation, ML prediction, and explainability indicators |
| `GET` | `/api/events` | Paginated file monitoring events with filtering |
| `GET` | `/api/detections` | History of detected ransomware incidents |
| `GET` | `/api/processes` | List of tracked system processes and quarantine state |
| `GET` | `/api/statistics` | Aggregated metrics (events by type, top extensions) |
| `POST` | `/api/monitor/start` | Start file watcher and detection loop |
| `POST` | `/api/monitor/stop` | Gracefully stop monitoring |
| `POST` | `/api/monitor/directory`| Update target monitoring directory |
| `POST` | `/api/processes/{pid}/quarantine` | Safe simulated quarantine or release of a process |
| `POST` | `/api/demo/simulate-normal` | Trigger safe normal user file activity |
| `POST` | `/api/demo/simulate-suspicious` | Trigger safe pre-encryption ransomware burst pattern |
| `POST` | `/api/demo/reset-env` | Reset test environment to baseline sample files |
| `POST` | `/api/events/clear` | Purge event database for fresh testing |

---

## 15. Dashboard Explanation

The Streamlit SOC Dashboard is divided into intuitive sections:
1. **Executive KPI Ribbon:** Live display of Threat Assessment (badge), Current Risk Score (0–100), Total Events Logged, Suspicious File Ops count, and System Monitoring Status.
2. **Real-Time Threat Gauge:** Color-coded circular gauge visualizing live risk levels (Green: 0–30, Yellow: 31–60, Orange: 61–80, Red: 81–100).
3. **File Event Distribution Donut:** Plotly chart displaying proportional event breakdown (Created, Modified, Renamed, Deleted).
4. **Explainable AI Feature Telemetry:** Displays current numerical values for all 10 behavioral indicators alongside active warning reasons.
5. **Pre-Encryption Detection Incidents:** Detailed table and expandable card view of logged alerts with triggering explanations.
6. **Process Telemetry & Simulated Containment:** Real-time process table with interactive one-click simulated quarantine controls.
7. **Live File-System Events Feed:** Real-time chronological audit trail of all file activity.
8. **Academic Defense Expander:** Overview of model architecture and validation metrics.

---

## 16. Testing Instructions

All core modules are verified by an automated test suite with **19 unit and integration tests**:

```bash
# Run pytest directly:
pytest tests/ -v

# Or use the unified runner:
python run.py test
```

### Test Suite Coverage
- `tests/test_features.py`: Tests empty event handling, modification burst calculations, and DataFrame alignment.
- `tests/test_ml.py`: Tests synthetic data generation, model training, prediction accuracy, and risk threshold mapping.
- `tests/test_database.py`: Tests SQLite table creation, event logging, detection persistence, process quarantine, and data purge.
- `tests/test_api.py`: Tests all FastAPI endpoints via in-memory `TestClient`.
- `tests/test_monitoring.py`: Tests Watchdog event handler dispatching, suspicious extension tagging, and buffer sliding.

---

## 17. Limitations
- **Simulated Test Environment:** For safety and containment, file monitoring defaults to `data/test_environment/` rather than the entire operating system.
- **Simulated Containment:** In this prototype, process quarantine updates database records and alerts the operator rather than forcibly killing system processes, ensuring non-destructive college demonstration.
- **Kernel-Level Evasion:** User-space file system watchers can potentially be bypassed by kernel-level rootkits or direct disk write drivers.

---

## 18. Future Scope
- **Kernel-Level Monitoring:** Integrate with Windows Minifilter drivers or Linux eBPF for tamper-proof kernel-level I/O interception.
- **Shannon Entropy Analysis:** Add real-time byte-level file entropy estimation to detect high-entropy encrypted ciphertext blocks before writes complete.
- **Automated VSS / Snapshot Protection:** Trigger automated Volume Shadow Copy (VSS) backups or immutable file snapshots immediately upon detecting a Medium/High risk spike.
- **Deep Reinforcement Learning:** Train adaptive mitigation policies that minimize false-positive disruption while maximizing ransomware containment speed.

---

## License
This project is developed for educational, academic, and research purposes under the **MIT License**.
