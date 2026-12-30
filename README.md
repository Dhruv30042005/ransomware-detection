# AI-Assisted Pre-Encryption Ransomware Detection Using Bi-LSTM

> **Safety & Academic Disclaimer:** This B.Tech final-year project is strictly **defensive and educational**. It never downloads, creates, or executes real ransomware or encryption payloads. All simulations operate non-destructively inside `data/test_environment/`, and quarantine actions are simulated in SQLite only. Offline ML evaluation metrics are computed on **synthetic behavioral datasets** and must **NOT** be represented as real-world ransomware detection performance.

## Overview

A real-time, macOS-compatible defensive cybersecurity prototype combining:
- **Watchdog** file-system monitoring (`created`, `modified`, `deleted`, `moved`)
- **psutil** unprivileged process telemetry (CPU%, memory%, open files)
- **Canonical 10-feature macOS-native behavioral schema** shared across training and live inference
- **Stacked Bidirectional LSTM (`20 × 10` causal window)** for temporal pre-encryption detection
- **Random Forest baseline (`1 × 10` single-step)** retained for comparison, fast warm-up fallback, and ensemble defense-in-depth
- **SQLite (WAL mode)** with safe, idempotent schema migrations
- **FastAPI REST API** (`http://localhost:8000/docs`)
- **Streamlit SOC Dashboard** (`http://localhost:8501`) with three tabs: *Live SOC Monitor*, *Model Evaluation & Comparison*, and *Synthetic Replay Lab*

## Quick Start

```bash
cd /Users/dhruvkaushik/Desktop/Codes/projects/ransomware
./.venv312/bin/python run.py all
```

(`run.py` automatically prefers `.venv312` when installed.)

- **Dashboard:** `http://localhost:8501`
- **API Docs:** `http://localhost:8000/docs`

### Installation (Fresh Setup, Apple Silicon macOS, Python 3.12)

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
pip install -r requirements.txt
python run.py train
python run.py train-lstm
python run.py test
python run.py all
```

## Key Results (Synthetic Data Only — Held-Out Process Split)

| Model | Schema | Accuracy | F1-Score | ROC-AUC | PR-AUC | Benign Proc. Ever-Alerted | Pre-Enc Det. Rate | Mean Lead Time |
|---|---|---|---|---|---|---|---|---|
| **Random Forest** (single-step) | `1 × 10` | 97.74% | 97.46% | 0.9974 | 0.9970 | 48.61% | 100.0% | 15.79 steps |
| **Bi-LSTM** (causal window) | `20 × 10` | **99.06%** | **98.93%** | **0.9980** | **0.9982** | **5.56%** | **100.0%** | **15.14 steps** |

## Documentation Index

- [FINAL_PROJECT_REPORT.md](FINAL_PROJECT_REPORT.md) — Final submission & viva technical completion report
- [architecture.md](architecture.md) — Mermaid architecture diagram, data flow, 10-feature rationale, Bi-LSTM architecture, DB schema, API reference, limitations
- [model_evaluation.md](model_evaluation.md) — Phase 1 (13-feature) & Phase 2 (10-feature) evaluation, RF vs Bi-LSTM comparison, workload FPR, dataset compatibility
- [TEST_REPORT.md](TEST_REPORT.md) — Automated pytest results (26/26 passed), 8-profile replay suite, live 3-mode verification, DB integrity, bugs fixed
- [implementation_plan.md](implementation_plan.md) — Completed two-phase execution plan
- [walkthrough.md](walkthrough.md) — Startup instructions and academic viva demo script
