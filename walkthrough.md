# Walkthrough — Completing & Integrating Bi-LSTM Pre-Encryption Ransomware Detection

## Overview
This walkthrough covers the exact steps to verify, start, and demonstrate the completed final-year project.

## 1. Backups & Safety
- **Original `ransomware` repo**: preserved intact on git branch `main` (commit `ffc568b`). All integration work lives on branch `feat/lstm-integration`.
- **Original SQLite DB**: backed up at `data/ransomware_defense.db.backup`; migrated DB preserves all 162 events, 10 detections, and 922 processes.
- **Original `ransomware-lstm` artifacts**: archived untouched at `/Users/dhruvkaushik/Desktop/Codes/projects/ransomware-lstm/baseline_archive/`.
- **Original virtual environments**: both `ransomware/venv` (Python 3.14) and `ransomware-lstm/venv` (Python 3.12) remain untouched. Integrated execution uses `ransomware/.venv312` (Python 3.12.16 + TensorFlow 2.19.0).

## 2. Launching the Integrated System

> **Note:** If an older server session is still bound to ports `8000` or `8501`, stop those processes first (e.g., Ctrl+C in their terminal or check with `lsof -iTCP:8000 -iTCP:8501 -sTCP:LISTEN`).

```bash
cd /Users/dhruvkaushik/Desktop/Codes/projects/ransomware
./.venv312/bin/python run.py all
```

(`run.py` also auto-detects `.venv312/bin/python` if invoked with `python run.py all`.)

Access:
- **Streamlit SOC Dashboard:** `http://localhost:8501`
- **FastAPI Swagger Docs:** `http://localhost:8000/docs`

## 3. Useful CLI Commands

```bash
# Run all 26 automated unit & integration tests
./.venv312/bin/python run.py test

# Retrain the 10-feature macOS-native Bi-LSTM & apples-to-apples RF comparison
./.venv312/bin/python run.py train-lstm

# Retrain legacy single-step Random Forest baseline
./.venv312/bin/python run.py train

# Run Phase 1 standalone 13-feature evaluation & held-out suite
cd /Users/dhruvkaushik/Desktop/Codes/projects/ransomware-lstm
./venv/bin/python src/evaluate.py
./venv/bin/python src/predict.py --suite
```

## 4. Academic Demonstration Flow (Viva / Project Defense)

1. **Tab 1 — Live SOC Monitor** (`LIVE OBSERVATION`):
   - Confirm Bi-LSTM status shows `READY (TF 2.19.0)` and active mode `ensemble`.
   - Note the rolling window warm-up bar (`k/20`): before 20 ticks, RF handles fallback transparently (`fallback_used=true`).
   - Click **Normal** in the sidebar to generate benign activity inside `data/test_environment/` and observe LOW risk.
   - Click **Burst** to generate safe rapid writes & `.locked`/`.crypto` renames inside `data/test_environment/` and observe risk spiking, alert logging with `model_name`, and dual-model probability curves.
   - Demonstrate **Simulated Quarantine** & **Release** on a process row (updates DB only — never terminates OS processes).
2. **Tab 2 — Model Evaluation & Comparison** (`OFFLINE EVALUATION`):
   - Show the apples-to-apples table comparing Bi-LSTM (`20×10`) vs Random Forest (`1×10`) on the same 144 held-out test processes — highlighting the drop in benign process false alarms from **48.6%** (RF) to **5.6%** (Bi-LSTM).
   - Walk through the Confusion Matrix, ROC curve, PR curve, Training curves, and Pre-Encryption Lead-Time histogram.
   - Point out the explicit synthetic-data academic disclaimer.
3. **Tab 3 — Synthetic Replay Lab** (`SYNTHETIC REPLAY`):
   - Select `backup_archive` (difficult benign) and click **Run Causal Step-by-Step Replay** to show Bi-LSTM ignoring transient spikes where RF fluctuates.
   - Select `stealthy_slow` or `rapid_burst` to visualize `P(suspicious)` rising after `behavior_onset` and crossing `0.5` well before `encryption_onset`.
4. **Cleanup**: Click **Reset Test Environment** (note: deleting/recreating the 8 mock files triggers a brief legitimate burst inside the rolling 10s Watchdog window — wait ~10–20 seconds before clicking **Normal** again if continuing the demo) and **Clear Demo Events & Windows**.
