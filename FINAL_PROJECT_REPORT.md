# FINAL PROJECT REPORT

## AI-Assisted Pre-Encryption Ransomware Detection Using Bi-LSTM

- **Project Type:** B.Tech Final-Year Capstone Prototype (Defensive Cybersecurity & Applied Deep Learning)
- **Project Directory:** `/Users/dhruvkaushik/Desktop/Codes/projects/ransomware`
- **Development Branch:** `feat/lstm-integration` (original `main` preserved at commit `ffc568b`)
- **Python Environment:** `.venv312` (Python `3.12.16`, Apple Silicon `arm64`, TensorFlow `2.19.0`, NumPy `2.1.3`, Pandas `2.2.3`, Scikit-learn `1.6.1`, FastAPI `0.170.4`, Streamlit `1.69.0`, Watchdog `7.1.1`, Psutil `7.2.2`, Plotly `7.3.0`, Pytest `9.2.0`)
- **Verification Date:** 2026-12-30
- **Submission Readiness:** **READY FOR COLLEGE SUBMISSION & VIVA** (~99% complete; remaining ~1% is optional real-world telemetry validation and explicit user approval to commit/push Git changes)

> **Safety & Academic Integrity Disclaimer:** This system is strictly defensive and educational. No real malware or encryption algorithms are ever downloaded or executed. All simulations are non-destructive inside `data/test_environment/`, and quarantine actions are simulated in SQLite only. All ML metrics reflect **synthetic behavioral datasets** and must **NOT** be represented as real-world ransomware detection accuracy.

---

## 1. Executive Architecture Summary

```text
Watchdog FileMonitor + psutil ProcessMonitor
    → EventCollector (bounded deque=2000, honest macOS attribution)
    → BehavioralFeatureExtractor (10s window, 10 macOS-native features)
    → Dual Inference:
        • Random Forest Baseline (1 × 10 single-step)
        • Stacked Bi-LSTM (20 × 10 causal sliding window, no Masking, capped 64 scopes)
        • Ensemble Mode (70% Bi-LSTM + 30% RF; explicit RF fallback during 20-tick warm-up)
    → SQLite WAL Database (idempotent migrations, 0 data loss)
    → FastAPI REST API (127.0.0.1:8000 /docs, restricted localhost CORS)
    → Streamlit SOC Dashboard (127.0.0.1:8501 — Live | Evaluation | Replay Lab)
```

---

## 2. Final Evaluation Metrics (Synthetic Data Only)

### A. Apples-to-Apples Held-Out Evaluation (144 Test PIDs, 4,464 Windows, `ml/model/model_comparison.json`)

| Metric | Random Forest (`1 × 10`) | Bi-LSTM (`20 × 10`) |
|---|---|---|
| Window Accuracy | 97.74% | **99.06%** |
| Window Precision | 97.73% | **100.00%** |
| Window Recall | 97.19% | **97.89%** |
| Window F1-Score | 97.46% | **98.93%** |
| ROC-AUC | 0.9974 | **0.9980** |
| PR-AUC (Average Precision) | 0.9970 | **0.9982** |
| Window FPR / FNR | 0.0182 / 0.0281 | **0.0000 / 0.0211** |
| Pre-Encryption Window F1 | 0.9126 | **0.9640** |
| Benign Process Ever-Alerted Rate | **48.61%** | **5.56%** *(~9× lower)* |
| Pre-Encryption Detection Rate | 100.0% | **100.0%** |
| Early Pre-Behavior FP Rate | 0.00% | **0.00%** |
| Mean Lead Time (steps before enc) | 15.79 | **15.14** |
| Batch Inference (ms / window) | 0.0026 | 0.0224 |

### B. Complete 8-Profile Synthetic Replay Verification (`POST /api/models/predict-replay`)

| Profile | PID | Class | Beh Onset | Enc Onset | LSTM 1st Alert | LSTM FP Steps | LSTM Max P | Lead Time | RF 1st Alert | RF Alert Steps | RF Max P | Outcome |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `backup_archive` | 13 | Benign | -1 | -1 | None | 0 | 0.0158 | — | 46 | 9 | 1.0000 | **PASS** |
| `cloud_sync` | 105 | Benign | -1 | -1 | None | 0 | 0.0370 | — | None | 0 | 0.4667 | **PASS** |
| `compiler_build` | 1 | Benign | -1 | -1 | None | 0 | 0.2595 | — | 39 | 1 | 0.5600 | **PASS** |
| `media_export` | 0 | Benign | -1 | -1 | None | 0 | 0.0470 | — | 46 | 2 | 0.5500 | **PASS** |
| `normal_idle` | 4 | Benign | -1 | -1 | None | 0 | 0.1528 | — | None | 0 | 0.0000 | **PASS** |
| `rapid_burst` | 361 | RW Sim | 19 | 35 | **20** | 0 | 1.0000 | **15** | 23 | 53 | 1.0000 | **PRE_ENC_DETECTED** |
| `staged_recon` | 364 | RW Sim | 29 | 47 | **30** | 0 | 1.0000 | **17** | 40 | 40 | 1.0000 | **PRE_ENC_DETECTED** |
| `stealthy_slow` | 366 | RW Sim | 26 | 43 | **31** | 0 | 1.0000 | **12** | 38 | 40 | 1.0000 | **PRE_ENC_DETECTED** |

*Note:* On the full 144-PID test split, 4/72 benign processes still produced transient false alerts (`5.56%` ever-alerted rate). The 8-profile Replay Lab represents one held-out sample per workload type.

---

## 3. Verification Summary

- **Causality Audit:** Perturbing all timesteps `t > 35` to `999.0` changed `P(t ≤ 35)` by **`0.0`**, confirming strictly causal inference.
- **Schema & Label Integrity:** `FEATURE_COLUMNS` matches both RF & LSTM configs and `StandardScaler` (`n_features_in_=10`, input shape `(None, 20, 10)`). Zero nulls, zero mislabeled pre-onset/benign rows in 57,600 dataset rows.
- **Live Monitoring (3 Modes Verified):**
  - Calm baseline + `simulate-normal` (no prior `reset-env`): `random_forest` (`risk=1.6 LOW`), `lstm` (`risk=14.2 LOW`), `ensemble` (`risk=8.8 LOW`) — all `NORMAL`.
  - Safe `simulate-suspicious?intensity=25` burst: all 3 modes escalated to `risk=100.0 CRITICAL` (`POTENTIAL_RANSOMWARE`), logging 12 persistent SQLite detection rows with `model_name`, `window_ready=True`, `data_source='live_monitor'`, `severity`.
  - Simulated quarantine toggle verified safely on synthetic PID `999999` (`on=True`, `off=False`).
- **Backend & Error Handling:** All 11 GET endpoints + all 6 plot endpoints returned HTTP `200`; invalid model (`400`), unknown plot (`404`), and unknown replay profile (`404`) returned expected errors.
- **Dashboard (`AppTest` + HTTP):** HTTP `200` on `:8501` and `/_stcore/health -> ok`; all 3 tabs, 2 selectboxes, 10 buttons, 16 metrics, and interactive `stealthy_slow` replay button executed with **`0` exceptions**.
- **Automated Testing:** `./.venv312/bin/python -m pytest tests -v` → **`26 passed, 0 failed, 0 skipped`** (`23.68s`, 1 unrelated Starlette `httpx`/`httpx2` deprecation warning).
- **SQLite Integrity:** Online WAL backup restoration verified `PRAGMA integrity_check = ok` with preserved counts (`162` monitoring_events, `10` detections, `1047` processes, `1` system_status, `0` invalid risks, `0` duplicate events).

---

## 4. Security Hardening Applied During Final Audit
1. **`run.py`**: Added `--server.address 127.0.0.1` to Streamlit in both `run_dashboard()` and `run_all()` so the local academic demo never unintentionally binds `*:8501`.
2. **`backend/main.py`**: Restricted CORS from `allow_origins=["*"]` with credentials to explicit localhost dashboard origins (`http://localhost:8501`, `http://127.0.0.1:8501`).
3. **`.gitignore`**: Added `*.bak`, `*.backup`, `*.tmp`, `.env`, `.env.*`, and WAL files while keeping clean local backup separation.

---

## 5. Known Limitations
- Synthetic behavioral datasets only; real-world malware detection performance is **unclaimed and untested**.
- Unprivileged macOS Watchdog cannot reliably attribute every file write to an originating PID (`monitored_dir` aggregate fallback used honestly).
- `avg_write_entropy` deferred because non-encrypting demos write plaintext payloads.
- Running `reset-env` inside the monitored folder generates genuine rapid delete/create events inside the rolling 10-second Watchdog window (demo operators should wait ~10–20s after resetting before running `Normal`).
- Pre-existing Streamlit session PID `42633` binds `*:8501` until restarted; restarting with `./.venv312/bin/python run.py all` activates the `127.0.0.1` binding.

---

## 6. Startup & College Viva Command
```bash
cd /Users/dhruvkaushik/Desktop/Codes/projects/ransomware
./.venv312/bin/python run.py all
```
- **Dashboard:** `http://localhost:8501`
- **FastAPI Swagger Docs:** `http://localhost:8000/docs`
