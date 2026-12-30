# Test & Verification Report

**Environment:** macOS (Apple Silicon `arm64`, macOS 27.2.1), Python `3.12.16` (`.venv312`), TensorFlow `2.19.0`, NumPy `2.1.3`, Pandas `2.2.3`, Scikit-learn `1.6.1`, FastAPI `0.170.4`, Streamlit `1.69.0`, Pytest `9.2.0`.

## 1. Automated Test Suite (`pytest tests -v`)

**Command:** `./.venv312/bin/python -m pytest tests -v`  
**Result:** **26 passed, 0 failed, 0 skipped** (1 unrelated Starlette `httpx`/`httpx2` deprecation warning) in `23.68s`.

| Test Module | Tests | Status | What Was Verified |
|---|---|---|---|
| `tests/test_api.py` | 8 | PASSED | `/api/status`, `/api/risk`, `/api/risk/history`, `/api/events`, `/api/statistics`, monitor start/stop/dir, normal & suspicious demo triggers, simulated quarantine, clear events |
| `tests/test_database.py` | 5 | PASSED | Schema init, event insert/stats, detection insert/JSON indicators, simulated quarantine toggle, demo data purge |
| `tests/test_features.py` | 3 | PASSED | Empty event window, burst/rate/extension calculation (fixed flaky clock boundary), DataFrame column alignment |
| `tests/test_lstm.py` | 6 | PASSED | Artifact loading & 10-feature schema match, 19-step `WARMING_UP` → 20-step `ACTIVE`, scope cap & eviction, benign vs escalating synthetic RW sequences, `NaN`/`Inf` sanitization, legacy SQLite migration preserving rows, `/api/models/*` endpoints & `synthetic_replay` |
| `tests/test_ml.py` | 2 | PASSED | Synthetic dataset generation, RF train/eval/prediction pipeline |
| `tests/test_monitoring.py` | 2 | PASSED | Watchdog `SafeFileSystemEventHandler` normalization (`.locked` suspicious flag), `EventCollector` window & clear |

## 2. Phase 1 Standalone LSTM Validation (`ransomware-lstm/`)

- Baseline ransomware test (`PID 305`, archived model): flagged at `t=19` (`P=0.711`) with 3 Keras `Masking` UserWarnings — confirmed pre-onset mislabeling defect.
- Updated model (`best_model.keras`, no `Masking` layer, shared baseline noise): **zero Keras masking warnings**, **0.00%** early pre-behavior false alarms, **100.0%** pre-encryption detection rate (73/73 held-out ransomware PIDs), **16.40 steps** mean lead time.
- Multi-process held-out prediction suite (`src/predict.py --suite`): 9/10 benign workloads passed (`backup_archive` PID 6 raised 1 realistic false positive at `t=42`); 6/6 ransomware profiles (`rapid_burst`, `staged_recon`, `stealthy_slow`) caught strictly pre-encryption (12–19 steps lead time).

## 3. Database Migration Verification (Real Existing DB)

Restored `data/ransomware_defense.db.backup` and executed `init_db()`:
- Preserved counts: `monitoring_events = 162`, `detections = 10`, `processes = 922`, `system_status = 1`.
- Added columns verified via `PRAGMA table_info`:
  - `detections`: `model_name`, `window_ready`, `data_source`, `severity`
  - `system_status`: `active_model`, `lstm_available`

## 4. Live Server Verification (FastAPI + Streamlit)

Port `8000` (PID `37945`) and port `8501` (PID `37946`) were already occupied by the user's pre-existing server session, so those processes were **not** terminated. End-to-end live verification ran cleanly on ports `8010` (FastAPI) and `8510` (Streamlit):

| Check | Endpoint | HTTP Status | Verified Payload |
|---|---|---|---|
| Swagger UI | `http://127.0.0.1:8010/docs` | `200` | `1,046` bytes |
| Status | `/api/status` | `200` | `active_model="ensemble"`, `lstm_available=true`, `is_monitoring=true` |
| Model Status | `/api/models/status` | `200` | `lstm.available=true`, `random_forest.available=true`, `tf_version="2.19.0"` |
| Metrics | `/api/models/metrics` | `200` | `comparison` present, `6` evaluation plots available |
| Plot Serving | `/api/models/plots/confusion_matrix` | `200` | `33,465` bytes PNG |
| Streamlit SOC | `http://127.0.0.1:8510` | `200` | `2,943` bytes HTML |

## 5. Errors Encountered & Resolved

1. **Python 3.14 incompatibility**: Original `ransomware/venv` used Python 3.14.7, which lacks TensorFlow 2.19.0 wheels. → Created isolated `.venv312` (Python 3.12.16) without altering either existing venv.
2. **Missing `Any` import in `monitoring/demo_generator.py`**: Masked by Python 3.14 deferred annotations (PEP 649); broke collection on Python 3.12. → Changed to `from typing import Any, Dict, List`.
3. **Flaky clock-boundary test in `tests/test_features.py`**: `now = datetime.now().timestamp()` could straddle a 2-second `int(ts // 2.0)` bucket boundary, yielding `2.0` instead of `3.0`. → Replaced with deterministic timestamp `1_700_000_001.8`.
4. **Scikit-learn version mismatch warning**: Existing `ransomware_detector.joblib` was pickled with `scikit-learn 1.9.1`. → Backed up original as `ransomware_detector_sklearn191.joblib.bak` and retrained cleanly with `scikit-learn 1.6.1`.
5. **Pre-onset variance shortcut in Phase 1 synthetic generator**: Baseline & pre-onset ransomware rows had different noise stds, producing `58.33%` early pre-behavior false alarms. → Extracted shared `_sample_baseline_row()`, dropping early pre-behavior FP rate to `0.00%`.
6. **Port 8000 already in use during initial smoke test**: Pre-existing Python PID occupied `:8000`. → Verified the integrated backend + dashboard cleanly on `:8010`/`:8510`, then verified live against user-restarted `:8000`/`:8501`.
7. **Streamlit bound all interfaces (`*:8501`) and wildcard CORS**: Added `--server.address 127.0.0.1` in `run.py` and restricted FastAPI CORS in `backend/main.py` to `http://localhost:8501` and `http://127.0.0.1:8501`.
8. **Harmless Streamlit deprecation notice**: `use_container_width=True` logs a deprecation message on Streamlit `1.69.0` (retained for compatibility with `streamlit>=1.39.0` in `requirements.txt`).

## 6. Final Full Verification Addendum (2026-12-30)

- **8-Profile Synthetic Replay (`POST /api/models/predict-replay`):** 5/5 benign profiles (`backup_archive`, `cloud_sync`, `compiler_build`, `media_export`, `normal_idle`) passed with **0 Bi-LSTM false alerts** (vs. RF false alerts on `backup_archive` [9 steps], `media_export` [2 steps], `compiler_build` [1 step]); 3/3 simulated ransomware profiles (`rapid_burst`, `staged_recon`, `stealthy_slow`) caught **strictly pre-encryption** with lead times of `15`, `17`, and `12` steps (faster than RF on every profile).
- **Causality Audit:** Perturbing `t > 35` to `999.0` produced `0.0` change in `P(t ≤ 35)`.
- **Live Monitoring (All 3 Modes):** Clean `simulate-normal` (after 10s/20s window decay) scored `LOW / NORMAL` in `random_forest` (`1.6`), `lstm` (`14.2`), and `ensemble` (`8.8`); `simulate-suspicious?intensity=25` triggered `100.0 / CRITICAL` across all 3 modes with 12 persisted SQLite alerts.
- **Note on `reset-env` Timing:** Calling `POST /api/demo/reset-env` immediately before `simulate-normal` produces genuine rapid delete/create Watchdog events inside the rolling 10s window; wait ~10–20s after reset before demonstrating normal baseline activity.
- **Streamlit `AppTest`:** All 3 tabs, 2 selectboxes, 10 buttons, 16 metrics, and interactive `stealthy_slow` replay button executed with **`0` exceptions**.
- **Final SQLite Integrity:** `PRAGMA integrity_check = ok`, `162` monitoring_events, `10` detections, `1047` processes, `1` system_status, `0` invalid risk scores, `0` duplicate events.

