# Implementation Plan (Completed)

## Phase 1: Complete Standalone LSTM Validation (`ransomware-lstm/`)
1. Archive original baseline models, data, scaler, and evaluation outputs to `baseline_archive/`.
2. Run remaining synthetic ransomware prediction test (`PID 305`) on baseline and inspect warnings.
3. Diagnose baseline flaws: pre-onset mislabeling, Keras 3 `Masking` warnings, trivial benign separability, missing onset annotations, missing JSON metrics.
4. Upgrade generator with 3-phase onset annotations (`benign`, `recon_suspicious`, `post_encryption`), difficult benign workloads, and shared baseline noise generator (eliminating pre-onset variance shortcut).
5. Remove unnecessary `Masking` layer from fixed-length Bi-LSTM model.
6. Update preprocessing to preserve process-level disjoint splitting, train-only `StandardScaler`, and onset/workload metadata.
7. Retrain, evaluate (including strict pre-encryption replay, latency, lead time, FPR by workload), and run held-out multi-process prediction suite.

## Phase 2: Integrate Bi-LSTM into Existing Project (`ransomware/`)
1. Create git branch `feat/lstm-integration` and database backup `data/ransomware_defense.db.backup`.
2. Create isolated Python 3.12 virtual environment `.venv312` with TensorFlow 2.19.0, NumPy 2.1.3, Pandas 2.2.3, Scikit-learn 1.6.1, FastAPI, Streamlit, Watchdog, Psutil, Plotly, Pytest — leaving both existing venvs untouched.
3. Standardize canonical 10-feature macOS-native schema shared across RF, Bi-LSTM, and live Watchdog/psutil extraction.
4. Generate temporal 10-feature onset-annotated dataset (`ml/temporal_synthetic_data.py`), train Bi-LSTM + comparable single-step RF baseline on identical process splits (`ml/train_lstm.py`), and re-serialize legacy RF baseline cleanly for sklearn 1.6.1.
5. Implement `ml/lstm_predictor.py` (single load, bounded rolling windows, honest warm-up, NaN/Inf sanitization, stale eviction, thread-safe inference).
6. Apply idempotent SQLite schema migrations (`model_name`, `window_ready`, `data_source`, `severity`, `active_model`, `lstm_available`).
7. Extend `DetectionEngine` and FastAPI backend with `/api/models/status`, `/api/models/select`, `/api/models/metrics`, `/api/models/plots/{plot_name}`, `/api/models/replay-profiles`, and `/api/models/predict-replay`.
8. Upgrade Streamlit SOC dashboard into 3 tabs (`Live SOC Monitor`, `Model Evaluation & Comparison`, `Synthetic Replay Lab`) with clear data-source badges.
9. Update `run.py` to auto-select `.venv312` and support `python run.py train-lstm` and `python run.py all`.
10. Write automated tests (`tests/test_lstm.py`), run full `pytest`, verify live FastAPI (`:8000/docs`) and Streamlit (`:8501`), and complete all documentation.
