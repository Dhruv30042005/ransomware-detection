# System Architecture — AI-Assisted Pre-Encryption Ransomware Detection Using Bi-LSTM

## 1. High-Level Architecture Diagram

```mermaid
flowchart LR
    subgraph OS["macOS User Space (Unprivileged)"]
        FS["Monitored Directory\n(data/test_environment/)"]
        PROC["Active Processes\n(psutil telemetry)"]
    end

    subgraph MON["Monitoring & Event Layer"]
        WD["Watchdog FileMonitor\n(created / modified / deleted / moved)"]
        PM["ProcessMonitor\n(CPU, mem, open_files, simulated quarantine)"]
        EC["EventCollector\n(bounded deque=2000 + attribution)"]
    end

    subgraph FEAT["Feature & Inference Layer (Canonical 10-Feature Schema)"]
        FE["BehavioralFeatureExtractor\n(10s rolling window)"]
        RF["RandomForest Baseline\n(1 × 10 single-step)"]
        WIN["Per-Scope Rolling Buffers\n(deque maxlen=20, cap=64)"]
        LSTM["Bi-LSTM Sequence Model\n(20 × 10 causal window, no Masking)"]
        DE["DetectionEngine\n(ensemble / lstm / random_forest)"]
    end

    subgraph PERSIST["Persistence & API Layer"]
        DB[("SQLite (WAL)\nmonitoring_events / detections /\nprocesses / system_status")]
        API["FastAPI Backend\n(:8000 /docs)"]
    end

    subgraph UI["Presentation Layer"]
        DASH["Streamlit SOC Dashboard\n(:8501)\nLive | Evaluation | Replay Lab"]
    end

    FS --> WD --> EC
    PROC --> PM --> EC
    EC --> DB
    EC --> FE
    FE --> RF --> DE
    FE --> WIN --> LSTM --> DE
    DE --> DB
    DE --> API
    DB --> API
    API <--> DASH
```

## 2. Data-Flow Pipeline

1. **Event Collection (Non-Destructive)**: `FileMonitor` (Watchdog) watches only the configured target directory (default: `data/test_environment/`) and emits normalized events (`created`, `modified`, `deleted`, `moved`). `ProcessMonitor` (psutil) polls top process CPU%, memory%, and open file counts safely without elevated privileges.
2. **Process Attribution Honesty**: On unprivileged macOS, FSEvents/Watchdog does not expose the originating PID for every write. Events without a verifiable open file handle are attributed explicitly to `monitored_dir` (`pid=0`, `process_name="user_interaction"`), never spoofed to an arbitrary process.
3. **Feature Extraction (10-Feature macOS-Native Schema)**: `BehavioralFeatureExtractor` computes a fixed-order 10-element feature vector every evaluation tick (`poll_interval = 1.0s`) over the last `window_seconds = 10.0s`:
   - `files_modified_per_min`
   - `files_created_per_min`
   - `files_deleted_per_min`
   - `rename_count`
   - `extension_diversity`
   - `directory_spread`
   - `modification_burst_score`
   - `suspicious_extension_change_count`
   - `process_cpu_usage`
   - `process_memory_usage`
4. **Excluded Windows-Only / Deferred Features**: From the standalone 13-feature synthetic prototype (`ransomware-lstm`), six features are **excluded** from the integrated macOS schema because unprivileged macOS cannot collect them reliably: `registry_access_count`, `api_crypt_calls`, `api_file_calls`, `file_read_count`, `network_connections`, and `process_creation_count`. `avg_write_entropy` is **deferred** because safe non-encrypting demos write plaintext payloads and idle windows have undefined entropy.
5. **Dual-Model Real-Time Inference**:
   - **Random Forest Baseline**: Evaluates each instantaneous `1 × 10` feature vector immediately.
   - **Bi-LSTM Sequence Classifier**: Appends each vector to a bounded per-scope rolling buffer (`deque(maxlen=20)`). During warm-up (`< 20` observations), it returns `status="WARMING_UP"`, `window_ready=False`, `prediction="INSUFFICIENT_DATA"`. Once 20 observations are collected, it scales the `(20, 10)` window with the training-only `StandardScaler` and outputs `P(ransomware)`.
   - **Model Modes**:
     - `ensemble` (default when LSTM is loaded): blends 70% Bi-LSTM + 30% RF once window is ready; uses RF during warm-up with explicit `fallback_used=True` and `model_name="random_forest (lstm_warmup_fallback)"`.
     - `lstm`: strictly Bi-LSTM once window is ready; reports `INSUFFICIENT_DATA` honestly during warm-up.
     - `random_forest`: single-step RF baseline only.
6. **Memory Bounds & Safety**:
   - `EventCollector._buffer`: `deque(maxlen=2000)`
   - `DetectionEngine._risk_history`: `deque(maxlen=120)`
   - `LSTMRansomwarePredictor._windows`: capped at `MAX_TRACKED_SCOPES = 64` with LRU eviction and `STALE_SCOPE_SECONDS = 300.0` cleanup.
   - Quarantine actions only toggle `is_quarantined` in memory and SQLite; no OS process is ever terminated.

## 3. Bi-LSTM Model Architecture (Integrated 10-Feature)

```
Input: (None, 20, 10)   [NO Masking layer — fixed-length causal window]
  -> Bidirectional(LSTM(64, return_sequences=True))   # 128 output units
  -> BatchNormalization()
  -> Dropout(0.30)
  -> Bidirectional(LSTM(32, return_sequences=False))  # 64 output units
  -> BatchNormalization()
  -> Dropout(0.30)
  -> Dense(24, activation='relu')
  -> Dropout(0.15)
  -> Dense(1, activation='sigmoid')                   # P(suspicious / ransomware)
```

- **Why `Masking` was removed**: All windows have fixed length `20` (no zero-padding). Keras 3 emits masking warnings on `Bidirectional(LSTM)`, and zero-centered `StandardScaler` features legitimately equal `0.0` at the training mean.
- **Why `Bidirectional` is causal here**: At time `t`, the window contains only already-observed historical snapshots `[t-19 .. t]`. Reading backward across past observations does not leak future timesteps beyond `t`.

## 4. Database Schema & Safe Migrations

SQLite (WAL mode) at `data/ransomware_defense.db`:
- `monitoring_events`: file events (`timestamp`, `event_type`, `file_path`, `file_extension`, `process_name`, `pid`, `is_suspicious`, `details`)
- `detections`: alerts with idempotently migrated columns (`model_name`, `window_ready`, `data_source`, `severity`) preserving all legacy rows
- `processes`: tracked process telemetry and simulated quarantine flag
- `system_status`: singleton row with migrated columns (`active_model`, `lstm_available`)

## 5. REST API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/status` | Monitoring state, active model, LSTM availability, window fill |
| `GET` | `/api/risk` | Live risk score, prediction, model metadata, features, history |
| `GET` | `/api/risk/history` | Rolling risk & dual-model probability timeline |
| `POST` | `/api/monitor/start` | Start Watchdog, psutil worker, and DetectionEngine |
| `POST` | `/api/monitor/stop` | Stop monitoring services cleanly |
| `POST` | `/api/monitor/directory` | Change monitored directory |
| `GET` | `/api/events` | Paginated file events |
| `GET` | `/api/detections` | Alert history with `model_name`, `severity`, `data_source` |
| `GET` | `/api/processes` | Monitored processes and simulated quarantine state |
| `POST` | `/api/processes/{pid}/quarantine` | Toggle safe simulated quarantine |
| `GET` | `/api/statistics` | Event counts by type, extension, and detections by model |
| `POST` | `/api/events/clear` | Clear demo events, detections, and rolling LSTM windows |
| `GET` | `/api/models/status` | Detailed RF and Bi-LSTM runtime status & feature schemas |
| `POST` | `/api/models/select` | Switch mode (`ensemble`, `lstm`, `random_forest`) |
| `GET` | `/api/models/metrics` | Offline evaluation & RF vs Bi-LSTM comparison JSON |
| `GET` | `/api/models/plots/{plot_name}` | Serve generated evaluation PNG plots |
| `GET` | `/api/models/replay-profiles` | List held-out synthetic Replay Lab profiles |
| `POST` | `/api/models/predict-replay` | Read-only causal step-by-step replay (`synthetic_replay`) |
| `POST` | `/api/demo/simulate-normal` | Safe benign activity inside `data/test_environment/` |
| `POST` | `/api/demo/simulate-suspicious` | Safe burst writes & `.locked`/`.crypto` renames inside test env |
| `POST` | `/api/demo/reset-env` | Restore baseline mock files in `data/test_environment/` |

## 6. Known Limitations

- **Synthetic Training Data**: Both Phase 1 (13-feature) and Phase 2 (10-feature) models are trained and evaluated on synthetic behavioral datasets. Results validate the pipeline architecture, not real-world ransomware detection accuracy.
- **Unprivileged macOS Attribution**: Reliable per-PID file-write attribution requires macOS EndpointSecurity (entitlement/privileged API). Unattributed events aggregate under `monitored_dir`.
- **No Write-Entropy Telemetry in Unified Schema**: Safe non-encrypting demos produce plaintext writes, so Shannon entropy is deferred.
- **Single-Host Prototype**: Local SQLite persistence and single-node FastAPI/Streamlit serving.
