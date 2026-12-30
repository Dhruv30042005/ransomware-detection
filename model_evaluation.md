# Model Evaluation Report — Bi-LSTM vs Random Forest

> **Academic Disclaimer:** All metrics reported in this document were produced on **synthetic behavioral datasets** with strict process-level train/validation/test splitting. They demonstrate architectural correctness and relative temporal modeling advantages, and must **NOT** be represented as real-world ransomware detection performance.

## 1. Phase 1 — Standalone 13-Feature Bi-LSTM (`ransomware-lstm/`)

### Improvements Made Over Archived Baseline
The original baseline artifacts are preserved untouched at `ransomware-lstm/baseline_archive/`.

| Issue in Baseline | Root Cause | Resolution |
|---|---|---|
| Premature alert at `t=19` on PID 305 | `_simulate_ransomware_process` labeled `t < behavior_onset` as `1` | Explicit 3-phase annotations (`benign`, `recon_suspicious`, `post_encryption`); `label=0` for `t < behavior_onset` |
| Keras 3 masking warnings | `layers.Masking(mask_value=0.0)` fed into `Bidirectional(LSTM)` on fixed-length unpadded windows | Removed `Masking` layer (zero warnings; avoids masking scaled mean `0.0`) |
| Pre-onset noise-variance shortcut (`58.33%` early FP) | Benign & pre-onset ransomware rows used different noise std formulas | Unified `_sample_baseline_row()` shared identically by benign processes and ransomware `t < behavior_onset` (`0.00%` early FP) |
| Trivial class separation | Benign processes were flat low noise | Added 5 benign workloads (`normal_idle`, `compiler_build`, `backup_archive`, `media_export`, `cloud_sync`) and 3 ransomware profiles (`rapid_burst`, `staged_recon`, `stealthy_slow`) |
| Incomplete metrics | Only printed classification report & plots | Saved machine-readable `outputs/evaluation_metrics.json`, lead-time histogram, FPR by workload, latency, and PR-AUC |

### Phase 1 Dataset Summary (13-Feature Synthetic)
- **Total rows:** 57,600 (720 processes × 80 timesteps; 360 benign, 360 ransomware)
- **Sequence windows:** 22,320 causal windows `(20, 13)`, stride `2`
- **Process-level split:** 504 train / 72 validation / 144 held-out test processes (disjoint PIDs)
- **Scaling:** `StandardScaler` fitted exclusively on training split
- **Model parameters:** 181,313 total (180,737 trainable)

### Phase 1 Held-Out Results (`outputs/evaluation_metrics.json`)
- **All test windows (4,464 windows):**
  - Accuracy: **99.55%** | Precision: **99.90%** | Recall: **99.11%** | F1: **99.50%**
  - ROC-AUC: **0.9993** | PR-AUC: **0.9993** | FPR: **0.0008** | FNR: **0.0089**
  - Confusion matrix: `[[2448, 2], [18, 1996]]`
- **Strict pre-encryption-only replay (excluding `post_encryption`, stride=1):**
  - Accuracy: **99.42%** | Precision: **99.67%** | Recall: **97.47%** | F1: **98.56%**
  - ROC-AUC: **0.9978** | PR-AUC: **0.9955** | FPR: **0.0008** | FNR: **0.0253**
  - Pre-encryption detection rate: **100.0%** (73/73 test ransomware processes)
  - Early pre-behavior false alarm rate: **0.00%** (down from 58.33% prior to shortcut fix)
  - Mean detection latency: **0.40 steps** after `behavior_onset` (median `0.0`)
  - Mean detection lead time: **16.40 steps** before `encryption_onset` (median `17.0`)
  - Benign window FPR: **0.0009** | Benign process ever-alerted rate: **5.63%** (`backup_archive`: 6.67%, `cloud_sync`: 16.67%, `media_export`: 9.09%, `compiler_build`: 0.00%, `normal_idle`: 0.00%)
  - Batch inference time: **0.0372 ms/window**

### Held-Out Prediction Suite Highlights
- Passed all 10 held-out benign examples except 1 difficult `backup_archive` burst (PID 6, `MaxP=0.758` at `t=42`), honestly reflecting workload overlap.
- Caught all 6 held-out ransomware examples (`rapid_burst`, `staged_recon`, `stealthy_slow`) strictly before `encryption_onset` with 12–19 steps of lead time.

---

## 2. Phase 2 — Integrated 10-Feature macOS-Native Model Comparison (`ransomware/`)

Both models were trained on the **exact same 504 `train_pids`** and evaluated on the **exact same 144 held-out `test_pids`** (4,464 sliding windows, stride `2`) using the canonical 10-feature macOS-native schema (`data/raw/temporal_macos_behavioral_dataset.csv`). Early `recon_suspicious` timesteps intentionally allow `suspicious_extension_change_count == 0` so models must learn temporal escalation rather than a single-feature rule.

### Apples-to-Apples Window-Level Metrics (`ml/model/model_comparison.json`)

| Metric | Random Forest (1 × 10) | Bi-LSTM (20 × 10) | Delta (Bi-LSTM vs RF) |
|---|---|---|---|
| Accuracy | 0.9774 | **0.9906** | +0.0132 |
| Precision | 0.9773 | **1.0000** | +0.0227 |
| Recall | 0.9719 | **0.9789** | +0.0070 |
| F1-Score | 0.9746 | **0.9893** | +0.0147 |
| ROC-AUC | 0.9974 | **0.9980** | +0.0006 |
| PR-AUC (Average Precision) | 0.9970 | **0.9982** | +0.0012 |
| False Positive Rate (FPR) | 0.0182 | **0.0000** | −0.0182 |
| False Negative Rate (FNR) | 0.0281 | **0.0211** | −0.0070 |
| Confusion Matrix | `[[2428, 45], [56, 1935]]` | `[[2473, 0], [42, 1949]]` | — |

### Strict Pre-Encryption Replay Metrics (Stride = 1, Excluding `post_encryption`)

| Metric | Random Forest (1 × 10) | Bi-LSTM (20 × 10) |
|---|---|---|
| Pre-Encryption Window Accuracy | 0.9666 | **0.9865** |
| Pre-Encryption Window Precision | 0.9218 | **0.9963** |
| Pre-Encryption Window Recall | 0.9035 | **0.9337** |
| Pre-Encryption Window F1 | 0.9126 | **0.9640** |
| Pre-Encryption Window ROC-AUC | 0.9915 | **0.9944** |
| Pre-Encryption Window PR-AUC | 0.9695 | **0.9880** |
| Pre-Encryption Window FPR | 0.0184 | **0.0008** |
| Benign Process Ever-Alerted Rate | **0.4861 (48.6%)** | **0.0556 (5.6%)** |
| Pre-Encryption Detection Rate | 1.0000 | 1.0000 |
| Early Pre-Behavior False Alarm Rate | 0.0000 | 0.0000 |
| Mean Detection Latency (steps after onset) | 0.36 | 1.01 |
| Mean Detection Lead Time (steps before enc) | 15.79 | 15.14 |
| Batch Inference Latency (ms / window) | 0.0026 | 0.0224 |

### False Positive Rate by Benign Workload (Ever-Alerted Per Process)

| Benign Workload | Random Forest (Single-Step) | Bi-LSTM (20-Step Window) |
|---|---|---|
| `backup_archive` | 92.86% | **7.14%** |
| `cloud_sync` | 90.91% | **0.00%** |
| `compiler_build` | 26.67% | **0.00%** |
| `media_export` | 50.00% | **0.00%** |
| `normal_idle` | 10.00% | 15.00% |

**Key Takeaway:** On bursty, realistic benign workloads (`backup_archive`, `cloud_sync`, `compiler_build`, `media_export`), the single-step Random Forest fires false alerts on **48.6%** of processes due to transient spikes, whereas the 20-step Bi-LSTM cuts process-level false alarms by nearly **9×** down to **5.6%** while retaining **100%** pre-encryption detection with **15.14 steps** of lead time.

### Generated Plot Artifacts
- `ml/model/plots/lstm_training_curves.png`
- `ml/model/plots/lstm_confusion_matrix.png`
- `ml/model/plots/lstm_roc_curve.png`
- `ml/model/plots/lstm_precision_recall_curve.png`
- `ml/model/plots/lstm_lead_time.png`
- `ml/model/plots/rf_vs_lstm_comparison.png`

## 3. Public Dataset Compatibility Assessment
- **UGRansome2020**: Primarily network/NetFlow-level ransomware features (protocol, flags, BTC/USD, seed/extended addresses), lacking per-process file-system burst telemetry required for local Watchdog/macOS inference.
- **CICAndMal2020 / CIC-Ransomware**: Android/Windows API & sandbox traces (`registry`, `CryptEncrypt`, Dalvik/network flows); incompatible with unprivileged macOS file-event monitoring without dropping most columns.
- **Conclusion**: No public non-executable dataset matches the live 10-feature macOS Watchdog schema directly. No fabricated real-world benchmark claims are made; collecting benign real macOS baseline telemetry + safe lab benchmark traces is documented as future work.
