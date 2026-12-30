"""
Training & Apples-to-Apples Evaluation Pipeline for the Integrated 10-Feature
macOS-Native Bi-LSTM Pre-Encryption Ransomware Detector (+ comparable RF baseline).

Produces:
  - ml/model/lstm_ransomware_detector.keras
  - ml/model/lstm_best_model.keras
  - ml/model/lstm_scaler.joblib
  - ml/model/lstm_feature_config.json
  - ml/model/rf_temporal_baseline.joblib
  - ml/model/lstm_evaluation_metrics.json
  - ml/model/model_comparison.json
  - ml/model/temporal_replay_samples.npz (held-out benign & RW examples for dashboard Replay Lab)
  - ml/model/plots/*.png (training curves, confusion matrix, ROC, PR, lead time, RF vs LSTM)
"""

import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras import layers, metrics, models, optimizers

from config.config import MODEL_DIR
from ml.feature_engineering import FEATURE_COLUMNS
from ml.temporal_synthetic_data import (
    BEHAVIOR_ONSET_COLUMN,
    ENCRYPTION_ONSET_COLUMN,
    GROUP_COLUMN,
    PHASE_COLUMN,
    TARGET_COLUMN,
    TEMPORAL_DATASET_PATH,
    TIME_COLUMN,
    WORKLOAD_COLUMN,
    save_temporal_dataset,
)

SEQUENCE_LENGTH = 20
STEP_SIZE = 2
TEST_SIZE = 0.2
VAL_SIZE = 0.1
RANDOM_STATE = 42
ALERT_THRESHOLD = 0.5

LSTM_MODEL_PATH = MODEL_DIR / "lstm_ransomware_detector.keras"
LSTM_BEST_MODEL_PATH = MODEL_DIR / "lstm_best_model.keras"
LSTM_SCALER_PATH = MODEL_DIR / "lstm_scaler.joblib"
LSTM_CONFIG_PATH = MODEL_DIR / "lstm_feature_config.json"
LSTM_METRICS_PATH = MODEL_DIR / "lstm_evaluation_metrics.json"
RF_TEMPORAL_PATH = MODEL_DIR / "rf_temporal_baseline.joblib"
MODEL_COMPARISON_PATH = MODEL_DIR / "model_comparison.json"
REPLAY_SAMPLES_PATH = MODEL_DIR / "temporal_replay_samples.npz"
PLOTS_DIR = MODEL_DIR / "plots"


def set_seeds(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_causal_sequences(df: pd.DataFrame, step_size: int = STEP_SIZE) -> Dict[str, np.ndarray]:
    X_list, y_list, pid_list, t_list = [], [], [], []
    phase_list, wl_list, beh_list, enc_list = [], [], [], []

    for pid, grp in df.groupby(GROUP_COLUMN):
        grp = grp.sort_values(TIME_COLUMN).reset_index(drop=True)
        if len(grp) < SEQUENCE_LENGTH:
            continue
        feats = grp[FEATURE_COLUMNS].values.astype(np.float32)
        labels = grp[TARGET_COLUMN].values.astype(np.int32)
        times = grp[TIME_COLUMN].values.astype(np.int32)
        phases = grp[PHASE_COLUMN].values.astype(str)
        wls = grp[WORKLOAD_COLUMN].values.astype(str)
        behs = grp[BEHAVIOR_ONSET_COLUMN].values.astype(np.int32)
        encs = grp[ENCRYPTION_ONSET_COLUMN].values.astype(np.int32)

        for start in range(0, len(grp) - SEQUENCE_LENGTH + 1, step_size):
            end = start + SEQUENCE_LENGTH
            idx = end - 1
            X_list.append(feats[start:end])
            y_list.append(labels[idx])
            pid_list.append(int(pid))
            t_list.append(int(times[idx]))
            phase_list.append(phases[idx])
            wl_list.append(wls[idx])
            beh_list.append(int(behs[idx]))
            enc_list.append(int(encs[idx]))

    return {
        "X": np.stack(X_list).astype(np.float32),
        "y": np.array(y_list, dtype=np.int32),
        "pids": np.array(pid_list, dtype=np.int32),
        "end_times": np.array(t_list, dtype=np.int32),
        "phases": np.array(phase_list, dtype=str),
        "workloads": np.array(wl_list, dtype=str),
        "behavior_onsets": np.array(beh_list, dtype=np.int32),
        "encryption_onsets": np.array(enc_list, dtype=np.int32),
    }


def split_by_process(seq: Dict[str, np.ndarray]):
    proc_df = pd.DataFrame({"pid": seq["pids"], "y": seq["y"], "workload": seq["workloads"]})
    summary = proc_df.groupby("pid").agg(is_rw=("y", "max"), workload=("workload", "first"))
    unique_pids = summary.index.values

    train_val_pids, test_pids = train_test_split(
        unique_pids, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=summary["workload"].values
    )
    tv_summary = summary.loc[train_val_pids]
    train_pids, val_pids = train_test_split(
        train_val_pids, test_size=VAL_SIZE / (1.0 - TEST_SIZE),
        random_state=RANDOM_STATE, stratify=tv_summary["workload"].values
    )

    assert set(train_pids).isdisjoint(val_pids)
    assert set(train_pids).isdisjoint(test_pids)
    assert set(val_pids).isdisjoint(test_pids)

    def _sub(pids):
        m = np.isin(seq["pids"], pids)
        return {k: v[m] for k, v in seq.items()}

    return _sub(train_pids), _sub(val_pids), _sub(test_pids), (train_pids, val_pids, test_pids)


def build_integrated_bilstm(n_features: int = len(FEATURE_COLUMNS), seq_len: int = SEQUENCE_LENGTH):
    """Fixed-length Bi-LSTM without Masking (zero masking warnings, causal window)."""
    inputs = layers.Input(shape=(seq_len, n_features), name="macos_behavior_sequence")
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True), name="bilstm_1")(inputs)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.Dropout(0.3, name="dropout_1")(x)
    x = layers.Bidirectional(layers.LSTM(32, return_sequences=False), name="bilstm_2")(x)
    x = layers.BatchNormalization(name="bn_2")(x)
    x = layers.Dropout(0.3, name="dropout_2")(x)
    x = layers.Dense(24, activation="relu", name="dense_1")(x)
    x = layers.Dropout(0.15, name="dropout_3")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="ransomware_probability")(x)

    model = models.Model(inputs, outputs, name="Integrated_MacOS_BiLSTM_Detector")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            metrics.Precision(name="precision"),
            metrics.Recall(name="recall"),
            metrics.AUC(name="auc"),
        ],
    )
    return model


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = ALERT_THRESHOLD) -> Dict:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "fpr": round(float(fp / max(1, fp + tn)), 4),
        "fnr": round(float(fn / max(1, fn + tp)), 4),
        "confusion_matrix": cm.tolist(),
        "support_benign": int(tn + fp),
        "support_ransomware": int(fn + tp),
    }


def eval_replay(df: pd.DataFrame, test_pids: np.ndarray, lstm_model, scaler: StandardScaler, rf_model) -> Tuple[Dict, Dict, list]:
    df_test = df[df[GROUP_COLUMN].isin(test_pids)].copy()
    X_rows, meta = [], []
    for pid, grp in df_test.groupby(GROUP_COLUMN):
        grp = grp.sort_values(TIME_COLUMN).reset_index(drop=True)
        feats = grp[FEATURE_COLUMNS].values.astype(np.float32)
        beh = int(grp[BEHAVIOR_ONSET_COLUMN].iloc[0])
        enc = int(grp[ENCRYPTION_ONSET_COLUMN].iloc[0])
        wl = str(grp[WORKLOAD_COLUMN].iloc[0])
        is_rw = 1 if beh >= 0 else 0
        times = grp[TIME_COLUMN].values.astype(np.int32)
        phases = grp[PHASE_COLUMN].values.astype(str)
        for end in range(SEQUENCE_LENGTH, len(grp) + 1):
            X_rows.append(feats[end - SEQUENCE_LENGTH:end])
            meta.append((int(pid), int(times[end - 1]), phases[end - 1], wl, is_rw, beh, enc))

    X_all = np.stack(X_rows)
    s = X_all.shape
    X_scaled = scaler.transform(X_all.reshape(-1, s[2])).reshape(s).astype(np.float32)

    t0 = time.perf_counter()
    lstm_probs = lstm_model.predict(X_scaled, batch_size=256, verbose=0).ravel()
    lstm_ms = (time.perf_counter() - t0) * 1000.0 / len(X_all)

    X_last = X_all[:, -1, :]
    t1 = time.perf_counter()
    rf_probs = rf_model.predict_proba(X_last)[:, 1]
    rf_ms = (time.perf_counter() - t1) * 1000.0 / len(X_last)

    def _summarize(probs, infer_ms):
        rdf = pd.DataFrame(meta, columns=["pid", "t", "phase", "workload", "is_rw", "beh", "enc"])
        rdf["prob"] = probs
        rdf["alert"] = (probs >= ALERT_THRESHOLD).astype(int)

        ben = rdf[rdf["is_rw"] == 0]
        ben_wl_fp = ben.groupby(["workload", "pid"])["alert"].max().groupby("workload").mean().to_dict()
        ben_proc_fp = float(ben.groupby("pid")["alert"].max().mean()) if len(ben) else 0.0
        ben_win_fpr = float(ben["alert"].mean()) if len(ben) else 0.0

        rw_pids = rdf[rdf["is_rw"] == 1]["pid"].unique()
        caught_pre, early_fp, latencies, leads = 0, 0, [], []
        for pid in rw_pids:
            p = rdf[rdf["pid"] == pid].sort_values("t")
            beh = int(p["beh"].iloc[0])
            enc = int(p["enc"].iloc[0])
            if len(p[(p["t"] < beh) & (p["alert"] == 1)]) > 0:
                early_fp += 1
            pre_a = p[(p["t"] >= beh) & (p["t"] < enc) & (p["alert"] == 1)]
            if len(pre_a) > 0:
                caught_pre += 1
                first_t = int(pre_a["t"].iloc[0])
                latencies.append(first_t - beh)
                leads.append(enc - first_t)

        pe_df = rdf[rdf["phase"] != "post_encryption"]
        pe_y = (pe_df["phase"] == "recon_suspicious").astype(int).values
        pe_metrics = compute_metrics(pe_y, pe_df["prob"].values)

        return {
            "inference_ms_per_window": round(infer_ms, 4),
            "benign_window_fpr": round(ben_win_fpr, 4),
            "benign_process_ever_alerted_rate": round(ben_proc_fp, 4),
            "benign_fp_rate_by_workload": {k: round(float(v), 4) for k, v in ben_wl_fp.items()},
            "pre_encryption_detection_rate": round(caught_pre / max(1, len(rw_pids)), 4),
            "early_pre_behavior_false_alarm_rate": round(early_fp / max(1, len(rw_pids)), 4),
            "mean_detection_latency_steps": round(float(np.mean(latencies)), 2) if latencies else None,
            "mean_detection_lead_time_steps": round(float(np.mean(leads)), 2) if leads else None,
            "pre_encryption_only_window_metrics": pe_metrics,
        }, leads

    lstm_res, lstm_leads = _summarize(lstm_probs, lstm_ms)
    rf_res, _ = _summarize(rf_probs, rf_ms)
    return lstm_res, rf_res, lstm_leads


def save_plots(history, y_test, lstm_prob, rf_prob, lstm_m, rf_m, lead_times) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Training curves
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    axes = axes.flatten()
    for i, m in enumerate(["loss", "accuracy", "precision", "recall", "auc"]):
        ax = axes[i]
        ax.plot(history.history[m], label="train", lw=2)
        ax.plot(history.history[f"val_{m}"], label="val", lw=2)
        ax.set_title(m.upper())
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        ax.legend()
    axes[-1].axis("off")
    plt.suptitle("Integrated 10-Feature Bi-LSTM Training Curves (macOS Schema)", fontsize=14)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "lstm_training_curves.png", dpi=150)
    plt.close()

    # 2. Confusion matrix
    cm = np.array(lstm_m["confusion_matrix"])
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Benign", "Suspicious/RW"],
                yticklabels=["Benign", "Suspicious/RW"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Bi-LSTM Confusion Matrix (10-Feature Held-Out Test)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "lstm_confusion_matrix.png", dpi=150)
    plt.close()

    # 3. ROC comparison
    fpr_l, tpr_l, _ = roc_curve(y_test, lstm_prob)
    fpr_r, tpr_r, _ = roc_curve(y_test, rf_prob)
    plt.figure(figsize=(6, 4.5))
    plt.plot(fpr_l, tpr_l, lw=2, color="#38bdf8", label=f"Bi-LSTM (AUC = {lstm_m['roc_auc']:.4f})")
    plt.plot(fpr_r, tpr_r, lw=2, color="#f59e0b", linestyle="--", label=f"Random Forest (AUC = {rf_m['roc_auc']:.4f})")
    plt.plot([0, 1], [0, 1], ":", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve: Bi-LSTM vs Random Forest (Same Test PIDs)")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "lstm_roc_curve.png", dpi=150)
    plt.close()

    # 4. PR Curve comparison
    p_l, r_l, _ = precision_recall_curve(y_test, lstm_prob)
    p_r, r_r, _ = precision_recall_curve(y_test, rf_prob)
    plt.figure(figsize=(6, 4.5))
    plt.plot(r_l, p_l, lw=2, color="#10b981", label=f"Bi-LSTM (AP = {lstm_m['pr_auc']:.4f})")
    plt.plot(r_r, p_r, lw=2, color="#f59e0b", linestyle="--", label=f"Random Forest (AP = {rf_m['pr_auc']:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve: Bi-LSTM vs Random Forest")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "lstm_precision_recall_curve.png", dpi=150)
    plt.close()

    # 5. Pre-encryption lead time histogram
    if lead_times:
        plt.figure(figsize=(6.2, 4.2))
        plt.hist(lead_times, bins=15, color="#38bdf8", edgecolor="#0f172a", alpha=0.9)
        plt.axvline(np.mean(lead_times), color="#ef4444", linestyle="--",
                    label=f"Mean lead time = {np.mean(lead_times):.2f} steps")
        plt.xlabel("Lead Time Before Simulated Encryption Onset (steps)")
        plt.ylabel("Held-Out Test Ransomware Processes")
        plt.title("Bi-LSTM Pre-Encryption Detection Lead Time")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "lstm_lead_time.png", dpi=150)
        plt.close()

    # 6. Bar chart comparison RF vs LSTM
    labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"]
    x = np.arange(len(labels))
    w = 0.36
    plt.figure(figsize=(8.2, 4.5))
    plt.bar(x - w / 2, [rf_m[k] for k in keys], width=w, label="Random Forest (Single-Step)", color="#f59e0b")
    plt.bar(x + w / 2, [lstm_m[k] for k in keys], width=w, label="Bi-LSTM (20-Step Window)", color="#38bdf8")
    plt.ylim(0.5, 1.03)
    plt.xticks(x, labels)
    plt.ylabel("Score")
    plt.title("RF vs Bi-LSTM on Identical Held-Out Test Processes (Synthetic 10-Feature)")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "rf_vs_lstm_comparison.png", dpi=150)
    plt.close()


def save_replay_samples(df: pd.DataFrame, test_pids: np.ndarray) -> None:
    """Save one clean held-out sample per workload_type for safe dashboard Replay Lab."""
    df_test = df[df[GROUP_COLUMN].isin(test_pids)]
    selected_pids = []
    wl_names = []
    for wl, grp in df_test.drop_duplicates(GROUP_COLUMN).groupby(WORKLOAD_COLUMN):
        selected_pids.append(int(grp[GROUP_COLUMN].iloc[0]))
        wl_names.append(str(wl))

    sub = df_test[df_test[GROUP_COLUMN].isin(selected_pids)].copy()
    replay_csv = MODEL_DIR / "temporal_replay_samples.csv"
    sub.to_csv(replay_csv, index=False)
    print(f"Saved {len(selected_pids)} held-out replay profiles ({wl_names}) -> {replay_csv}")


def main():
    set_seeds()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not TEMPORAL_DATASET_PATH.exists():
        save_temporal_dataset(TEMPORAL_DATASET_PATH)

    print("1/6 Loading temporal 10-feature macOS-native dataset...")
    df = pd.read_csv(TEMPORAL_DATASET_PATH)
    seq = build_causal_sequences(df, step_size=STEP_SIZE)
    print(f"   Sequences: {seq['X'].shape} | benign={(seq['y']==0).sum()}, rw={(seq['y']==1).sum()}")

    print("2/6 Process-level stratified splitting...")
    train_s, val_s, test_s, (train_pids, val_pids, test_pids) = split_by_process(seq)
    print(f"   PIDs -> train={len(train_pids)}, val={len(val_pids)}, test={len(test_pids)}")

    print("3/6 Fitting StandardScaler on train split only...")
    n_features = len(FEATURE_COLUMNS)
    scaler = StandardScaler()
    scaler.fit(train_s["X"].reshape(-1, n_features))

    def _scale(X):
        s = X.shape
        return scaler.transform(X.reshape(-1, n_features)).reshape(s).astype(np.float32)

    X_train, X_val, X_test = _scale(train_s["X"]), _scale(val_s["X"]), _scale(test_s["X"])
    y_train, y_val, y_test = train_s["y"], val_s["y"], test_s["y"]

    print("4/6 Training integrated Bi-LSTM (no Masking layer)...")
    classes = np.unique(y_train)
    cw_vals = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weights = dict(zip(classes.tolist(), cw_vals.tolist()))

    lstm_model = build_integrated_bilstm(n_features=n_features, seq_len=SEQUENCE_LENGTH)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=7, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(str(LSTM_BEST_MODEL_PATH), monitor="val_auc", mode="max", save_best_only=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=3, min_lr=1e-6),
    ]
    history = lstm_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=40,
        batch_size=64,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )
    lstm_model.save(str(LSTM_MODEL_PATH))
    joblib.dump(scaler, str(LSTM_SCALER_PATH))

    print("5/6 Training comparable single-step Random Forest baseline on SAME train_pids...")
    rf_model = RandomForestClassifier(
        n_estimators=120, max_depth=12, min_samples_split=4, min_samples_leaf=2,
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1,
    )
    rf_model.fit(train_s["X"][:, -1, :], y_train)
    joblib.dump(rf_model, str(RF_TEMPORAL_PATH))

    print("6/6 Running apples-to-apples evaluation & strict pre-encryption replay...")
    lstm_prob = lstm_model.predict(X_test, verbose=0).ravel()
    rf_prob = rf_model.predict_proba(test_s["X"][:, -1, :])[:, 1]

    lstm_win_m = compute_metrics(y_test, lstm_prob)
    rf_win_m = compute_metrics(y_test, rf_prob)
    lstm_replay, rf_replay, lstm_leads = eval_replay(df, test_pids, lstm_model, scaler, rf_model)

    save_plots(history, y_test, lstm_prob, rf_prob, lstm_win_m, rf_win_m, lstm_leads)
    save_replay_samples(df, test_pids)

    feature_config = {
        "model_type": "BidirectionalLSTM",
        "schema_name": "macos_native_10_feature_v1",
        "feature_columns": FEATURE_COLUMNS,
        "n_features": n_features,
        "sequence_length": SEQUENCE_LENGTH,
        "step_size": STEP_SIZE,
        "alert_threshold": ALERT_THRESHOLD,
        "scaling": "StandardScaler (fit on training processes only)",
        "classes": ["NORMAL", "POTENTIAL_RANSOMWARE"],
        "excluded_windows_features": [
            "registry_access_count",
            "api_crypt_calls",
            "api_file_calls",
            "file_read_count",
            "network_connections",
            "process_creation_count",
        ],
        "deferred_features": {
            "avg_write_entropy": "Omitted because safe non-encrypting demos write plaintext and idle windows have undefined entropy."
        },
        "trained_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(LSTM_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(feature_config, f, indent=2)

    lstm_metrics_payload = {
        "dataset_type": "SYNTHETIC_TEMPORAL_MACOS_10_FEATURE",
        "disclaimer": "Synthetic behavioral data for academic prototype validation only; NOT real-world malware detection performance.",
        "model_type": "BidirectionalLSTM",
        "sequence_length": SEQUENCE_LENGTH,
        "n_features": n_features,
        "test_processes": int(len(test_pids)),
        "test_window_metrics": lstm_win_m,
        "pre_encryption_replay_metrics": lstm_replay,
    }
    with open(LSTM_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(lstm_metrics_payload, f, indent=2)

    comparison = {
        "dataset": "temporal_macos_behavioral_dataset.csv (10 features, 720 processes, process-level split)",
        "disclaimer": "Both models trained on identical train_pids and evaluated on identical held-out test_pids. Synthetic data only.",
        "test_processes": int(len(test_pids)),
        "test_windows": int(len(y_test)),
        "random_forest": {
            "input_shape": "1 x 10 (single timestep)",
            "window_metrics": rf_win_m,
            "pre_encryption_replay": rf_replay,
        },
        "lstm": {
            "input_shape": f"{SEQUENCE_LENGTH} x 10 (causal sliding window)",
            "window_metrics": lstm_win_m,
            "pre_encryption_replay": lstm_replay,
        },
    }
    with open(MODEL_COMPARISON_PATH, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    print("\n=== Apples-to-Apples Summary (Synthetic 10-Feature Held-Out Test PIDs) ===")
    print(f"Bi-LSTM -> Acc={lstm_win_m['accuracy']:.4f} F1={lstm_win_m['f1_score']:.4f} "
          f"AUC={lstm_win_m['roc_auc']:.4f} PR-AUC={lstm_win_m['pr_auc']:.4f} "
          f"FPR={lstm_win_m['fpr']:.4f} PreEncDet={lstm_replay['pre_encryption_detection_rate']:.4f} "
          f"MeanLead={lstm_replay['mean_detection_lead_time_steps']}")
    print(f"RF      -> Acc={rf_win_m['accuracy']:.4f} F1={rf_win_m['f1_score']:.4f} "
          f"AUC={rf_win_m['roc_auc']:.4f} PR-AUC={rf_win_m['pr_auc']:.4f} "
          f"FPR={rf_win_m['fpr']:.4f} PreEncDet={rf_replay['pre_encryption_detection_rate']:.4f} "
          f"MeanLead={rf_replay['mean_detection_lead_time_steps']}")
    print(f"Saved comparison -> {MODEL_COMPARISON_PATH}")


if __name__ == "__main__":
    main()
