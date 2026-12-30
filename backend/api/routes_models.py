"""
API routes for model status, selection, evaluation metrics, plots, and safe synthetic replay.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from config.config import MODEL_DIR
from backend.api.schemas import GenericResponse, ModelSelectRequest, ReplayRequest
from backend.services.system_manager import system_manager
from ml.feature_engineering import FEATURE_COLUMNS

router = APIRouter(prefix="/api/models", tags=["ML Models & Evaluation"])

PLOTS_DIR = MODEL_DIR / "plots"
ALLOWED_PLOTS = {
    "training_curves": "lstm_training_curves.png",
    "confusion_matrix": "lstm_confusion_matrix.png",
    "roc_curve": "lstm_roc_curve.png",
    "precision_recall_curve": "lstm_precision_recall_curve.png",
    "lead_time": "lstm_lead_time.png",
    "rf_vs_lstm_comparison": "rf_vs_lstm_comparison.png",
}
REPLAY_CSV_PATH = MODEL_DIR / "temporal_replay_samples.csv"
COMPARISON_JSON_PATH = MODEL_DIR / "model_comparison.json"
LSTM_METRICS_PATH = MODEL_DIR / "lstm_evaluation_metrics.json"


@router.get("/status")
def get_models_status() -> Dict[str, Any]:
    """Return runtime status for both Bi-LSTM and Random Forest classifiers."""
    de = system_manager.detection_engine
    lstm_status = de.lstm_predictor.get_status()
    return {
        "active_model": de.active_model,
        "python_version": sys.version.split()[0],
        "random_forest": {
            "available": de.predictor.model is not None,
            "model_name": "random_forest",
            "model_path": de.predictor.model_path.name,
            "feature_columns": list(de.predictor.feature_columns),
            "n_features": len(de.predictor.feature_columns),
        },
        "lstm": lstm_status,
        "available_modes": ["ensemble", "lstm", "random_forest"],
    }


@router.post("/select", response_model=GenericResponse)
def select_active_model(req: ModelSelectRequest):
    """Switch active inference mode ('ensemble', 'lstm', or 'random_forest')."""
    try:
        res = system_manager.detection_engine.set_active_model(req.model)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return GenericResponse(
        status="success",
        message=f"Active model switched to {res['active_model']}.",
        data=res,
    )


@router.get("/metrics")
def get_model_metrics() -> Dict[str, Any]:
    """Return offline evaluation metrics and apples-to-apples RF vs Bi-LSTM comparison."""
    payload: Dict[str, Any] = {
        "data_source": "offline_evaluation",
        "disclaimer": "All metrics reflect synthetic behavioral datasets for academic validation only — NOT real-world malware detection performance.",
        "comparison": None,
        "lstm_metrics": None,
        "available_plots": [k for k, fn in ALLOWED_PLOTS.items() if (PLOTS_DIR / fn).exists()],
    }
    if COMPARISON_JSON_PATH.exists():
        with open(COMPARISON_JSON_PATH, "r", encoding="utf-8") as f:
            payload["comparison"] = json.load(f)
    if LSTM_METRICS_PATH.exists():
        with open(LSTM_METRICS_PATH, "r", encoding="utf-8") as f:
            payload["lstm_metrics"] = json.load(f)
    return payload


@router.get("/plots/{plot_name}")
def get_model_plot(plot_name: str):
    """Serve generated PNG evaluation plots safely."""
    filename = ALLOWED_PLOTS.get(plot_name)
    if not filename:
        raise HTTPException(status_code=404, detail=f"Unknown plot '{plot_name}'. Allowed: {sorted(ALLOWED_PLOTS)}")
    path = PLOTS_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Plot file not generated yet: {filename}")
    return FileResponse(path, media_type="image/png")


@router.get("/replay-profiles")
def list_replay_profiles() -> Dict[str, Any]:
    """List held-out synthetic profiles available for safe Replay Lab evaluation."""
    if not REPLAY_CSV_PATH.exists():
        return {"profiles": [], "available": False}
    df = pd.read_csv(REPLAY_CSV_PATH)
    profiles = []
    for wl, grp in df.drop_duplicates("process_id").groupby("workload_type"):
        beh = int(grp["behavior_onset"].iloc[0])
        enc = int(grp["encryption_onset"].iloc[0])
        profiles.append({
            "profile": str(wl),
            "process_id": int(grp["process_id"].iloc[0]),
            "category": "ransomware_simulated" if beh >= 0 else "benign_simulated",
            "behavior_onset": beh,
            "encryption_onset": enc,
        })
    return {"available": True, "profiles": profiles}


@router.post("/predict-replay")
def run_synthetic_replay(req: ReplayRequest) -> Dict[str, Any]:
    """
    Safely replay a held-out synthetic behavioral sequence through Bi-LSTM and RF.
    Strictly read-only & tagged `data_source='synthetic_replay'`; touches NO real files.
    """
    if not REPLAY_CSV_PATH.exists():
        raise HTTPException(status_code=404, detail="Replay samples not found. Run `python run.py train-lstm` first.")

    df = pd.read_csv(REPLAY_CSV_PATH)
    sub = df[df["workload_type"] == req.profile].sort_values("timestamp").reset_index(drop=True)
    if sub.empty:
        available = sorted(df["workload_type"].unique().tolist())
        raise HTTPException(status_code=404, detail=f"Profile '{req.profile}' not found. Available: {available}")

    de = system_manager.detection_engine
    lstm_pred = de.lstm_predictor
    rf_pred = de.predictor
    seq_len = lstm_pred.sequence_length

    feats = sub[FEATURE_COLUMNS].values.astype(np.float32)
    beh_onset = int(sub["behavior_onset"].iloc[0])
    enc_onset = int(sub["encryption_onset"].iloc[0])
    pid = int(sub["process_id"].iloc[0])

    timeline: List[Dict[str, Any]] = []
    first_alert_lstm = None
    for end in range(seq_len, len(sub) + 1):
        t = int(sub["timestamp"].iloc[end - 1])
        phase = str(sub["phase"].iloc[end - 1])
        row_dict = {col: float(feats[end - 1, idx]) for idx, col in enumerate(FEATURE_COLUMNS)}

        rf_res = rf_pred.predict_features(row_dict)
        rf_prob = float(rf_res["confidence"]) if rf_res["prediction"] == "POTENTIAL_RANSOMWARE" else (1.0 - float(rf_res["confidence"]))

        lstm_prob = None
        if lstm_pred.is_available:
            lres = lstm_pred.predict_sequence(feats[end - seq_len:end], latest_features=row_dict)
            lstm_prob = lres.get("probability_ransomware")
            if lstm_prob is not None and lstm_prob >= lstm_pred.alert_threshold and first_alert_lstm is None:
                if beh_onset < 0 or t >= beh_onset:
                    first_alert_lstm = t

        timeline.append({
            "t": t,
            "phase": phase,
            "lstm_probability": round(float(lstm_prob), 4) if lstm_prob is not None else None,
            "rf_probability": round(float(rf_prob), 4),
            "label": int(sub["label"].iloc[end - 1]),
        })

    lead_time = (enc_onset - first_alert_lstm) if (first_alert_lstm is not None and enc_onset >= 0) else None
    return {
        "data_source": "synthetic_replay",
        "profile": req.profile,
        "process_id": pid,
        "behavior_onset": beh_onset,
        "encryption_onset": enc_onset,
        "lstm_available": lstm_pred.is_available,
        "first_alert_t": first_alert_lstm,
        "lead_time_steps": lead_time,
        "timeline": timeline,
    }
