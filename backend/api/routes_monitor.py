"""
API routes for monitoring controls, status, and real-time risk assessment.
"""

from pathlib import Path
from typing import List
from fastapi import APIRouter, HTTPException
from config.config import settings
from database.database import get_system_status
from backend.api.schemas import (
    DirectoryRequest,
    GenericResponse,
    RiskHistoryItem,
    RiskResponse,
    StatusResponse,
)
from backend.services.system_manager import system_manager

router = APIRouter(prefix="/api", tags=["Monitoring & Risk"])


@router.get("/status", response_model=StatusResponse)
def get_status():
    """Fetch current system status, monitoring state, active model, and risk metrics."""
    status_data = get_system_status()
    de = system_manager.detection_engine
    lstm_status = de.lstm_predictor.get_status()
    fills = lstm_status.get("scope_window_fills", {})
    primary_fill = fills.get("monitored_dir", max(fills.values(), default=0))

    return StatusResponse(
        is_monitoring=bool(system_manager.event_collector.file_monitor.is_running),
        monitored_directory=str(system_manager.monitored_directory),
        current_risk_score=float(status_data["current_risk_score"]),
        current_threat_level=str(status_data["current_threat_level"]),
        total_events_processed=int(status_data["total_events_processed"]),
        detection_window_sec=float(status_data["detection_window_sec"]),
        app_name=settings.app_name,
        version=settings.version,
        active_model=de.active_model,
        lstm_available=bool(lstm_status["available"]),
        rf_available=bool(de.predictor.model is not None),
        window_fill=int(primary_fill),
        sequence_length=int(lstm_status["sequence_length"]),
    )


@router.get("/risk", response_model=RiskResponse)
def get_current_risk():
    """Evaluate and return instantaneous risk score, model metadata, indicators, and recent history."""
    eval_result = system_manager.detection_engine.evaluate_now()
    pred = eval_result["prediction"]
    history_items = [RiskHistoryItem(**item) for item in eval_result.get("history", [])]
    return RiskResponse(
        prediction=pred["prediction"],
        confidence=pred["confidence"],
        risk_score=pred["risk_score"],
        threat_level=pred["threat_level"],
        triggering_indicators=pred["triggering_indicators"],
        features=eval_result["features"],
        window_event_count=eval_result["window_event_count"],
        history=history_items,
        model_name=pred.get("model_name", "random_forest"),
        requested_model=pred.get("requested_model", "ensemble"),
        fallback_used=bool(pred.get("fallback_used", False)),
        window_ready=bool(pred.get("window_ready", True)),
        window_fill=int(pred.get("window_fill", 0)),
        sequence_length=int(pred.get("sequence_length", 20)),
        data_source=pred.get("data_source", "live_monitor"),
        attribution_scope=pred.get("attribution_scope", "monitored_dir"),
        lstm_probability=pred.get("lstm_probability"),
        rf_probability=pred.get("rf_probability"),
    )


@router.get("/risk/history", response_model=List[RiskHistoryItem])
def get_risk_history():
    """Return rolling timeline of risk scores over recent evaluation ticks."""
    history = system_manager.detection_engine.get_risk_history()
    return [RiskHistoryItem(**item) for item in history]


@router.post("/monitor/start", response_model=GenericResponse)
def start_monitoring():
    success = system_manager.start_monitoring()
    return GenericResponse(
        status="success" if success else "already_running",
        message=f"Monitoring started on directory: {system_manager.monitored_directory}"
    )


@router.post("/monitor/stop", response_model=GenericResponse)
def stop_monitoring():
    system_manager.stop_monitoring()
    return GenericResponse(
        status="success",
        message="Monitoring and detection engine stopped successfully."
    )


@router.post("/monitor/directory", response_model=GenericResponse)
def update_directory(req: DirectoryRequest):
    target_path = Path(req.directory_path).resolve()
    try:
        target_path.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid directory path: {e}")

    system_manager.set_monitored_directory(target_path)
    return GenericResponse(
        status="success",
        message=f"Monitored directory changed to {target_path}"
    )
