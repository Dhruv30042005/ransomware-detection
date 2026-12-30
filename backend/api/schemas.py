"""
Pydantic schemas for request and response models.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class StatusResponse(BaseModel):
    is_monitoring: bool
    monitored_directory: str
    current_risk_score: float
    current_threat_level: str
    total_events_processed: int
    detection_window_sec: float
    app_name: str
    version: str
    active_model: str = "ensemble"
    lstm_available: bool = False
    rf_available: bool = True
    window_fill: int = 0
    sequence_length: int = 20


class RiskHistoryItem(BaseModel):
    timestamp: str
    risk_score: float
    threat_level: str
    prediction: str
    event_count: int
    model_name: str = "random_forest"
    lstm_probability: Optional[float] = None
    rf_probability: Optional[float] = None
    window_ready: bool = True


class RiskResponse(BaseModel):
    prediction: str
    confidence: float
    risk_score: float
    threat_level: str
    triggering_indicators: List[str]
    features: Dict[str, float]
    window_event_count: int
    history: List[RiskHistoryItem] = []
    model_name: str = "random_forest"
    requested_model: str = "ensemble"
    fallback_used: bool = False
    window_ready: bool = True
    window_fill: int = 0
    sequence_length: int = 20
    data_source: str = "live_monitor"
    attribution_scope: str = "monitored_dir"
    lstm_probability: Optional[float] = None
    rf_probability: Optional[float] = None


class ModelSelectRequest(BaseModel):
    model: str = Field(..., description="One of: 'ensemble', 'lstm', 'random_forest'")


class ReplayRequest(BaseModel):
    profile: str = Field(..., description="Held-out synthetic profile name, e.g. 'backup_archive' or 'stealthy_slow'")


class DirectoryRequest(BaseModel):
    directory_path: str = Field(..., description="Absolute or relative path to target directory to monitor")


class QuarantineRequest(BaseModel):
    quarantine: bool = Field(default=True, description="True to simulate quarantine, False to release")


class EventItem(BaseModel):
    id: int
    timestamp: str
    event_type: str
    file_path: str
    file_extension: Optional[str] = None
    process_name: str
    pid: int
    is_suspicious: bool
    details: Optional[str] = None


class DetectionItem(BaseModel):
    id: int
    timestamp: str
    risk_score: float
    threat_level: str
    prediction: str
    confidence: float
    triggering_indicators: List[str]
    affected_files_count: int
    associated_process: str
    associated_pid: int
    mitigation_action: str
    model_name: str = "random_forest"
    window_ready: bool = True
    data_source: str = "live_monitor"
    severity: str = "LOW"


class ProcessItem(BaseModel):
    pid: int
    process_name: str
    cpu_percent: float
    memory_percent: float
    open_files_count: int
    is_quarantined: bool


class StatisticsResponse(BaseModel):
    total_events: int
    suspicious_events: int
    by_type: Dict[str, int]
    by_extension: Dict[str, int]
    detections_by_model: Dict[str, int] = {}


class GenericResponse(BaseModel):
    status: str
    message: str
    data: Optional[Dict[str, Any]] = None
