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


class RiskHistoryItem(BaseModel):
    timestamp: str
    risk_score: float
    threat_level: str
    prediction: str
    event_count: int


class RiskResponse(BaseModel):
    prediction: str
    confidence: float
    risk_score: float
    threat_level: str
    triggering_indicators: List[str]
    features: Dict[str, float]
    window_event_count: int
    history: List[RiskHistoryItem] = []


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


class GenericResponse(BaseModel):
    status: str
    message: str
    data: Optional[Dict[str, Any]] = None
