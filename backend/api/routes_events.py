"""
API routes for querying events, detections, statistics, and process quarantine actions.
"""

from typing import List, Optional
from fastapi import APIRouter, HTTPException, Path as FastPath, Query
from database.database import (
    clear_demo_data,
    get_event_statistics,
    get_recent_detections,
    get_recent_events,
)
from backend.api.schemas import (
    DetectionItem,
    EventItem,
    GenericResponse,
    ProcessItem,
    QuarantineRequest,
    StatisticsResponse,
)
from backend.services.system_manager import system_manager

router = APIRouter(prefix="/api", tags=["Events & Telemetry"])


@router.get("/events", response_model=List[EventItem])
def list_events(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    suspicious_only: bool = Query(False),
    event_type: Optional[str] = Query(None)
):
    """Fetch paginated monitoring events with optional filters."""
    events = get_recent_events(
        limit=limit,
        offset=offset,
        suspicious_only=suspicious_only,
        event_type=event_type
    )
    return [EventItem(**ev) for ev in events]


@router.get("/detections", response_model=List[DetectionItem])
def list_detections(limit: int = Query(50, ge=1, le=200)):
    """Fetch recent pre-encryption ransomware detection incidents."""
    detections = get_recent_detections(limit=limit)
    return [DetectionItem(**d) for d in detections]


@router.get("/processes", response_model=List[ProcessItem])
def list_processes():
    """List tracked processes and their simulated containment status."""
    procs = system_manager.process_service.list_processes()
    return [
        ProcessItem(
            pid=p["pid"],
            process_name=p["process_name"],
            cpu_percent=float(p.get("cpu_percent", 0.0)),
            memory_percent=float(p.get("memory_percent", 0.0)),
            open_files_count=int(p.get("open_files_count", 0)),
            is_quarantined=bool(p.get("is_quarantined", False))
        )
        for p in procs
    ]


@router.post("/processes/{pid}/quarantine", response_model=GenericResponse)
def quarantine_process(
    pid: int = FastPath(..., description="Process ID to apply simulated quarantine"),
    req: QuarantineRequest = QuarantineRequest(quarantine=True)
):
    """
    Execute SAFE simulated quarantine.
    Updates security record without terminating arbitrary system services.
    """
    result = system_manager.process_service.quarantine_process(pid=pid, quarantine=req.quarantine)
    return GenericResponse(
        status="success",
        message=result["message"],
        data={"pid": pid, "is_quarantined": req.quarantine}
    )


@router.get("/statistics", response_model=StatisticsResponse)
def get_statistics():
    """Aggregated event metrics and frequency distributions."""
    stats = get_event_statistics()
    return StatisticsResponse(**stats)


@router.post("/events/clear", response_model=GenericResponse)
def clear_events():
    """Reset demo events, detections, rolling LSTM windows, and risk gauge."""
    clear_demo_data()
    system_manager.event_collector.clear()
    system_manager.detection_engine.reset_state()
    return GenericResponse(
        status="success",
        message="Demo events, detection logs, and rolling windows have been reset."
    )
