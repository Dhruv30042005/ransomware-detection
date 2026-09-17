"""
Unit tests for SQLite database operations.
"""

from pathlib import Path
import pytest
from database.database import (
    clear_demo_data,
    get_event_statistics,
    get_monitored_processes,
    get_recent_detections,
    get_recent_events,
    get_system_status,
    init_db,
    insert_detection,
    insert_event,
    set_process_quarantine,
    update_system_status,
    upsert_process,
)


@pytest.fixture
def temp_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "test_ransomware.db"
    init_db(db_file)
    return db_file


def test_database_init(temp_db: Path):
    """Verify tables exist and system status row is initialized."""
    status = get_system_status(temp_db)
    assert status is not None
    assert status["id"] == 1
    assert status["is_monitoring"] == 0
    assert status["current_threat_level"] == "LOW"


def test_insert_and_get_events(temp_db: Path):
    """Test event insertion and retrieval."""
    ev_id1 = insert_event(
        event_type="created",
        file_path="/tmp/test1.docx",
        file_extension=".docx",
        db_path=temp_db
    )
    ev_id2 = insert_event(
        event_type="modified",
        file_path="/tmp/test2.locked",
        file_extension=".locked",
        is_suspicious=True,
        db_path=temp_db
    )

    events = get_recent_events(limit=10, db_path=temp_db)
    assert len(events) == 2
    assert events[0]["id"] == ev_id2
    assert events[0]["is_suspicious"] == 1

    stats = get_event_statistics(temp_db)
    assert stats["total_events"] == 2
    assert stats["suspicious_events"] == 1
    assert stats["by_type"]["created"] == 1
    assert stats["by_type"]["modified"] == 1


def test_insert_and_get_detections(temp_db: Path):
    """Test threat detection logging and retrieval."""
    det_id = insert_detection(
        risk_score=85.5,
        threat_level="CRITICAL",
        prediction="POTENTIAL_RANSOMWARE",
        confidence=0.96,
        triggering_indicators=["Rapid file burst", "Renamed with .locked extension"],
        affected_files_count=18,
        associated_process="python.exe",
        associated_pid=4321,
        mitigation_action="SIMULATED_QUARANTINE",
        db_path=temp_db
    )

    detections = get_recent_detections(limit=5, db_path=temp_db)
    assert len(detections) == 1
    d = detections[0]
    assert d["id"] == det_id
    assert d["risk_score"] == 85.5
    assert d["threat_level"] == "CRITICAL"
    assert "Rapid file burst" in d["triggering_indicators"]


def test_process_quarantine_simulation(temp_db: Path):
    """Test safe process tracking and simulated quarantine toggle."""
    upsert_process(
        pid=9999,
        process_name="test_worker.exe",
        cpu_percent=12.5,
        memory_percent=5.0,
        open_files_count=3,
        db_path=temp_db
    )

    procs = get_monitored_processes(temp_db)
    assert any(p["pid"] == 9999 for p in procs)

    # Apply simulated quarantine
    success = set_process_quarantine(9999, True, temp_db)
    assert success is True

    procs_after = get_monitored_processes(temp_db)
    target = next(p for p in procs_after if p["pid"] == 9999)
    assert target["is_quarantined"] == 1


def test_clear_demo_data(temp_db: Path):
    """Test database purge for clean testing sessions."""
    insert_event("created", "/tmp/a.txt", db_path=temp_db)
    insert_detection(90.0, "CRITICAL", "POTENTIAL_RANSOMWARE", 0.9, ["Burst"], db_path=temp_db)

    clear_demo_data(temp_db)

    assert len(get_recent_events(db_path=temp_db)) == 0
    assert len(get_recent_detections(db_path=temp_db)) == 0
    status = get_system_status(temp_db)
    assert status["current_risk_score"] == 0.0
    assert status["total_events_processed"] == 0
