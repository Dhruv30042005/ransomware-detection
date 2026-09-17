"""
Integration tests for FastAPI REST endpoints using TestClient.
"""

from pathlib import Path
from fastapi.testclient import TestClient
import pytest
from backend.main import app
from database.database import init_db


@pytest.fixture(scope="module")
def client():
    """Initializes TestClient context."""
    init_db()
    with TestClient(app) as test_client:
        yield test_client


def test_api_status(client: TestClient):
    """Verify /api/status endpoint response contract."""
    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert "is_monitoring" in data
    assert "current_risk_score" in data
    assert "current_threat_level" in data
    assert "monitored_directory" in data


def test_api_risk(client: TestClient):
    """Verify /api/risk endpoint real-time evaluation."""
    response = client.get("/api/risk")
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] in ("NORMAL", "POTENTIAL_RANSOMWARE")
    assert "confidence" in data
    assert "risk_score" in data
    assert "threat_level" in data
    assert "features" in data
    assert isinstance(data["triggering_indicators"], list)
    assert "history" in data


def test_api_risk_history(client: TestClient):
    """Verify /api/risk/history endpoint returns timeline list."""
    response = client.get("/api/risk/history")
    assert response.status_code == 200
    history = response.json()
    assert isinstance(history, list)


def test_api_events_and_stats(client: TestClient):
    """Verify /api/events and /api/statistics endpoints."""
    response_events = client.get("/api/events")
    assert response_events.status_code == 200
    assert isinstance(response_events.json(), list)

    response_stats = client.get("/api/statistics")
    assert response_stats.status_code == 200
    stats = response_stats.json()
    assert "total_events" in stats
    assert "suspicious_events" in stats
    assert "by_type" in stats


def test_api_monitor_controls(client: TestClient, tmp_path: Path):
    """Verify monitor start, stop, and directory update endpoints."""
    # Update directory
    new_dir = tmp_path / "sandbox_test"
    resp_dir = client.post("/api/monitor/directory", json={"directory_path": str(new_dir)})
    assert resp_dir.status_code == 200

    # Start monitoring
    resp_start = client.post("/api/monitor/start")
    assert resp_start.status_code == 200

    # Stop monitoring
    resp_stop = client.post("/api/monitor/stop")
    assert resp_stop.status_code == 200


def test_api_demo_simulations(client: TestClient):
    """Verify safe normal and suspicious demo trigger endpoints."""
    # Normal simulation
    resp_norm = client.post("/api/demo/simulate-normal")
    assert resp_norm.status_code == 200
    assert resp_norm.json()["status"] == "success"

    # Suspicious simulation
    resp_susp = client.post("/api/demo/simulate-suspicious?intensity=15")
    assert resp_susp.status_code == 200
    assert resp_susp.json()["status"] == "success"


def test_api_process_quarantine_simulation(client: TestClient):
    """Verify simulated quarantine endpoint."""
    resp = client.post("/api/processes/1234/quarantine", json={"quarantine": True})
    assert resp.status_code == 200
    assert resp.json()["status"] == "success"
    assert resp.json()["data"]["is_quarantined"] is True

    # Release
    resp_release = client.post("/api/processes/1234/quarantine", json={"quarantine": False})
    assert resp_release.status_code == 200
    assert resp_release.json()["data"]["is_quarantined"] is False


def test_api_clear_events(client: TestClient):
    """Verify event clearance endpoint."""
    resp = client.post("/api/events/clear")
    assert resp.status_code == 200
    assert resp.json()["status"] == "success"
