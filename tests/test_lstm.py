"""
Unit & integration tests for the integrated 10-feature Bi-LSTM predictor,
rolling sliding windows, database migrations, and new model API endpoints.
"""

from pathlib import Path
import sqlite3
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from database.database import get_recent_detections, init_db, insert_detection
from ml.feature_engineering import FEATURE_COLUMNS
from ml.lstm_predictor import LSTMRansomwarePredictor, default_lstm_predictor


def _benign_vec() -> dict:
    return {
        "files_modified_per_min": 5.0,
        "files_created_per_min": 2.0,
        "files_deleted_per_min": 0.5,
        "rename_count": 0.0,
        "extension_diversity": 1.0,
        "directory_spread": 1.0,
        "modification_burst_score": 1.0,
        "suspicious_extension_change_count": 0.0,
        "process_cpu_usage": 12.0,
        "process_memory_usage": 22.0,
    }


def _suspicious_vec(step: int) -> dict:
    p = min(1.0, step / 15.0)
    return {
        "files_modified_per_min": 20.0 + p * 180.0,
        "files_created_per_min": 5.0 + p * 25.0,
        "files_deleted_per_min": 3.0 + p * 20.0,
        "rename_count": 2.0 + p * 14.0,
        "extension_diversity": 2.0 + p * 6.0,
        "directory_spread": 2.0 + p * 6.0,
        "modification_burst_score": 6.0 + p * 40.0,
        "suspicious_extension_change_count": max(0.0, (step - 5) * 1.0),
        "process_cpu_usage": 25.0 + p * 65.0,
        "process_memory_usage": 28.0 + p * 25.0,
    }


def test_lstm_artifact_loading_and_schema():
    """Verify LSTM model, scaler, and 10-feature schema match extractor exactly."""
    pred = default_lstm_predictor
    assert pred.is_available, f"LSTM failed to load: {pred.load_error}"
    status = pred.get_status()
    assert status["feature_columns"] == FEATURE_COLUMNS
    assert status["n_features"] == len(FEATURE_COLUMNS)
    assert status["sequence_length"] == 20


def test_lstm_warmup_and_memory_bounds():
    """Verify insufficient observation handling, stale eviction, and scope cap."""
    pred = LSTMRansomwarePredictor(max_tracked_scopes=3)
    # First 19 steps must return WARMING_UP honestly
    for i in range(19):
        res = pred.update_and_predict(_benign_vec(), scope_key="pid:9001", now=100.0 + i)
        assert res["window_ready"] is False
        assert res["status"] == "WARMING_UP"
        assert res["prediction"] == "INSUFFICIENT_DATA"
        assert res["window_fill"] == i + 1

    # 20th step activates LSTM inference
    res20 = pred.update_and_predict(_benign_vec(), scope_key="pid:9001", now=120.0)
    assert res20["window_ready"] is True
    assert res20["status"] == "ACTIVE"
    assert res20["prediction"] == "NORMAL"
    assert res20["risk_score"] is not None

    # Enforce max_tracked_scopes bound
    for idx in range(5):
        pred.update_and_predict(_benign_vec(), scope_key=f"pid:{idx}", now=200.0 + idx)
    assert pred.get_status()["tracked_scopes_count"] <= 3

    # Removal simulates process termination cleanup
    pred.remove_scope("pid:4")
    assert "pid:4" not in pred.get_status()["scope_window_fills"]


def test_lstm_benign_vs_synthetic_ransomware_sequences():
    """Verify LSTM separates calm benign sequence from escalating ransomware sequence."""
    pred = default_lstm_predictor
    assert pred.is_available

    benign_mat = np.array([[_benign_vec()[c] for c in FEATURE_COLUMNS] for _ in range(20)], dtype=np.float32)
    b_res = pred.predict_sequence(benign_mat)
    assert b_res["prediction"] == "NORMAL"
    assert b_res["probability_ransomware"] < 0.3

    rw_mat = np.array([[_suspicious_vec(i)[c] for c in FEATURE_COLUMNS] for i in range(20)], dtype=np.float32)
    r_res = pred.predict_sequence(rw_mat)
    assert r_res["prediction"] == "POTENTIAL_RANSOMWARE"
    assert r_res["probability_ransomware"] > 0.7
    assert r_res["threat_level"] in ("HIGH", "CRITICAL")


def test_lstm_handles_nan_and_inf_safely():
    """Verify non-finite feature values are sanitized instead of crashing inference."""
    pred = LSTMRansomwarePredictor()
    bad_vec = _benign_vec()
    bad_vec["files_modified_per_min"] = float("nan")
    bad_vec["process_cpu_usage"] = float("inf")
    for _ in range(20):
        res = pred.update_and_predict(bad_vec, scope_key="nan_test")
    assert res["window_ready"] is True
    assert np.isfinite(res["probability_ransomware"])


def test_legacy_database_migration_preserves_records(tmp_path: Path):
    """Verify safe migration on a legacy detections table preserves existing rows."""
    db_file = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        """
        CREATE TABLE detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            risk_score REAL NOT NULL,
            threat_level TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            triggering_indicators TEXT,
            affected_files_count INTEGER DEFAULT 0,
            associated_process TEXT DEFAULT 'unknown',
            associated_pid INTEGER DEFAULT 0,
            mitigation_action TEXT DEFAULT 'LOGGED_ALERT'
        )
        """
    )
    conn.execute(
        """
        INSERT INTO detections (timestamp, risk_score, threat_level, prediction, confidence, triggering_indicators)
        VALUES ('2026-01-01T00:00:00Z', 82.0, 'CRITICAL', 'POTENTIAL_RANSOMWARE', 0.91, '["Legacy alert"]')
        """
    )
    conn.commit()
    conn.close()

    init_db(db_file)
    insert_detection(
        risk_score=75.0, threat_level="HIGH", prediction="POTENTIAL_RANSOMWARE",
        confidence=0.88, triggering_indicators=["LSTM alert"],
        model_name="bilstm", window_ready=True, data_source="live_monitor",
        severity="HIGH", db_path=db_file,
    )
    dets = get_recent_detections(db_path=db_file)
    assert len(dets) == 2
    assert dets[0]["model_name"] == "bilstm"
    assert dets[1]["triggering_indicators"] == ["Legacy alert"]
    assert dets[1]["severity"] == "CRITICAL"


def test_model_endpoints_and_synthetic_replay():
    """Verify /api/models/* endpoints, model switching, metrics, plots, and replay."""
    init_db()
    with TestClient(app) as client:
        st = client.get("/api/models/status")
        assert st.status_code == 200
        sdata = st.json()
        assert sdata["lstm"]["available"] is True
        assert sdata["random_forest"]["available"] is True

        # Switch models cleanly
        for mode in ("random_forest", "lstm", "ensemble"):
            resp = client.post("/api/models/select", json={"model": mode})
            assert resp.status_code == 200
            assert resp.json()["data"]["active_model"] == mode

        # Reject invalid model
        bad = client.post("/api/models/select", json={"model": "invalid_xyz"})
        assert bad.status_code == 400

        # Metrics & comparison
        met = client.get("/api/models/metrics")
        assert met.status_code == 200
        assert met.json()["comparison"] is not None

        # Replay profiles & step-by-step replay
        profs = client.get("/api/models/replay-profiles")
        assert profs.status_code == 200
        plist = profs.json()["profiles"]
        assert len(plist) > 0
        sample_prof = plist[0]["profile"]

        rep = client.post("/api/models/predict-replay", json={"profile": sample_prof})
        assert rep.status_code == 200
        rdata = rep.json()
        assert rdata["data_source"] == "synthetic_replay"
        assert len(rdata["timeline"]) > 0

        # Plot endpoint
        plot_resp = client.get("/api/models/plots/confusion_matrix")
        assert plot_resp.status_code == 200
        assert plot_resp.headers["content-type"] == "image/png"
