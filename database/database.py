"""
SQLite database management for security events, detections, and system status.
Includes safe, idempotent schema migrations to preserve existing records.
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.config import DATABASE_PATH, TEST_ENV_DIR


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Create and return a database connection with row factory enabled."""
    target_path = db_path or DATABASE_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_path), timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set:
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {row["name"] for row in rows}


def _migrate_db(conn: sqlite3.Connection) -> None:
    """Apply safe, idempotent ALTER TABLE migrations preserving existing records."""
    det_cols = _table_columns(conn, "detections")
    det_migrations = {
        "model_name": "TEXT DEFAULT 'random_forest'",
        "window_ready": "INTEGER DEFAULT 1",
        "data_source": "TEXT DEFAULT 'live_monitor'",
        "severity": "TEXT DEFAULT 'LOW'",
    }
    for col, ddl in det_migrations.items():
        if col not in det_cols:
            conn.execute(f"ALTER TABLE detections ADD COLUMN {col} {ddl}")
    # Backfill severity from threat_level for legacy rows if still default
    conn.execute("UPDATE detections SET severity = threat_level WHERE severity IS NULL OR severity = 'LOW'")

    status_cols = _table_columns(conn, "system_status")
    status_migrations = {
        "active_model": "TEXT DEFAULT 'ensemble'",
        "lstm_available": "INTEGER DEFAULT 0",
    }
    for col, ddl in status_migrations.items():
        if col not in status_cols:
            conn.execute(f"ALTER TABLE system_status ADD COLUMN {col} {ddl}")


def init_db(db_path: Optional[Path] = None) -> None:
    """Initialize SQLite database tables and run safe schema migrations."""
    schema_file = Path(__file__).resolve().parent / "schema.sql"
    with open(schema_file, "r", encoding="utf-8") as f:
        schema_sql = f.read()

    with get_connection(db_path) as conn:
        conn.executescript(schema_sql)
        _migrate_db(conn)
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT OR IGNORE INTO system_status (
                id, updated_at, is_monitoring, monitored_directory,
                detection_window_sec, current_risk_score, current_threat_level,
                total_events_processed, active_model, lstm_available
            ) VALUES (1, ?, 0, ?, 10.0, 0.0, 'LOW', 0, 'ensemble', 0)
            """,
            (now, str(TEST_ENV_DIR))
        )
        conn.commit()


# --- Event Management ---

def insert_event(
    event_type: str,
    file_path: str,
    file_extension: Optional[str] = None,
    process_name: str = "unknown",
    pid: int = 0,
    is_suspicious: bool = False,
    details: Optional[str] = None,
    timestamp: Optional[str] = None,
    db_path: Optional[Path] = None
) -> int:
    """Record a single file monitoring event."""
    ts = timestamp or datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO monitoring_events (
                timestamp, event_type, file_path, file_extension,
                process_name, pid, is_suspicious, details
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ts, event_type, file_path, file_extension, process_name, pid, int(is_suspicious), details)
        )
        event_id = cursor.lastrowid
        conn.execute(
            """
            UPDATE system_status
            SET total_events_processed = total_events_processed + 1,
                updated_at = ?
            WHERE id = 1
            """,
            (ts,)
        )
        conn.commit()
        return event_id


def get_recent_events(
    limit: int = 100,
    offset: int = 0,
    suspicious_only: bool = False,
    event_type: Optional[str] = None,
    db_path: Optional[Path] = None
) -> List[Dict[str, Any]]:
    query = "SELECT * FROM monitoring_events WHERE 1=1"
    params: List[Any] = []
    if suspicious_only:
        query += " AND is_suspicious = 1"
    if event_type:
        query += " AND event_type = ?"
        params.append(event_type)
    query += " ORDER BY id DESC LIMIT ? OFFSET ?"
    params.extend([limit, offset])

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]


def get_event_statistics(db_path: Optional[Path] = None) -> Dict[str, Any]:
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        total_events = cursor.execute("SELECT COUNT(*) FROM monitoring_events").fetchone()[0]
        suspicious_events = cursor.execute("SELECT COUNT(*) FROM monitoring_events WHERE is_suspicious = 1").fetchone()[0]
        by_type = {
            row["event_type"]: row["count"]
            for row in cursor.execute("SELECT event_type, COUNT(*) as count FROM monitoring_events GROUP BY event_type")
        }
        by_extension = {
            row["file_extension"]: row["count"]
            for row in cursor.execute(
                """
                SELECT file_extension, COUNT(*) as count
                FROM monitoring_events
                WHERE file_extension IS NOT NULL AND file_extension != ''
                GROUP BY file_extension
                ORDER BY count DESC
                LIMIT 10
                """
            )
        }
        by_model = {
            (row["model_name"] or "random_forest"): row["count"]
            for row in cursor.execute("SELECT model_name, COUNT(*) as count FROM detections GROUP BY model_name")
        }
        return {
            "total_events": total_events,
            "suspicious_events": suspicious_events,
            "by_type": by_type,
            "by_extension": by_extension,
            "detections_by_model": by_model,
        }


# --- Detection Management ---

def insert_detection(
    risk_score: float,
    threat_level: str,
    prediction: str,
    confidence: float,
    triggering_indicators: List[str],
    affected_files_count: int = 0,
    associated_process: str = "unknown",
    associated_pid: int = 0,
    mitigation_action: str = "LOGGED_ALERT",
    model_name: str = "random_forest",
    window_ready: bool = True,
    data_source: str = "live_monitor",
    severity: Optional[str] = None,
    timestamp: Optional[str] = None,
    db_path: Optional[Path] = None
) -> int:
    ts = timestamp or datetime.now(timezone.utc).isoformat()
    indicators_json = json.dumps(triggering_indicators)
    sev = severity or threat_level
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO detections (
                timestamp, risk_score, threat_level, prediction,
                confidence, triggering_indicators, affected_files_count,
                associated_process, associated_pid, mitigation_action,
                model_name, window_ready, data_source, severity
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts, risk_score, threat_level, prediction, confidence,
                indicators_json, affected_files_count, associated_process,
                associated_pid, mitigation_action, model_name,
                int(window_ready), data_source, sev
            )
        )
        det_id = cursor.lastrowid
        conn.execute(
            """
            UPDATE system_status
            SET current_risk_score = ?,
                current_threat_level = ?,
                updated_at = ?
            WHERE id = 1
            """,
            (risk_score, threat_level, ts)
        )
        conn.commit()
        return det_id


def get_recent_detections(limit: int = 50, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM detections ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        results = []
        for r in rows:
            d = dict(r)
            try:
                d["triggering_indicators"] = json.loads(d["triggering_indicators"])
            except (json.JSONDecodeError, TypeError):
                d["triggering_indicators"] = []
            d.setdefault("model_name", "random_forest")
            d.setdefault("window_ready", 1)
            d.setdefault("data_source", "live_monitor")
            d.setdefault("severity", d.get("threat_level", "LOW"))
            results.append(d)
        return results


# --- Process Management ---

def upsert_process(
    pid: int,
    process_name: str,
    cpu_percent: float = 0.0,
    memory_percent: float = 0.0,
    open_files_count: int = 0,
    is_quarantined: bool = False,
    notes: Optional[str] = None,
    db_path: Optional[Path] = None
) -> None:
    ts = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO processes (
                timestamp, pid, process_name, cpu_percent,
                memory_percent, open_files_count, is_quarantined, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(pid) DO UPDATE SET
                timestamp = excluded.timestamp,
                process_name = excluded.process_name,
                cpu_percent = excluded.cpu_percent,
                memory_percent = excluded.memory_percent,
                open_files_count = excluded.open_files_count,
                notes = COALESCE(excluded.notes, processes.notes)
            """,
            (ts, pid, process_name, cpu_percent, memory_percent, open_files_count, int(is_quarantined), notes)
        )
        conn.commit()


def get_monitored_processes(db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM processes ORDER BY cpu_percent DESC, timestamp DESC LIMIT 50").fetchall()
        return [dict(r) for r in rows]


def set_process_quarantine(pid: int, quarantined: bool, db_path: Optional[Path] = None) -> bool:
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE processes SET is_quarantined = ?, notes = ? WHERE pid = ?",
            (int(quarantined), f"Simulated quarantine {'applied' if quarantined else 'released'}", pid)
        )
        conn.commit()
        return cursor.rowcount > 0


# --- System Status ---

def get_system_status(db_path: Optional[Path] = None) -> Dict[str, Any]:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM system_status WHERE id = 1").fetchone()
        if not row:
            init_db(db_path)
            row = conn.execute("SELECT * FROM system_status WHERE id = 1").fetchone()
        return dict(row)


def update_system_status(
    is_monitoring: Optional[bool] = None,
    monitored_directory: Optional[str] = None,
    detection_window_sec: Optional[float] = None,
    current_risk_score: Optional[float] = None,
    current_threat_level: Optional[str] = None,
    active_model: Optional[str] = None,
    lstm_available: Optional[bool] = None,
    db_path: Optional[Path] = None
) -> Dict[str, Any]:
    updates = ["updated_at = ?"]
    params: List[Any] = [datetime.now(timezone.utc).isoformat()]

    if is_monitoring is not None:
        updates.append("is_monitoring = ?")
        params.append(int(is_monitoring))
    if monitored_directory is not None:
        updates.append("monitored_directory = ?")
        params.append(str(monitored_directory))
    if detection_window_sec is not None:
        updates.append("detection_window_sec = ?")
        params.append(detection_window_sec)
    if current_risk_score is not None:
        updates.append("current_risk_score = ?")
        params.append(current_risk_score)
    if current_threat_level is not None:
        updates.append("current_threat_level = ?")
        params.append(current_threat_level)
    if active_model is not None:
        updates.append("active_model = ?")
        params.append(str(active_model))
    if lstm_available is not None:
        updates.append("lstm_available = ?")
        params.append(int(lstm_available))

    query = f"UPDATE system_status SET {', '.join(updates)} WHERE id = 1"
    with get_connection(db_path) as conn:
        conn.execute(query, params)
        conn.commit()
        return get_system_status(db_path)


def clear_demo_data(db_path: Optional[Path] = None) -> None:
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM monitoring_events")
        conn.execute("DELETE FROM detections")
        conn.execute("DELETE FROM processes")
        ts = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            UPDATE system_status
            SET current_risk_score = 0.0,
                current_threat_level = 'LOW',
                total_events_processed = 0,
                updated_at = ?
            WHERE id = 1
            """,
            (ts,)
        )
        conn.commit()
