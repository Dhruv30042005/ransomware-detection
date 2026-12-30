-- Database schema for Pre-Encryption Ransomware Detection System

CREATE TABLE IF NOT EXISTS monitoring_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    file_path TEXT NOT NULL,
    file_extension TEXT,
    process_name TEXT DEFAULT 'unknown',
    pid INTEGER DEFAULT 0,
    is_suspicious INTEGER DEFAULT 0,
    details TEXT
);

CREATE INDEX IF NOT EXISTS idx_events_timestamp ON monitoring_events(timestamp);
CREATE INDEX IF NOT EXISTS idx_events_suspicious ON monitoring_events(is_suspicious);

CREATE TABLE IF NOT EXISTS detections (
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
    mitigation_action TEXT DEFAULT 'LOGGED_ALERT',
    model_name TEXT DEFAULT 'random_forest',
    window_ready INTEGER DEFAULT 1,
    data_source TEXT DEFAULT 'live_monitor',
    severity TEXT DEFAULT 'LOW'
);

CREATE INDEX IF NOT EXISTS idx_detections_timestamp ON detections(timestamp);

CREATE TABLE IF NOT EXISTS processes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    pid INTEGER NOT NULL UNIQUE,
    process_name TEXT NOT NULL,
    cpu_percent REAL DEFAULT 0.0,
    memory_percent REAL DEFAULT 0.0,
    open_files_count INTEGER DEFAULT 0,
    is_quarantined INTEGER DEFAULT 0,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS system_status (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    updated_at TEXT NOT NULL,
    is_monitoring INTEGER DEFAULT 0,
    monitored_directory TEXT NOT NULL,
    detection_window_sec REAL DEFAULT 10.0,
    current_risk_score REAL DEFAULT 0.0,
    current_threat_level TEXT DEFAULT 'LOW',
    total_events_processed INTEGER DEFAULT 0,
    active_model TEXT DEFAULT 'ensemble',
    lstm_available INTEGER DEFAULT 0
);
