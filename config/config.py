"""
Configuration module for the Pre-Encryption Ransomware Detection System.
Provides centralized, cross-platform paths and tunable behavioral thresholds.
"""

import os
from pathlib import Path
from typing import Set
from pydantic import BaseModel, Field

# Base Directory: root of the ransomware detection project
BASE_DIR = Path(__file__).resolve().parent.parent

# Data Paths
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
TEST_ENV_DIR = DATA_DIR / "test_environment"
DATABASE_PATH = DATA_DIR / "ransomware_defense.db"

# ML Paths
ML_DIR = BASE_DIR / "ml"
MODEL_DIR = ML_DIR / "model"
MODEL_PATH = MODEL_DIR / "ransomware_detector.joblib"
FEATURE_CONFIG_PATH = MODEL_DIR / "feature_config.json"
METRICS_PATH = MODEL_DIR / "evaluation_metrics.json"
DATASET_PATH = RAW_DATA_DIR / "synthetic_behavioral_dataset.csv"

# Log Path
LOGS_DIR = BASE_DIR / "logs"


class RiskThresholds(BaseModel):
    """Configurable risk score boundaries (0-100 scale)."""
    low_max: int = 30
    medium_max: int = 60
    high_max: int = 80
    critical_min: int = 81


class DetectionConfig(BaseModel):
    """Behavioral detection and time window parameters."""
    window_seconds: float = Field(default=10.0, description="Rolling time window for event aggregation")
    poll_interval_seconds: float = Field(default=1.0, description="Evaluation frequency for real-time engine")
    burst_modification_threshold: int = Field(default=15, description="High file modifications within window")
    burst_rename_threshold: int = Field(default=5, description="High file renames within window")
    burst_deletion_threshold: int = Field(default=10, description="High file deletions within window")
    extension_diversity_threshold: int = Field(default=4, description="Distinct extensions modified in window")
    directory_spread_threshold: int = Field(default=3, description="Distinct directories modified in window")
    suspicious_extensions: Set[str] = {
        ".locked", ".crypto", ".enc", ".crypted", ".crypt",
        ".wnry", ".locky", ".ransom", ".aes", ".dark", ".vault"
    }


class SystemSettings(BaseModel):
    """Global system runtime settings."""
    app_name: str = "AI-Assisted Pre-Encryption Ransomware Detection"
    version: str = "1.0.0"
    api_host: str = os.getenv("API_HOST", "127.0.0.1")
    api_port: int = int(os.getenv("API_PORT", 8000))
    dashboard_port: int = int(os.getenv("DASHBOARD_PORT", 8501))
    monitored_directory: Path = TEST_ENV_DIR
    risk_thresholds: RiskThresholds = RiskThresholds()
    detection: DetectionConfig = DetectionConfig()


# Ensure critical runtime directories exist
def init_directories() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    TEST_ENV_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


init_directories()
settings = SystemSettings()
