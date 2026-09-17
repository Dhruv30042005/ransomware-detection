"""
Unit and integration tests for ML pipeline, synthetic data generation, and prediction.
"""

from pathlib import Path
import pytest
from ml.feature_engineering import FEATURE_COLUMNS
from ml.predict import RansomwarePredictor
from ml.synthetic_data import generate_synthetic_dataset
from ml.train_model import train_and_evaluate


def test_synthetic_data_generation():
    """Verify synthetic dataset properties, balance, and completeness."""
    df = generate_synthetic_dataset(n_samples=200, random_state=42)

    assert len(df) == 200
    for col in FEATURE_COLUMNS:
        assert col in df.columns
    assert "label" in df.columns
    assert sorted(df["label"].unique()) == [0, 1]
    assert df["label"].value_counts()[0] == 100
    assert df["label"].value_counts()[1] == 100
    assert df.isnull().sum().sum() == 0


def test_model_training_and_prediction(tmp_path: Path):
    """Test full training pipeline with temporary artifacts and verify inference outputs."""
    data_path = tmp_path / "test_data.csv"
    model_path = tmp_path / "test_model.joblib"
    config_path = tmp_path / "test_config.json"

    # Generate small dataset
    df = generate_synthetic_dataset(n_samples=200, random_state=42)
    df.to_csv(data_path, index=False)

    # Train model to temporary paths
    metrics = train_and_evaluate(
        dataset_path=data_path,
        model_output_path=model_path,
        feature_config_path=config_path,
        metrics_output_path=tmp_path / "test_metrics.json",
        test_size=0.2
    )
    assert metrics["accuracy"] >= 0.85
    assert metrics["precision"] >= 0.85
    assert metrics["recall"] >= 0.85
    assert metrics["f1_score"] >= 0.85

    # Test predictor with isolated test model
    predictor = RansomwarePredictor(model_path=model_path, config_path=config_path)
    normal_features = {
        "files_modified_per_min": 6.0,
        "files_created_per_min": 2.0,
        "files_deleted_per_min": 0.0,
        "rename_count": 0.0,
        "extension_diversity": 1.0,
        "directory_spread": 1.0,
        "modification_burst_score": 1.0,
        "suspicious_extension_change_count": 0.0,
        "process_cpu_usage": 15.0,
        "process_memory_usage": 20.0
    }
    pred_normal = predictor.predict_features(normal_features)
    assert pred_normal["prediction"] == "NORMAL"
    assert pred_normal["threat_level"] in ("LOW", "MEDIUM")
    assert pred_normal["risk_score"] <= 50.0

    # Test predictor with aggressive ransomware burst signature
    burst_features = {
        "files_modified_per_min": 220.0,
        "files_created_per_min": 15.0,
        "files_deleted_per_min": 8.0,
        "rename_count": 12.0,
        "extension_diversity": 6.0,
        "directory_spread": 5.0,
        "modification_burst_score": 35.0,
        "suspicious_extension_change_count": 5.0,
        "process_cpu_usage": 88.0,
        "process_memory_usage": 55.0
    }
    pred_burst = predictor.predict_features(burst_features)
    assert pred_burst["prediction"] == "POTENTIAL_RANSOMWARE"
    assert pred_burst["threat_level"] in ("HIGH", "CRITICAL")
    assert pred_burst["risk_score"] >= 70.0
    assert len(pred_burst["triggering_indicators"]) > 0
