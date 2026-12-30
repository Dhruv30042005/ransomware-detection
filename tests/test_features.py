"""
Unit tests for behavioral feature extraction.
"""

from datetime import datetime, timezone
import pytest
from ml.feature_engineering import BehavioralFeatureExtractor, FEATURE_COLUMNS


def test_feature_extractor_empty_events():
    """Verify feature extractor handles empty event windows gracefully."""
    extractor = BehavioralFeatureExtractor(window_seconds=10.0)
    features = extractor.extract_from_events(events=[])

    assert isinstance(features, dict)
    assert set(features.keys()) == set(FEATURE_COLUMNS)
    assert features["files_modified_per_min"] == 0.0
    assert features["files_created_per_min"] == 0.0
    assert features["rename_count"] == 0.0
    assert features["modification_burst_score"] == 0.0
    assert features["suspicious_extension_change_count"] == 0.0


def test_feature_extractor_burst_calculation():
    """Verify modification rate and burst score calculations."""
    extractor = BehavioralFeatureExtractor(window_seconds=10.0)
    # Use a deterministic timestamp so events do not randomly straddle a 2-second bucket boundary
    now = 1_700_000_001.8

    events = [
        {"timestamp": now - 1.0, "event_type": "modified", "file_path": "/test/doc1.txt", "file_extension": ".txt"},
        {"timestamp": now - 1.1, "event_type": "modified", "file_path": "/test/doc2.txt", "file_extension": ".txt"},
        {"timestamp": now - 1.2, "event_type": "modified", "file_path": "/test/doc3.pdf", "file_extension": ".pdf"},
        {"timestamp": now - 1.3, "event_type": "created", "file_path": "/test/doc4.docx", "file_extension": ".docx"},
        {"timestamp": now - 1.4, "event_type": "moved", "file_path": "/test/doc5.locked", "file_extension": ".locked", "details": "Renamed to doc5.locked"},
    ]

    features = extractor.extract_from_events(events=events, current_time=now, process_cpu=45.0, process_memory=30.0)

    # 3 modified in 10s window => 3 * (60/10) = 18.0 / min
    assert features["files_modified_per_min"] == 18.0
    assert features["files_created_per_min"] == 6.0
    assert features["rename_count"] == 1.0
    assert features["modification_burst_score"] == 3.0
    assert features["suspicious_extension_change_count"] == 1.0
    assert features["extension_diversity"] == 4.0  # .txt, .pdf, .docx, .locked
    assert features["process_cpu_usage"] == 45.0
    assert features["process_memory_usage"] == 30.0


def test_to_dataframe_conversion():
    """Verify DataFrame structure aligns with expected feature columns."""
    extractor = BehavioralFeatureExtractor(window_seconds=10.0)
    features = extractor.extract_from_events(events=[])
    df = extractor.to_dataframe(features)

    assert df.shape == (1, len(FEATURE_COLUMNS))
    assert list(df.columns) == FEATURE_COLUMNS
