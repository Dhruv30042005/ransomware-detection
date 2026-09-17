"""
Feature engineering pipeline for pre-encryption ransomware detection.
Extracts rolling-window behavioral statistics from file system events and process telemetry.
"""

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
from config.config import settings

FEATURE_COLUMNS: List[str] = [
    "files_modified_per_min",
    "files_created_per_min",
    "files_deleted_per_min",
    "rename_count",
    "extension_diversity",
    "directory_spread",
    "modification_burst_score",
    "suspicious_extension_change_count",
    "process_cpu_usage",
    "process_memory_usage"
]


def parse_iso_timestamp(ts: Any) -> float:
    """Safely parse timestamp into epoch seconds."""
    if isinstance(ts, (int, float)):
        return float(ts)
    if isinstance(ts, str):
        try:
            # Handle ISO format strings
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            return dt.timestamp()
        except ValueError:
            pass
    return datetime.now(timezone.utc).timestamp()


class BehavioralFeatureExtractor:
    """Extracts behavioral metrics over sliding time windows."""

    def __init__(self, window_seconds: float = 10.0):
        self.window_seconds = max(window_seconds, 1.0)
        self.feature_columns = FEATURE_COLUMNS
        self.suspicious_extensions = settings.detection.suspicious_extensions

    def extract_from_events(
        self,
        events: List[Dict[str, Any]],
        process_cpu: float = 0.0,
        process_memory: float = 0.0,
        current_time: Optional[float] = None
    ) -> Dict[str, float]:
        """
        Compute behavioral feature vector from raw events in the current window.
        
        Args:
            events: List of event dicts with keys (timestamp, event_type, file_path, file_extension)
            process_cpu: Observed active process CPU percent (0-100)
            process_memory: Observed active process memory percent (0-100)
            current_time: Reference epoch timestamp (defaults to now)
        """
        now = current_time or datetime.now(timezone.utc).timestamp()
        window_start = now - self.window_seconds

        # Filter events belonging to current sliding window
        window_events: List[Dict[str, Any]] = []
        for ev in events:
            ev_ts = parse_iso_timestamp(ev.get("timestamp"))
            if ev_ts >= window_start:
                window_events.append(ev)

        # Behavioral counters
        modified_count = 0
        created_count = 0
        deleted_count = 0
        rename_count = 0
        unique_extensions = set()
        unique_dirs = set()
        suspicious_ext_count = 0
        slice_modifications = defaultdict(int)

        for ev in window_events:
            etype = str(ev.get("event_type", "")).lower()
            fpath = str(ev.get("file_path", ""))
            fext = str(ev.get("file_extension", "")).lower()

            # Normalize extension if empty
            if not fext and "." in Path(fpath).name:
                fext = Path(fpath).suffix.lower()

            is_event_sus_ext = False
            if fext:
                unique_extensions.add(fext)
                if fext in self.suspicious_extensions:
                    is_event_sus_ext = True

            parent_dir = str(Path(fpath).parent)
            if parent_dir and parent_dir != ".":
                unique_dirs.add(parent_dir)

            ev_ts = parse_iso_timestamp(ev.get("timestamp"))
            slice_bucket = int(ev_ts // 2.0)  # 2-second granularity for burst score

            if etype in ("modified", "file_modified"):
                modified_count += 1
                slice_modifications[slice_bucket] += 1
            elif etype in ("created", "file_created"):
                created_count += 1
            elif etype in ("deleted", "file_deleted"):
                deleted_count += 1
            elif etype in ("moved", "renamed", "file_renamed"):
                rename_count += 1
                # Check if rename destination has suspicious extension
                if not is_event_sus_ext:
                    details = str(ev.get("details", "")).lower()
                    for sus_ext in self.suspicious_extensions:
                        if sus_ext in details or sus_ext in fpath.lower():
                            is_event_sus_ext = True
                            break

            if is_event_sus_ext:
                suspicious_ext_count += 1

        # Compute burst score: peak modifications within any 2-second sub-slice
        burst_score = max(slice_modifications.values(), default=0)

        # Scale rates to per-minute
        time_factor = 60.0 / self.window_seconds
        features: Dict[str, float] = {
            "files_modified_per_min": round(modified_count * time_factor, 2),
            "files_created_per_min": round(created_count * time_factor, 2),
            "files_deleted_per_min": round(deleted_count * time_factor, 2),
            "rename_count": float(rename_count),
            "extension_diversity": float(len(unique_extensions)),
            "directory_spread": float(len(unique_dirs)),
            "modification_burst_score": float(burst_score),
            "suspicious_extension_change_count": float(suspicious_ext_count),
            "process_cpu_usage": round(float(process_cpu), 2),
            "process_memory_usage": round(float(process_memory), 2)
        }
        return features

    def to_dataframe(self, feature_dict: Dict[str, float]) -> pd.DataFrame:
        """Convert feature dictionary to properly aligned DataFrame for model input."""
        return pd.DataFrame([[feature_dict[col] for col in self.feature_columns]], columns=self.feature_columns)
