"""
Real-Time Bidirectional LSTM Inference Module (10-feature macOS-native schema).

Design Guarantees:
  - Loads trained Keras model, StandardScaler, and feature config ONCE.
  - Maintains independent, bounded rolling behavioral windows (`deque(maxlen=20)`)
    keyed by attribution scope (e.g., `pid:<PID>` when reliably attributed via
    open file handles, or `monitored_dir` aggregate stream when macOS FSEvents
    does not expose the writing PID).
  - Strictly causal: predictions use only historical and current observations.
  - Handles incomplete windows (`WARMING_UP`), missing/NaN values, process
    termination, stale scope eviction, and missing TensorFlow/artifacts safely.
  - Prevents unbounded memory usage (`MAX_TRACKED_SCOPES = 64`).
  - Thread-safe inference guarded by an internal lock.
"""

from collections import deque
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import joblib
import numpy as np

from config.config import MODEL_DIR, settings
from ml.feature_engineering import FEATURE_COLUMNS

logger = logging.getLogger("ransomware_defense.lstm_predictor")

DEFAULT_LSTM_MODEL_PATH = MODEL_DIR / "lstm_best_model.keras"
DEFAULT_LSTM_FALLBACK_MODEL_PATH = MODEL_DIR / "lstm_ransomware_detector.keras"
DEFAULT_LSTM_SCALER_PATH = MODEL_DIR / "lstm_scaler.joblib"
DEFAULT_LSTM_CONFIG_PATH = MODEL_DIR / "lstm_feature_config.json"

MAX_TRACKED_SCOPES = 64
STALE_SCOPE_SECONDS = 300.0


class LSTMRansomwarePredictor:
    """Reusable, bounded, thread-safe real-time Bi-LSTM sequence predictor."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        scaler_path: Path = DEFAULT_LSTM_SCALER_PATH,
        config_path: Path = DEFAULT_LSTM_CONFIG_PATH,
        max_tracked_scopes: int = MAX_TRACKED_SCOPES,
        stale_seconds: float = STALE_SCOPE_SECONDS,
    ):
        self.model_path = model_path or (
            DEFAULT_LSTM_MODEL_PATH if DEFAULT_LSTM_MODEL_PATH.exists() else DEFAULT_LSTM_FALLBACK_MODEL_PATH
        )
        self.scaler_path = scaler_path
        self.config_path = config_path
        self.max_tracked_scopes = max_tracked_scopes
        self.stale_seconds = stale_seconds

        self.feature_columns: List[str] = list(FEATURE_COLUMNS)
        self.sequence_length: int = 20
        self.alert_threshold: float = 0.5
        self.schema_name: str = "macos_native_10_feature_v1"

        self.model = None
        self.scaler = None
        self.tf_version: Optional[str] = None
        self.load_error: Optional[str] = None
        self._is_loaded: bool = False

        # Bounded per-scope rolling windows: scope -> deque of 1D float32 arrays
        self._windows: Dict[str, Deque[np.ndarray]] = {}
        self._last_seen: Dict[str, float] = {}
        self._lock = threading.Lock()

        self.load_model()

    @property
    def is_available(self) -> bool:
        return self._is_loaded and self.model is not None and self.scaler is not None

    def load_model(self) -> bool:
        """Load Keras Bi-LSTM model, StandardScaler, and feature configuration once."""
        with self._lock:
            self.load_error = None
            if self.config_path.exists():
                try:
                    with open(self.config_path, "r", encoding="utf-8") as f:
                        cfg = json.load(f)
                    cfg_cols = cfg.get("feature_columns", FEATURE_COLUMNS)
                    if list(cfg_cols) != list(FEATURE_COLUMNS):
                        self.load_error = (
                            f"Feature schema mismatch: config has {cfg_cols}, "
                            f"extractor provides {FEATURE_COLUMNS}"
                        )
                        logger.error(self.load_error)
                        self._is_loaded = False
                        return False
                    self.feature_columns = list(cfg_cols)
                    self.sequence_length = int(cfg.get("sequence_length", 20))
                    self.alert_threshold = float(cfg.get("alert_threshold", 0.5))
                    self.schema_name = str(cfg.get("schema_name", self.schema_name))
                except Exception as e:
                    self.load_error = f"Failed reading LSTM feature config: {e}"
                    logger.error(self.load_error)
                    self._is_loaded = False
                    return False

            if not self.model_path.exists():
                self.load_error = f"LSTM model file not found: {self.model_path}"
                self._is_loaded = False
                return False

            if not self.scaler_path.exists():
                self.load_error = f"LSTM scaler file not found: {self.scaler_path}"
                self._is_loaded = False
                return False

            try:
                import tensorflow as tf
                self.tf_version = tf.__version__
            except Exception as e:
                self.load_error = f"TensorFlow unavailable in current Python environment: {e}"
                logger.warning(self.load_error)
                self._is_loaded = False
                return False

            try:
                self.scaler = joblib.load(self.scaler_path)
                self.model = tf.keras.models.load_model(str(self.model_path))

                # Validate model input shape matches (None, sequence_length, n_features)
                in_shape = self.model.input_shape
                expected = (None, self.sequence_length, len(self.feature_columns))
                if tuple(in_shape) != expected:
                    self.load_error = f"Model input shape {in_shape} != expected {expected}"
                    logger.error(self.load_error)
                    self.model = None
                    self._is_loaded = False
                    return False

                self._is_loaded = True
                logger.info(
                    f"Loaded Bi-LSTM model ({self.model_path.name}) | "
                    f"TF {self.tf_version} | shape=({self.sequence_length}, {len(self.feature_columns)})"
                )
                return True
            except Exception as e:
                self.load_error = f"Error loading LSTM model/scaler: {e}"
                logger.error(self.load_error)
                self.model = None
                self.scaler = None
                self._is_loaded = False
                return False

    def _vectorize(self, features: Dict[str, Any]) -> np.ndarray:
        """Convert feature dict to sanitized float32 vector in exact schema order."""
        vals: List[float] = []
        for col in self.feature_columns:
            raw = features.get(col, 0.0)
            try:
                v = float(raw)
            except (TypeError, ValueError):
                v = 0.0
            if not np.isfinite(v):
                v = 0.0
            vals.append(max(0.0, v))
        return np.array(vals, dtype=np.float32)

    def _evict_stale_locked(self, now: float) -> None:
        stale_keys = [k for k, ts in self._last_seen.items() if (now - ts) > self.stale_seconds]
        for k in stale_keys:
            self._windows.pop(k, None)
            self._last_seen.pop(k, None)

        if len(self._windows) >= self.max_tracked_scopes:
            # Evict least-recently-seen scope
            oldest_key = min(self._last_seen, key=self._last_seen.get)
            self._windows.pop(oldest_key, None)
            self._last_seen.pop(oldest_key, None)

    def _compute_indicators(self, features: Dict[str, float], prob_rw: float) -> Tuple[float, List[str]]:
        """Map LSTM probability + behavioral telemetry to 0-100 risk score and indicators."""
        rule_penalty = 0.0
        indicators: List[str] = []

        mod_rate = float(features.get("files_modified_per_min", 0.0))
        rename_cnt = float(features.get("rename_count", 0.0))
        burst = float(features.get("modification_burst_score", 0.0))
        sus_ext = float(features.get("suspicious_extension_change_count", 0.0))
        dir_spread = float(features.get("directory_spread", 0.0))
        ext_div = float(features.get("extension_diversity", 0.0))
        cpu_usage = float(features.get("process_cpu_usage", 0.0))

        if sus_ext > 0:
            rule_penalty += min(sus_ext * 8.0, 20.0)
            indicators.append(f"Detected {int(sus_ext)} file(s) transitioning to suspicious extensions")
        if burst >= settings.detection.burst_modification_threshold:
            rule_penalty += 10.0
            indicators.append(f"High modification burst ({int(burst)} writes in 2s)")
        if mod_rate > 50.0:
            indicators.append(f"Abnormal file write velocity ({mod_rate:.1f}/min)")
        if rename_cnt >= settings.detection.burst_rename_threshold:
            rule_penalty += 10.0
            indicators.append(f"Rapid file renaming observed ({int(rename_cnt)} renames in window)")
        if dir_spread >= settings.detection.directory_spread_threshold and mod_rate > 20.0:
            indicators.append(f"Broad directory traversal spanning {int(dir_spread)} directories")
        if ext_div >= settings.detection.extension_diversity_threshold and mod_rate > 20.0:
            indicators.append(f"Diverse target extensions affected ({int(ext_div)} extensions)")
        if cpu_usage > 70.0 and mod_rate > 20.0:
            indicators.append(f"Elevated CPU ({cpu_usage:.1f}%) correlated with file burst")

        final_risk = min(max(prob_rw * 100.0 * 0.8 + rule_penalty, 0.0), 100.0)
        return round(final_risk, 1), indicators

    def _classify_risk(self, final_risk: float, prob_rw: float, indicators: List[str]) -> Dict[str, Any]:
        thresholds = settings.risk_thresholds
        if final_risk <= thresholds.low_max:
            threat_level, prediction = "LOW", "NORMAL"
        elif final_risk <= thresholds.medium_max:
            threat_level = "MEDIUM"
            prediction = "NORMAL" if prob_rw < 0.55 else "POTENTIAL_RANSOMWARE"
        elif final_risk <= thresholds.high_max:
            threat_level, prediction = "HIGH", "POTENTIAL_RANSOMWARE"
        else:
            threat_level, prediction = "CRITICAL", "POTENTIAL_RANSOMWARE"

        if not indicators and prediction == "POTENTIAL_RANSOMWARE":
            indicators.append("Bi-LSTM flagged temporal escalation pattern across rolling window")

        return {
            "prediction": prediction,
            "probability_ransomware": round(prob_rw, 4),
            "confidence": round(prob_rw if prediction == "POTENTIAL_RANSOMWARE" else (1.0 - prob_rw), 4),
            "risk_score": round(final_risk, 1),
            "threat_level": threat_level,
            "triggering_indicators": indicators,
            "model_name": "bilstm",
        }

    def predict_sequence(self, window_2d: np.ndarray, latest_features: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """Run stateless inference on an explicit (SEQUENCE_LENGTH, n_features) array."""
        if not self.is_available:
            return {
                "status": "UNAVAILABLE",
                "window_ready": False,
                "prediction": "UNAVAILABLE",
                "probability_ransomware": None,
                "confidence": 0.0,
                "risk_score": None,
                "threat_level": "UNKNOWN",
                "triggering_indicators": [],
                "model_name": "bilstm",
                "error": self.load_error,
            }

        arr = np.asarray(window_2d, dtype=np.float32)
        expected_shape = (self.sequence_length, len(self.feature_columns))
        if arr.shape != expected_shape:
            raise ValueError(f"Expected sequence shape {expected_shape}, got {arr.shape}")

        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        with self._lock:
            scaled = self.scaler.transform(arr).reshape(1, self.sequence_length, len(self.feature_columns)).astype(np.float32)
            # Use direct forward call for lower single-sample overhead than model.predict()
            prob_rw = float(self.model(scaled, training=False).numpy()[0][0])

        feat_dict = latest_features or {
            col: float(arr[-1, idx]) for idx, col in enumerate(self.feature_columns)
        }
        final_risk, indicators = self._compute_indicators(feat_dict, prob_rw)
        res = self._classify_risk(final_risk, prob_rw, indicators)
        res.update({
            "status": "ACTIVE",
            "window_ready": True,
            "window_fill": self.sequence_length,
            "sequence_length": self.sequence_length,
        })
        return res

    def update_and_predict(
        self,
        features: Dict[str, float],
        scope_key: str = "monitored_dir",
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Append current feature vector to scope's rolling window and evaluate if ready."""
        ts = now if now is not None else time.time()
        vec = self._vectorize(features)

        with self._lock:
            if scope_key not in self._windows:
                self._evict_stale_locked(ts)
                self._windows[scope_key] = deque(maxlen=self.sequence_length)

            buf = self._windows[scope_key]
            buf.append(vec)
            self._last_seen[scope_key] = ts
            fill = len(buf)

            if not self.is_available:
                return {
                    "status": "UNAVAILABLE",
                    "scope_key": scope_key,
                    "window_ready": False,
                    "window_fill": fill,
                    "sequence_length": self.sequence_length,
                    "prediction": "UNAVAILABLE",
                    "probability_ransomware": None,
                    "confidence": 0.0,
                    "risk_score": None,
                    "threat_level": "UNKNOWN",
                    "triggering_indicators": [],
                    "model_name": "bilstm",
                    "error": self.load_error,
                }

            if fill < self.sequence_length:
                return {
                    "status": "WARMING_UP",
                    "scope_key": scope_key,
                    "window_ready": False,
                    "window_fill": fill,
                    "sequence_length": self.sequence_length,
                    "prediction": "INSUFFICIENT_DATA",
                    "probability_ransomware": None,
                    "confidence": 0.0,
                    "risk_score": None,
                    "threat_level": "LOW",
                    "triggering_indicators": [
                        f"Collecting temporal baseline ({fill}/{self.sequence_length} observations)"
                    ],
                    "model_name": "bilstm",
                }

            window_arr = np.stack(list(buf)).astype(np.float32)

        result = self.predict_sequence(window_arr, latest_features=features)
        result["scope_key"] = scope_key
        return result

    def remove_scope(self, scope_key: str) -> None:
        """Clean up buffer when a tracked process terminates."""
        with self._lock:
            self._windows.pop(scope_key, None)
            self._last_seen.pop(scope_key, None)

    def reset_windows(self) -> None:
        """Clear all rolling sequence buffers (e.g., when clearing demo data)."""
        with self._lock:
            self._windows.clear()
            self._last_seen.clear()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            scope_fills = {k: len(v) for k, v in self._windows.items()}
            return {
                "available": self.is_available,
                "model_name": "bilstm",
                "model_path": str(self.model_path.name),
                "schema_name": self.schema_name,
                "feature_columns": list(self.feature_columns),
                "n_features": len(self.feature_columns),
                "sequence_length": self.sequence_length,
                "alert_threshold": self.alert_threshold,
                "tf_version": self.tf_version,
                "load_error": self.load_error,
                "tracked_scopes_count": len(self._windows),
                "max_tracked_scopes": self.max_tracked_scopes,
                "scope_window_fills": scope_fills,
            }


default_lstm_predictor = LSTMRansomwarePredictor()
