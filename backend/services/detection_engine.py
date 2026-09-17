"""
Real-time Detection Engine.
Continuously analyzes the sliding event window, extracts behavioral features,
evaluates risk with the ML model, and logs security detections.
"""

from collections import deque
from datetime import datetime, timezone
import logging
import threading
import time
from typing import Any, Dict, List, Optional

from config.config import settings
from database.database import (
    get_system_status,
    insert_detection,
    update_system_status,
)
from ml.feature_engineering import BehavioralFeatureExtractor
from ml.predict import RansomwarePredictor, default_predictor
from monitoring.event_collector import EventCollector

logger = logging.getLogger("ransomware_defense.detection_engine")


class DetectionEngine:
    """Orchestrates rolling-window event ingestion, ML evaluation, and alert dispatch."""

    def __init__(
        self,
        event_collector: EventCollector,
        predictor: Optional[RansomwarePredictor] = None,
        window_seconds: float = 10.0,
        poll_interval: float = 1.0
    ):
        self.event_collector = event_collector
        self.predictor = predictor or default_predictor
        self.window_seconds = window_seconds
        self.poll_interval = poll_interval
        self.feature_extractor = BehavioralFeatureExtractor(window_seconds=window_seconds)

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._last_detection_time: float = 0.0
        self._alert_cooldown_seconds: float = 3.0  # Prevent alert storming for the same burst
        self._current_features: Dict[str, float] = {}
        self._current_prediction: Dict[str, Any] = {
            "prediction": "NORMAL",
            "confidence": 1.0,
            "risk_score": 0.0,
            "threat_level": "LOW",
            "triggering_indicators": []
        }
        self._risk_history: deque = deque(maxlen=60)
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._running

    def evaluate_now(self) -> Dict[str, Any]:
        """Perform instantaneous evaluation of the current rolling event window."""
        window_events = self.event_collector.get_window_events(self.window_seconds)

        # Get approximate CPU/memory usage from top process
        top_procs = self.event_collector.process_monitor.get_top_processes(limit=1)
        proc_cpu = top_procs[0]["cpu_percent"] if top_procs else 0.0
        proc_mem = top_procs[0]["memory_percent"] if top_procs else 0.0

        # Extract behavioral features
        features = self.feature_extractor.extract_from_events(
            events=window_events,
            process_cpu=proc_cpu,
            process_memory=proc_mem
        )

        # Run ML inference
        pred_result = self.predictor.predict_features(features)

        eval_point = {
            "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S"),
            "risk_score": pred_result["risk_score"],
            "threat_level": pred_result["threat_level"],
            "prediction": pred_result["prediction"],
            "event_count": len(window_events)
        }

        with self._lock:
            self._current_features = features
            self._current_prediction = pred_result
            self._risk_history.append(eval_point)

        # Update live status in database
        update_system_status(
            current_risk_score=pred_result["risk_score"],
            current_threat_level=pred_result["threat_level"]
        )

        # Check if alert condition is met
        is_threat = (
            pred_result["threat_level"] in ("HIGH", "CRITICAL") or
            pred_result["prediction"] == "POTENTIAL_RANSOMWARE"
        )
        now = time.time()
        if is_threat and (now - self._last_detection_time > self._alert_cooldown_seconds):
            self._last_detection_time = now
            # Log incident to database
            affected_count = len(window_events)
            proc_name = top_procs[0]["process_name"] if top_procs else "unknown"
            proc_pid = top_procs[0]["pid"] if top_procs else 0

            insert_detection(
                risk_score=pred_result["risk_score"],
                threat_level=pred_result["threat_level"],
                prediction=pred_result["prediction"],
                confidence=pred_result["confidence"],
                triggering_indicators=pred_result["triggering_indicators"],
                affected_files_count=affected_count,
                associated_process=proc_name,
                associated_pid=proc_pid,
                mitigation_action="LOGGED_ALERT"
            )
            logger.warning(
                f"[THREAT DETECTED] {pred_result['threat_level']} Risk ({pred_result['risk_score']}): "
                f"{pred_result['triggering_indicators']}"
            )

        return {
            "prediction": pred_result,
            "features": features,
            "window_event_count": len(window_events),
            "history": list(self._risk_history)
        }

    def get_risk_history(self) -> List[Dict[str, Any]]:
        """Return rolling history of risk evaluations."""
        with self._lock:
            return list(self._risk_history)

    def _loop(self) -> None:
        """Continuous evaluation background loop."""
        while self._running:
            try:
                self.evaluate_now()
            except Exception as e:
                logger.error(f"Error in detection engine evaluation: {e}")
            time.sleep(self.poll_interval)

    def start(self) -> None:
        """Start real-time detection background loop."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(target=self._loop, daemon=True, name="DetectionEngineWorker")
            self._thread.start()
            logger.info("Detection Engine background loop started.")

    def stop(self) -> None:
        """Stop real-time detection background loop."""
        with self._lock:
            self._running = False
            if self._thread and self._thread.is_alive():
                self._thread.join(timeout=2.0)
            self._thread = None
            logger.info("Detection Engine stopped.")

    def get_current_state(self) -> Dict[str, Any]:
        """Fetch cached latest state for rapid API responses."""
        with self._lock:
            return {
                "prediction": self._current_prediction,
                "features": self._current_features,
                "is_running": self._running,
                "window_seconds": self.window_seconds,
                "risk_history": list(self._risk_history)
            }
