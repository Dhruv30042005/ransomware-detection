"""
Real-time Detection Engine supporting Bi-LSTM, Random Forest, and Ensemble modes.

Model selection transparency:
  - 'random_forest': Uses single-step Random Forest classifier (instantaneous).
  - 'lstm': Uses Bi-LSTM strictly once rolling window reaches 20 observations;
            reports WARMING_UP honestly when insufficient observations exist.
  - 'ensemble': Blends Bi-LSTM (70%) and Random Forest (30%) once the LSTM
                window is ready; falls back to Random Forest during warm-up
                while explicitly marking `fallback_used=True`.
"""

from collections import deque
from datetime import datetime, timezone
import logging
import threading
import time
from typing import Any, Dict, List, Optional

from config.config import settings
from database.database import insert_detection, update_system_status
from ml.feature_engineering import BehavioralFeatureExtractor
from ml.lstm_predictor import LSTMRansomwarePredictor, default_lstm_predictor
from ml.predict import RansomwarePredictor, default_predictor
from monitoring.event_collector import EventCollector

logger = logging.getLogger("ransomware_defense.detection_engine")

VALID_MODELS = {"ensemble", "lstm", "random_forest"}


class DetectionEngine:
    """Orchestrates rolling-window event ingestion, dual-model evaluation, and alert logging."""

    def __init__(
        self,
        event_collector: EventCollector,
        predictor: Optional[RansomwarePredictor] = None,
        lstm_predictor: Optional[LSTMRansomwarePredictor] = None,
        window_seconds: float = 10.0,
        poll_interval: float = 1.0,
        active_model: str = "ensemble",
    ):
        self.event_collector = event_collector
        self.predictor = predictor or default_predictor
        self.lstm_predictor = lstm_predictor or default_lstm_predictor
        self.window_seconds = window_seconds
        self.poll_interval = poll_interval
        self.feature_extractor = BehavioralFeatureExtractor(window_seconds=window_seconds)

        if active_model not in VALID_MODELS:
            active_model = "ensemble"
        self._active_model = active_model if (active_model == "random_forest" or self.lstm_predictor.is_available) else "random_forest"

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._last_detection_time: float = 0.0
        self._alert_cooldown_seconds: float = 3.0
        self._current_features: Dict[str, float] = {}
        self._current_prediction: Dict[str, Any] = {
            "prediction": "NORMAL",
            "confidence": 1.0,
            "risk_score": 0.0,
            "threat_level": "LOW",
            "triggering_indicators": [],
            "model_name": self._active_model,
            "requested_model": self._active_model,
            "fallback_used": False,
            "window_ready": False,
            "window_fill": 0,
            "sequence_length": self.lstm_predictor.sequence_length,
            "data_source": "live_monitor",
            "attribution_scope": "monitored_dir",
            "lstm_probability": None,
            "rf_probability": None,
        }
        self._risk_history: deque = deque(maxlen=120)
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def active_model(self) -> str:
        return self._active_model

    def set_active_model(self, model_name: str) -> Dict[str, Any]:
        name = str(model_name).strip().lower()
        if name not in VALID_MODELS:
            raise ValueError(f"Unsupported model '{model_name}'. Choose from {sorted(VALID_MODELS)}.")
        if name == "lstm" and not self.lstm_predictor.is_available:
            raise RuntimeError(
                f"LSTM model is unavailable: {self.lstm_predictor.load_error or 'TensorFlow/model missing'}"
            )
        with self._lock:
            self._active_model = name
        update_system_status(active_model=name, lstm_available=self.lstm_predictor.is_available)
        logger.info(f"Active detection model switched to: {name}")
        return {"active_model": name, "lstm_available": self.lstm_predictor.is_available}

    def _rf_prob_from_result(self, rf_res: Dict[str, Any]) -> float:
        conf = float(rf_res.get("confidence", 0.5))
        return round(conf if rf_res.get("prediction") == "POTENTIAL_RANSOMWARE" else (1.0 - conf), 4)

    def _threat_from_risk(self, risk_score: float, prob_rw: float) -> tuple:
        t = settings.risk_thresholds
        if risk_score <= t.low_max:
            return "LOW", "NORMAL"
        if risk_score <= t.medium_max:
            return "MEDIUM", ("NORMAL" if prob_rw < 0.55 else "POTENTIAL_RANSOMWARE")
        if risk_score <= t.high_max:
            return "HIGH", "POTENTIAL_RANSOMWARE"
        return "CRITICAL", "POTENTIAL_RANSOMWARE"

    def _determine_scope(self, window_events: List[Dict[str, Any]]) -> tuple:
        """Honest attribution: only use pid:<PID> when reliably attributed, else monitored_dir."""
        pids = [int(ev.get("pid", 0)) for ev in window_events if int(ev.get("pid", 0)) > 0]
        if pids:
            dominant_pid = max(set(pids), key=pids.count)
            return f"pid:{dominant_pid}", dominant_pid
        return "monitored_dir", 0

    def evaluate_now(self) -> Dict[str, Any]:
        window_events = self.event_collector.get_window_events(self.window_seconds)
        scope_key, attributed_pid = self._determine_scope(window_events)

        top_procs = self.event_collector.process_monitor.get_top_processes(limit=1)
        proc_cpu = top_procs[0]["cpu_percent"] if top_procs else 0.0
        proc_mem = top_procs[0]["memory_percent"] if top_procs else 0.0

        features = self.feature_extractor.extract_from_events(
            events=window_events,
            process_cpu=proc_cpu,
            process_memory=proc_mem,
        )

        # Always compute RF and feed LSTM rolling window for smooth switching
        rf_res = self.predictor.predict_features(features)
        rf_prob = self._rf_prob_from_result(rf_res)
        lstm_res = self.lstm_predictor.update_and_predict(features, scope_key=scope_key)
        lstm_prob = lstm_res.get("probability_ransomware")
        window_ready = bool(lstm_res.get("window_ready", False))
        window_fill = int(lstm_res.get("window_fill", 0))
        seq_len = int(lstm_res.get("sequence_length", self.lstm_predictor.sequence_length))

        with self._lock:
            requested = self._active_model

        fallback_used = False
        if requested == "random_forest":
            pred_result = dict(rf_res)
            pred_result["model_name"] = "random_forest"
        elif requested == "lstm":
            if window_ready and lstm_prob is not None:
                pred_result = {
                    "prediction": lstm_res["prediction"],
                    "confidence": lstm_res["confidence"],
                    "risk_score": lstm_res["risk_score"],
                    "threat_level": lstm_res["threat_level"],
                    "triggering_indicators": lstm_res["triggering_indicators"],
                    "model_name": "bilstm",
                }
            else:
                # Honest insufficient-observations response (no silent spoofing)
                pred_result = {
                    "prediction": "INSUFFICIENT_DATA",
                    "confidence": 0.0,
                    "risk_score": 0.0,
                    "threat_level": "LOW",
                    "triggering_indicators": lstm_res.get("triggering_indicators", [
                        f"Warming up Bi-LSTM window ({window_fill}/{seq_len})"
                    ]),
                    "model_name": "bilstm (warming_up)",
                }
        else:  # ensemble
            if window_ready and lstm_prob is not None:
                blend_prob = 0.7 * float(lstm_prob) + 0.3 * float(rf_prob)
                blend_risk = round(min(max(0.7 * float(lstm_res["risk_score"]) + 0.3 * float(rf_res["risk_score"]), 0.0), 100.0), 1)
                threat_level, prediction = self._threat_from_risk(blend_risk, blend_prob)
                indicators = list(dict.fromkeys(
                    list(lstm_res.get("triggering_indicators", [])) + list(rf_res.get("triggering_indicators", []))
                ))
                pred_result = {
                    "prediction": prediction,
                    "confidence": round(blend_prob if prediction == "POTENTIAL_RANSOMWARE" else (1.0 - blend_prob), 4),
                    "risk_score": blend_risk,
                    "threat_level": threat_level,
                    "triggering_indicators": indicators,
                    "model_name": "ensemble (bilstm+rf)",
                }
            else:
                fallback_used = True
                pred_result = dict(rf_res)
                pred_result["model_name"] = "random_forest (lstm_warmup_fallback)"
                pred_result["triggering_indicators"] = list(rf_res.get("triggering_indicators", [])) + [
                    f"Bi-LSTM warming up ({window_fill}/{seq_len}); using Random Forest fallback"
                ]

        pred_result.update({
            "requested_model": requested,
            "fallback_used": fallback_used,
            "window_ready": window_ready,
            "window_fill": window_fill,
            "sequence_length": seq_len,
            "data_source": "live_monitor",
            "attribution_scope": scope_key,
            "lstm_probability": lstm_prob,
            "rf_probability": rf_prob,
        })

        eval_point = {
            "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S"),
            "risk_score": pred_result["risk_score"],
            "threat_level": pred_result["threat_level"],
            "prediction": pred_result["prediction"],
            "event_count": len(window_events),
            "model_name": pred_result["model_name"],
            "lstm_probability": lstm_prob,
            "rf_probability": rf_prob,
            "window_ready": window_ready,
        }

        with self._lock:
            self._current_features = features
            self._current_prediction = pred_result
            self._risk_history.append(eval_point)

        update_system_status(
            current_risk_score=pred_result["risk_score"],
            current_threat_level=pred_result["threat_level"],
            active_model=requested,
            lstm_available=self.lstm_predictor.is_available,
        )

        is_threat = (
            pred_result["threat_level"] in ("HIGH", "CRITICAL")
            or pred_result["prediction"] == "POTENTIAL_RANSOMWARE"
        )
        now = time.time()
        if is_threat and (now - self._last_detection_time > self._alert_cooldown_seconds):
            self._last_detection_time = now
            affected_count = len(window_events)
            proc_name = (
                top_procs[0]["process_name"] if (top_procs and attributed_pid == 0)
                else next((ev.get("process_name", "unknown") for ev in window_events if ev.get("pid") == attributed_pid), "unknown")
            )
            proc_pid = attributed_pid if attributed_pid > 0 else (top_procs[0]["pid"] if top_procs else 0)

            insert_detection(
                risk_score=pred_result["risk_score"],
                threat_level=pred_result["threat_level"],
                prediction=pred_result["prediction"],
                confidence=pred_result["confidence"],
                triggering_indicators=pred_result["triggering_indicators"],
                affected_files_count=affected_count,
                associated_process=proc_name,
                associated_pid=proc_pid,
                mitigation_action="LOGGED_ALERT",
                model_name=pred_result["model_name"],
                window_ready=window_ready,
                data_source="live_monitor",
                severity=pred_result["threat_level"],
            )
            logger.warning(
                f"[THREAT DETECTED] [{pred_result['model_name']}] {pred_result['threat_level']} "
                f"Risk ({pred_result['risk_score']}): {pred_result['triggering_indicators']}"
            )

        return {
            "prediction": pred_result,
            "features": features,
            "window_event_count": len(window_events),
            "history": list(self._risk_history),
        }

    def get_risk_history(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._risk_history)

    def reset_state(self) -> None:
        self.lstm_predictor.reset_windows()
        with self._lock:
            self._risk_history.clear()
            self._last_detection_time = 0.0

    def _loop(self) -> None:
        while self._running:
            try:
                self.evaluate_now()
            except Exception as e:
                logger.error(f"Error in detection engine evaluation: {e}")
            time.sleep(self.poll_interval)

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(target=self._loop, daemon=True, name="DetectionEngineWorker")
            self._thread.start()
            logger.info(f"Detection Engine started (active_model={self._active_model}).")

    def stop(self) -> None:
        with self._lock:
            self._running = False
            if self._thread and self._thread.is_alive():
                self._thread.join(timeout=2.0)
            self._thread = None
            logger.info("Detection Engine stopped.")

    def get_current_state(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "prediction": self._current_prediction,
                "features": self._current_features,
                "is_running": self._running,
                "window_seconds": self.window_seconds,
                "active_model": self._active_model,
                "risk_history": list(self._risk_history),
            }
