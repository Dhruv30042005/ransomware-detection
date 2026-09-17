"""
Real-time inference and risk prediction engine.
Loads trained Random Forest model and maps behavioral feature vectors to classification,
confidence, risk scores (0-100), and human-readable explainability indicators.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import pandas as pd

from config.config import (
    FEATURE_CONFIG_PATH,
    MODEL_PATH,
    settings,
)
from ml.feature_engineering import FEATURE_COLUMNS


class RansomwarePredictor:
    """Inference engine for behavioral ransomware detection."""

    def __init__(self, model_path: Path = MODEL_PATH, config_path: Path = FEATURE_CONFIG_PATH):
        self.model_path = model_path
        self.config_path = config_path
        self.model = None
        self.feature_columns = FEATURE_COLUMNS
        self.feature_importances: Dict[str, float] = {}
        self.load_model()

    def load_model(self) -> bool:
        """Load serialized Random Forest model and feature configuration."""
        if not self.model_path.exists():
            return False

        try:
            self.model = joblib.load(self.model_path)
            if self.config_path.exists():
                with open(self.config_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                    self.feature_columns = cfg.get("feature_columns", FEATURE_COLUMNS)
                    self.feature_importances = cfg.get("feature_importances", {})
            return True
        except Exception as e:
            print(f"Error loading model from {self.model_path}: {e}")
            self.model = None
            return False

    def predict_features(self, features: Dict[str, float]) -> Dict[str, Any]:
        """
        Run inference on extracted behavioral features.
        
        Returns:
            Dict containing:
                prediction: 'NORMAL' | 'POTENTIAL_RANSOMWARE'
                confidence: float (0.0 to 1.0)
                risk_score: float (0.0 to 100.0)
                threat_level: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL'
                triggering_indicators: List[str]
        """
        if self.model is None and not self.load_model():
            # Fallback heuristic if model not yet trained
            return self._heuristic_fallback(features)

        # Prepare single-row DataFrame matching training column order
        df_row = pd.DataFrame([[features.get(col, 0.0) for col in self.feature_columns]], columns=self.feature_columns)

        try:
            prob_rw = float(self.model.predict_proba(df_row)[0][1])
        except Exception:
            prob_rw = float(self.model.predict(df_row)[0])

        # Hybrid defense-in-depth risk score calculation:
        # Base risk from ML probability (0 to 80 weight) + direct critical behavioral triggers (0 to 20 weight)
        rule_penalty = 0.0
        indicators = []

        mod_rate = features.get("files_modified_per_min", 0.0)
        rename_cnt = features.get("rename_count", 0.0)
        burst = features.get("modification_burst_score", 0.0)
        sus_ext = features.get("suspicious_extension_change_count", 0.0)
        dir_spread = features.get("directory_spread", 0.0)
        ext_div = features.get("extension_diversity", 0.0)
        cpu_usage = features.get("process_cpu_usage", 0.0)

        # Explainability & behavioral rule triggers
        if sus_ext > 0:
            rule_penalty += min(sus_ext * 8.0, 20.0)
            indicators.append(f"Detected {int(sus_ext)} file(s) transitioning to known ransomware/encrypted extensions")

        if burst >= settings.detection.burst_modification_threshold:
            rule_penalty += 10.0
            indicators.append(f"High modification burst detected ({int(burst)} writes in 2s)")

        if mod_rate > 50.0:
            indicators.append(f"Abnormal file write velocity ({mod_rate:.1f} modifications/min)")

        if rename_cnt >= settings.detection.burst_rename_threshold:
            rule_penalty += 10.0
            indicators.append(f"Rapid mass renaming observed ({int(rename_cnt)} renames in window)")

        if dir_spread >= settings.detection.directory_spread_threshold and mod_rate > 20.0:
            indicators.append(f"Broad directory traversal spanning {int(dir_spread)} directories")

        if ext_div >= settings.detection.extension_diversity_threshold and mod_rate > 20.0:
            indicators.append(f"Diverse target extensions affected ({int(ext_div)} extensions)")

        if cpu_usage > 70.0 and mod_rate > 20.0:
            indicators.append(f"Elevated process CPU activity ({cpu_usage:.1f}%) during file burst")

        # Synthesize final risk score (clamped to 0 - 100)
        base_risk = prob_rw * 100.0
        final_risk = min(max(base_risk * 0.8 + rule_penalty, 0.0), 100.0)

        # Determine threat level from configurable thresholds
        thresholds = settings.risk_thresholds
        if final_risk <= thresholds.low_max:
            threat_level = "LOW"
            prediction = "NORMAL"
        elif final_risk <= thresholds.medium_max:
            threat_level = "MEDIUM"
            prediction = "NORMAL" if prob_rw < 0.55 else "POTENTIAL_RANSOMWARE"
        elif final_risk <= thresholds.high_max:
            threat_level = "HIGH"
            prediction = "POTENTIAL_RANSOMWARE"
        else:
            threat_level = "CRITICAL"
            prediction = "POTENTIAL_RANSOMWARE"

        if not indicators and prediction == "POTENTIAL_RANSOMWARE":
            indicators.append("ML ensemble flagged abnormal behavioral write signature")

        return {
            "prediction": prediction,
            "confidence": round(prob_rw if prediction == "POTENTIAL_RANSOMWARE" else (1.0 - prob_rw), 4),
            "risk_score": round(final_risk, 1),
            "threat_level": threat_level,
            "triggering_indicators": indicators
        }

    def _heuristic_fallback(self, features: Dict[str, float]) -> Dict[str, Any]:
        """Safe heuristic evaluator used if model artifact has not yet been compiled."""
        burst = features.get("modification_burst_score", 0.0)
        sus_ext = features.get("suspicious_extension_change_count", 0.0)
        mod_rate = features.get("files_modified_per_min", 0.0)
        rename_cnt = features.get("rename_count", 0.0)

        score = 10.0
        indicators = []
        if sus_ext > 0:
            score += 40.0
            indicators.append(f"Suspicious extension alteration detected ({int(sus_ext)})")
        if burst >= 15:
            score += 30.0
            indicators.append(f"Burst write frequency spike ({int(burst)})")
        if rename_cnt >= 5:
            score += 20.0
            indicators.append(f"High rename velocity ({int(rename_cnt)})")

        score = min(score, 100.0)
        threat_level = "LOW" if score <= 30 else ("MEDIUM" if score <= 60 else ("HIGH" if score <= 80 else "CRITICAL"))
        pred = "POTENTIAL_RANSOMWARE" if score > 50 else "NORMAL"

        return {
            "prediction": pred,
            "confidence": 0.85,
            "risk_score": round(score, 1),
            "threat_level": threat_level,
            "triggering_indicators": indicators or ["Normal baseline behavior"]
        }


# Singleton instance for live backend inference
default_predictor = RansomwarePredictor()
