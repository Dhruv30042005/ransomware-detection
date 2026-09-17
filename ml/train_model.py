"""
Model training pipeline for pre-encryption ransomware detection.
Loads dataset, validates features, trains Random Forest classifier, evaluates metrics,
and serializes model artifacts and metadata.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict

# Ensure project root is on sys.path for direct script execution
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from config.config import (
    DATASET_PATH,
    FEATURE_CONFIG_PATH,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_PATH,
)
from ml.feature_engineering import FEATURE_COLUMNS
from ml.synthetic_data import save_synthetic_dataset


def load_and_validate_data(dataset_path: Path) -> pd.DataFrame:
    """Load dataset from disk or generate if absent, validating columns and completeness."""
    if not dataset_path.exists():
        print(f"Dataset not found at {dataset_path}. Generating synthetic demonstration dataset...")
        save_synthetic_dataset(dataset_path)

    df = pd.read_csv(dataset_path)

    # Validate required columns
    required_cols = set(FEATURE_COLUMNS + ["label"])
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    # Clean missing values if any
    initial_rows = len(df)
    df = df.dropna(subset=list(required_cols))
    if len(df) < initial_rows:
        print(f"Dropped {initial_rows - len(df)} rows with missing values.")

    # Validate label classes
    unique_labels = sorted(df["label"].unique())
    if unique_labels != [0, 1]:
        raise ValueError(f"Labels must be binary [0, 1], found: {unique_labels}")

    return df


def train_and_evaluate(
    dataset_path: Path = DATASET_PATH,
    model_output_path: Path = MODEL_PATH,
    feature_config_path: Path = FEATURE_CONFIG_PATH,
    metrics_output_path: Path = METRICS_PATH,
    test_size: float = 0.2,
    random_state: int = 42
) -> Dict[str, Any]:
    """Execute complete training and evaluation pipeline."""
    model_output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Step 1/5: Loading and validating dataset...")
    df = load_and_validate_data(dataset_path)
    X = df[FEATURE_COLUMNS]
    y = df["label"]

    print("Step 2/5: Splitting training and testing datasets (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print("Step 3/5: Training Random Forest Classifier...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=1
    )
    model.fit(X_train, y_train)

    print("Step 4/5: Evaluating model performance...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred))
    rec = float(recall_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred))
    roc_auc = float(roc_auc_score(y_test, y_prob))
    cm = confusion_matrix(y_test, y_pred).tolist()

    feature_importances = {
        col: float(imp)
        for col, imp in zip(FEATURE_COLUMNS, model.feature_importances_)
    }
    # Sort importances descending
    feature_importances = dict(sorted(feature_importances.items(), key=lambda item: item[1], reverse=True))

    metrics = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": cm,
        "test_samples": len(y_test),
        "feature_importances": feature_importances
    }

    print("\n--- Model Evaluation Results ---")
    print(f"Accuracy:  {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision: {metrics['precision'] * 100:.2f}%")
    print(f"Recall:    {metrics['recall'] * 100:.2f}%")
    print(f"F1-Score:  {metrics['f1_score'] * 100:.2f}%")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"Confusion Matrix (TN, FP / FN, TP):\n{cm}")

    print("\nStep 5/5: Saving model artifacts...")
    joblib.dump(model, model_output_path)
    print(f"Model saved to: {model_output_path}")

    feature_config = {
        "model_type": "RandomForestClassifier",
        "feature_columns": FEATURE_COLUMNS,
        "classes": ["NORMAL", "POTENTIAL_RANSOMWARE"],
        "feature_importances": feature_importances
    }
    with open(feature_config_path, "w", encoding="utf-8") as f:
        json.dump(feature_config, f, indent=2)
    print(f"Feature config saved to: {feature_config_path}")

    with open(metrics_output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Evaluation metrics saved to: {metrics_output_path}")

    return metrics


if __name__ == "__main__":
    train_and_evaluate()
