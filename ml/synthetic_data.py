"""
Synthetic Demonstration Dataset Generator for Pre-Encryption Ransomware Detection.

Generates statistically sound behavioral telemetry datasets modeling:
1. Normal system & user activity (text editing, compiling, web downloads, media viewing)
2. Pre-encryption ransomware behavior (rapid write bursts, mass renames, broad directory spread,
   suspicious extension alterations, elevated CPU activity).

STRICTLY NON-DESTRUCTIVE: Generates numerical behavioral feature vectors only.
"""

import sys
from pathlib import Path
from typing import Tuple

# Ensure project root is on sys.path for direct script execution
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from config.config import DATASET_PATH, FEATURE_CONFIG_PATH
from ml.feature_engineering import FEATURE_COLUMNS


def generate_synthetic_dataset(
    n_samples: int = 5000,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Generate synthetic behavioral dataset for ML model training and evaluation.
    
    Args:
        n_samples: Total number of records (half NORMAL, half POTENTIAL_RANSOMWARE)
        random_state: Seed for reproducibility
    """
    np.random.seed(random_state)
    n_class = n_samples // 2

    # --- 1. NORMAL CLASS (0) ---
    # Benign behaviors: low rename rate, small directory spread, normal modification bursts
    norm_modified = np.random.gamma(shape=2.0, scale=4.0, size=n_class)  # mean ~ 8 / min
    norm_created = np.random.gamma(shape=1.5, scale=2.0, size=n_class)   # mean ~ 3 / min
    norm_deleted = np.random.exponential(scale=1.0, size=n_class)        # mean ~ 1 / min
    norm_rename = np.random.poisson(lam=0.2, size=n_class)               # usually 0, occasionally 1
    norm_ext_div = np.clip(np.random.poisson(lam=1.2, size=n_class), 1, 4)
    norm_dir_spread = np.clip(np.random.poisson(lam=1.1, size=n_class), 1, 3)
    norm_burst = np.clip(norm_modified * np.random.uniform(0.1, 0.3, size=n_class), 0, 8)
    norm_sus_ext = np.zeros(n_class, dtype=int)  # Benign activity does not change to ransomware extensions
    norm_cpu = np.clip(np.random.normal(loc=12.0, scale=8.0, size=n_class), 1.0, 45.0)
    norm_mem = np.clip(np.random.normal(loc=25.0, scale=10.0, size=n_class), 5.0, 60.0)

    # Add a small proportion of benign "busy" activity (e.g. software build/temp file churn)
    busy_indices = np.random.choice(n_class, size=int(n_class * 0.08), replace=False)
    norm_modified[busy_indices] = np.random.uniform(20.0, 40.0, size=len(busy_indices))
    norm_burst[busy_indices] = np.random.uniform(6.0, 12.0, size=len(busy_indices))
    norm_cpu[busy_indices] = np.random.uniform(40.0, 65.0, size=len(busy_indices))

    df_normal = pd.DataFrame({
        "files_modified_per_min": norm_modified,
        "files_created_per_min": norm_created,
        "files_deleted_per_min": norm_deleted,
        "rename_count": norm_rename,
        "extension_diversity": norm_ext_div,
        "directory_spread": norm_dir_spread,
        "modification_burst_score": norm_burst,
        "suspicious_extension_change_count": norm_sus_ext,
        "process_cpu_usage": norm_cpu,
        "process_memory_usage": norm_mem,
        "label": 0  # NORMAL
    })

    # --- 2. POTENTIAL RANSOMWARE CLASS (1) ---
    # Ransomware pre-encryption & early phase signatures:
    # High burst modification rates, high rename rates, diverse file extensions, broad directory spread
    rw_modified = np.random.gamma(shape=5.0, scale=25.0, size=n_class) + 35.0  # mean ~ 160 / min
    rw_created = np.random.gamma(shape=2.0, scale=5.0, size=n_class)           # creating temporary locks/copies
    rw_deleted = np.random.exponential(scale=12.0, size=n_class)               # unlinking originals
    rw_rename = np.random.poisson(lam=8.0, size=n_class) + 2                   # frequent rename phase
    rw_ext_div = np.clip(np.random.poisson(lam=4.0, size=n_class) + 2, 2, 10) # targeting pdf, docx, jpg, etc.
    rw_dir_spread = np.clip(np.random.poisson(lam=4.0, size=n_class) + 2, 2, 12)
    rw_burst = np.clip(rw_modified * np.random.uniform(0.35, 0.6, size=n_class), 12.0, 80.0)
    rw_sus_ext = np.random.poisson(lam=4.5, size=n_class) + 1                 # .locked, .crypto, etc.
    rw_cpu = np.clip(np.random.normal(loc=65.0, scale=15.0, size=n_class), 30.0, 98.0)
    rw_mem = np.clip(np.random.normal(loc=45.0, scale=15.0, size=n_class), 15.0, 90.0)

    # Add a small proportion of "stealthy/slow" ransomware patterns for realistic boundary testing
    stealth_indices = np.random.choice(n_class, size=int(n_class * 0.05), replace=False)
    rw_modified[stealth_indices] = np.random.uniform(25.0, 45.0, size=len(stealth_indices))
    rw_burst[stealth_indices] = np.random.uniform(8.0, 14.0, size=len(stealth_indices))
    rw_sus_ext[stealth_indices] = np.random.choice([1, 2], size=len(stealth_indices))

    df_ransomware = pd.DataFrame({
        "files_modified_per_min": rw_modified,
        "files_created_per_min": rw_created,
        "files_deleted_per_min": rw_deleted,
        "rename_count": rw_rename,
        "extension_diversity": rw_ext_div,
        "directory_spread": rw_dir_spread,
        "modification_burst_score": rw_burst,
        "suspicious_extension_change_count": rw_sus_ext,
        "process_cpu_usage": rw_cpu,
        "process_memory_usage": rw_mem,
        "label": 1  # POTENTIAL_RANSOMWARE
    })

    # Concatenate and shuffle
    df = pd.concat([df_normal, df_ransomware], ignore_index=True)
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    # Round numerical values for clean display
    for col in FEATURE_COLUMNS:
        df[col] = df[col].round(2)

    return df


def save_synthetic_dataset(output_path: Path = DATASET_PATH) -> Path:
    """Generate and persist the synthetic behavioral dataset."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_dataset()
    df.to_csv(output_path, index=False)
    print(f"Generated synthetic behavioral dataset with {len(df)} samples at: {output_path}")
    return output_path


if __name__ == "__main__":
    save_synthetic_dataset()
