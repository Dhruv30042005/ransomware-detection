"""
Shared Temporal Synthetic Behavioral Dataset Generator (10-feature macOS-native schema).

Generates process-level time-series behavioral sequences matching the EXACT 10 features
collected on unprivileged macOS by `ml/feature_engineering.py`:
  1. files_modified_per_min
  2. files_created_per_min
  3. files_deleted_per_min
  4. rename_count
  5. extension_diversity
  6. directory_spread
  7. modification_burst_score
  8. suspicious_extension_change_count
  9. process_cpu_usage
  10. process_memory_usage

Explicitly includes:
  - Diverse difficult benign workloads (normal_idle, compiler_build, backup_archive,
    media_export, cloud_sync) with overlapping spikes in writes, renames, CPU, and
    rare benign extension edge cases.
  - Multi-phase ransomware profiles (rapid_burst, stealthy_slow, staged_recon) with
    explicit `behavior_onset` and `encryption_onset` annotations:
      * t < behavior_onset                    -> label=0, phase="benign"
      * behavior_onset <= t < encryption_onset -> label=1, phase="recon_suspicious"
      * t >= encryption_onset                  -> label=1, phase="post_encryption"

STRICTLY NON-DESTRUCTIVE: Numerical telemetry only. Synthetic data for academic
evaluation — NOT real-world malware detection performance.
"""

import sys
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from config.config import RAW_DATA_DIR
from ml.feature_engineering import FEATURE_COLUMNS

TEMPORAL_DATASET_PATH = RAW_DATA_DIR / "temporal_macos_behavioral_dataset.csv"

GROUP_COLUMN = "process_id"
TIME_COLUMN = "timestamp"
TARGET_COLUMN = "label"
PHASE_COLUMN = "phase"
WORKLOAD_COLUMN = "workload_type"
BEHAVIOR_ONSET_COLUMN = "behavior_onset"
ENCRYPTION_ONSET_COLUMN = "encryption_onset"


def _clip_row(row: dict) -> dict:
    for col in FEATURE_COLUMNS:
        row[col] = float(max(0.0, row[col]))
    row["process_cpu_usage"] = float(min(100.0, row["process_cpu_usage"]))
    row["process_memory_usage"] = float(min(100.0, row["process_memory_usage"]))
    row["rename_count"] = float(round(row["rename_count"], 2))
    row["extension_diversity"] = float(round(max(0.0, row["extension_diversity"]), 2))
    row["directory_spread"] = float(round(max(0.0, row["directory_spread"]), 2))
    row["modification_burst_score"] = float(round(row["modification_burst_score"], 2))
    row["suspicious_extension_change_count"] = float(round(row["suspicious_extension_change_count"], 0))
    return row


def _make_base_params(jitter: float, rng: np.random.Generator) -> dict:
    return {
        "base_mod": rng.uniform(3.5, 10.5) * jitter,
        "base_create": rng.uniform(1.0, 4.5) * jitter,
        "base_del": rng.uniform(0.2, 1.8) * jitter,
        "base_cpu": rng.uniform(7.0, 20.0) * jitter,
        "base_mem": rng.uniform(13.0, 36.0),
    }


def _sample_baseline_row(bp: dict, rng: np.random.Generator) -> dict:
    """Identical baseline distribution for benign processes and ransomware t < behavior_onset."""
    mod = max(0.0, rng.normal(bp["base_mod"], 3.8))
    cre = max(0.0, rng.normal(bp["base_create"], 2.0))
    dele = max(0.0, rng.normal(bp["base_del"], 1.1))
    ren = float(rng.poisson(0.25))
    ext_div = max(0.0, rng.normal(1.3, 0.7))
    dir_sp = max(0.0, rng.normal(1.2, 0.6))
    burst = max(0.0, mod * rng.uniform(0.08, 0.25))
    sus_ext = 0.0
    cpu = max(0.0, rng.normal(bp["base_cpu"], 6.0))
    mem = max(0.0, rng.normal(bp["base_mem"], 5.5))
    if rng.random() < 0.03:
        mod += rng.uniform(12.0, 28.0)
        burst += rng.uniform(3.0, 7.0)
        cpu += rng.uniform(8.0, 20.0)
    return {
        "files_modified_per_min": mod,
        "files_created_per_min": cre,
        "files_deleted_per_min": dele,
        "rename_count": ren,
        "extension_diversity": ext_div,
        "directory_spread": dir_sp,
        "modification_burst_score": burst,
        "suspicious_extension_change_count": sus_ext,
        "process_cpu_usage": cpu,
        "process_memory_usage": mem,
    }


def _sim_benign_process(pid: int, n_steps: int, workload_type: str, rng: np.random.Generator) -> List[dict]:
    rows = []
    jitter = rng.uniform(0.75, 1.35)
    bp = _make_base_params(jitter, rng)

    burst_start = int(rng.uniform(0.18, 0.65) * n_steps)
    burst_len = int(rng.integers(10, 24))
    burst_end = min(n_steps, burst_start + burst_len)

    for t in range(n_steps):
        in_burst = burst_start <= t < burst_end
        r = _sample_baseline_row(bp, rng)
        mod, cre, dele, ren = r["files_modified_per_min"], r["files_created_per_min"], r["files_deleted_per_min"], r["rename_count"]
        ext_div, dir_sp, burst, sus_ext = r["extension_diversity"], r["directory_spread"], r["modification_burst_score"], r["suspicious_extension_change_count"]
        cpu, mem = r["process_cpu_usage"], r["process_memory_usage"]

        if workload_type == "compiler_build" and in_burst:
            mod += rng.normal(32.0, 12.0)
            cre += rng.normal(16.0, 6.0)
            dele += rng.normal(8.0, 3.5)
            ren += rng.poisson(2.2)
            ext_div += rng.normal(2.2, 1.0)
            dir_sp += rng.normal(2.0, 0.9)
            burst = max(burst, rng.normal(10.0, 3.8))
            cpu += rng.normal(36.0, 11.0)
            mem += rng.normal(14.0, 6.0)

        elif workload_type == "backup_archive" and in_burst:
            # Difficult benign case: touches many directories & extensions with bursts
            mod += rng.normal(40.0, 14.0)
            cre += rng.normal(10.0, 4.5)
            dele += rng.normal(4.0, 2.5)
            ren += rng.poisson(3.0)
            ext_div += rng.normal(2.8, 1.1)
            dir_sp += rng.normal(2.6, 1.0)
            burst = max(burst, rng.normal(12.0, 4.2))
            cpu += rng.normal(28.0, 10.0)
            mem += rng.normal(10.0, 5.0)
            if rng.random() < 0.05:
                sus_ext = 1.0  # rare benign file with .enc/.vault-like extension

        elif workload_type == "media_export" and in_burst:
            mod += rng.normal(24.0, 9.0)
            cre += rng.normal(8.0, 4.0)
            ren += rng.poisson(1.8)
            ext_div += rng.normal(1.2, 0.7)
            dir_sp += rng.normal(1.3, 0.7)
            burst = max(burst, rng.normal(8.0, 3.0))
            cpu += rng.normal(42.0, 12.0)
            mem += rng.normal(20.0, 7.0)

        elif workload_type == "cloud_sync" and in_burst:
            mod += rng.normal(28.0, 10.0)
            cre += rng.normal(12.0, 5.0)
            dele += rng.normal(5.0, 2.8)
            ren += rng.poisson(3.2)
            ext_div += rng.normal(2.4, 1.0)
            dir_sp += rng.normal(2.4, 1.0)
            burst = max(burst, rng.normal(9.5, 3.5))
            cpu += rng.normal(16.0, 7.0)

        row = _clip_row({
            "files_modified_per_min": mod,
            "files_created_per_min": cre,
            "files_deleted_per_min": dele,
            "rename_count": ren,
            "extension_diversity": ext_div,
            "directory_spread": dir_sp,
            "modification_burst_score": burst,
            "suspicious_extension_change_count": sus_ext,
            "process_cpu_usage": cpu,
            "process_memory_usage": mem,
        })
        row[GROUP_COLUMN] = pid
        row[TIME_COLUMN] = t
        row[TARGET_COLUMN] = 0
        row[PHASE_COLUMN] = "benign"
        row[WORKLOAD_COLUMN] = workload_type
        row[BEHAVIOR_ONSET_COLUMN] = -1
        row[ENCRYPTION_ONSET_COLUMN] = -1
        rows.append(row)
    return rows


def _sim_ransomware_process(pid: int, n_steps: int, profile: str, rng: np.random.Generator) -> List[dict]:
    rows = []
    jitter = rng.uniform(0.75, 1.35)
    behavior_onset = int(rng.integers(18, 34))
    pre_enc_duration = int(rng.integers(12, 22))
    encryption_onset = min(n_steps - 10, behavior_onset + pre_enc_duration)

    if profile == "rapid_burst":
        scale = rng.uniform(0.95, 1.25)
    elif profile == "stealthy_slow":
        scale = rng.uniform(0.45, 0.72)
    else:  # staged_recon
        scale = rng.uniform(0.68, 0.98)

    base_mod = rng.uniform(3.5, 10.0) * jitter
    base_create = rng.uniform(1.0, 4.0) * jitter
    base_del = rng.uniform(0.2, 1.8) * jitter
    base_cpu = rng.uniform(7.0, 20.0) * jitter
    base_mem = rng.uniform(14.0, 36.0)

    for t in range(n_steps):
        if t < behavior_onset:
            phase = "benign"
            label = 0
            p = 0.0
            enc_p = 0.0
        elif t < encryption_onset:
            phase = "recon_suspicious"
            label = 1
            p = (t - behavior_onset + 1) / max(1, (encryption_onset - behavior_onset))
            enc_p = 0.0
        else:
            phase = "post_encryption"
            label = 1
            p = 1.0
            enc_p = min(1.0, (t - encryption_onset + 1) / max(1, (n_steps - encryption_onset)))

        # Apply escalation strictly on top of identical baseline row
        bp = _make_base_params(jitter, rng) if t == 0 else bp
        r = _sample_baseline_row(bp, rng)
        mod, cre, dele, ren = r["files_modified_per_min"], r["files_created_per_min"], r["files_deleted_per_min"], r["rename_count"]
        ext_div, dir_sp, burst, sus_ext = r["extension_diversity"], r["directory_spread"], r["modification_burst_score"], r["suspicious_extension_change_count"]
        cpu, mem = r["process_cpu_usage"], r["process_memory_usage"]

        if p > 0.0 or enc_p > 0.0:
            mod += rng.normal((70.0 * p * scale + 115.0 * enc_p) * jitter, 10.0)
            cre += rng.normal((14.0 * p * scale + 16.0 * enc_p) * jitter, 3.5)
            dele += rng.normal((11.0 * p * scale + 15.0 * enc_p) * jitter, 3.0)
            ren += rng.normal((6.5 * p * scale + 10.0 * enc_p) * jitter, 2.0)
            ext_div += rng.normal(3.8 * p * scale + 3.0 * enc_p, 0.9)
            dir_sp += rng.normal(3.9 * p * scale + 4.0 * enc_p, 0.9)
            burst += rng.normal((18.0 * p * scale + 32.0 * enc_p) * jitter, 3.8)
            cpu += rng.normal((32.0 * p * scale + 26.0 * enc_p) * jitter, 7.0)
            mem += rng.normal(15.0 * p * scale + 14.0 * enc_p, 4.5)

        if phase == "recon_suspicious":
            expected_sus = max(0.0, (p - 0.35) * 3.2 * scale)
            sus_ext = float(rng.poisson(expected_sus))
        elif phase == "post_encryption":
            sus_ext = float(rng.poisson(4.5 * scale) + 1)

        row = _clip_row({
            "files_modified_per_min": mod,
            "files_created_per_min": cre,
            "files_deleted_per_min": dele,
            "rename_count": ren,
            "extension_diversity": ext_div,
            "directory_spread": dir_sp,
            "modification_burst_score": burst,
            "suspicious_extension_change_count": sus_ext,
            "process_cpu_usage": cpu,
            "process_memory_usage": mem,
        })
        row[GROUP_COLUMN] = pid
        row[TIME_COLUMN] = t
        row[TARGET_COLUMN] = label
        row[PHASE_COLUMN] = phase
        row[WORKLOAD_COLUMN] = profile
        row[BEHAVIOR_ONSET_COLUMN] = behavior_onset
        row[ENCRYPTION_ONSET_COLUMN] = encryption_onset
        rows.append(row)
    return rows


def generate_temporal_dataset(
    n_benign_processes: int = 360,
    n_ransomware_processes: int = 360,
    timesteps_per_process: int = 80,
    random_state: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    benign_types = ["normal_idle", "compiler_build", "backup_archive", "media_export", "cloud_sync"]
    benign_weights = [0.32, 0.20, 0.20, 0.14, 0.14]
    rw_profiles = ["rapid_burst", "stealthy_slow", "staged_recon"]
    rw_weights = [0.35, 0.30, 0.35]

    all_rows: List[dict] = []
    pid = 0
    for _ in range(n_benign_processes):
        wt = str(rng.choice(benign_types, p=benign_weights))
        all_rows.extend(_sim_benign_process(pid, timesteps_per_process, wt, rng))
        pid += 1
    for _ in range(n_ransomware_processes):
        prof = str(rng.choice(rw_profiles, p=rw_weights))
        all_rows.extend(_sim_ransomware_process(pid, timesteps_per_process, prof, rng))
        pid += 1

    df = pd.DataFrame(all_rows)
    cols = (
        [GROUP_COLUMN, TIME_COLUMN]
        + FEATURE_COLUMNS
        + [TARGET_COLUMN, PHASE_COLUMN, WORKLOAD_COLUMN, BEHAVIOR_ONSET_COLUMN, ENCRYPTION_ONSET_COLUMN]
    )
    return df[cols]


def save_temporal_dataset(output_path: Path = TEMPORAL_DATASET_PATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_temporal_dataset()
    df.to_csv(output_path, index=False)
    print(f"Saved temporal macOS 10-feature dataset ({len(df)} rows, {df[GROUP_COLUMN].nunique()} processes) -> {output_path}")
    return output_path


if __name__ == "__main__":
    save_temporal_dataset()
