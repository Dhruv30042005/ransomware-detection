"""
Safe demonstration activity generator for pre-encryption ransomware detection testing.
Generates controlled, benign file operations inside data/test_environment/ to test
the system's detection engine and machine learning classification.

SAFETY GUARANTEE:
- Strictly non-destructive.
- No encryption algorithms are used.
- Only operates inside data/test_environment/.
- No system files, credentials, or OS processes are touched.
"""

from datetime import datetime, timezone
import logging
from pathlib import Path
import time
from typing import Any, Dict, List
from config.config import TEST_ENV_DIR

logger = logging.getLogger("ransomware_defense.demo_generator")


def _validate_safe_directory(target_dir: Path) -> Path:
    """Strict security guard: ensure target_dir is strictly within data/test_environment/."""
    resolved = Path(target_dir).resolve()
    safe_base = TEST_ENV_DIR.resolve()
    if resolved != safe_base and safe_base not in resolved.parents:
        logger.warning(
            f"Security boundary check: {target_dir} is outside {TEST_ENV_DIR}. "
            f"Enforcing execution strictly inside {safe_base}."
        )
        return safe_base
    return resolved


SAMPLE_FILES = [
    ("documents", "financial_report_2025.docx", "Financial report summary: revenue growth +12%."),
    ("documents", "client_contracts.pdf", "Standard service level agreement provisions."),
    ("documents", "project_brief.txt", "Architecture notes for the final-year B.Tech project."),
    ("spreadsheets", "budget_forecast.xlsx", "Quarterly expenditure and budget allocation."),
    ("spreadsheets", "payroll_summary.csv", "Employee payroll mock records."),
    ("photos", "campus_photo.jpg", "Campus presentation banner photograph."),
    ("research", "literature_review.docx", "Academic review of machine learning in cybersecurity."),
    ("research", "dataset_citations.txt", "References for behavioral ransomware detection literature.")
]


def prepare_test_environment(target_dir: Path = TEST_ENV_DIR) -> List[Path]:
    """Populate test directory with clean, benign mock files."""
    target_dir = _validate_safe_directory(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    created_paths = []
    for folder, fname, content in SAMPLE_FILES:
        subdir = target_dir / folder
        subdir.mkdir(parents=True, exist_ok=True)
        file_path = subdir / fname
        if not file_path.exists():
            file_path.write_text(content, encoding="utf-8")
        created_paths.append(file_path)

    logger.info(f"Initialized test environment at {target_dir} with {len(created_paths)} sample files.")
    return created_paths


def simulate_normal_activity(target_dir: Path = TEST_ENV_DIR) -> Dict[str, Any]:
    """
    Simulate standard benign user activity:
    - Modifies 2-3 files with human-like delays (0.5s - 1.0s)
    - Creates a single new benign file
    - Low event frequency, no suspicious extensions, no mass renames
    """
    target_dir = _validate_safe_directory(target_dir)
    prepare_test_environment(target_dir)

    actions = []
    # 1. Gentle modification of 2 files
    docs_dir = target_dir / "documents"
    test_file = docs_dir / "project_brief.txt"
    if test_file.exists():
        with open(test_file, "a", encoding="utf-8") as f:
            f.write(f"\n[Benign Update] Saved at {datetime.now(timezone.utc).isoformat()}")
        actions.append(f"Modified {test_file.name}")
        time.sleep(0.6)

    # 2. Occasional creation of a new text file
    new_file = target_dir / "documents" / f"notes_{int(time.time())}.txt"
    new_file.write_text("Meeting notes: Scheduled project review session.\n", encoding="utf-8")
    actions.append(f"Created {new_file.name}")
    time.sleep(0.5)

    # 3. Another minor modification
    research_file = target_dir / "research" / "dataset_citations.txt"
    if research_file.exists():
        with open(research_file, "a", encoding="utf-8") as f:
            f.write(f"\n[User Note] Verified citation index {datetime.now(timezone.utc).isoformat()}")
        actions.append(f"Modified {research_file.name}")

    return {
        "status": "success",
        "mode": "NORMAL",
        "actions_performed": actions,
        "message": "Simulated normal user file activity (low velocity, benign extensions)."
    }


def simulate_suspicious_activity(target_dir: Path = TEST_ENV_DIR, intensity: int = 25) -> Dict[str, Any]:
    """
    Simulate safe pre-encryption ransomware burst behavior:
    - Rapid file modifications across multiple directories in sub-second intervals
    - Rapid file renames
    - File extension alterations to simulated ransomware indicators (.locked, .crypto)
    
    STRICTLY BENIGN: Overwrites mock text strings only. Does NOT encrypt data.
    """
    target_dir = _validate_safe_directory(target_dir)
    prepare_test_environment(target_dir)

    # Create dummy mock files in multiple directories to simulate traversal
    subdirs = ["documents", "spreadsheets", "photos", "research", "archive"]
    for s in subdirs:
        (target_dir / s).mkdir(parents=True, exist_ok=True)

    burst_files: List[Path] = []
    for i in range(intensity):
        s_folder = subdirs[i % len(subdirs)]
        fpath = target_dir / s_folder / f"demo_target_file_{i:02d}.dat"
        fpath.write_text(f"Mock user document content {i}\n", encoding="utf-8")
        burst_files.append(fpath)

    # Short pause to let created events register
    time.sleep(0.3)

    actions = []
    # Rapid burst write simulation: modify all files in high-velocity burst (< 1 second)
    for bf in burst_files:
        try:
            with open(bf, "a", encoding="utf-8") as f:
                f.write(f"\nDEMO_SIMULATED_RAPID_MODIFICATION_PAYLOAD_BLOCK_{time.time()}")
            actions.append(f"Rapid write to {bf.name}")
        except Exception as e:
            logger.debug(f"File write error: {e}")

    # Rapid rename burst with simulated ransomware extensions (.locked, .crypto)
    renamed_count = 0
    for i in range(0, min(8, len(burst_files))):
        bf = burst_files[i]
        ext = ".locked" if i % 2 == 0 else ".crypto"
        new_path = bf.with_suffix(bf.suffix + ext)
        try:
            bf.rename(new_path)
            renamed_count += 1
            actions.append(f"Renamed {bf.name} -> {new_path.name}")
        except Exception as e:
            logger.debug(f"File rename error: {e}")

    return {
        "status": "success",
        "mode": "SUSPICIOUS_BURST",
        "modified_count": len(burst_files),
        "renamed_count": renamed_count,
        "actions_performed": actions[:10] + [f"...and {len(actions)-10} more actions"],
        "message": f"Simulated high-velocity pre-encryption activity ({len(burst_files)} rapid writes, {renamed_count} suspicious renames)."
    }


def reset_test_environment(target_dir: Path = TEST_ENV_DIR) -> Dict[str, Any]:
    """Clean all mock and renamed files from the test environment directory."""
    target_dir = _validate_safe_directory(target_dir)
    if target_dir.exists():
        import shutil
        for item in target_dir.iterdir():
            if item.name == ".gitkeep":
                continue
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink(missing_ok=True)

    prepare_test_environment(target_dir)
    return {
        "status": "success",
        "message": "Test environment reset to clean baseline files."
    }
