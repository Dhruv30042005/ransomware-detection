"""
Unified Runner for AI-Assisted Pre-Encryption Ransomware Detection System.
Automatically prefers the Python 3.12 TensorFlow-enabled venv (`.venv312`) if present.

Usage:
    python run.py train       # Generate synthetic data & train Random Forest baseline
    python run.py train-lstm  # Generate temporal 10-feature dataset & train Bi-LSTM + RF comparison
    python run.py test        # Run all automated test suites with pytest
    python run.py backend     # Start FastAPI REST API on http://127.0.0.1:8000
    python run.py dashboard   # Start Streamlit SOC dashboard on http://localhost:8501
    python run.py all         # Concurrently start both backend and dashboard
"""

import argparse
from pathlib import Path
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent


def _resolve_python() -> str:
    """Prefer `.venv312` (Python 3.12 + TensorFlow 2.19) when running outside it."""
    venv312_py = PROJECT_ROOT / ".venv312" / "bin" / "python"
    if venv312_py.exists() and Path(sys.executable).resolve() != venv312_py.resolve():
        return str(venv312_py)
    return sys.executable


PYTHON_EXE = _resolve_python()


def run_train():
    print("=" * 64)
    print(f"Training Random Forest Baseline Model ({PYTHON_EXE})")
    print("=" * 64)
    subprocess.run([PYTHON_EXE, str(PROJECT_ROOT / "ml" / "train_model.py")], cwd=str(PROJECT_ROOT), check=True)


def run_train_lstm():
    print("=" * 64)
    print(f"Training Integrated 10-Feature Bi-LSTM & RF Comparison ({PYTHON_EXE})")
    print("=" * 64)
    subprocess.run([PYTHON_EXE, str(PROJECT_ROOT / "ml" / "train_lstm.py")], cwd=str(PROJECT_ROOT), check=True)


def run_tests():
    print("=" * 64)
    print(f"Executing Automated Verification Tests ({PYTHON_EXE})")
    print("=" * 64)
    result = subprocess.run([PYTHON_EXE, "-m", "pytest", "tests", "-v"], cwd=str(PROJECT_ROOT))
    sys.exit(result.returncode)


def run_backend():
    print("=" * 64)
    print(f"Starting FastAPI Backend Server ({PYTHON_EXE})")
    print("Swagger Documentation: http://localhost:8000/docs")
    print("=" * 64)
    subprocess.run(
        [PYTHON_EXE, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(PROJECT_ROOT),
    )


def run_dashboard():
    print("=" * 64)
    print(f"Starting Streamlit SOC Dashboard ({PYTHON_EXE})")
    print("URL: http://localhost:8501")
    print("=" * 64)
    subprocess.run(
        [
            PYTHON_EXE, "-m", "streamlit", "run", "dashboard/app.py",
            "--server.address", "127.0.0.1",
            "--server.port", "8501",
            "--server.headless", "true",
        ],
        cwd=str(PROJECT_ROOT),
    )


def run_all():
    print("=" * 64)
    print("Launching Integrated Bi-LSTM Ransomware Detection System")
    print(f"Python Interpreter:  {PYTHON_EXE}")
    print("FastAPI Backend:     http://localhost:8000 (Swagger: /docs)")
    print("Streamlit Dashboard: http://localhost:8501")
    print("=" * 64)

    backend_proc = subprocess.Popen(
        [PYTHON_EXE, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(PROJECT_ROOT),
    )
    time.sleep(2.5)
    dashboard_proc = subprocess.Popen(
        [
            PYTHON_EXE, "-m", "streamlit", "run", "dashboard/app.py",
            "--server.address", "127.0.0.1",
            "--server.port", "8501",
            "--server.headless", "true",
        ],
        cwd=str(PROJECT_ROOT),
    )

    try:
        backend_proc.wait()
        dashboard_proc.wait()
    except KeyboardInterrupt:
        print("\nTerminating background services...")
        backend_proc.terminate()
        dashboard_proc.terminate()
        backend_proc.wait()
        dashboard_proc.wait()
        print("Defensive system shut down cleanly.")


def main():
    parser = argparse.ArgumentParser(description="Pre-Encryption Ransomware Defense CLI Runner")
    parser.add_argument(
        "action",
        choices=["train", "train-lstm", "test", "backend", "dashboard", "all"],
        default="all",
        nargs="?",
        help="Action to execute (default: all)",
    )
    args = parser.parse_args()

    actions = {
        "train": run_train,
        "train-lstm": run_train_lstm,
        "test": run_tests,
        "backend": run_backend,
        "dashboard": run_dashboard,
        "all": run_all,
    }
    actions[args.action]()


if __name__ == "__main__":
    main()
