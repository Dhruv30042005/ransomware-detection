"""
Unified Runner for AI-Assisted Pre-Encryption Ransomware Detection System.
Provides simple CLI controls to train the model, run tests, or start the backend & dashboard.

Usage:
    python run.py train       # Generate synthetic data & train the Random Forest model
    python run.py test        # Run all automated test suites with pytest
    python run.py backend     # Start FastAPI REST API on http://127.0.0.1:8000
    python run.py dashboard   # Start Streamlit SOC dashboard on http://localhost:8501
    python run.py all         # Concurrently start both backend and dashboard
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent
PYTHON_EXE = sys.executable


def run_train():
    """Train the machine learning model."""
    print("=" * 60)
    print("Training AI Pre-Encryption Ransomware Detection Model")
    print("=" * 60)
    script_path = PROJECT_ROOT / "ml" / "train_model.py"
    cmd = [PYTHON_EXE, str(script_path)]
    subprocess.run(cmd, check=True)


def run_tests():
    """Execute pytest automated test suites."""
    print("=" * 60)
    print("Executing Automated Verification Tests")
    print("=" * 60)
    cmd = [PYTHON_EXE, "-m", "pytest", "tests", "-v"]
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    sys.exit(result.returncode)


def run_backend():
    """Start FastAPI backend server."""
    print("=" * 60)
    print("Starting FastAPI Backend Server")
    print("Swagger Documentation: http://127.0.0.1:8000/docs")
    print("=" * 60)
    cmd = [
        PYTHON_EXE, "-m", "uvicorn", "backend.main:app",
        "--host", "127.0.0.1",
        "--port", "8000"
    ]
    subprocess.run(cmd, cwd=str(PROJECT_ROOT))


def run_dashboard():
    """Start Streamlit dashboard."""
    print("=" * 60)
    print("Starting Streamlit SOC Dashboard")
    print("URL: http://localhost:8501")
    print("=" * 60)
    cmd = [
        PYTHON_EXE, "-m", "streamlit", "run", "dashboard/app.py",
        "--server.port", "8501",
        "--server.headless", "true"
    ]
    subprocess.run(cmd, cwd=str(PROJECT_ROOT))


def run_all():
    """Launch both backend server and Streamlit dashboard concurrently."""
    print("=" * 60)
    print("Launching Full Defensive Ransomware Detection System")
    print("FastAPI Backend:     http://127.0.0.1:8000 (Swagger: /docs)")
    print("Streamlit Dashboard: http://localhost:8501")
    print("=" * 60)

    # 1. Start backend process
    backend_proc = subprocess.Popen(
        [PYTHON_EXE, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(PROJECT_ROOT)
    )

    # Allow backend 1.5 seconds to initialize
    time.sleep(1.5)

    # 2. Start dashboard process
    dashboard_proc = subprocess.Popen(
        [PYTHON_EXE, "-m", "streamlit", "run", "dashboard/app.py", "--server.port", "8501", "--server.headless", "true"],
        cwd=str(PROJECT_ROOT)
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
        choices=["train", "test", "backend", "dashboard", "all"],
        default="all",
        nargs="?",
        help="Action to execute (default: all)"
    )

    args = parser.parse_args()

    if args.action == "train":
        run_train()
    elif args.action == "test":
        run_tests()
    elif args.action == "backend":
        run_backend()
    elif args.action == "dashboard":
        run_dashboard()
    elif args.action == "all":
        run_all()


if __name__ == "__main__":
    main()
