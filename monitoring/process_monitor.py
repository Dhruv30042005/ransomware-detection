"""
Process telemetry and activity monitoring using psutil.
Provides safe process inspection, metadata tracking, and simulated quarantine actions.
"""

from datetime import datetime, timezone
import logging
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Set
import psutil

from database.database import upsert_process, set_process_quarantine

logger = logging.getLogger("ransomware_defense.process_monitor")


class ProcessMonitor:
    """Safely monitors process activity and provides simulated quarantine controls."""

    def __init__(self, poll_interval: float = 2.0):
        self.poll_interval = poll_interval
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._quarantined_pids: Set[int] = set()
        self._lock = threading.Lock()

    def get_process_info(self, proc: psutil.Process) -> Optional[Dict[str, Any]]:
        """Safely extract metadata for a psutil Process instance."""
        try:
            with proc.oneshot():
                pid = proc.pid
                name = proc.name()
                cpu = proc.cpu_percent(interval=None)
                mem = proc.memory_percent()
                open_files_count = 0
                try:
                    open_files = proc.open_files()
                    open_files_count = len(open_files)
                except (psutil.AccessDenied, psutil.NoSuchProcess):
                    open_files_count = 0

                is_q = pid in self._quarantined_pids
                return {
                    "pid": pid,
                    "process_name": name,
                    "cpu_percent": round(cpu, 1),
                    "memory_percent": round(mem, 1),
                    "open_files_count": open_files_count,
                    "is_quarantined": is_q,
                    "status": proc.status()
                }
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            return None

    def get_top_processes(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Fetch list of highest resource-consuming processes on the system."""
        procs: List[Dict[str, Any]] = []
        for proc in psutil.process_iter():
            info = self.get_process_info(proc)
            if info:
                procs.append(info)

        # Sort by cpu_percent descending
        procs.sort(key=lambda p: (p["cpu_percent"], p["memory_percent"]), reverse=True)
        return procs[:limit]

    def find_active_file_touching_process(self, directory: Path) -> Optional[Dict[str, Any]]:
        """Safely locate any process with open handles in the target directory."""
        resolved_dir = str(directory.resolve())
        for proc in psutil.process_iter():
            try:
                open_files = proc.open_files()
                for of in open_files:
                    if resolved_dir in of.path:
                        info = self.get_process_info(proc)
                        if info:
                            return info
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                continue
        return None

    def simulate_quarantine(self, pid: int, quarantine: bool = True) -> bool:
        """
        SAFE SIMULATED ACTION:
        Marks a process as quarantined in database and memory without terminating it.
        Protects operating system stability while demonstrating containment response.
        """
        with self._lock:
            if quarantine:
                self._quarantined_pids.add(pid)
                logger.warning(f"[SIMULATED CONTAINMENT] Process PID {pid} placed in isolated quarantine.")
            else:
                self._quarantined_pids.discard(pid)
                logger.info(f"[SIMULATED CONTAINMENT] Process PID {pid} released from quarantine.")

            set_process_quarantine(pid, quarantine)
            return True

    def _telemetry_loop(self) -> None:
        """Background loop updating tracked process telemetry in SQLite."""
        while self._running:
            try:
                top_procs = self.get_top_processes(limit=10)
                for p in top_procs:
                    upsert_process(
                        pid=p["pid"],
                        process_name=p["process_name"],
                        cpu_percent=p["cpu_percent"],
                        memory_percent=p["memory_percent"],
                        open_files_count=p["open_files_count"],
                        is_quarantined=p["is_quarantined"]
                    )
            except Exception as e:
                logger.debug(f"Error in process telemetry polling: {e}")

            time.sleep(self.poll_interval)

    def start(self) -> None:
        """Start background process polling."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(target=self._telemetry_loop, daemon=True, name="ProcessTelemetryWorker")
            self._thread.start()
            logger.info("Process monitor telemetry worker started.")

    def stop(self) -> None:
        """Stop background process polling."""
        with self._lock:
            self._running = False
            if self._thread and self._thread.is_alive():
                self._thread.join(timeout=2.0)
            self._thread = None
            logger.info("Process monitor stopped.")
