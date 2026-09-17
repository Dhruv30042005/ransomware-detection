"""
Service layer for process monitoring and simulated containment.
"""

from typing import Any, Dict, List
from database.database import get_monitored_processes, set_process_quarantine
from monitoring.process_monitor import ProcessMonitor


class ProcessService:
    """Manages process operations, telemetry polling, and safe quarantine simulation."""

    def __init__(self, process_monitor: ProcessMonitor):
        self.process_monitor = process_monitor

    def list_processes(self) -> List[Dict[str, Any]]:
        """Return monitored processes from DB or live snapshot."""
        db_procs = get_monitored_processes()
        if db_procs:
            return db_procs
        return self.process_monitor.get_top_processes(limit=15)

    def quarantine_process(self, pid: int, quarantine: bool = True) -> Dict[str, Any]:
        """
        Execute safe simulated quarantine.
        Updates state in database and memory without terminating actual OS process.
        """
        success = self.process_monitor.simulate_quarantine(pid, quarantine)
        return {
            "pid": pid,
            "quarantined": quarantine,
            "success": success,
            "message": (
                f"Simulated quarantine {'applied' if quarantine else 'lifted'} for PID {pid}. "
                "OS process preserved safely for non-destructive demonstration."
            )
        }
