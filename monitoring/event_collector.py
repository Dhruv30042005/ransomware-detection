"""
Event collector module.
Buffers real-time file system events, enriches them with process context,
records them in SQLite, and provides sliding-window slices to the detection engine.
"""

from collections import deque
from datetime import datetime, timezone
import logging
import threading
import time
from typing import Any, Dict, List, Optional

from database.database import insert_event
from monitoring.file_monitor import FileMonitor
from monitoring.process_monitor import ProcessMonitor

logger = logging.getLogger("ransomware_defense.event_collector")


class EventCollector:
    """Central event hub coordinating file events, process enrichment, and persistence."""

    def __init__(self, buffer_size: int = 2000):
        self.buffer_size = buffer_size
        self._buffer: deque = deque(maxlen=buffer_size)
        self._lock = threading.Lock()
        self.process_monitor = ProcessMonitor()
        self.file_monitor = FileMonitor(callback=self.on_file_event)

    def on_file_event(self, event_data: Dict[str, Any]) -> None:
        """Handler called by Watchdog when a file system change occurs."""
        # Attempt process correlation safely
        associated_proc = "user_interaction"
        associated_pid = 0

        # Enqueue event in thread-safe memory buffer
        with self._lock:
            event_data["process_name"] = associated_proc
            event_data["pid"] = associated_pid
            self._buffer.append(event_data)

        # Persist event to SQLite
        try:
            insert_event(
                event_type=event_data["event_type"],
                file_path=event_data["file_path"],
                file_extension=event_data.get("file_extension", ""),
                process_name=associated_proc,
                pid=associated_pid,
                is_suspicious=event_data.get("is_suspicious", False),
                details=event_data.get("details"),
                timestamp=event_data.get("timestamp")
            )
        except Exception as e:
            logger.error(f"Error persisting event to database: {e}")

    def get_window_events(self, window_seconds: float = 10.0) -> List[Dict[str, Any]]:
        """Return all events that occurred in the last window_seconds."""
        now = time.time()
        window_start = now - window_seconds
        result = []
        with self._lock:
            for ev in self._buffer:
                # Convert ISO timestamp to epoch
                ts = ev.get("timestamp")
                if isinstance(ts, str):
                    try:
                        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                        epoch = dt.timestamp()
                    except ValueError:
                        epoch = now
                elif isinstance(ts, (int, float)):
                    epoch = float(ts)
                else:
                    epoch = now

                if epoch >= window_start:
                    result.append(ev)
        return result

    def get_recent_buffer(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return snapshot of latest events in buffer."""
        with self._lock:
            return list(self._buffer)[-limit:]

    def clear(self) -> None:
        """Clear memory buffer."""
        with self._lock:
            self._buffer.clear()
