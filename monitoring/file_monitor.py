"""
File system monitoring module using Watchdog.
Safely monitors a user-designated directory for file creation, modification,
deletion, renaming, and extension transformations.
"""

from datetime import datetime, timezone
import logging
from pathlib import Path
import threading
from typing import Callable, Optional
from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from config.config import settings

logger = logging.getLogger("ransomware_defense.file_monitor")


class SafeFileSystemEventHandler(FileSystemEventHandler):
    """Event handler that filters and normalizes Watchdog file events."""

    def __init__(self, callback: Callable[[dict], None]):
        super().__init__()
        self.callback = callback
        self.suspicious_extensions = settings.detection.suspicious_extensions

    def _dispatch_event(
        self,
        event_type: str,
        src_path: str,
        dest_path: Optional[str] = None,
        details: Optional[str] = None
    ) -> None:
        """Normalize event details and forward to event collector."""
        path_obj = Path(dest_path if dest_path else src_path)
        ext = path_obj.suffix.lower()

        # Flag suspicious extension
        is_suspicious = ext in self.suspicious_extensions
        if dest_path:
            # Also check if destination of a rename is suspicious
            dest_ext = Path(dest_path).suffix.lower()
            if dest_ext in self.suspicious_extensions:
                is_suspicious = True
                details = f"Renamed from {Path(src_path).name} to {Path(dest_path).name} (Suspicious Extension)"

        event_payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "file_path": str(path_obj),
            "file_extension": ext,
            "is_suspicious": is_suspicious,
            "details": details or f"{event_type.capitalize()} {path_obj.name}"
        }
        self.callback(event_payload)

    def on_created(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        self._dispatch_event("created", event.src_path)

    def on_modified(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        self._dispatch_event("modified", event.src_path)

    def on_deleted(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        self._dispatch_event("deleted", event.src_path)

    def on_moved(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        self._dispatch_event(
            "moved",
            event.src_path,
            dest_path=event.dest_path,
            details=f"Renamed {Path(event.src_path).name} -> {Path(event.dest_path).name}"
        )


class FileMonitor:
    """Manages Watchdog observer lifecycle for target directory."""

    def __init__(self, callback: Callable[[dict], None]):
        self.callback = callback
        self.observer: Optional[Observer] = None
        self.monitored_directory: Optional[Path] = None
        self._is_running = False
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._is_running

    def start(self, target_directory: Path) -> bool:
        """Start monitoring target directory."""
        with self._lock:
            if self._is_running:
                logger.warning("File monitor is already running.")
                return True

            target_directory = Path(target_directory).resolve()
            target_directory.mkdir(parents=True, exist_ok=True)
            self.monitored_directory = target_directory

            event_handler = SafeFileSystemEventHandler(self.callback)
            self.observer = Observer()
            self.observer.schedule(event_handler, str(target_directory), recursive=True)
            self.observer.start()
            self._is_running = True
            logger.info(f"File monitor started on: {target_directory}")
            return True

    def stop(self) -> bool:
        """Stop file monitor observer."""
        with self._lock:
            if not self._is_running or self.observer is None:
                return False

            try:
                self.observer.stop()
                self.observer.join(timeout=3.0)
            except Exception as e:
                logger.error(f"Error stopping file observer: {e}")
            finally:
                self.observer = None
                self._is_running = False
                logger.info("File monitor stopped.")
            return True
