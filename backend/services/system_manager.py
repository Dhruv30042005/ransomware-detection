"""
System manager singleton coordinating file monitoring, detection engine,
and process services.
"""

from pathlib import Path
from typing import Optional
from config.config import settings
from database.database import get_system_status, update_system_status
from backend.services.detection_engine import DetectionEngine
from backend.services.process_service import ProcessService
from monitoring.event_collector import EventCollector


class SystemManager:
    """Central singleton managing all running services."""

    def __init__(self):
        self.event_collector = EventCollector()
        self.process_service = ProcessService(self.event_collector.process_monitor)
        self.detection_engine = DetectionEngine(
            event_collector=self.event_collector,
            window_seconds=settings.detection.window_seconds,
            poll_interval=settings.detection.poll_interval_seconds
        )
        self.monitored_directory = settings.monitored_directory

    def start_monitoring(self, directory_path: Optional[Path] = None) -> bool:
        """Start both file watcher and detection loop."""
        target_dir = Path(directory_path or self.monitored_directory).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        self.monitored_directory = target_dir

        self.event_collector.process_monitor.start()
        file_started = self.event_collector.file_monitor.start(target_dir)
        self.detection_engine.start()

        update_system_status(
            is_monitoring=True,
            monitored_directory=str(target_dir)
        )
        return file_started

    def stop_monitoring(self) -> bool:
        """Stop file watcher, process telemetry, and detection loop."""
        self.detection_engine.stop()
        self.event_collector.file_monitor.stop()
        self.event_collector.process_monitor.stop()

        update_system_status(is_monitoring=False)
        return True

    def set_monitored_directory(self, new_dir: Path) -> bool:
        """Update monitored directory, restarting file monitor if currently active."""
        target = Path(new_dir).resolve()
        target.mkdir(parents=True, exist_ok=True)
        self.monitored_directory = target

        was_running = self.event_collector.file_monitor.is_running
        if was_running:
            self.event_collector.file_monitor.stop()
            self.event_collector.file_monitor.start(target)

        update_system_status(monitored_directory=str(target))
        return True


system_manager = SystemManager()
