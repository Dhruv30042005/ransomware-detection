"""
Unit tests for file monitoring event handler and collector buffer logic.
"""

from pathlib import Path
import pytest
from monitoring.event_collector import EventCollector
from monitoring.file_monitor import SafeFileSystemEventHandler
from watchdog.events import (
    FileCreatedEvent,
    FileDeletedEvent,
    FileModifiedEvent,
    FileMovedEvent,
)


def test_file_event_handler_dispatches_events(tmp_path: Path):
    """Verify SafeFileSystemEventHandler filters and dispatches normalized events."""
    collected = []

    def test_cb(event_dict):
        collected.append(event_dict)

    handler = SafeFileSystemEventHandler(callback=test_cb)

    test_file = str(tmp_path / "notes.txt")
    renamed_file = str(tmp_path / "notes.txt.locked")

    handler.on_created(FileCreatedEvent(test_file))
    handler.on_modified(FileModifiedEvent(test_file))
    handler.on_moved(FileMovedEvent(test_file, renamed_file))
    handler.on_deleted(FileDeletedEvent(test_file))

    assert len(collected) == 4
    assert collected[0]["event_type"] == "created"
    assert collected[0]["is_suspicious"] is False

    assert collected[1]["event_type"] == "modified"

    assert collected[2]["event_type"] == "moved"
    assert collected[2]["is_suspicious"] is True  # Destination has .locked extension

    assert collected[3]["event_type"] == "deleted"


def test_event_collector_window():
    """Verify EventCollector window filtering and clearing."""
    collector = EventCollector(buffer_size=100)

    collector.on_file_event({
        "timestamp": 1000.0,
        "event_type": "created",
        "file_path": "/tmp/old.txt",
        "file_extension": ".txt",
        "is_suspicious": False
    })

    recent = collector.get_recent_buffer()
    assert len(recent) == 1

    collector.clear()
    assert len(collector.get_recent_buffer()) == 0
