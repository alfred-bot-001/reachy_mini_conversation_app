"""Tests for app-level runtime behavior."""

import argparse
import threading
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import reachy_mini_conversation_app.main as main_mod
from reachy_mini_conversation_app.console import LocalStream


@pytest.mark.parametrize("muted", [True, False])
def test_startup_wakes_only_when_unmuted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, muted: bool) -> None:
    """Only a live startup may trigger the SDK wake-up movement."""
    if muted:
        (tmp_path / ".mic-muted").touch()
    wake = MagicMock()
    movement = MagicMock()
    monkeypatch.setattr(main_mod.app_lifecycle, "wake_up_if_sleeping", wake)
    monkeypatch.setattr(main_mod.app_lifecycle, "initialize_tools_with_default_fallback", MagicMock())
    monkeypatch.setattr(main_mod, "setup_logger", MagicMock())
    monkeypatch.setattr(main_mod.time, "sleep", MagicMock())
    monkeypatch.setattr("reachy_mini_conversation_app.config.set_instance_path", MagicMock())
    monkeypatch.setattr("reachy_mini_conversation_app.config.set_custom_profile", MagicMock())
    monkeypatch.setattr("reachy_mini_conversation_app.config.face_follow_enabled", lambda: False)
    monkeypatch.setattr("reachy_mini_conversation_app.config.motor_watchdog_enabled", lambda: False)
    monkeypatch.setattr("reachy_mini_conversation_app.config.resolve_app_timeout_minutes", lambda: None)
    monkeypatch.setattr("reachy_mini_conversation_app.moves.MovementManager", lambda **kwargs: movement)
    monkeypatch.setattr(LocalStream, "launch", MagicMock())
    args = argparse.Namespace(debug=False, no_camera=True, ui=False)
    main_mod.run(args, robot=MagicMock(), instance_path=str(tmp_path))
    movement.start.assert_called_once_with(from_current_pose=muted)
    if muted:
        wake.assert_not_called()
        movement.set_dozing.assert_called_once_with(True)
    else:
        wake.assert_called_once()
        movement.set_dozing.assert_not_called()


def test_inactivity_timeout_thread_goes_to_sleep() -> None:
    """The watchdog should use the shared sleep shutdown path once activity is too old."""
    stream_manager = SimpleNamespace(seconds_since_activity=lambda: 10.0, close=MagicMock())
    go_to_sleep = MagicMock(return_value={"status": "sleeping"})

    thread = main_mod._start_inactivity_timeout_thread(
        timeout_minutes=0.0001,
        stream_manager=stream_manager,
        logger=MagicMock(),
        app_stop_event=threading.Event(),
        go_to_sleep=go_to_sleep,
    )

    thread.join(timeout=1.0)
    assert not thread.is_alive()
    go_to_sleep.assert_called_once_with()
    stream_manager.close.assert_not_called()


def test_inactivity_timeout_thread_closes_stream_manager_without_sleep_callback() -> None:
    """The watchdog should still close the stream when no sleep callback is available."""
    stream_manager = SimpleNamespace(seconds_since_activity=lambda: 10.0, close=MagicMock())

    thread = main_mod._start_inactivity_timeout_thread(
        timeout_minutes=0.0001,
        stream_manager=stream_manager,
        logger=MagicMock(),
        app_stop_event=threading.Event(),
    )

    thread.join(timeout=1.0)
    assert not thread.is_alive()
    stream_manager.close.assert_called_once_with()
