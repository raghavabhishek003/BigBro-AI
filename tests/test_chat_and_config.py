"""Unit tests for chat helpers, status loading, and Streamlit UI flows."""

from __future__ import annotations

from pathlib import Path
import re

import pytest
from streamlit.testing.v1 import AppTest

import app.main as app_main
from app.components.chat import _build_preview_reply, _current_timestamp

APP_ENTRY_POINT = str(Path(__file__).resolve().parent.parent / "app" / "main.py")


# --- Chat helper unit tests ---


def test_current_timestamp_format() -> None:
    stamp = _current_timestamp()
    assert re.fullmatch(r"\d{2}:\d{2}", stamp) is not None


def test_build_preview_reply_with_zero_pdfs() -> None:
    reply = _build_preview_reply(0)
    assert "No PDFs are uploaded yet" in reply
    assert "Day 1 UI Preview Mode" in reply
    assert "not connected yet" in reply


def test_build_preview_reply_singular_pdf() -> None:
    reply = _build_preview_reply(1)
    assert "**1 PDF**" in reply
    assert "1 PDFs" not in reply


def test_build_preview_reply_plural_pdfs() -> None:
    reply = _build_preview_reply(3)
    assert "**3 PDFs**" in reply


# --- Environment status loading (isolated from real .env) ---


def test_load_app_status_defaults_without_env_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app_main.load_app_status.clear()
    monkeypatch.setattr(app_main, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    status = app_main.load_app_status()

    assert status == {
        "app_env": "development",
        "gemini_model": "Not set",
        "api_key_configured": False,
    }


def test_load_app_status_reports_configured_flag_without_exposing_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel_value = "fake-test-sentinel-not-a-real-key"
    app_main.load_app_status.clear()
    monkeypatch.setattr(app_main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("APP_ENV", "staging")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("GEMINI_API_KEY", sentinel_value)

    status = app_main.load_app_status()

    assert status == {
        "app_env": "staging",
        "gemini_model": "gemini-2.5-flash",
        "api_key_configured": True,
    }
    assert sentinel_value not in repr(status)


def test_load_app_status_treats_blank_key_as_not_configured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app_main.load_app_status.clear()
    monkeypatch.setattr(app_main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "   ")

    status = app_main.load_app_status()

    assert status["api_key_configured"] is False


# --- Streamlit UI integration smoke tests (AppTest) ---


def test_app_initial_load_shows_welcome_and_no_errors() -> None:
    at = AppTest.from_file(APP_ENTRY_POINT, default_timeout=10).run()

    assert not at.exception
    assert not at.error
    assert len(at.session_state["messages"]) == 0
    assert any("Welcome to BigBro-AI" in m.value for m in at.markdown)
    clear_btn = next(b for b in at.button if b.key == "main_clear_chat_btn")
    assert clear_btn.disabled is True


def test_chat_whitespace_input_shows_warning_without_adding_message() -> None:
    at = AppTest.from_file(APP_ENTRY_POINT, default_timeout=10).run()

    at.chat_input[0].set_value("   ").run()

    assert not at.exception
    assert len(at.session_state["messages"]) == 0
    assert any("non-empty message" in w.value for w in at.warning)


def test_reset_conversation_clears_messages_and_keeps_uploaded_docs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_state = {
        "messages": [{"role": "user", "content": "hi", "timestamp": "12:00"}],
        "input_warning": "old warning",
        "uploaded_docs": [{"name": "notes.pdf", "size": 100, "size_label": "100 B"}],
    }
    monkeypatch.setattr(app_main.st, "session_state", fake_state)

    app_main.reset_conversation()

    assert fake_state["messages"] == []
    assert fake_state["input_warning"] is None
    assert fake_state["uploaded_docs"] == [
        {"name": "notes.pdf", "size": 100, "size_label": "100 B"}
    ]


def test_chat_send_clear_and_new_chat_flows() -> None:
    at = AppTest.from_file(APP_ENTRY_POINT, default_timeout=10).run()

    # Send a valid message and verify user + preview assistant replies.
    at.chat_input[0].set_value("Hello BigBro-AI").run()
    assert not at.exception
    assert len(at.session_state["messages"]) == 2
    assert at.session_state["messages"][0]["role"] == "user"
    assert at.session_state["messages"][0]["content"] == "Hello BigBro-AI"
    assert at.session_state["messages"][1]["role"] == "assistant"
    assert "Day 1 UI Preview Mode" in at.session_state["messages"][1]["content"]

    # Clear conversation resets messages.
    clear_btn = next(b for b in at.button if b.key == "main_clear_chat_btn")
    assert clear_btn.disabled is False
    clear_btn.click().run()
    assert not at.exception
    assert len(at.session_state["messages"]) == 0

    # Start New Chat clears messages as well.
    at.chat_input[0].set_value("Second message").run()
    assert len(at.session_state["messages"]) == 2
    new_chat_btn = next(b for b in at.button if b.key == "sidebar_new_chat_btn")
    new_chat_btn.click().run()
    assert not at.exception
    assert len(at.session_state["messages"]) == 0
