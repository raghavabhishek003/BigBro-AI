"""Unit tests for chat helpers, status loading, and Streamlit UI flows."""

from __future__ import annotations

from pathlib import Path
import re

import pytest
from streamlit.testing.v1 import AppTest

import app.main as app_main
from app.components.chat import (
    _build_preview_reply,
    _current_timestamp,
    _format_error_message,
    build_chat_history,
    format_sources,
)
from src.generation.generator import ConfigurationError
from src.routing.rag_engine import RAGEngineError, RAGResponse, SourceReference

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


def test_build_chat_history_filters_errors_and_blank_entries() -> None:
    messages = [
        {"role": "user", "content": "  What is RAG?  "},
        {"role": "assistant", "content": "RAG stands for Retrieval Augmented Generation."},
        {"role": "assistant", "content": "API failed", "is_error": True},
        {"role": "user", "content": "   "},
        {"role": "system", "content": "ignore me"},
    ]

    assert build_chat_history(messages) == [
        {"role": "user", "content": "What is RAG?"},
        {"role": "assistant", "content": "RAG stands for Retrieval Augmented Generation."},
    ]


def test_format_sources_handles_objects_and_dicts() -> None:
    raw = [
        SourceReference(source="notes.pdf", page_number=2),
        {"source": "guide.pdf", "page_number": 5},
        {"source": "", "page_number": None},
    ]

    assert format_sources(raw) == [
        {"source": "notes.pdf", "page_number": 2},
        {"source": "guide.pdf", "page_number": 5},
    ]


def test_format_error_message_handles_config_and_engine_errors() -> None:
    config_err = ConfigurationError("Missing key")
    wrapped_config = RAGEngineError("Answer generation failed")
    wrapped_config.__cause__ = config_err
    assert "GEMINI_API_KEY" in _format_error_message(wrapped_config)

    engine_err = RAGEngineError("Retrieval failed: DB offline")
    assert _format_error_message(engine_err) == "Retrieval failed: DB offline"

    assert "unexpected error" in _format_error_message(RuntimeError("boom")).lower()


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
    def _empty_kb_app() -> None:
        from app.components.chat import render_chat_area
        import streamlit as st

        st.session_state.setdefault("messages", [])
        render_chat_area(
            on_clear_conversation=lambda: st.session_state.__setitem__("messages", []),
            get_rag_engine=lambda: (_ for _ in ()).throw(AssertionError("Should not call RAG")),
            stored_chunk_count=0,
        )

    at_empty = AppTest.from_function(_empty_kb_app, default_timeout=10).run()
    at_empty.chat_input[0].set_value("What is RAG?").run()
    assert not at_empty.exception
    assert len(at_empty.session_state["messages"]) == 0
    assert any("No PDFs are indexed yet" in info.value for info in at_empty.info)

    def _rag_chat_app() -> None:
        from app.components.chat import render_chat_area
        from app.components.sidebar import render_sidebar
        from src.routing.rag_engine import RAGResponse, SourceReference
        import streamlit as st

        class _FakeRAGEngine:
            def ask(self, question: str, chat_history=None) -> RAGResponse:
                st.session_state["last_call"] = {
                    "question": question,
                    "chat_history": chat_history,
                }
                return RAGResponse(
                    question=question,
                    answer="Mocked grounded answer (notes.pdf, Page 2).",
                    retrieved_chunks=[],
                    sources=[SourceReference(source="notes.pdf", page_number=2)],
                )

        st.session_state.setdefault("messages", [])
        st.session_state.setdefault("uploaded_docs", [])
        st.session_state.setdefault("rejected_docs", [])
        st.session_state.setdefault("ingestion_records", {})
        st.session_state.setdefault("rag_engine", _FakeRAGEngine())

        def _reset() -> None:
            st.session_state["messages"] = []

        render_sidebar(
            app_status={
                "app_env": "test",
                "gemini_model": "gemini-2.5-flash",
                "api_key_configured": True,
            },
            on_new_chat=_reset,
            get_pipeline=lambda: None,
            get_stored_chunk_count=lambda: 3,
        )
        render_chat_area(
            on_clear_conversation=_reset,
            get_rag_engine=lambda: st.session_state["rag_engine"],
            stored_chunk_count=3,
        )

    at = AppTest.from_function(_rag_chat_app, default_timeout=10).run()
    at.chat_input[0].set_value("What is RAG?").run()
    assert not at.exception
    assert len(at.session_state["messages"]) == 2
    assert at.session_state["messages"][0]["role"] == "user"
    assert at.session_state["messages"][0]["content"] == "What is RAG?"
    assert at.session_state["messages"][1]["role"] == "assistant"
    assert "Mocked grounded answer" in at.session_state["messages"][1]["content"]
    assert at.session_state["messages"][1]["sources"] == [
        {"source": "notes.pdf", "page_number": 2}
    ]
    assert at.session_state["last_call"] == {
        "question": "What is RAG?",
        "chat_history": [],
    }

    # Follow-up question forwards prior conversation history.
    at.chat_input[0].set_value("Tell me more").run()
    assert not at.exception
    assert len(at.session_state["messages"]) == 4
    assert len(at.session_state["last_call"]["chat_history"]) == 2

    # Clear conversation resets messages.
    clear_btn = next(b for b in at.button if b.key == "main_clear_chat_btn")
    assert clear_btn.disabled is False
    clear_btn.click().run()
    assert not at.exception
    assert len(at.session_state["messages"]) == 0

    # Start new chat clears messages as well.
    at.chat_input[0].set_value("Second message").run()
    assert len(at.session_state["messages"]) == 2
    new_chat_btn = next(b for b in at.button if b.key == "sidebar_new_chat_btn")
    new_chat_btn.click().run()
    assert not at.exception
    assert len(at.session_state["messages"]) == 0
