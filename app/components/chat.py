"""Main chat area UI component for BigBro-AI."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

import streamlit as st

from src.generation.generator import ConfigurationError
from src.routing.rag_engine import RAGEngineError

MAX_INPUT_CHARS = 4000


def _current_timestamp() -> str:
    """Return a short local timestamp for message metadata."""
    return datetime.now().strftime("%H:%M")


def _build_preview_reply(uploaded_count: int) -> str:
    """Build a safe placeholder response without calling external APIs or RAG."""
    doc_note = (
        f"You currently have **{uploaded_count} PDF"
        f"{'s' if uploaded_count != 1 else ''}** uploaded in the sidebar."
        if uploaded_count > 0
        else "No PDFs are uploaded yet — you can stage PDF files in the sidebar."
    )
    return (
        "Thanks for your message! **BigBro-AI** is currently running in "
        "**Day 1 UI Preview Mode**.\n\n"
        f"- {doc_note}\n"
        "- PDF text extraction, ChromaDB indexing, BM25 search, and Gemini API "
        "responses are **not connected yet**.\n\n"
        "Your message was recorded in this session so you can verify the chat interface."
    )


def build_chat_history(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Convert stored UI messages into clean history dicts for RAGEngine."""
    history: list[dict[str, str]] = []
    for message in messages:
        if message.get("is_error"):
            continue
        role = str(message.get("role", "")).strip()
        content = str(message.get("content", "")).strip()
        if role in ("user", "assistant") and content:
            history.append({"role": role, "content": content})
    return history


def format_sources(sources: list[Any]) -> list[dict[str, Any]]:
    """Convert SourceReference objects or dicts into session-serializable dicts."""
    formatted: list[dict[str, Any]] = []
    for item in sources or []:
        if isinstance(item, dict):
            source = str(item.get("source", "")).strip()
            page_number = item.get("page_number")
        else:
            source = str(getattr(item, "source", "") or "").strip()
            page_number = getattr(item, "page_number", None)
        if not source and page_number is None:
            continue
        formatted.append(
            {
                "source": source or "Unknown source",
                "page_number": page_number,
            }
        )
    return formatted


def _render_sources(sources: list[dict[str, Any]]) -> None:
    """Display deduplicated source filename and page number references."""
    if not sources:
        return
    with st.expander(
        f"Sources ({len(sources)})",
        icon=":material/menu_book:",
        expanded=False,
    ):
        for ref in sources:
            source_name = ref.get("source") or "Unknown source"
            page_number = ref.get("page_number")
            page_label = (
                f"Page {page_number}" if page_number is not None else "Page unknown"
            )
            st.markdown(f"- **{source_name}** — {page_label}")


def _render_welcome(has_indexed_docs: bool) -> None:
    """Render the empty-state welcome screen."""
    with st.container(border=True):
        st.markdown("### Welcome to BigBro-AI")
        st.write(
            "Your AI learning and coding companion. Upload one or more study PDFs "
            "in the sidebar to index them, then ask questions grounded directly in "
            "your documents with page-level citations."
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**1. Upload PDFs**")
            st.caption("Add lecture notes, guides, or textbooks in the sidebar.")
        with col2:
            st.markdown("**2. Ask questions**")
            st.caption("BigBro-AI retrieves the most relevant passages from ChromaDB.")
        with col3:
            st.markdown("**3. Verify sources**")
            st.caption("Every grounded answer lists its source filenames and pages.")

        if not has_indexed_docs:
            st.info(
                "Upload a PDF in the sidebar to populate the knowledge base before asking questions.",
                title="No indexed documents yet",
                icon=":material/upload_file:",
            )


def _render_messages(messages: list[dict[str, Any]]) -> None:
    """Render all messages stored in the active session."""
    for message in messages:
        role = message.get("role", "assistant")
        if role not in ("user", "assistant"):
            role = "assistant"
        content = str(message.get("content", ""))
        timestamp = message.get("timestamp", "")

        with st.chat_message(role):
            if message.get("is_error"):
                st.error(content)
            else:
                st.markdown(content)
            if role == "assistant":
                _render_sources(message.get("sources") or [])
            if timestamp:
                st.caption(timestamp)


def _format_error_message(exc: Exception) -> str:
    """Return a clear, user-friendly error message without exposing secrets."""
    cause = exc.__cause__
    if isinstance(exc, ConfigurationError) or isinstance(cause, ConfigurationError):
        return (
            "Gemini API is not properly configured. "
            "Check `GEMINI_API_KEY` and `GEMINI_MODEL` in your `.env` file and try again."
        )
    if isinstance(exc, RAGEngineError):
        return str(exc)
    return "An unexpected error occurred while generating an answer. Please try again."


def render_chat_area(
    on_clear_conversation: Callable[[], None],
    get_rag_engine: Callable[[], Any],
    stored_chunk_count: int = 0,
) -> None:
    """Render the main chat header, messages, and RAG-powered chat input."""
    messages: list[dict[str, Any]] = st.session_state.get("messages", [])
    has_indexed_docs = stored_chunk_count > 0

    # --- Header with Clear Conversation button ---
    header_col, action_col = st.columns([4, 1.4], vertical_alignment="center")
    with header_col:
        st.title("BigBro-AI")
        st.caption(
            f"RAG document assistant · {stored_chunk_count} indexed chunk"
            f"{'s' if stored_chunk_count != 1 else ''}"
        )
    with action_col:
        if st.button(
            "Clear conversation",
            key="main_clear_chat_btn",
            type="secondary",
            icon=":material/delete_sweep:",
            disabled=len(messages) == 0,
            width="stretch",
            help="Remove all messages from the current conversation.",
        ):
            on_clear_conversation()
            st.toast("Conversation cleared.", icon=":material/check_circle:")
            st.rerun()

    st.divider()

    # --- Welcome message or chat history ---
    if not messages:
        _render_welcome(has_indexed_docs=has_indexed_docs)
    else:
        _render_messages(messages)

    # Show any transient validation/info notice from the previous submission.
    input_warning = st.session_state.pop("input_warning", None)
    if input_warning:
        st.warning(input_warning)

    input_info = st.session_state.pop("input_info", None)
    if input_info:
        st.info(input_info, icon=":material/upload_file:")

    # --- Chat input box ---
    user_prompt = st.chat_input(
        "Ask a question about your uploaded PDFs...",
        max_chars=MAX_INPUT_CHARS,
        key="main_chat_input",
    )

    if user_prompt is not None:
        cleaned_prompt = user_prompt.strip()
        if not cleaned_prompt:
            st.session_state["input_warning"] = (
                "Please enter a non-empty message before sending."
            )
            st.rerun()

        if not has_indexed_docs:
            st.session_state["input_info"] = (
                "No PDFs are indexed yet. Upload a PDF in the sidebar first, "
                "then ask your question."
            )
            st.rerun()

        # Build prior conversation history before appending the new question.
        prior_history = build_chat_history(messages)
        now = _current_timestamp()
        messages.append(
            {
                "role": "user",
                "content": cleaned_prompt,
                "timestamp": now,
            }
        )

        with st.chat_message("user"):
            st.markdown(cleaned_prompt)
            st.caption(now)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating answer..."):
                try:
                    engine = get_rag_engine()
                    response = engine.ask(
                        question=cleaned_prompt,
                        chat_history=prior_history,
                    )
                    answer_text = response.answer
                    sources = format_sources(response.sources)
                    is_error = False
                except Exception as exc:
                    answer_text = _format_error_message(exc)
                    sources = []
                    is_error = True

        messages.append(
            {
                "role": "assistant",
                "content": answer_text,
                "sources": sources,
                "is_error": is_error,
                "timestamp": _current_timestamp(),
            }
        )
        st.session_state["messages"] = messages
        st.rerun()
