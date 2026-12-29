"""Main chat area UI component for BigBro-AI."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

import streamlit as st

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


def _render_welcome() -> None:
    """Render the empty-state welcome screen."""
    with st.container(border=True):
        st.markdown("### Welcome to BigBro-AI")
        st.write(
            "Your personal AI learning and coding companion. This initial interface "
            "gives you a clean workspace for uploading study PDFs and chatting once "
            "the RAG pipeline and Gemini API are connected."
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Upload PDFs**")
            st.caption("Stage lecture notes, docs, or textbooks in the sidebar (PDF only).")
        with col2:
            st.markdown("**Ask Questions**")
            st.caption("Use the chat box below to test the conversation flow.")
        with col3:
            st.markdown("**Coming Next**")
            st.caption("Text extraction, embeddings, hybrid search, and Gemini responses.")


def _render_messages(messages: list[dict[str, Any]]) -> None:
    """Render all messages stored in the active session."""
    for message in messages:
        role = message.get("role", "assistant")
        if role not in ("user", "assistant"):
            role = "assistant"
        content = str(message.get("content", ""))
        timestamp = message.get("timestamp", "")

        with st.chat_message(role):
            st.markdown(content)
            if timestamp:
                st.caption(timestamp)


def render_chat_area(on_clear_conversation: Callable[[], None]) -> None:
    """Render the main chat header, messages, and chat input."""
    messages: list[dict[str, Any]] = st.session_state.get("messages", [])
    uploaded_docs: list[dict[str, Any]] = st.session_state.get("uploaded_docs", [])

    # --- Header with Clear Conversation button ---
    header_col, action_col = st.columns([4, 1.3], vertical_alignment="center")
    with header_col:
        st.title("BigBro-AI")
        st.caption("Interactive assistant workspace · Day 1 UI preview (no live LLM calls)")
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
        _render_welcome()
    else:
        _render_messages(messages)

    # Show any transient validation warning from the previous submission.
    input_warning = st.session_state.pop("input_warning", None)
    if input_warning:
        st.warning(input_warning)

    # --- Chat input box ---
    user_prompt = st.chat_input(
        "Type a message to BigBro-AI...",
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

        try:
            now = _current_timestamp()
            messages.append(
                {
                    "role": "user",
                    "content": cleaned_prompt,
                    "timestamp": now,
                }
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": _build_preview_reply(len(uploaded_docs)),
                    "timestamp": now,
                }
            )
            st.session_state["messages"] = messages
            st.rerun()
        except Exception:
            st.error("Something went wrong while recording your message. Please try again.")
