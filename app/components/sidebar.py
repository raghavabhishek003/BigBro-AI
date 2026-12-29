"""Sidebar UI component for BigBro-AI."""

from __future__ import annotations

from collections.abc import Callable
import html
from typing import Any

import streamlit as st

MAX_FILE_SIZE_MB = 25
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
PDF_MAGIC_BYTES = b"%PDF-"


def format_file_size(size_bytes: int) -> str:
    """Format a byte count into a human-readable string."""
    if size_bytes < 0:
        return "0 B"
    units = ("B", "KB", "MB", "GB")
    size = float(size_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size_bytes} B"


def _validate_pdf_file(uploaded_file: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Validate an uploaded PDF file without extracting text or parsing content.

    Returns ``(metadata, None)`` when valid, or ``(None, reason)`` when invalid.
    """
    filename = (getattr(uploaded_file, "name", "") or "").strip()
    if not filename:
        return None, "File has no valid name."

    if not filename.lower().endswith(".pdf"):
        return None, "Only .pdf files are supported."

    size_bytes = getattr(uploaded_file, "size", None)
    if size_bytes is None:
        return None, "Could not determine file size."
    if size_bytes == 0:
        return None, "File is empty (0 B)."
    if size_bytes > MAX_FILE_SIZE_BYTES:
        return None, f"Exceeds the {MAX_FILE_SIZE_MB} MB upload limit."

    # Verify the PDF magic header without parsing the document.
    try:
        header = uploaded_file.read(len(PDF_MAGIC_BYTES))
        uploaded_file.seek(0)
    except Exception:
        return None, "Could not read file header safely."

    if header != PDF_MAGIC_BYTES:
        return None, "File content does not appear to be a valid PDF."

    return {
        "name": filename,
        "size": size_bytes,
        "size_label": format_file_size(size_bytes),
    }, None


def process_uploaded_files(
    uploaded_files: list[Any] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Validate and deduplicate uploaded PDF files."""
    if not uploaded_files:
        return [], []

    valid_docs: list[dict[str, Any]] = []
    rejected_docs: list[dict[str, str]] = []
    seen: set[tuple[str, int]] = set()

    for file_obj in uploaded_files:
        metadata, error_reason = _validate_pdf_file(file_obj)
        if error_reason is not None or metadata is None:
            rejected_name = (getattr(file_obj, "name", "") or "Unnamed file").strip()
            rejected_docs.append(
                {
                    "name": rejected_name,
                    "reason": error_reason or "Invalid PDF file.",
                }
            )
            continue

        dedup_key = (metadata["name"], metadata["size"])
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        valid_docs.append(metadata)

    return valid_docs, rejected_docs


def render_sidebar(
    app_status: dict[str, Any],
    on_new_chat: Callable[[], None],
) -> None:
    """Render the BigBro-AI sidebar."""
    with st.sidebar:
        # --- Branding ---
        st.markdown(
            """
            <div class="bb-brand">
                <div class="bb-brand-title">BigBro-AI</div>
                <div class="bb-brand-subtitle">AI Learning &amp; Coding Companion</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Day 1 · UI Foundation Preview")

        st.divider()

        # --- New Chat section ---
        st.subheader("New Chat")
        if st.button(
            "Start New Chat",
            key="sidebar_new_chat_btn",
            type="primary",
            icon=":material/add_comment:",
            width="stretch",
            help="Clear the current messages and begin a fresh conversation.",
        ):
            on_new_chat()
            st.toast("Started a new chat.", icon=":material/check_circle:")
            st.rerun()
        st.caption("Uploaded PDFs stay listed when starting a new chat.")

        st.divider()

        # --- Document Upload section ---
        st.subheader("Documents")
        uploader_key = f"pdf_uploader_{st.session_state.get('uploader_version', 0)}"
        try:
            uploaded_files = st.file_uploader(
                "Upload PDF files",
                type=["pdf"],
                accept_multiple_files=True,
                max_upload_size=MAX_FILE_SIZE_MB,
                key=uploader_key,
                help=f"PDF files only (max {MAX_FILE_SIZE_MB} MB each). Text extraction will be added in a later step.",
            )
            valid_docs, rejected_docs = process_uploaded_files(uploaded_files)
            st.session_state["uploaded_docs"] = valid_docs
            st.session_state["rejected_docs"] = rejected_docs
        except Exception:
            st.error("Unable to process uploaded files right now. Please try again.")
            valid_docs = st.session_state.get("uploaded_docs", [])
            rejected_docs = []

        if rejected_docs:
            for item in rejected_docs:
                st.warning(f"Skipped **{item['name']}**: {item['reason']}")

        # --- Uploaded Document List ---
        st.markdown("**Uploaded Documents**")
        if valid_docs:
            total_bytes = sum(doc["size"] for doc in valid_docs)
            st.caption(
                f"{len(valid_docs)} PDF{'s' if len(valid_docs) != 1 else ''} "
                f"· {format_file_size(total_bytes)} total"
            )
            for doc in valid_docs:
                with st.container(border=True):
                    st.markdown(f"**{doc['name']}**")
                    st.caption(f"Size: {doc['size_label']} · Ready (not indexed yet)")
        else:
            st.caption("No PDFs uploaded yet.")

        st.divider()

        # --- Application Status ---
        st.subheader("Application Status")
        api_key_ready = bool(app_status.get("api_key_configured", False))
        env_name = app_status.get("app_env", "development")
        model_name = app_status.get("gemini_model", "Not set")
        message_count = len(st.session_state.get("messages", []))

        status_rows = [
            ("UI", "Ready"),
            ("Environment", env_name),
            ("Model", model_name),
            ("API Key", "Configured" if api_key_ready else "Not configured"),
            ("RAG Engine", "Pending setup"),
            ("PDFs Loaded", str(len(valid_docs))),
            ("Messages", str(message_count)),
        ]
        with st.container(border=True):
            for label, value in status_rows:
                col_label, col_value = st.columns([1.15, 1.35])
                col_label.caption(label)
                col_value.markdown(
                    f"<div class='bb-status-val'>{html.escape(str(value))}</div>",
                    unsafe_allow_html=True,
                )
