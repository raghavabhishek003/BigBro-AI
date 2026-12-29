"""Entry point for the BigBro-AI Streamlit application (Day 1 UI foundation)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

# Ensure the repository root is on sys.path when launched via `streamlit run app/main.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.chat import render_chat_area  # noqa: E402
from app.components.sidebar import render_sidebar  # noqa: E402

APP_TITLE = "BigBro-AI"

CUSTOM_CSS = """
<style>
    .bb-brand {
        padding: 0.25rem 0 0.1rem 0;
    }
    .bb-brand-title {
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        line-height: 1.2;
    }
    .bb-brand-subtitle {
        font-size: 0.85rem;
        opacity: 0.78;
        margin-top: 0.15rem;
    }
    .bb-status-val {
        text-align: right;
        font-size: 0.84rem;
        font-weight: 600;
        word-break: break-word;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 980px;
    }
</style>
"""


@st.cache_data(ttl=60, show_spinner=False)
def load_app_status() -> dict[str, Any]:
    """Load non-secret environment status for display in the sidebar.

    Never returns raw API keys or credentials.
    """
    env_path = PROJECT_ROOT / ".env"
    try:
        if env_path.is_file():
            load_dotenv(dotenv_path=env_path, override=False)
    except Exception:
        pass

    app_env = (os.getenv("APP_ENV") or "development").strip() or "development"
    gemini_model = (os.getenv("GEMINI_MODEL") or "Not set").strip() or "Not set"
    api_key_configured = bool((os.getenv("GEMINI_API_KEY") or "").strip())

    return {
        "app_env": app_env,
        "gemini_model": gemini_model,
        "api_key_configured": api_key_configured,
    }


def init_session_state() -> None:
    """Initialize required Streamlit session state keys once per session."""
    defaults: dict[str, Any] = {
        "messages": [],
        "uploaded_docs": [],
        "rejected_docs": [],
        "uploader_version": 0,
        "input_warning": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_conversation() -> None:
    """Clear conversation messages while keeping staged documents intact."""
    st.session_state["messages"] = []
    st.session_state["input_warning"] = None


def main() -> None:
    """Configure and render the BigBro-AI Streamlit application."""
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=":material/smart_toy:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    try:
        init_session_state()
        app_status = load_app_status()
        render_sidebar(app_status=app_status, on_new_chat=reset_conversation)
        render_chat_area(on_clear_conversation=reset_conversation)
    except Exception:
        st.error(
            "BigBro-AI encountered an unexpected UI error. "
            "Please refresh the page and try again."
        )


if __name__ == "__main__":
    main()
