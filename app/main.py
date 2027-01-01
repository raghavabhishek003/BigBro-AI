"""Entry point for the BigBro-AI Streamlit RAG application."""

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
DEFAULT_CHROMA_DIR = "data/chroma_db"
DEFAULT_COLLECTION = "bigbro_ai_documents"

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


@st.cache_resource(show_spinner=False)
def get_vector_store() -> Any:
    """Create and share a single persistent ChromaDB VectorStore instance."""
    from src.memory.vector_store import VectorStore

    persist_dir = str(PROJECT_ROOT / DEFAULT_CHROMA_DIR)
    return VectorStore(
        persist_directory=persist_dir,
        collection_name=DEFAULT_COLLECTION,
    )


@st.cache_resource(show_spinner=False)
def get_embedder() -> Any:
    """Lazily load and cache the SentenceTransformer embedder once per server."""
    from src.embeddings.embedder import Embedder

    return Embedder()


def get_ingestion_pipeline() -> Any:
    """Return a session-reused IngestionPipeline backed by shared resources."""
    if st.session_state.get("ingestion_pipeline") is None:
        from src.ingestion.ingestion_pipeline import IngestionPipeline
        from src.ingestion.text_chunker import TextChunker

        st.session_state["ingestion_pipeline"] = IngestionPipeline(
            chunker=TextChunker(),
            embedder=get_embedder(),
            vector_store=get_vector_store(),
        )
    return st.session_state["ingestion_pipeline"]


def get_rag_engine() -> Any:
    """Return a session-reused RAGEngine backed by shared resources."""
    if st.session_state.get("rag_engine") is None:
        from src.generation.generator import Generator
        from src.retrieval.retriever import Retriever
        from src.routing.rag_engine import RAGEngine

        retriever = Retriever(
            embedder=get_embedder(),
            vector_store=get_vector_store(),
        )
        generator = Generator()
        st.session_state["rag_engine"] = RAGEngine(
            retriever=retriever,
            generator=generator,
        )
    return st.session_state["rag_engine"]


def get_stored_chunk_count() -> int:
    """Return the number of chunks currently stored in ChromaDB."""
    return int(get_vector_store().count())


def init_session_state() -> None:
    """Initialize required Streamlit session state keys once per session."""
    defaults: dict[str, Any] = {
        "messages": [],
        "uploaded_docs": [],
        "rejected_docs": [],
        "ingestion_records": {},
        "uploader_version": 0,
        "input_warning": None,
        "input_info": None,
        "rag_engine": None,
        "ingestion_pipeline": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_conversation() -> None:
    """Clear conversation messages while keeping indexed documents intact."""
    st.session_state["messages"] = []
    st.session_state["input_warning"] = None
    st.session_state["input_info"] = None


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
        render_sidebar(
            app_status=app_status,
            on_new_chat=reset_conversation,
            get_pipeline=get_ingestion_pipeline,
            get_stored_chunk_count=get_stored_chunk_count,
        )
        try:
            stored_chunk_count = get_stored_chunk_count()
        except Exception:
            stored_chunk_count = 0
        render_chat_area(
            on_clear_conversation=reset_conversation,
            get_rag_engine=get_rag_engine,
            stored_chunk_count=stored_chunk_count,
        )
    except Exception:
        st.error(
            "BigBro-AI encountered an unexpected UI error. "
            "Please refresh the page and try again."
        )


if __name__ == "__main__":
    main()
