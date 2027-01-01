"""Answer generation for BigBro-AI using the Google GenAI (Gemini) SDK."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

DEFAULT_MODEL = "gemini-2.5-flash"
MAX_HISTORY_MESSAGES = 6

SYSTEM_INSTRUCTION = (
    "You are BigBro-AI, a helpful and accurate study and coding assistant. "
    "Answer questions using ONLY the provided PDF context. "
    "Do not invent facts or assume information that is not in the context. "
    "If the answer is not available in the uploaded documents, clearly state "
    "that the information is not found in the uploaded documents. "
    "Keep your answers clear, concise, and easy to understand. "
    "Whenever possible, cite the source filename and page number "
    "(for example: Source: notes.pdf, Page 2)."
)


class GeneratorError(Exception):
    """Base exception for answer generation errors."""


class ConfigurationError(GeneratorError):
    """Raised when Gemini API or model configuration is missing or invalid."""


class GenerationError(GeneratorError):
    """Raised when Gemini API invocation fails or returns an invalid response."""


class Generator:
    """Generates grounded answers from retrieved PDF chunks via Gemini."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        client: Any | None = None,
        temperature: float = 0.2,
    ) -> None:
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not (0.0 <= float(temperature) <= 2.0)
        ):
            raise ConfigurationError("Temperature must be a number between 0.0 and 2.0.")

        # Avoid touching .env when a client is injected (e.g., in unit tests).
        if client is None:
            load_dotenv(override=False)

        resolved_model = (
            model_name
            if model_name is not None
            else (os.getenv("GEMINI_MODEL") or DEFAULT_MODEL)
        ).strip()
        if not resolved_model:
            raise ConfigurationError("GEMINI_MODEL cannot be empty.")

        self.model_name = resolved_model
        self.temperature = float(temperature)

        if client is not None:
            self.client = client
            return

        resolved_key = (
            api_key if api_key is not None else (os.getenv("GEMINI_API_KEY") or "")
        ).strip()
        if not resolved_key:
            raise ConfigurationError(
                "GEMINI_API_KEY is not configured. Set it in your .env file."
            )

        try:
            self.client = genai.Client(api_key=resolved_key)
        except Exception as exc:
            raise ConfigurationError(
                "Failed to initialize Gemini client."
            ) from exc

    @staticmethod
    def _validate_question(question: str) -> str:
        if not isinstance(question, str):
            raise ValueError("Question must be a string.")

        cleaned = question.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty or whitespace.")

        return cleaned

    @staticmethod
    def _format_chunk(index: int, chunk: Any) -> str:
        """Format a RetrievedChunk object or compatible dict into context text."""
        if isinstance(chunk, dict):
            metadata = chunk.get("metadata") if isinstance(chunk.get("metadata"), dict) else {}
            text = str(chunk.get("text") or chunk.get("document") or "").strip()
            source = str(chunk.get("source") or metadata.get("source") or "unknown").strip()
            page_number = chunk.get("page_number", metadata.get("page_number"))
            chunk_index = chunk.get("chunk_index", metadata.get("chunk_index"))
        else:
            text = str(getattr(chunk, "text", "") or "").strip()
            source = str(getattr(chunk, "source", "") or "unknown").strip()
            page_number = getattr(chunk, "page_number", None)
            chunk_index = getattr(chunk, "chunk_index", None)

        page_label = str(page_number) if page_number is not None else "unknown"
        header = f"[Context {index} | Source: {source} | Page: {page_label}"
        if chunk_index is not None:
            header += f" | Chunk: {chunk_index}"
        header += "]"
        return f"{header}\n{text}"

    @staticmethod
    def _format_history(chat_history: list[dict[str, Any]] | None) -> str:
        """Format the most recent valid conversation turns, if provided."""
        if not chat_history:
            return ""

        formatted_turns: list[str] = []
        for entry in chat_history[-MAX_HISTORY_MESSAGES:]:
            if not isinstance(entry, dict):
                continue
            role = str(entry.get("role", "")).strip().lower()
            content = str(entry.get("content", "")).strip()
            if not content:
                continue
            label = "User" if role == "user" else "Assistant"
            formatted_turns.append(f"{label}: {content}")

        return "\n".join(formatted_turns)

    def build_prompt(
        self,
        question: str,
        retrieved_chunks: list[Any],
        chat_history: list[dict[str, Any]] | None = None,
    ) -> str:
        """Construct a structured, citation-friendly RAG prompt."""
        sections: list[str] = [
            "## Instructions\n"
            "- Answer using ONLY the retrieved PDF context below.\n"
            "- Do not invent or guess information.\n"
            "- If the answer is not in the uploaded documents, clearly say so.\n"
            "- Keep the answer clear and understandable.\n"
            "- Cite source filenames and page numbers where possible."
        ]

        history_text = self._format_history(chat_history)
        if history_text:
            sections.append(f"## Conversation History\n{history_text}")

        if retrieved_chunks:
            formatted_chunks = [
                self._format_chunk(idx, chunk)
                for idx, chunk in enumerate(retrieved_chunks, start=1)
            ]
            context_block = "\n\n".join(formatted_chunks)
        else:
            context_block = (
                "No relevant PDF context was retrieved from the uploaded documents."
            )

        sections.append(f"## Retrieved PDF Context\n{context_block}")
        sections.append(f"## User Question\n{question}")
        sections.append("## Answer")

        return "\n\n".join(sections)

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[Any],
        chat_history: list[dict[str, Any]] | None = None,
    ) -> str:
        """Generate a grounded answer string using Gemini.

        Args:
            question: User's natural-language question.
            retrieved_chunks: Ordered list of ``RetrievedChunk`` objects or dicts.
            chat_history: Optional list of ``{"role": ..., "content": ...}`` dicts.

        Returns:
            Generated answer text as a non-empty string.

        Raises:
            ValueError: If input arguments have invalid types or an empty question.
            GenerationError: If the Gemini API call fails or returns empty/invalid output.
        """
        cleaned_question = self._validate_question(question)

        if not isinstance(retrieved_chunks, list):
            raise ValueError("retrieved_chunks must be a list.")

        if chat_history is not None and not isinstance(chat_history, list):
            raise ValueError("chat_history must be a list or None.")

        prompt = self.build_prompt(
            question=cleaned_question,
            retrieved_chunks=retrieved_chunks,
            chat_history=chat_history,
        )

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=self.temperature,
        )

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config,
            )
        except Exception as exc:
            raise GenerationError(
                f"Failed to generate answer with model '{self.model_name}': {exc}"
            ) from exc

        answer = getattr(response, "text", None)
        if not isinstance(answer, str) or not answer.strip():
            raise GenerationError(
                "Gemini returned an empty or invalid response."
            )

        return answer.strip()
